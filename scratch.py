
import numpy as np
from math import prod

from op import AddOp, MulOp, RsqrtOp, SoftmaxOp, GELUOp, LayerNormOp, MatMulOp, PermuteOp, TransposeOp, CrossEntropyLossOp
from op import ScaledDotProductAttenOp, FusedLinearCrossEntropyOp, FusedMLPOp, FusedQKVProjOp, FlashAttentionOp
from op import FusedRMSNormLinearCrossEntropyOp
from gemm import FP16_QUANT_BUDGET_BYTES, get_fp16_gemm_config, fp16_gemm_k_tile, build_fp16_k_tile_configs, get_cuda_gemm_config

def align_up(n, align=64):
	return (n + align - 1) // align * align

def nbytes_of(shape, dtype):
	return prod(shape) * np.dtype(dtype).itemsize

def _reduce_keepdims_shape(shape, axis):
	shape = list(shape)
	shape[axis % len(shape)] = 1 
	return tuple(shape)

def _matmul_dw_shape(x_shape, grad_shape):
	batch = np.broadcast_shapes(x_shape[:-2], grad_shape[:-2])
	return batch + (x_shape[-1], grad_shape[-1])

def _matmul_acc_shape(x_shape, out_shape):
	dw_shape = _matmul_dw_shape(x_shape, out_shape)
	return x_shape if prod(x_shape) >= prod(dw_shape) else dw_shape

def arena_view_u8(arena_u8, offset, shape, dtype):
	dt = np.dtype(dtype)
	nbytes = prod(shape) * dt.itemsize
	end = offset + nbytes
	if end > arena_u8.nbytes:
		raise RuntimeError(f"scratch overflow: need {end}, have {arena_u8.nbytes}")
	return np.ndarray(shape, dtype=dt, buffer=arena_u8.data, offset=int(offset))

class ScratchLayout:
	__slots__ = ("slots", "nbytes", "gemm_configs")
	def __init__(self, slots, nbytes, gemm_configs=None):
		self.slots = slots 
		self.nbytes = nbytes
		self.gemm_configs = {} if gemm_configs is None else gemm_configs

class ScratchViews:
	__slots__ = ('_views', "gemm_configs")
	def __init__(self, views, gemm_configs=None):
		self._views = views
		self.gemm_configs = {} if gemm_configs is None else gemm_configs
	def __getitem__(self, key):
		return self._views[key]

class ScratchArena:
	__slots__ = ("nbytes", "storage")
	def __init__(self, nbytes, allocator):
		self.nbytes = int(nbytes)
		self.storage = allocator.alloc((self.nbytes,), np.uint8)
	def bind(self, layout, allocator):
		if layout is None:
			return None 
		views = {}
		for name, (off, shape, dtype) in layout.slots.items():
			views[name] = allocator.view(self.storage, off, shape, dtype)
		return ScratchViews(views, layout.gemm_configs)

def pack_slots(slot_specs, align=64):
	offset = 0
	slots = {}
	for name, shape, dtype in slot_specs:
		offset = align_up(offset, align)
		slots[name] = (offset, tuple(shape), np.dtype(dtype))
		offset += nbytes_of(shape, dtype)
	return ScratchLayout(slots, align_up(offset, align))

def pack_slots_reuse(groups, align=64):
	offset = 0  
	slots = {}
	for group in groups:
		offset = align_up(offset, align)
		max_n = 0
		for name, shape, dtype in group:
			n = nbytes_of(shape, dtype)
			max_n = max(max_n, n)
			slots[name] = (offset, tuple(shape), np.dtype(dtype))
		offset += max_n  
	return ScratchLayout(slots, align_up(offset, align))

def fp16_gemm_quant_size(*tiled_cfgs, reuse_bytes=0):
	need = max((cfg["quant_bytes"] for cfg in tiled_cfgs), default=0)
	return 0 if need <= reuse_bytes else align_up(need, 64)

def fp16_quant_bytes(rows, cols, scale_len, elem_bytes=2):
	return align_up(rows * cols * elem_bytes, 16) + align_up(scale_len * 4, 16)

def plan_node_scratch(node, use_gemm="fp32", device_info=1, use_bf16=False):
	use_fp16_gemm = use_gemm in ("fp16", "fp8")
	use_fp8_gemm = (use_gemm == "fp8")
	tc16_gemm = "fp16" if use_fp16_gemm else "fp32"
	op = node.op 
	inputs, outputs = node.inputs, node.outputs
	fwd, bwd = None, None 

	if isinstance(op, AddOp):
		x, y = inputs[0], inputs[1]
		bwd = pack_slots_reuse([
			[('tmp_x', x.shape, x.dtype)],
			[('tmp_y', y.shape, y.dtype)],
		])
	elif isinstance(op, MulOp):
		x, y, out = inputs[0], inputs[1], outputs[0]
		bwd = pack_slots_reuse([
			[('full', out.shape, out.dtype)],
			[('red_x', x.shape, x.dtype), ('red_y', y.shape, y.dtype)],
		])
	elif isinstance(op, RsqrtOp):
		x = inputs[0]
		fwd = pack_slots([("tmp", x.shape, x.dtype)])
	elif isinstance(op, SoftmaxOp):
		out = outputs[0]
		red = _reduce_keepdims_shape(out.shape, op.dim)
		fwd = pack_slots([("max", red, out.dtype), ("sum", red, out.dtype)])
		bwd = pack_slots_reuse([
			[('dot', red, out.dtype)],
			[('t', out.shape, out.dtype)],
		])
	elif isinstance(op, GELUOp):
		x = inputs[0]
		fwd = pack_slots_reuse([[("buf", x.shape, x.dtype)],
		])
		bwd = pack_slots_reuse([
			[('buf', x.shape, x.dtype)],
			[('acc', x.shape, x.dtype)],
		])
	elif isinstance(op, LayerNormOp):
		x, gamma, beta = inputs[0], inputs[1], inputs[2]
		axis = op.normalized_dim 
		red = _reduce_keepdims_shape(x.shape, axis)
		fwd = pack_slots_reuse([
			[("red", red, x.dtype)],
			[("full", x.shape, x.dtype)],
		])
		bwd = pack_slots_reuse([
			[('red', red, x.dtype)],
			[('full', x.shape, x.dtype)],
			[('red2', red, x.dtype)],
			[('full2', x.shape, x.dtype)],
			[('full3', x.shape, x.dtype)],
			[('gamma_tmp', gamma.shape, gamma.dtype), ('beta_tmp', beta.shape, beta.dtype)],
		])
	elif isinstance(op, CrossEntropyLossOp):
		logits = inputs[0]
		red = _reduce_keepdims_shape(logits.shape, -1)
		fwd = pack_slots_reuse([
			[("red", red, logits.dtype)],
			[('full', logits.shape, logits.dtype)],
		])
		bwd = pack_slots_reuse([
			[('red', red, logits.dtype)],
			[('full', logits.shape, logits.dtype)],
		])
	elif isinstance(op, MatMulOp):
		x, out = inputs[0], outputs[0]
		if x.requires_grad or inputs[1].requires_grad or out.requires_grad:
			dw_shape = _matmul_dw_shape(x.shape, out.shape)
			acc_shape = _matmul_acc_shape(x.shape, out.shape)
			bwd = pack_slots_reuse([
				[('acc', acc_shape, out.dtype)],
				[('tmp', dw_shape, out.dtype)],
			])
	elif isinstance(op, PermuteOp):
		x = inputs[0]
		bwd = pack_slots([('t', x.shape, x.dtype)])
	elif isinstance(op, TransposeOp):
		x = inputs[0]
		bwd = pack_slots([('t', x.shape, x.dtype)])
	elif isinstance(op, ScaledDotProductAttenOp):
		q = inputs[0]
		B, H, T, D = q.shape 
		fwd = pack_slots_reuse([
			[('attn', (B, H, T, T), q.dtype)],
			[('row_sum', (B, H, T, 1), q.dtype), ('row_max', (B, H, T, 1), q.dtype)],
			[('mask', (T, T), bool)],
		])
		bwd = pack_slots_reuse([
			[('probs', (B, H, T, T), q.dtype)],
			[('work', (B, H, T, T), q.dtype)],
			[('tmp', (B, H, T, T), q.dtype)],
			[('row_sum', (B, H, T, 1), q.dtype), ('row_max', (B, H, T, 1), q.dtype)],
			[('tmp_v', (B, H, T, D), q.dtype), ('tmp_q', (B, H, T, D), q.dtype), ('tmp_k', (B, H, T, D), q.dtype)],
			[('mask', (T, T), bool)],
		])
	elif isinstance(op, FusedLinearCrossEntropyOp):
		x, w = inputs[0], inputs[1]
		V = w.shape[0]
		C = x.shape[-1]
		N = prod(x.shape[:-1])
		logits_budget_elements = max(V, 8*N*C)
		logits_rows = max(1, min(512, logits_budget_elements//V, N))

		if x.device == "mps":
			vocab_blocks = (V+95)//96
			slots = [
				('row_loss', (N, 1), x.dtype),
				('lse',      (N, 1), x.dtype),
				('logits',   (logits_rows, V), x.dtype),
			]

			configs = {}
			row_sizes = [logits_rows]
			if N % logits_rows:
				row_sizes.append(N % logits_rows)
			ce_fp16 = use_fp16_gemm and len(inputs) == 3
			gemm_dtype = "fp16" if ce_fp16 else "fp32"
			dl_lda = (2 * V) if ce_fp16 else None
			for rows in row_sizes:
				configs[("logits", rows, False)] = get_fp16_gemm_config(M=rows, N=V, K=C, with_accum=False, b_transpose=True, dtype=gemm_dtype)
			if x.requires_grad:
				# dx[rows, C] = dlogits[rows, V] @ W[V, C]
				for rows in row_sizes:
					configs[("dx", rows, False)] = get_fp16_gemm_config(M=rows, N=C, K=V, with_accum=False, b_transpose=False, dtype=gemm_dtype, lda=dl_lda)
			if w.requires_grad:
				# dW[V,C] += dlogits.T[V,rows] @ X[rows,C]
				for rows in row_sizes:
					for accum in (False, True):
						configs["dw", rows, accum] = get_fp16_gemm_config(M=V, N=C, K=rows, with_accum=accum, a_transpose=True, b_transpose=False, dtype=gemm_dtype, lda=dl_lda)

			capacity = logits_rows * V
			tile_rows = min(logits_rows, capacity - C)
			tile_v = min(V, capacity // (tile_rows + C))
			tile_row_sizes = [tile_rows] + ([N % tile_rows] if N % tile_rows else [])
			tile_col_sizes = [tile_v] + ([V % tile_v] if V % tile_v else [])
			for rows in tile_row_sizes:
				for cols in tile_col_sizes:
					configs[("logits_tile", rows, cols)] = get_fp16_gemm_config(M=rows, N=cols, K=C, with_accum=False, b_transpose=True, dtype="fp32")
					for accum in (False, True):
						configs[("dw_tile", cols, rows, accum)] = get_fp16_gemm_config(M=cols, N=C, K=rows, with_accum=accum, a_transpose=True, b_transpose=False, dtype="fp32")

			if ce_fp16:
				sdl_len = max(2, logits_rows, V) if (x.requires_grad or w.requires_grad) else 2
				quant_bytes = align_up(N*C*2, 16) + align_up(V*C*2, 16) + align_up(max(logits_rows, C)*4, 16) + align_up(max(V, C)*4, 16) + align_up(sdl_len*4, 16)
				slots.append(("gemm_quant", (quant_bytes,), np.uint8))

			fwd = pack_slots(slots)
			fwd.gemm_configs = configs
			bwd = None
		elif x.device == "cuda":
			slots = [
				('row_loss', (N, 1), x.dtype),
				('lse',      (N, 1), x.dtype),
				('logits',   (logits_rows, V), x.dtype),
			]
			dw_bf16 = w.requires_grad and str(getattr(w, "grad_dtype", "")).lower() in ("bf16", "bfloat16")
			mlp_node = x.op.inputs[1].op if (x.op is not None and x.op.op.op_name == "Add" and len(x.op.inputs) == 2) else None
			has_dw_fp32 = False
			if dw_bf16 and N > logits_rows and mlp_node is not None and mlp_node.op.op_name == "FusedRMSNormMLP":
				H = mlp_node.inputs[-2].shape[1] // 2
				mlp_bwd_bytes = align_up(N * 2 * H * 4, 64) + align_up(N * H * 4, 64)
				ce_base_bytes = 2 * align_up(N * 4, 64) + align_up(logits_rows * V * 4, 64)
				if ce_base_bytes + align_up(V * C * 4, 64) <= mlp_bwd_bytes:
					slots.append(('dw_fp32', (V, C), np.float32))
					has_dw_fp32 = True
			if use_fp16_gemm and not use_bf16:
				quant_bytes = (1024
					+ align_up(logits_rows * C * 2, 16)
					+ align_up(V * C * 2, 16)
					+ align_up(max(logits_rows, C) * 4, 16)
					+ align_up(max(V, C) * 4, 16)
					+ align_up(max(logits_rows, V) * 4, 16))
				slots.append(('gemm_quant', (align_up(quant_bytes, 64),), np.uint8))
			ce_block_x = 256 if V <= 8192 else (512 if V <= 16384 else 1024)
			dx_ws_splits = (V // (2 * C)) if (use_bf16 and (V & 1) == 0) else 1
			configs = {"has_dw_fp32": has_dw_fp32, "ce_block_x": ce_block_x}
			row_sizes = [logits_rows] + ([N % logits_rows] if N % logits_rows else [])
			for rows in row_sizes:
				configs[("logits", rows)] = get_cuda_gemm_config(M=rows, N=V, K=C, b_transpose=True, device_info=device_info, 
					use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16)
				if x.requires_grad:
					configs[("dx", rows)] = get_cuda_gemm_config(M=rows, N=C, K=V, b_transpose=False, device_info=device_info, 
						max_ws_splits=dx_ws_splits, use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16, out_bf16=use_bf16)
				if w.requires_grad:
					configs[("dw", rows)] = get_cuda_gemm_config(M=V, N=C, K=rows, a_transpose=True, device_info=device_info, 
						use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16)

			if w.requires_grad and N > logits_rows and not has_dw_fp32:
				capacity = logits_rows * V
				raw_tr = min(logits_rows, max(1, (capacity - C) // (2 if use_bf16 else 1)))
				tile_rows = ((raw_tr // 8) * 8 or raw_tr) if use_bf16 else raw_tr
				raw_tv = max(1, min(V, capacity // ((2 if use_bf16 else 1) * tile_rows + C)))
				tile_v = (raw_tv // 128) * 128 if raw_tv >= 128 else ((raw_tv // 4) * 4 or raw_tv)
				configs["ce_tile_shape"] = (tile_rows, tile_v)
				tile_row_sizes = [tile_rows] + ([N % tile_rows] if N % tile_rows else [])
				tile_col_sizes = [tile_v] + ([V % tile_v] if V % tile_v else [])
				for rows in tile_row_sizes:
					for cols in tile_col_sizes:
						configs[("logits_tile", rows, cols)] = get_cuda_gemm_config(M=rows, N=cols, K=C, b_transpose=True, device_info=device_info, 
							use_gemm=tc16_gemm, use_bf16=use_bf16)
						configs[("dw_tile", cols, rows)] = get_cuda_gemm_config(M=cols, N=C, K=rows, a_transpose=True, device_info=device_info, 
							use_gemm=tc16_gemm, use_bf16=use_bf16)

			fwd = pack_slots(slots)
			fwd.gemm_configs = configs
			bwd = None
		else:
			fwd = pack_slots_reuse([
				[('logits', (1024, V), x.dtype)],
				[('max', (1024, 1), x.dtype), ('sum', (1024, 1), x.dtype)],
			])
			bwd = pack_slots_reuse([
				[('probs', (1024,V), x.dtype)],
				[('max', (1024, 1), x.dtype), ('sum', (1024, 1), x.dtype)],
				[('tmp_dx', (1024, C), x.dtype), ('tmp_dw', (V, C), x.dtype)]
			])
	elif isinstance(op, FusedRMSNormLinearCrossEntropyOp):
		x, w, norm_weight, targets = inputs[:4]
		V = w.shape[0]
		C = x.shape[-1]
		N = prod(x.shape[:-1])

		if x.device == "mps":
			mlp_node = x.op.inputs[1].op if (x.op is not None and x.op.op.op_name == "Add" and len(x.op.inputs) == 2) else None
			if mlp_node is not None and mlp_node.op.op_name == "FusedRMSNormMLP":
				H = mlp_node.inputs[-2].shape[1] // 2
				avail_bytes = align_up(N * 2 * H * 4, 64) + align_up(N * H * 4, 64) - 2 * align_up(N * 4, 64) - 512
				raw_rows = max(1, min(512, avail_bytes // ((V + C + 1) * 4), N))
				logits_rows = (1 << (raw_rows.bit_length() - 1)) if raw_rows >= 64 else ((raw_rows // 16) * 16 if raw_rows >= 16 else raw_rows)
			else:
				logits_budget_elements = max(V, 8*N*C)
				logits_rows = max(1, min(512, logits_budget_elements//V, N))

			fwd = pack_slots_reuse([
				[("row_loss", (N, 1), x.dtype)],
				[("lse", (N, 1), x.dtype)],
				[("logits", (logits_rows, V), x.dtype)],
				[("x_norm", (logits_rows, C), x.dtype), ("dx_norm", (logits_rows, C), x.dtype)],
				[("inv_rms", (logits_rows, 1), x.dtype)],
			])
			bwd = None
		elif x.device == "cuda":
			l2_bytes = device_info[1] if isinstance(device_info, tuple) else (4 * 1024 * 1024)
			use_tc16 = bool(use_bf16 or use_fp16_gemm)
			xn_eb = 2 if use_bf16 else 4
			dl_ld = align_up(V, 8)
			need_dxn = bool(x.requires_grad or norm_weight.requires_grad)
			use_xg_xnorm = bool(use_bf16 and x.requires_grad and x.op is not None)
			base_rows = max(1, min(512, max(V, 8 * N * C) // V, N))
			dw_bf16 = w.requires_grad and str(getattr(w, "grad_dtype", "")).lower() in ("bf16", "bfloat16")
			mlp_node = x.op.inputs[1].op if (x.op is not None and x.op.op.op_name == "Add" and len(x.op.inputs) == 2) else None
			mlp_bwd_bytes = 0
			has_dw_fp32 = False
			if mlp_node is not None and mlp_node.op.op_name == "FusedRMSNormMLP":
				H = mlp_node.inputs[-2].shape[1] // 2
				mlp_bwd_bytes = align_up(N * 2 * H * 4, 64) + align_up(N * H * 4, 64)
				if dw_bf16 and N > base_rows and (2 * align_up(N * 4, 64) + align_up(base_rows * V * 4, 64) + align_up(V * C * 4, 64) <= mlp_bwd_bytes):
					has_dw_fp32 = True

			work_bytes = align_up(base_rows * V * 4, 64)
			min_r = min(N, 64)
			min_need = ((0 if use_xg_xnorm else align_up(min_r * C * xn_eb, 64))
				+ (align_up(min_r * dl_ld * 2, 64) + align_up(min_r * V * 4, 64) if use_tc16 else align_up(min_r * V * 4, 64))
				+ ((align_up(min_r * C * xn_eb, 64) + align_up(min_r * 4, 64)) if need_dxn else 0))
			if mlp_bwd_bytes > 0:
				q_est = (1024 + align_up(min(N, 4 * base_rows) * C * 2, 16) + align_up(V * C * 2, 16)
					+ align_up(max(min(N, 4 * base_rows), C) * 4, 16) + align_up(max(V, C) * 4, 16)
					+ align_up(max(min(N, 4 * base_rows), V) * 4, 16)) if (use_fp16_gemm and not use_bf16) else 0
				max_avail = mlp_bwd_bytes - 2 * align_up(N * 4, 64) - (align_up(V * C * 4, 64) if has_dw_fp32 else 0) - align_up(q_est, 64)
				if not has_dw_fp32 and not dw_bf16:
					work_bytes = max(work_bytes, min(max_avail, align_up(2 * base_rows * V * 4, 64)))
				work_bytes = max(work_bytes, min(max_avail, align_up(min_need, 64)))
			else:
				work_bytes = max(work_bytes, align_up(min_need, 64))

			l2_cap = max(4 * V, int(l2_bytes * 0.75))
			raw_sr = max(1, min(N, l2_cap // (4 * V)))
			sr_max = (raw_sr // 128) * 128 if raw_sr >= 128 else ((raw_sr // 16) * 16 if raw_sr >= 16 else raw_sr)
			min_bm = 128 if sr_max >= 128 else 1

			macro_rows, macro_subs = 1, (1,)
			cand_ms = ([N] if N < 128 or N % 128 == 0 else []) + list(range((N // 128) * 128, 0, -128)) + [N] + list(range(min(N, 127), 0, -1))
			seen_m = set()
			for m_cand in cand_ms:
				if m_cand <= 0 or m_cand > N or m_cand in seen_m:
					continue
				seen_m.add(m_cand)
				meta_b = 0 if use_xg_xnorm else align_up(m_cand * C * xn_eb, 64)
				dxn_b = (align_up(m_cand * C * xn_eb, 64) + align_up(m_cand * 4, 64)) if need_dxn else 0
				if not use_tc16:
					if meta_b + align_up(m_cand * V * 4, 64) + dxn_b <= work_bytes:
						macro_rows, macro_subs = m_cand, (m_cand,)
						break
					continue
				if meta_b + align_up(m_cand * dl_ld * 2, 64) + dxn_b > work_bytes:
					continue
				subs_tmp, r_cur, ok_m = [], 0, True
				while r_cur < m_cand:
					rem_r = m_cand - r_cur
					cap_r = min(rem_r, sr_max, (work_bytes - meta_b - 2 * r_cur * dl_ld) // (2 * dl_ld + 4 * V))
					if cap_r <= 0 or (rem_r >= min_bm and cap_r < min_bm):
						ok_m = False
						break
					sr_cur = rem_r if rem_r <= cap_r else ((cap_r // 128) * 128 if cap_r >= 128 else ((cap_r // 16) * 16 if cap_r >= 16 else cap_r))
					subs_tmp.append(sr_cur)
					r_cur += sr_cur
				if ok_m:
					macro_rows, macro_subs = m_cand, tuple(subs_tmp)
					break

			sub_map = {macro_rows: macro_subs}
			tail_m = N % macro_rows
			if tail_m:
				if not use_tc16:
					sub_map[tail_m] = (tail_m,)
				else:
					meta_t = 0 if use_xg_xnorm else align_up(tail_m * C * xn_eb, 64)
					subs_t, r_cur = [], 0
					while r_cur < tail_m:
						rem_r = tail_m - r_cur
						cap_r = min(rem_r, sr_max, (work_bytes - meta_t - 2 * r_cur * dl_ld) // (2 * dl_ld + 4 * V))
						sr_cur = rem_r if rem_r <= cap_r else ((cap_r // 128) * 128 if cap_r >= 128 else ((cap_r // 16) * 16 if cap_r >= 16 else cap_r))
						subs_t.append(sr_cur)
						r_cur += sr_cur
					sub_map[tail_m] = tuple(subs_t)

			slots = [
				('row_loss', (N, 1), x.dtype),
				('lse',      (N, 1), x.dtype),
				('logits',   (work_bytes // 4,), np.float32),
			]
			if has_dw_fp32:
				slots.append(('dw_fp32', (V, C), np.float32))
			if use_fp16_gemm and not use_bf16:
				quant_bytes = (1024
					+ align_up(macro_rows * C * 2, 16)
					+ align_up(V * C * 2, 16)
					+ align_up(max(macro_rows, C) * 4, 16)
					+ align_up(max(V, C) * 4, 16)
					+ align_up(max(macro_rows, V) * 4, 16))
				slots.append(('gemm_quant', (align_up(quant_bytes, 64),), np.uint8))

			ce_block_x = 256 if V <= 8192 else (512 if V <= 16384 else 1024)
			configs = {
				"has_dw_fp32": has_dw_fp32,
				"ce_block_x": ce_block_x,
				"ce_macro_rows": macro_rows,
				"ce_use_xg_xnorm": use_xg_xnorm,
				"ce_subchunks": sub_map,
			}
			for sr in sorted({s for subs in sub_map.values() for s in subs}):
				configs[("logits", sr)] = get_cuda_gemm_config(M=sr, N=V, K=C, b_transpose=True, device_info=device_info,
					use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16)
			for rows in sub_map:
				if need_dxn:
					meta_r = 0 if use_xg_xnorm else align_up(rows * C * xn_eb, 64)
					used_r = meta_r + align_up(rows * (dl_ld * 2 if use_tc16 else V * 4), 64) + align_up(rows * C * xn_eb, 64) + align_up(rows * 4, 64)
					ws_dx = max(1, (work_bytes - used_r) // max(1, rows * C * 4)) if use_bf16 else 1
					configs[("dx", rows)] = get_cuda_gemm_config(M=rows, N=C, K=V, b_transpose=False, device_info=device_info,
						max_ws_splits=ws_dx, use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16, out_bf16=use_bf16)
				if w.requires_grad:
					configs[("dw", rows)] = get_cuda_gemm_config(M=V, N=C, K=rows, a_transpose=True, device_info=device_info,
						use_gemm=tc16_gemm, prequant_fp16=use_fp16_gemm, use_bf16=use_bf16)

			if w.requires_grad and N > macro_rows and not has_dw_fp32 and dw_bf16:
				capacity = work_bytes // 4
				xnf_row = (C + 1) // 2 if use_bf16 else C
				raw_tr = min(macro_rows, 512, max(1, (capacity - C - 16) // ((2 if use_bf16 else 1) + xnf_row)))
				tile_rows = ((raw_tr // 8) * 8 or raw_tr) if use_bf16 else raw_tr
				xn_tb = align_up(tile_rows * C * xn_eb, 64)
				rem_f = (work_bytes - xn_tb) // 4
				raw_tv = max(1, min(V, rem_f // ((2 if use_bf16 else 1) * tile_rows + C)))
				tile_v = (raw_tv // 128) * 128 if raw_tv >= 128 else ((raw_tv // 4) * 4 or raw_tv)
				configs["ce_tile_shape"] = (tile_rows, tile_v)
				for rows in ([tile_rows] + ([N % tile_rows] if N % tile_rows else [])):
					for cols in ([tile_v] + ([V % tile_v] if V % tile_v else [])):
						configs[("logits_tile", rows, cols)] = get_cuda_gemm_config(M=rows, N=cols, K=C, b_transpose=True, device_info=device_info,
							use_gemm=tc16_gemm, use_bf16=use_bf16)
						configs[("dw_tile", cols, rows)] = get_cuda_gemm_config(M=cols, N=C, K=rows, a_transpose=True, device_info=device_info,
							use_gemm=tc16_gemm, use_bf16=use_bf16)

			fwd = pack_slots(slots)
			fwd.gemm_configs = configs
			bwd = None
		else:
			fwd = pack_slots_reuse([
				[("logits", (N, V), x.dtype)],
				[("x_norm", (N, C), x.dtype)],
				[("inv_rms", (N, 1), x.dtype)],
				[("max", (N, 1), x.dtype)], 
				[("sum", (N, 1), x.dtype)], 
				[("target_logits", (N, 1), x.dtype)],
			])
			bwd = pack_slots_reuse([
				[("logits", (N, V), x.dtype)],
				[("x_norm", (N, C), x.dtype)],
				[("dx_norm", (N, C), x.dtype)],
				[("inv_rms", (N, 1), x.dtype)],
				[("max", (N, 1), x.dtype), ("sum", (N, 1), x.dtype)],
				[("tmp_x", (N, C), x.dtype)],
				[("tmp_dw", (V, C), x.dtype)],
				[("tmp_dgamma", (C,), x.dtype)],
			])
	elif isinstance(op, FusedMLPOp):
		x, w1, b1, w2, b2 = inputs
		C4 = w1.shape[-1]
		h_shape = x.shape[:-1] + (C4,)
		fwd = pack_slots([
			('h1', h_shape, x.dtype),
			('h2', h_shape, x.dtype),
			('tmp', h_shape, x.dtype),
		])
		bwd = pack_slots([
			('h1', h_shape, x.dtype),
			('h2', h_shape, x.dtype),
			('dh_buf', h_shape, x.dtype),
			('tmp1', h_shape, x.dtype),
			('tmp2', h_shape, x.dtype),
			('tmp_dx', x.shape, x.dtype),
			('tmp_dw1', w1.shape, x.dtype),
			('tmp_dw2', w2.shape, x.dtype),
			('tmp_db1', b1.shape, x.dtype),
			('tmp_db2', b2.shape, x.dtype),
		])
	elif type(op).__name__ == "FusedQKVProjOp":
		x = inputs[0]
		B, T, C = x.shape
		fwd = pack_slots([
			('tmp_q', (B, T, C), x.dtype),
			('tmp_k', (B, T, C), x.dtype),
			('tmp_v', (B, T, C), x.dtype),
		])
		bwd = pack_slots_reuse([
			[('tmp_dq', (B, T, C), x.dtype)],
			[('tmp_dk', (B, T, C), x.dtype)],
			[('tmp_dv', (B, T, C), x.dtype)],
			[('tmp_dx', (B, T, C), x.dtype)],
			[('tmp_dx_k', (B, T, C), x.dtype), ('tmp_dx_v', (B, T, C), x.dtype)],
		])
	elif type(op).__name__ == "FusedRMSNormMLPOp":
		if len(inputs) == 3:
			x, wgu, wdown = inputs
		elif len(inputs) == 4:
			x, norm_weight, wgu, wdown = inputs
		H = wgu.shape[1] // 2
		gu_shape = x.shape[:-1] + (2*H,)
		hidden_shape = x.shape[:-1] + (H,)

		if x.device == "mps":
			fwd_slots = [
				('gu', gu_shape, x.dtype),
				('hidden', hidden_shape, x.dtype),
			]
			if use_fp16_gemm:
				N = prod(x.shape[:-1])
				C = x.shape[-1]
				H2 = wgu.shape[-1]
				gu_cap = (N * H2 * 4) & ~15
				hid_cap = (N * H * 4) & ~15
				s1_bytes = align_up(N * 4, 16)
				xq_bytes = align_up(N * C * 2, 16)
				max_h2 = max(1, (hid_cap - s1_bytes - xq_bytes - 32) // (C * 2 + 4))
				h2_tile = min(H2, (max_h2 // 64) * 64 if max_h2 >= 64 else max(1, (max_h2 // 8) * 8))
				wgu_fwd_bytes = fp16_quant_bytes(C, h2_tile, h2_tile)

				max_cf = max(1, (gu_cap - 32) // (H * 2 + 4))
				c_fwd_tile = min(C, (max_cf // 64) * 64 if max_cf >= 64 else max(1, (max_cf // 8) * 8))
				wdown_fwd_bytes = fp16_quant_bytes(H, c_fwd_tile, c_fwd_tile)

				need_hid = max(align_up(N * H * 2, 16), xq_bytes + wgu_fwd_bytes) + s1_bytes
				if need_hid > hid_cap or wdown_fwd_bytes > gu_cap:
					fwd_slots.append(('gemm_quant', (align_up(s1_bytes + max(xq_bytes + wgu_fwd_bytes, wdown_fwd_bytes), 64),), np.uint8))

				h2_sizes = sorted({min(h2_tile, H2 - j0) for j0 in range(0, H2, h2_tile)})
				cf_sizes = sorted({min(c_fwd_tile, C - c0) for c0 in range(0, C, c_fwd_tile)})
				fwd = pack_slots(fwd_slots)
				fwd.gemm_configs = {
					"mlp_fwd_shape": (h2_tile, c_fwd_tile),
					"gu": {
						j: get_fp16_gemm_config(M=N, N=j, K=C, with_accum=False, a_transpose=False, b_transpose=False, dtype="fp16", ldd=H2)
						for j in h2_sizes
					},
					"out": {
						c: get_fp16_gemm_config(M=N, N=c, K=H, with_accum=False, a_transpose=False, b_transpose=False, dtype="fp16", ldd=C)
						for c in cf_sizes
					},
				}
			else:
				fwd = pack_slots(fwd_slots)
			bwd_slots = [
				('gu', gu_shape, x.dtype),
				('hidden', hidden_shape, x.dtype),
			]
			if use_fp16_gemm:
				N = prod(x.shape[:-1])
				C = x.shape[-1]
				H2 = wgu.shape[-1]
				gu_bf16 = wgu.requires_grad and str(getattr(wgu, "grad_dtype", "")).lower() in ("bf16", "bfloat16")
				chunk_rows = (N // 128) * 64 if N >= 128 else (max(4, (N // 8) * 4) if N >= 8 else 1)
				sdgu_bytes = align_up(N * 4, 16)
				hid_cap = (N * H * 4) & ~15
				cap_12 = hid_cap - sdgu_bytes
				head_bytes = max(align_up(N * H * 2, 16), align_up(chunk_rows * H * 4, 16))
				dout_bytes = fp16_quant_bytes(N, C, max(chunk_rows, C))
				rem_12 = cap_12 - head_bytes - dout_bytes
				h_tile = min(H, max(64, ((rem_12 - 32) // (C * 2 + 4) // 64) * 64))
				wdown_bytes = max(align_up(H * 4, 16), fp16_quant_bytes(h_tile, C, h_tile))

				xnorm_bytes = align_up(N * C * 4, 16)
				avail_3 = cap_12 - xnorm_bytes
				z_bytes = fp16_quant_bytes(N, C, C) + align_up(H2 * 4, 16)
				gu_tile_r = C
				step11_bytes = z_bytes if wgu.requires_grad else 0
				max_c = max(1, (avail_3 - 32) // (H2 * 2 + 4))
				c_tile = min(C, (max_c // 64) * 64 if max_c >= 64 else max(1, (max_c // 8) * 8))
				wgu_bytes = fp16_quant_bytes(c_tile, H2, c_tile)

				need_gu = xq_bytes + wgu_fwd_bytes + sdgu_bytes
				need_a = head_bytes + dout_bytes + wdown_bytes + sdgu_bytes
				need_b = xnorm_bytes + max(step11_bytes, wgu_bytes) + sdgu_bytes
				if max(need_gu, need_a, need_b) > hid_cap:
					bwd_slots.append(('gemm_quant', (align_up(max(xq_bytes + wgu_fwd_bytes, dout_bytes + wdown_bytes, step11_bytes, wgu_bytes) + sdgu_bytes, 64),), np.uint8))

				r_sizes = sorted({min(chunk_rows, N - r0) for r0 in range(0, N, chunk_rows)})
				h_sizes = sorted({min(h_tile, H - h0) for h0 in range(0, H, h_tile)})
				c_sizes = sorted({min(c_tile, C - c0) for c0 in range(0, C, c_tile)})
				bwd_configs = {
					"gu": fwd.gemm_configs["gu"],
					"mlp_shape": (h2_tile, chunk_rows, h_tile, c_tile, gu_tile_r, head_bytes, xnorm_bytes),
					"dhidden": {
						(r, h): get_fp16_gemm_config(M=r, N=h, K=C, a_transpose=False, b_transpose=True, dtype="fp16", ldd=H)
						for r in r_sizes for h in h_sizes
					},
					"dx_norm": {
						c: get_fp16_gemm_config(M=N, N=c, K=H2, a_transpose=False, b_transpose=True, dtype="fp16", lda=2*H2, ldd=C)
						for c in c_sizes
					},
				}
				if wdown.requires_grad:
					bwd_configs["dwdown"] = get_fp16_gemm_config(M=H, N=C, K=N, a_transpose=True, b_transpose=False, dtype="fp16")
				if wgu.requires_grad:
					bwd_configs["dwgu"] = get_fp16_gemm_config(M=C, N=H2, K=N, a_transpose=True, b_transpose=False, dtype="fp16", ldb=2*H2)
				bwd = pack_slots(bwd_slots)
				bwd.gemm_configs = bwd_configs
			else:
				bwd = pack_slots(bwd_slots)
		elif x.device == "cuda":
			N = prod(x.shape[:-1])
			C = x.shape[-1]
			H2 = wgu.shape[-1]

			fp8_wgu = bool(use_fp8_gemm) and ((C & 127) == 0) and ((H & 127) == 0)
			out_conf = get_cuda_gemm_config(
				M=N, N=C, K=H, device_info=device_info,
				use_gemm=("fp8" if fp8_wgu else tc16_gemm), prequant_fp16=use_fp16_gemm,
				use_bf16=use_bf16, out_bf16=use_bf16
			)
			wgu_qb = (fp16_quant_bytes(N, C, (C >> 7) * align_up(N, 4), 1) + fp16_quant_bytes(C, H2, (C >> 7) * (H2 >> 7), 1)) if fp8_wgu else 0
			out_qb = (fp16_quant_bytes(N, H, (H >> 7) * align_up(N, 4), 1) + fp16_quant_bytes(H, C, (H >> 7) * (C >> 7), 1)) if out_conf["bk"] == 128 else (fp16_quant_bytes(H, C, C) if (use_fp16_gemm and not use_bf16) else 0)
			fwd_qb = max(wgu_qb, out_qb) if fp8_wgu else ((fp16_quant_bytes(N, C, N) + fp16_quant_bytes(C, H2, H2)) if (use_fp16_gemm and not use_bf16) else 0)
			if use_bf16:
				fwd_slots = [('hidden', hidden_shape, np.uint16)]
				if fwd_qb > 0:
					fwd_slots.append(('gemm_quant', (align_up(fwd_qb, 64),), np.uint8))
			else:
				fwd_slots = [
					('gu', gu_shape, x.dtype),
					('hidden', hidden_shape, x.dtype),
				]
				if fwd_qb > ((N * H2 * 4) & ~15):
					fwd_slots.append(('gemm_quant', (align_up(fwd_qb, 64),), np.uint8))
			fwd = pack_slots(fwd_slots)
			fwd.gemm_configs = {"out": out_conf}

			def _bal_tile_bf16(raw_t, full_v):
				if raw_t < full_v and raw_t >= 128:
					r128 = (raw_t // 128) * 128
					nt = (full_v + r128 - 1) // r128
					bal = ((full_v + nt - 1) // nt + 127) // 128 * 128
					return bal if bal <= raw_t else r128
				return max(1, raw_t)
			fla_node = x.op
			recompute_fla = (fla_node is not None and fla_node.op.op_name == "FusedLinearAdd" and len(fla_node.inputs) == 4
				and fla_node.inputs[1].op is not None and fla_node.inputs[1].op.op.op_name == "FusedRMSNormFlashAttention")
			fp8_qkv_raw = (fp16_quant_bytes(N, C, (C >> 7) * align_up(N, 4), 1) + 3 * fp16_quant_bytes(C, C, (C >> 7) * (C >> 7), 1)) if (use_fp8_gemm and (C & 127) == 0) else 0
			fp8_qkv_b = fp8_qkv_raw if fp8_qkv_raw <= 8 * N * C else 0
			fa_stats_bytes = 0
			if recompute_fla and H >= 2 * C and fla_node.inputs[1].grad is not None and fla_node.inputs[1].op.scratch_bwd_layout is not None:
				sb = 2 * align_up(N * fla_node.inputs[1].op.op.n_head * 4, 256)
				gu_b = align_up(N * H2 * (2 if use_bf16 else np.dtype(x.dtype).itemsize), 64)
				hid_b0 = N * (max(H, C) * 4 if use_bf16 else H * np.dtype(x.dtype).itemsize)
				if hid_b0 > sb and gu_b + align_up(hid_b0 - sb, 64) >= fla_node.inputs[1].op.scratch_bwd_layout.nbytes:
					if use_bf16:
						xnb = align_up(N * C * 2, 64)
						min_sub = (N * 2 * min(128, H)) if wdown.requires_grad else 0
						wb0, wb1 = hid_b0 - xnb, hid_b0 - sb - xnb
						k0, k1 = wb0 >= xnb + min_sub, wb1 >= xnb + min_sub
						av0, av1 = (wb0 - xnb) if k0 else wb0, (wb1 - xnb) if k1 else wb1
						if (fp8_qkv_b <= hid_b0 - sb and k0 == k1 and av0 // max(1, C * H2 * 4) == av1 // max(1, C * H2 * 4)
								and _bal_tile_bf16(min(H, max(1, av0 // max(1, N * 2))), H) == _bal_tile_bf16(min(H, max(1, av1 // max(1, N * 2))), H)):
							fa_stats_bytes = sb
					elif use_fp16_gemm:
						xqb = align_up(N * C * 2, 16)
						t7b = align_up(N * 4, 16) + align_up(max(H2, C) * 4, 16) + align_up(C * H2 * 2, 16)
						mb = align_up(N * 4, 16) + align_up(C * 4, 16) + t7b
						ntot = max(max(1024 + xqb, max(N, H) * 4) + mb, align_up(N * C * 4, 16) + t7b)
						qkvb = fp16_quant_bytes(N, C, N) + 3 * fp16_quant_bytes(C, C, C)
						wb0, wb1 = (N * (H - C) * 4) & ~15, (hid_b0 - sb - N * C * 4) & ~15
						if wb1 >= ntot and qkvb <= ((hid_b0 - sb) & ~15):
							wf0, wf1 = (wb0 - mb) // 4, (wb1 - mb) // 4
							if ((wb0 - mb - xqb) // max(1, C * H2 * 4) == (wb1 - mb - xqb) // max(1, C * H2 * 4)
									and _bal_tile_bf16(min(H, wf0 // N), H) == _bal_tile_bf16(min(H, wf1 // N), H)
									and _bal_tile_bf16(min(N, max(1, wf0 // H)), N) == _bal_tile_bf16(min(N, max(1, wf1 // H)), N)):
								fa_stats_bytes = sb
					else:
						wf0, wf1 = N * (H - C), (hid_b0 - sb) // 4 - N * C
						if (fp8_qkv_b <= hid_b0 - sb and wf1 >= max(N * C, H) and (wf0 - N * C) // max(1, C * H2) == (wf1 - N * C) // max(1, C * H2)
								and (H + min(H, wf0 // N) - 1) // min(H, wf0 // N) == (H + min(H, wf1 // N) - 1) // min(H, wf1 // N)
								and (N + max(1, wf0 // H) - 1) // max(1, wf0 // H) == (N + max(1, wf1 // H) - 1) // max(1, wf1 // H)):
							fa_stats_bytes = sb
			hid_bytes = N * max(H, C) * 4 - fa_stats_bytes
			if use_bf16:
				bwd_slots = [
					('gu', gu_shape, np.uint16),
					('hidden', (hid_bytes // 4,), np.float32),
				]
			else:
				bwd_slots = [
					('gu', gu_shape, x.dtype),
					('hidden', ((N * H * 4 - fa_stats_bytes) // np.dtype(x.dtype).itemsize,) if fa_stats_bytes else hidden_shape, x.dtype),
				]
			bwd_configs = {"fa_stats_bytes": fa_stats_bytes}
			if recompute_fla:
				rfla_wb = hid_bytes - (align_up(N * C * 2, 64) if use_bf16 else N * C * 4)
				rfla_qb = fp16_quant_bytes(N, C, (C >> 7) * align_up(N, 4), 1) + fp16_quant_bytes(C, C, (C >> 7) * (C >> 7), 1)
				rfla_fp8 = use_fp8_gemm and ((C & 127) == 0) and ((C // fla_node.inputs[1].op.op.n_head) == 64) and (rfla_qb <= rfla_wb)
				bwd_configs["recompute_fla"] = get_cuda_gemm_config(M=N, N=C, K=C, device_info=device_info, fused_linear_add=True, use_gemm=("fp8" if rfla_fp8 else tc16_gemm), use_bf16=use_bf16)
			work_floats = ((N * H * 4 - fa_stats_bytes) // 4 - N * C) if recompute_fla else N * H

			if use_bf16:
				work_bytes = (hid_bytes - align_up(N * C * 2, 64)) if recompute_fla else hid_bytes
				xn_bytes = align_up(N * C * 2, 64)
				xn_cap = max(xn_bytes, align_up(wgu_qb, 64)) if fp8_wgu else xn_bytes
				min_sub = (N * 2 * min(128, H)) if wdown.requires_grad else 0
				keep_xn = work_bytes >= xn_cap + min_sub
				avail_bytes = (work_bytes - xn_cap) if keep_xn else work_bytes
				h_tile = _bal_tile_bf16(min(H, max(1, avail_bytes // max(1, N * 2))), H)
				fuse_gu_swiglu = bool(keep_xn and wdown.requires_grad and h_tile == H)
				need_bwd_gu = bool(wgu.requires_grad or x.requires_grad or (len(inputs) == 4 and inputs[1].requires_grad))
				bwd_configs["mlp_bf16_shape"] = (h_tile, avail_bytes, keep_xn, fuse_gu_swiglu)
				if not fuse_gu_swiglu:
					bwd_configs["gu"] = get_cuda_gemm_config(M=N, N=H2, K=C, device_info=device_info, use_bf16=True, out_bf16=True)
				if wdown.requires_grad:
					for h_sub in sorted({min(h_tile, H - h0) for h0 in range(0, H, h_tile)}):
						ws_dwdown = max(1, (avail_bytes - align_up(N * h_sub * 2, 16)) // max(1, h_sub * C * 4))
						bwd_configs[("dwdown", h_sub)] = get_cuda_gemm_config(M=h_sub, N=C, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwdown, use_bf16=True)
				if wgu.requires_grad:
					dwgu_ws_bytes = avail_bytes if keep_xn else max(0, work_bytes - xn_bytes)
					ws_dwgu = max(1, dwgu_ws_bytes // max(1, C * H2 * 4))
					bwd_configs["dwgu"] = get_cuda_gemm_config(M=C, N=H2, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwgu, use_bf16=True)
				need_dxn = bool(x.requires_grad or (len(inputs) == 4 and inputs[1].requires_grad))
				sub_need = 0
				if wdown.requires_grad:
					for h_sub in sorted({min(h_tile, H - h0) for h0 in range(0, H, h_tile)}):
						dc = bwd_configs[("dwdown", h_sub)]
						sub_need = max(sub_need, align_up(N * h_sub * 2, 16) + (dc["split_k"] * h_sub * C * 4 if dc["use_ws"] else 0))
				dwgu_need = (bwd_configs["dwgu"]["split_k"] * C * H2 * 4) if (wgu.requires_grad and bwd_configs["dwgu"]["use_ws"]) else 0
				dx_need = (N * C * 4) if need_dxn else 0
				xn_bwd = xn_cap if fuse_gu_swiglu else xn_bytes
				work_need = max(xn_bwd + max(sub_need, dwgu_need), dx_need) if keep_xn else max(xn_bytes + dwgu_need, sub_need, dx_need)
				hid_need = max(align_up((xn_bytes if recompute_fla else 0) + max(xn_bytes, work_need), 64), align_up(fp8_qkv_b, 64) if recompute_fla else 0)
				work_cap_bwd = hid_need - (xn_bytes if recompute_fla else 0)
				fp8_mlp_ok = use_fp8_gemm and ((C & 127) == 0) and ((H & 127) == 0)
				dh_qb = (fp16_quant_bytes(N, C, (C >> 7) * align_up(N, 4), 1) + fp16_quant_bytes(H, C, (H >> 7) * (C >> 7), 1)) if (need_bwd_gu and fp8_mlp_ok) else 0
				if need_bwd_gu:
					fp8_dh = fp8_mlp_ok and (((xn_cap + dh_qb) <= work_cap_bwd) if (keep_xn and not (fp8_wgu and fuse_gu_swiglu) and wgu.requires_grad) else (dh_qb <= work_cap_bwd))
					bwd_configs["dhidden"] = get_cuda_gemm_config(M=N, N=H, K=C, b_transpose=True, device_info=device_info, max_ws_splits=1, use_gemm=("fp8" if fp8_dh else "fp16"), use_bf16=True, out_bf16=2)
				if need_dxn:
					dxn_a_qb = align_up(fp16_quant_bytes(N, H2, (H2 >> 7) * align_up(N, 4), 1), 64)
					dxn_b_qb = align_up(fp16_quant_bytes(C, H2, (C >> 7) * (H2 >> 7), 1), 64)
					dxn_qb = dxn_a_qb + dxn_b_qb
					dgu_q_base = max(dxn_b_qb, align_up(dh_qb, 64) if (need_bwd_gu and bwd_configs["dhidden"]["bk"] == 128) else 0)
					dxn_chunk = N if (dgu_q_base + dxn_a_qb + xn_bytes <= work_cap_bwd) else min(N, 4864)
					inv_b = align_up(dxn_chunk * 4, 64) if (dxn_chunk < N and len(inputs) == 4 and inputs[1] is not None and inputs[1].requires_grad) else 0
					fuse_need = dgu_q_base + dxn_a_qb + align_up(dxn_chunk * C * 2, 64) + inv_b
					fuse_cap = work_bytes - fa_stats_bytes
					fuse_dgu = (need_bwd_gu and fp8_mlp_ok and dwgu_need == 0
						and not (keep_xn and not (fp8_wgu and fuse_gu_swiglu) and wgu.requires_grad)
						and (fuse_need <= fuse_cap))
					if fuse_dgu:
						hid_need = max(hid_need, align_up((xn_bytes if recompute_fla else 0) + fuse_need, 64))
						work_cap_bwd = hid_need - (xn_bytes if recompute_fla else 0)
					fp8_dxn = fuse_dgu or (fp8_mlp_ok and (dxn_qb <= work_cap_bwd) and (N * H2 * 2 >= N * C * 2))
					bwd_configs["dx_norm"] = get_cuda_gemm_config(M=N, N=C, K=H2, b_transpose=True, device_info=device_info, use_gemm=("fp8" if fp8_dxn else "fp16"), use_bf16=True, out_bf16=fp8_dxn, prequant_fp8=fuse_dgu)
					if fuse_dgu and dxn_chunk < N:
						for mr in sorted({min(dxn_chunk, N - r0) for r0 in range(0, N, dxn_chunk)}):
							bwd_configs[("dx_norm", mr)] = get_cuda_gemm_config(M=mr, N=C, K=H2, b_transpose=True, device_info=device_info, use_gemm="fp8", use_bf16=True, out_bf16=True, prequant_fp8=True)
				if hid_need != hid_bytes:
					bwd_slots[1] = ('hidden', (hid_need // 4,), np.float32)
				if fa_stats_bytes > 0 and (C // fla_node.inputs[1].op.op.n_head) == 64:
					fa_op = fla_node.inputs[1].op.op
					r_bytes = (2 * align_up(N * fa_op.n_head * 4, 64)) if getattr(fa_op, "qk_norm", False) else 0
					bwd_configs["fa_qkv_bytes"] = 3 * xn_bytes + r_bytes
			elif use_fp16_gemm:
				def _bal_tile(raw_t, full_v):
					if raw_t < full_v and raw_t >= 128:
						r128 = (raw_t // 128) * 128
						nt = (full_v + r128 - 1) // r128
						bal = ((full_v + nt - 1) // nt + 127) // 128 * 128
						return bal if bal <= raw_t else r128
					return max(1, raw_t)
				work_bytes = (work_floats * 4) & ~15
				xq_bytes = align_up(N * C * 2, 16)
				xnorm_bytes = align_up(N * C * 4, 16)
				sx_bytes = align_up(N * 4, 16)
				sz_bytes = align_up(C * 4, 16)
				tail7_bytes = align_up(N * 4, 16) + align_up(max(H2, C) * 4, 16) + align_up(C * H2 * 2, 16)
				meta_bytes = sx_bytes + sz_bytes + tail7_bytes
				need_total = max(max(1024 + xq_bytes, max(N, H) * 4) + meta_bytes, xnorm_bytes + tail7_bytes)
				qkv_qb = (fp16_quant_bytes(N, C, N) + 3 * fp16_quant_bytes(C, C, C)) if recompute_fla else 0
				if need_total > work_bytes or qkv_qb > ((N * H * 4) & ~15):
					work_cap = 1024 + xq_bytes
					bwd_slots.append(('gemm_quant', (align_up(max(work_cap + meta_bytes, qkv_qb), 64),), np.uint8))
					wf_eff = work_floats
				else:
					work_cap = work_bytes - meta_bytes
					wf_eff = work_cap // 4
				h_tile = _bal_tile(min(H, wf_eff // N), H)
				chunk_rows = _bal_tile(min(N, max(1, wf_eff // H)), N)
				bwd_configs["mlp_hgemm_shape"] = (h_tile, chunk_rows, work_cap)
				bwd_configs["gu"] = get_cuda_gemm_config(M=N, N=H2, K=C, device_info=device_info, use_gemm="fp16", prequant_fp16=True)
				if wdown.requires_grad:
					for h_sub in sorted({min(h_tile, H - h0) for h0 in range(0, H, h_tile)}):
						ws_dwdown = max(1, (wf_eff - N * h_sub) // max(1, h_sub * C))
						bwd_configs[("dwdown", h_sub)] = get_cuda_gemm_config(M=h_sub, N=C, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwdown, use_gemm="fp16")
				for rows in sorted({min(chunk_rows, N - r0) for r0 in range(0, N, chunk_rows)}):
					bwd_configs[("dhidden", rows)] = get_cuda_gemm_config(M=rows, N=H, K=C, b_transpose=True, device_info=device_info, use_gemm="fp16")
				if wgu.requires_grad:
					ws_dwgu = max(1, (work_cap - xq_bytes) // max(1, C * H2 * 4))
					bwd_configs["dwgu"] = get_cuda_gemm_config(M=C, N=H2, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwgu, use_gemm="fp16", prequant_fp16=True)
				if x.requires_grad or (len(inputs) == 4 and inputs[1].requires_grad):
					bwd_configs["dx_norm"] = get_cuda_gemm_config(M=N, N=C, K=H2, b_transpose=True, device_info=device_info, use_gemm="fp16", prequant_fp16=True)
			else:
				bwd_configs["gu"] = get_cuda_gemm_config(M=N, N=H2, K=C, device_info=device_info, use_gemm=tc16_gemm)
				h_tile = min(H, work_floats // N)
				chunk_rows = max(1, work_floats // H)
				h_sizes = sorted({min(h_tile, H - h0) for h0 in range(0, H, h_tile)})
				r_sizes = sorted({min(chunk_rows, N - r0) for r0 in range(0, N, chunk_rows)})
				if wdown.requires_grad:
					for h_sub in h_sizes:
						ws_dwdown = max(1, (work_floats - N * h_sub) // max(1, h_sub * C))
						bwd_configs[("dwdown", h_sub)] = get_cuda_gemm_config(M=h_sub, N=C, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwdown, use_gemm=tc16_gemm)
				for rows in r_sizes:
					bwd_configs[("dhidden", rows)] = get_cuda_gemm_config(M=rows, N=H, K=C, b_transpose=True, device_info=device_info, use_gemm=tc16_gemm)
				if wgu.requires_grad:
					ws_dwgu = max(1, (work_floats - N * C) // max(1, C * H2))
					bwd_configs["dwgu"] = get_cuda_gemm_config(M=C, N=H2, K=N, a_transpose=True, device_info=device_info, max_ws_splits=ws_dwgu, use_gemm=tc16_gemm)
				if x.requires_grad or (len(inputs) == 4 and inputs[1].requires_grad):
					bwd_configs["dx_norm"] = get_cuda_gemm_config(M=N, N=C, K=H2, b_transpose=True, device_info=device_info, use_gemm=tc16_gemm)
			bwd = pack_slots(bwd_slots)
			bwd.gemm_configs = bwd_configs
		else:
			fwd = pack_slots([
				# RMSNorm
				('inv_rms', x.shape[:-1] + (1,), x.dtype),
				('x_norm', x.shape, x.dtype),
				# SwiGLU
				("gu", gu_shape, x.dtype),
				("hidden", hidden_shape, x.dtype),
			])
			bwd = pack_slots([
				# RMSNorm
				('inv_rms', x.shape[:-1]+(1,), x.dtype),
				('x_norm', x.shape, x.dtype),
				('dx_norm', x.shape, x.dtype),
				# GU
				('gu', gu_shape, x.dtype),

				('dhidden', hidden_shape, x.dtype),
				('gate', hidden_shape, x.dtype),
				('sigmoid', hidden_shape, x.dtype),
				('tmp_dwgu', wgu.shape, x.dtype),
				('tmp_dwdown', wdown.shape, x.dtype),
			])
	elif type(op).__name__ == "FlashAttentionOp":
		x = inputs[0]
		B, T, C = x.shape 
		# H, D = outputs[0].shape[1], outputs[0].shape[3]
		H = op.n_head
		D = C // H
		if x.device in ("mps", "cuda"):
			fwd = pack_slots([
				('k', (B, H, T, D), x.dtype),
				('v', (B, H, T, D), x.dtype),
			])
			bwd = pack_slots([
				('k', (B, H, T, D), x.dtype),
				('v', (B, H, T, D), x.dtype),
				('lse', (B, H, T), x.dtype),
				('d_val', (B, H, T), x.dtype),
				('q', (B, H, T, D), x.dtype),
				('dq', (B, H, T, D), x.dtype),
				('dk', (B, H, T, D), x.dtype),
				('dv', (B, H, T, D), x.dtype),
			])
		else:
			fwd = pack_slots([
				('q', (B, T, H, D), x.dtype),
				('k', (B, T, H, D), x.dtype),
				('v', (B, T, H, D), x.dtype),
				('attn', (B, H, T, T), x.dtype),
				('row_sum', (B, H, T, 1), x.dtype), 
				('row_max', (B, H, T, 1), x.dtype),
				('mask', (T, T), bool),
			])
			bwd = pack_slots([
				('tmp_dq', (B, H, T, D), x.dtype),
				('tmp_dk', (B, H, T, D), x.dtype),
				('tmp_dv', (B, H, T, D), x.dtype),
				('probs', (B, H, T, T), x.dtype),
				('work', (B, H, T, T), x.dtype),
				('tmp', (B, H, T, T), x.dtype),
				('row_sum', (B, H, T, 1), x.dtype), 
				('row_max', (B, H, T, 1), x.dtype),
				('tmp_dx', (B, T, C), x.dtype),
				('tmp_dx_k', (B, T, C), x.dtype),
				('tmp_dx_v', (B, T, C), x.dtype),
				('mask', (T, T), bool),
			])
	elif type(op).__name__ == "FusedRMSNormFlashAttentionOp":
		x = inputs[0]
		B, T, C = x.shape
		H = op.n_head
		D = C // H 
		if x.device in ("mps", "cuda"):
			bf16_fa = bool(use_bf16) and x.device == "cuda" and (D == 64)
			qkv_dt = np.uint16 if bf16_fa else x.dtype
			fwd_slots = [
				('q', (B, H, T, D), qkv_dt),
				('k', (B, H, T, D), qkv_dt),
				('v', (B, H, T, D), qkv_dt),
			]
			bwd_slots = [
				('k', (B, H, T, D), qkv_dt),
				('v', (B, H, T, D), qkv_dt),
				('lse', (B, H, T), x.dtype),
				('d_val', (B, H, T), x.dtype),
				('q', (B, H, T, D), x.dtype),
				('dq', (B, H, T, D), x.dtype),
				('dk', (B, H, T, D), qkv_dt),
				('dv', (B, H, T, D), qkv_dt),
			]
			if x.device == "cuda":
				N_tok = B * T
				arch = device_info[3] if isinstance(device_info, tuple) else 80
				tc_fa_bwd = (not use_bf16) and bool(use_fp16_gemm) and (arch >= 75) and (D == 64)
				fp8_raw = (fp16_quant_bytes(N_tok, C, (C >> 7) * align_up(N_tok, 4), 1) + 3 * fp16_quant_bytes(C, C, (C >> 7) * (C >> 7), 1)) if (use_fp8_gemm and (C & 127) == 0) else 0
				fp8_qb = fp8_raw if fp8_raw <= 8 * N_tok * C else 0
				if bf16_fa:
					if fp8_qb > ((N_tok * C * 2) & ~15):
						fwd_slots.append(('gemm_quant', (align_up(fp8_qb, 64),), np.uint8))
					dqkv_need = align_up(N_tok * 3 * C * 2, 16) + align_up(3 * C * 4, 16)
					kv_q_span = 2 * align_up(N_tok * C * 2, 64) + 2 * align_up(N_tok * H * 4, 64) + align_up(N_tok * C * 4, 64)
					if dqkv_need > kv_q_span:
						bwd_slots.insert(2, ('dqkv_pad', (align_up(dqkv_need - kv_q_span, 64),), np.uint8))
				elif use_bf16:
					xnorm_slot = ('gemm_quant', (align_up(max(N_tok * C * 2, fp8_qb), 64),), np.uint8)
					fwd_slots.append(xnorm_slot)
					bwd_slots.append(xnorm_slot)
				elif use_fp16_gemm and arch >= 75:
					qkv_qb = fp16_quant_bytes(N_tok, C, N_tok) + 3 * fp16_quant_bytes(C, C, C)
					qslot = ('gemm_quant', (align_up(qkv_qb, 64),), np.uint8)
					if qkv_qb > ((N_tok * C * 4) & ~15):
						fwd_slots.append(qslot)
					bwd_slots.append(qslot)
					if tc_fa_bwd:
						num_q_tiles = (T + 31) // 32
						meta_bytes = align_up(B * H * num_q_tiles * 4, 64)
						bwd_slots.insert(4, ('qdo_meta', (B * H * num_q_tiles,), np.uint32))
						dqkv_qb = align_up(N_tok * 3 * C * 2, 16) + align_up(N_tok * 4, 16) + align_up(3 * C * 4, 16)
						kv_span = 2 * align_up(N_tok * C * 4, 64) + 2 * align_up(N_tok * H * 4, 64) + meta_bytes
						if dqkv_qb > kv_span:
							bwd_slots.insert(2, ('dqkv_pad', (align_up(dqkv_qb - kv_span, 64),), np.uint8))
				elif fp8_qb > ((N_tok * C * 4) & ~15):
					fwd_slots.append(('gemm_quant', (align_up(fp8_qb, 64),), np.uint8))
				if getattr(op, "qk_norm", False) and not bf16_fa:
					bwd_slots.append(('qk_r', (2 * B * H * T,), np.float32))
			fwd = pack_slots(fwd_slots)
			bwd = pack_slots(bwd_slots)
			if x.device == "cuda":
				bwd_configs = {}
				if inputs[1].requires_grad or inputs[3].requires_grad or inputs[5].requires_grad:
					if bf16_fa:
						bwd_configs["dw_hgemm"] = get_cuda_gemm_config(M=C, N=C, K=N_tok, a_transpose=True, device_info=device_info, max_ws_splits=max(1, N_tok // C), use_bf16=True)
						bwd_configs["dw_hgemm_3c"] = get_cuda_gemm_config(M=C, N=3 * C, K=N_tok, a_transpose=True, device_info=device_info, max_ws_splits=max(1, N_tok // (3 * C)), use_bf16=True)
					else:
						bwd_configs["dw"] = get_cuda_gemm_config(M=C, N=C, K=N_tok, a_transpose=True, device_info=device_info, max_ws_splits=max(1, N_tok//C), use_gemm=tc16_gemm)
						if tc_fa_bwd:
							bwd_configs["dw_hgemm"] = get_cuda_gemm_config(M=C, N=C, K=N_tok, a_transpose=True, device_info=device_info, max_ws_splits=max(1, N_tok // C), use_gemm="fp16", prequant_fp16=True)
							bwd_configs["dw_hgemm_3c"] = get_cuda_gemm_config(M=C, N=3 * C, K=N_tok, a_transpose=True, device_info=device_info, max_ws_splits=max(1, N_tok // (3 * C)), use_gemm="fp16", prequant_fp16=True)
				if x.requires_grad:
					bwd_configs["dx_norm"] = get_cuda_gemm_config(M=N_tok, N=C, K=C, b_transpose=True, device_info=device_info, use_gemm=tc16_gemm, use_bf16=bf16_fa)
					if tc_fa_bwd or bf16_fa:
						fa_dx_qb = (fp16_quant_bytes(3 * N_tok, C, 3 * (C >> 7) * align_up(N_tok, 4), 1) + fp16_quant_bytes(3 * C, C, 3 * (C >> 7) * (C >> 7), 1)) if (use_fp8_gemm and bf16_fa and (C & 127) == 0) else 0
						fuse_dqkv = bool(fa_dx_qb and (align_up(N_tok * 3 * C * 2, 16) + align_up(3 * C * 4, 64) + align_up(fa_dx_qb, 64) <= bwd.slots["dq"][0] + align_up(N_tok * C * 2, 64)))
						fa_dx_fp8 = fuse_dqkv or bool(fa_dx_qb and fa_dx_qb <= (bwd.slots["dv"][0] + nbytes_of(*bwd.slots["dv"][1:]) - bwd.slots["dq"][0]))
						bwd_configs["dx_norm_3c"] = get_cuda_gemm_config(M=N_tok, N=C, K=3 * C, b_transpose=True, device_info=device_info, use_gemm=("fp8" if fa_dx_fp8 else tc16_gemm), prequant_fp16=tc_fa_bwd, use_bf16=bf16_fa, out_bf16=fuse_dqkv, prequant_fp8=fuse_dqkv)
				bwd.gemm_configs = bwd_configs
		else:
			fwd = pack_slots([
				('inv_rms', (B, T, 1), x.dtype),
				('x_norm', (B, T, C), x.dtype),
				('q', (B, T, H, D), x.dtype),
				('k', (B, T, H, D), x.dtype),
				('v', (B, T, H, D), x.dtype),
				('attn', (B, H, T, T), x.dtype),
				('row_sum', (B, H, T, 1), x.dtype), 
				('row_max', (B, H, T, 1), x.dtype),
				('mask', (T, T), bool),
			])
			bwd = pack_slots([
				('tmp_dq', (B, H, T, D), x.dtype),
				('tmp_dk', (B, H, T, D), x.dtype),
				('tmp_dv', (B, H, T, D), x.dtype),
				('probs', (B, H, T, T), x.dtype),
				('work', (B, H, T, T), x.dtype),
				('tmp', (B, H, T, T), x.dtype),
				('row_sum', (B, H, T, 1), x.dtype), 
				('row_max', (B, H, T, 1), x.dtype),
				('tmp_dx_k', (B, T, C), x.dtype),
				('tmp_dx_v', (B, T, C), x.dtype),
				('mask', (T, T), bool),
				('dx_norm', (B, T, C), x.dtype),
				('inv_rms', (B, T, 1), x.dtype),
				('x_hat', (B, T, C), x.dtype),
				('rms_dot', (B, T, 1), x.dtype),
			])
	elif type(op).__name__ == "FusedRMSNormGQAOp":
		x = inputs[0]
		B, T, C = x.shape
		H, HKV = op.n_head, op.n_kv_head
		D = C // H
		if x.device in ("mps", "cuda"):
			fwd = pack_slots([
				("q", (B, H, T, D), x.dtype),
				("k", (B, HKV, T, D), x.dtype),
				("v", (B, HKV, T, D), x.dtype),
			])
			bwd = pack_slots([
				("k", (B, HKV, T, D), x.dtype),
				("v", (B, HKV, T, D), x.dtype),
				("lse", (B, H, T), x.dtype),
				("d_val", (B, H, T), x.dtype),
				("q", (B, H, T, D), x.dtype),
				("dq", (B, H, T, D), x.dtype),
				("dk", (B, HKV, T, D), x.dtype),
				("dv", (B, HKV, T, D), x.dtype),
			])
		else:
			fwd = pack_slots([
				('q', (B,T,H,D), x.dtype),
				('k', (B,T,HKV,D), x.dtype),
				('v', (B,T,HKV,D), x.dtype),
				('z', x.shape, x.dtype),
				('inv', (B,T,1), x.dtype),
				('tmp_x', x.shape, x.dtype),
				('p', (T,T), x.dtype),
				('row', (T,1), x.dtype),
				('rope0', (T,D//2), x.dtype),
				('rope1', (T,D//2), x.dtype),
			])
			bwd = pack_slots([
				('q', (B,T,H,D), x.dtype),
				('k', (B,T,HKV,D), x.dtype),
				('v', (B,T,HKV,D), x.dtype),
				('z', x.shape, x.dtype),
				('inv', (B,T,1), x.dtype),
				('tmp_x', x.shape, x.dtype),
				('p', (T,T), x.dtype),
				('row', (T,1), x.dtype),
				('rope0', (T,D//2), x.dtype),
				('rope1', (T,D//2), x.dtype),
				('dq', (B,T,H,D), x.dtype),
				('dk', (B,T,HKV,D), x.dtype),
				('dv', (B,T,HKV,D), x.dtype),
				('dz', x.shape, x.dtype),
				('dp', (T,T), x.dtype),
				('ds', (T,T), x.dtype),
				('tmp_kv', (T,D), x.dtype),
				('tmp_w', (C,C), x.dtype),
				('tmp_b', (C,), x.dtype),
				('dot', (B,T,1), x.dtype),
			])
	elif type(op).__name__ == "FusedLinearAddOp":
		x, act, w, b = inputs
		out = outputs[0]
		if x.device in ("mps", "cuda"):
			if act.op is not None and type(act.op.op).__name__ == "FusedRMSNormFlashAttentionOp":
				B, T, C = x.shape
				H = act.op.op.n_head
				D = C // H

				fla_slots = [
					('fa_k', (B, H, T, D), x.dtype),
					('fa_v', (B, H, T, D), x.dtype),
				]
				if x.device == "cuda":
					N_tok = B * T
					fp8_raw = (fp16_quant_bytes(N_tok, C, (C >> 7) * align_up(N_tok, 4), 1) + 3 * fp16_quant_bytes(C, C, (C >> 7) * (C >> 7), 1)) if (use_fp8_gemm and (C & 127) == 0) else 0
					fp8_qb = fp8_raw if fp8_raw <= 8 * N_tok * C else 0
					if use_bf16:
						fla_slots.append(('fa_xnorm', (align_up(max(N_tok * C * 2, fp8_qb), 64),), np.uint8))
					elif use_fp16_gemm:
						qkv_qb = fp16_quant_bytes(N_tok, C, N_tok) + 3 * fp16_quant_bytes(C, C, C)
						fla_slots.append(('fa_xnorm', (align_up(max(N_tok * C * 4, qkv_qb), 64),), np.uint8))
					elif fp8_qb:
						fla_slots.append(('fa_xnorm', (align_up(fp8_qb, 64),), np.uint8))
				bwd = pack_slots(fla_slots)
			elif act.op is not None and type(act.op.op).__name__ == "FusedRMSNormGQAOp":
				B, T, C = x.shape
				H, HKV = act.op.op.n_head, act.op.op.n_kv_head
				D = C // H 
				bwd = pack_slots([
					('fa_q', (B, H, T, D), x.dtype),
					('fa_k', (B, HKV, T ,D), x.dtype),
					('fa_v', (B, HKV, T, D), x.dtype),
					('fa_out', act.shape, act.dtype),
				])
			if x.device == "cuda":
				M_fla = prod(x.shape[:-1])
				K_fla = act.shape[-1]
				N_fla = w.shape[-1]
				fwd_conf = get_cuda_gemm_config(M=M_fla, N=N_fla, K=K_fla, device_info=device_info, fused_linear_add=True, 
					use_gemm=use_gemm, use_bf16=use_bf16)
				fla_fwd_qb = (fp16_quant_bytes(M_fla, K_fla, (K_fla >> 7) * align_up(M_fla, 4), 1) + fp16_quant_bytes(K_fla, N_fla, (K_fla >> 7) * (N_fla >> 7), 1)) if fwd_conf["bk"] == 128 else 0
				fwd = pack_slots([('gemm_quant', (align_up(fla_fwd_qb, 64),), np.uint8)]) if fla_fwd_qb else ScratchLayout({}, 64)
				fwd.gemm_configs = {"fwd": fwd_conf}
				bwd_configs = {}
				has_fa_scratch = (act.op is not None and type(act.op.op).__name__ == "FusedRMSNormFlashAttentionOp")
				bwd_group = []
				if w.requires_grad:
					ws_fla = max(1, (M_fla * K_fla) // max(1, K_fla * N_fla)) if has_fa_scratch else (8 if bwd is None else 1)
					dw_conf = get_cuda_gemm_config(M=K_fla, N=N_fla, K=M_fla, a_transpose=True, device_info=device_info, max_ws_splits=ws_fla, 
						use_gemm=tc16_gemm, use_bf16=use_bf16)
					bwd_configs["dw"] = dw_conf
					if dw_conf["use_ws"] and not has_fa_scratch and bwd is None:
						bwd_group.append(('dw_split', (dw_conf["split_k"] * K_fla * N_fla,), np.float32))
				if act.requires_grad:
					fla_bwd_qb = (fp16_quant_bytes(M_fla, N_fla, (N_fla >> 7) * align_up(M_fla, 4), 1) + fp16_quant_bytes(N_fla, K_fla, (N_fla >> 7) * (K_fla >> 7), 1)) if (use_fp8_gemm and (K_fla & 127) == 0 and (N_fla & 127) == 0) else 0
					dact_fp8 = bool(fla_bwd_qb and ((fla_bwd_qb <= bwd.nbytes - bwd.slots["fa_v"][0]) if has_fa_scratch else (bwd is None)))
					dact_conf = get_cuda_gemm_config(M=M_fla, N=K_fla, K=N_fla, b_transpose=True, device_info=device_info, 
						use_gemm=("fp8" if dact_fp8 else tc16_gemm), use_bf16=use_bf16, out_bf16=use_bf16)
					bwd_configs["dact"] = dact_conf
					if dact_conf["bk"] == 128 and not has_fa_scratch and bwd is None:
						bwd_group.append(('gemm_quant', (align_up(fla_bwd_qb, 64),), np.uint8))
				if bwd_group:
					bwd = pack_slots_reuse([bwd_group])
				if bwd is None:
					bwd = ScratchLayout({}, 64)
				bwd.gemm_configs = bwd_configs
		else:
			if act.op is not None and type(act.op.op).__name__ == "FusedRMSNormFlashAttentionOp":
				B, T, C = x.shape 
				H = act.op.op.n_head
				D = C // H 

				bwd = pack_slots([
					# FlashAttention recompute
					('fa_q', (B, H, T, D), x.dtype),
					('fa_k', (B, H, T, D), x.dtype),
					('fa_v', (B, H, T, D), x.dtype),
					('fa_inv_rms', (B, T, 1), x.dtype),
					('fa_x_norm', (B, T, C), x.dtype),
					('fa_attn', (B, H, T, T), x.dtype),
					('fa_row_max', (B, H, T, 1), x.dtype),
					('fa_row_sum', (B, H, T, 1), x.dtype),
					('fa_mask', (T, T), bool),
					('fa_attn_out', (B, T, C), x.dtype),

					# backward
					('tmp_dact', act.shape, act.dtype),
					('tmp_dw', w.shape, w.dtype),
					('tmp_db', b.shape, b.dtype),
				])

			elif act.op is not None and type(act.op.op).__name__ == "FusedRMSNormGQAOp":
				B, T, C = x.shape
				H, HKV = act.op.op.n_head, act.op.op.n_kv_head
				D = C // H 
				bwd = pack_slots([
					("q", (B, T, H, D), x.dtype),
					("k", (B, T, HKV, D), x.dtype),
					("v", (B, T, HKV, D), x.dtype),
					('z', x.shape, x.dtype),
					('inv', (B, T, 1), x.dtype),
					('tmp_x', x.shape, x.dtype),
					('p', (T, T), x.dtype),
					('row', (T, 1), x.dtype),
					('rope0', (T, D//2), x.dtype),
					('rope1', (T, D//2), x.dtype),
					('fa_out', act.shape, act.dtype),
				])
			else:
				bwd = pack_slots([
					('tmp_act', act.shape, act.dtype),
					('tmp_dw', w.shape, w.dtype),
					('tmp_db', b.shape, b.dtype),
					('tmp_dact', act.shape, act.dtype),
				])
	elif type(op).__name__ == "KVCacheAttentionOp":
		x = inputs[0]
		B, T, C = x.shape
		H = op.n_head
		D = C // H
		S = inputs[7].shape[1]

		if x.device in ("mps", "cuda"):
			fwd = pack_slots([
				("q", (B, H, T, D), x.dtype),
				("k", (B, H, T, D), x.dtype),
				("v", (B, H, T, D), x.dtype),
			])
		else:
			R = min(T, 32)
			fwd = pack_slots([
				("inv_rms", (B, T, 1), x.dtype),
				("x_norm", (B, T, C), x.dtype),
				("q", (B, T, H, D), x.dtype),
				("k", (B, T, H, D), x.dtype),
				("v", (B, T, H, D), x.dtype),
				("scores", (R, S), x.dtype),
				("row_stat", (R, 1), x.dtype),
				("rope_lo", (B, T, H, D // 2), x.dtype),
				("rope_hi", (B, T, H, D // 2), x.dtype),
				("rope_q0", (B, T, H, D // 2), x.dtype),
				("rope_q1", (B, T, H, D // 2), x.dtype),
				("rope_k0", (B, T, H, D // 2), x.dtype),
				("rope_k1", (B, T, H, D // 2), x.dtype),
			])
	elif type(op).__name__ == "RolloutSampleOp":
		x = inputs[0]
		if x.device in ("mps", "cuda"):
			B, V = inputs[7].shape[0], inputs[12].shape[-1]
			P = 1 << (V-1).bit_length()
			fwd = pack_slots([
				("sort_values", (B, P), x.dtype),
				("sort_indices", (B, P), np.int32),
			])

	return fwd, bwd