
import numpy as np
from math import prod
from .base import Backend
from op import (
	GatherOp, FusedLinearAddOp, FusedRMSNormMLPOp, FusedRMSNormFlashAttentionOp, FusedLinearCrossEntropyOp, FusedRMSNormLinearCrossEntropyOp
)
from utils import f32_bits, bf16_bits


class CudaBackend(Backend):
	def __init__(self):
		super().__init__()
		import cuda_ext
		self.ctx = cuda_ext.get_ctx()
		self._device_info = tuple(int(x) for x in self.ctx.device_info())
		self._num_sms = int(self.ctx.num_sms())
		self._rollout_cache = None
		self._rollout_cache_dirty = True
		self._recomputed_attention_cache = set()
		self._recomputed_fa_stats = set()
		self._fa_stats_map = {}
		self._recomputed_fa_qkv = set()
		self._fa_qkv_map = {}
		self._sr_step = 0
		self.forward_kernels = {
			GatherOp: self.cuda_gather_forward,
			FusedLinearAddOp: self.cuda_fused_linear_add_forward,
			FusedRMSNormMLPOp: self.cuda_fused_rmsnorm_mlp_forward,
			FusedRMSNormFlashAttentionOp: self.cuda_fused_rms_fa_forward,
			FusedLinearCrossEntropyOp: self.cuda_fused_linear_ce_forward,
			FusedRMSNormLinearCrossEntropyOp: self.cuda_fused_rmsnorm_linear_ce_forward,
		}
		self.backward_kernels = {
			GatherOp: self.cuda_gather_backward,
			FusedLinearAddOp: self.cuda_fused_linear_add_backward,
			FusedRMSNormMLPOp: self.cuda_fused_rmsnorm_mlp_backward,
			FusedRMSNormFlashAttentionOp: self.cuda_fused_rms_fa_backward,
			FusedLinearCrossEntropyOp: self.cuda_fused_linear_ce_backward,
			FusedRMSNormLinearCrossEntropyOp: self.cuda_fused_rmsnorm_linear_ce_backward,
		}

	def copy_from_host(self, tensor, host_np):
		if tensor.requires_grad or (tensor.ndim >= 2 and np.dtype(tensor.dtype) == np.dtype(np.float32)):
			self._rollout_cache_dirty = True
		if np.dtype(tensor.storage.dtype) == np.dtype(np.uint16):
			bits = np.asarray(host_np, dtype=np.float32).view(np.uint32)
			rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
			special = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
			nan = special & ((bits & np.uint32(0x007FFFFF)) != np.uint32(0))
			special_bits = (bits >> np.uint32(16)) | np.where(nan, np.uint32(0x0040), np.uint32(0))
			arr = np.ascontiguousarray(np.where(special, special_bits, rounded), dtype=np.uint16)
		else:
			arr = np.ascontiguousarray(host_np, dtype=tensor.dtype)
		self.ctx.copy_bytes_from_host(tensor.storage.ptr.buffer_id, tensor.storage.ptr.offset, arr)

	def copy_to_host(self, tensor):
		st_dtype = np.dtype(tensor.storage.dtype)
		raw = self.ctx.copy_bytes_to_host(
			tensor.storage.ptr.buffer_id, tensor.storage.ptr.offset, prod(tensor.shape) * st_dtype.itemsize
		)
		arr = np.frombuffer(raw, dtype=st_dtype).reshape(tuple(tensor.shape))
		if st_dtype == np.dtype(np.uint16):
			return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
		return arr.copy()

	def get_forward_kernel(self, op):
		return self.forward_kernels.get(type(op), None)

	def get_backward_kernel(self, op):
		return self.backward_kernels.get(type(op), None)

	def fill_storage(self, storage, value):
		if storage.nbytes == 0:
			return
		if float(value) == 0.0:
			self.ctx.memset_zero(storage.ptr.buffer_id, storage.ptr.offset, storage.nbytes)
			return
		dtype = np.dtype(storage.dtype)
		if dtype == np.dtype(np.uint16):
			bits = bf16_bits(value)
		elif dtype == np.dtype(np.float32):
			bits = f32_bits(value)
		else:
			raise TypeError(f"Unsupported fill_storage dtype: {dtype}")
		numel = prod(storage.shape)
		self.ctx.dispatch("fill_scalar_kernel2",
			[storage.ptr.buffer_id], [storage.ptr.offset], [numel, bits, dtype.itemsize], 
			(numel + 255)//256, 1, 1, 256)

	def fill_storage2(self, storage, value):
		self.fill_storage(storage, value)

	def synchronize(self):
		self.ctx.synchronize()

	def begin_pass(self):
		self.ctx.begin_pass()

	def end_pass(self):
		self.ctx.end_pass()

	def _dispatch_gemm(self, conf, a_id, a_off, b_id, b_off, c_id, c_off, M, N, K, accum=0, out_bf16=None, ws_id=0, ws_off=0):
		gx = conf["grid_x"]
		gy = conf["grid_y"]
		gz = conf["grid_z"]
		sk = conf["split_k"]
		if conf["use_ws"]:
			flags = (1 << 1) | (conf["swizzle_cfg"] << 2)
			self.ctx.dispatch(conf["kernel"],
				[a_id, b_id, ws_id], [a_off, b_off, ws_off],
				[M, N, K, flags, 0],
				gx, gy, gz, conf["block_x"], conf["smem_bytes"])
			count = M * N
			n_red = (count >> 2) if (count & 3) == 0 else count
			self.ctx.dispatch("splitk_reduce_accum_kernel",
				[ws_id, c_id], [ws_off, c_off],
				[count, sk, int(bool(accum)), int(out_bf16 or 0), 0, 0],
				(n_red + 255) // 256, 1, 1, 256)
			return
		if sk > 1 and not accum:
			self.ctx.memset_zero(c_id, c_off, M * N * 4)
		flags = int(bool(accum)) | (conf["swizzle_cfg"] << 2)
		u32 = [M, N, K, flags] if out_bf16 is None else [M, N, K, flags, int(out_bf16)]
		self.ctx.dispatch(conf["kernel"],
			[a_id, b_id, c_id], [a_off, b_off, c_off],
			u32, gx, gy, gz, conf["block_x"], conf["smem_bytes"])

	def _dispatch_hgemm(self, conf, a_id, a_off, b_id, b_off, sa_id, sa_off, sb_id, sb_off,
						c_id, c_off, M, N, K, accum=0, ldc=0, lda=0, ldb=0, out_bf16=None, ws_id=0, ws_off=0, is_bf16=False, is_fp8=False):
		gx = conf["grid_x"]
		gy = conf["grid_y"]
		gz = conf["grid_z"]
		sk = conf["split_k"]
		ldc_val = int(ldc)
		lda_val = int(lda)
		ldb_val = int(ldb)
		bf16_flag = (0x80000000 if is_bf16 else 0) | (0x10000000 if is_fp8 else 0)
		smem_bytes = 49152 if is_fp8 else conf["smem_bytes"]
		is_tn = ("_tn_" in conf["kernel"])
		if conf["use_ws"]:
			flags = (1 << 1) | (conf["swizzle_cfg"] << 2) | bf16_flag
			u32_ws = [M, N, K, flags, int(out_bf16 or 0) & ~1, 0, lda_val, ldb_val] if is_tn else [M, N, K, flags, ldc_val, lda_val, ldb_val]
			self.ctx.dispatch(conf["kernel"],
				[a_id, b_id, sa_id, sb_id, ws_id], [a_off, b_off, sa_off, sb_off, ws_off],
				u32_ws, gx, gy, gz, conf["block_x"], smem_bytes)
			count = M * N
			strided_ws = (not is_tn) and (ldc_val > N)
			n_red = (count >> 2) if ((count & 3) == 0 and (not strided_ws or ((N & 3) == 0 and (ldc_val & 3) == 0))) else count
			self.ctx.dispatch("splitk_reduce_accum_kernel",
				[ws_id, c_id], [ws_off, c_off],
				[count, sk, int(bool(accum)), int(out_bf16 or 0) & 1, N if strided_ws else 0, ldc_val if strided_ws else 0],
				(n_red + 255) // 256, 1, 1, 256)
			return
		if sk > 1 and not accum:
			self.ctx.memset_zero(c_id, c_off, M * N * 4)
		out_mode = int(out_bf16 or 0)
		out16_flag = ((0x40000000 if (out_mode & 1) else 0) | (0x20000000 if (out_mode & 2) else 0) | (0x08000000 if (out_mode & 4) else 0)) if not is_tn else 0
		flags = int(bool(accum)) | (conf["swizzle_cfg"] << 2) | bf16_flag | out16_flag
		u32 = [M, N, K, flags, int(out_bf16 or 0), ldc_val, lda_val, ldb_val] if is_tn else [M, N, K, flags, ldc_val, lda_val, ldb_val]
		kname = "cuda_hgemm_dhidden_fp8_128_kernel" if ((out_mode & 4) and not is_tn) else conf["kernel"]
		self.ctx.dispatch(kname,
			[a_id, b_id, sa_id, sb_id, c_id], [a_off, b_off, sa_off, sb_off, c_off],
			u32, gx, gy, gz, conf["block_x"], smem_bytes)

	def _dispatch_fused_rms_fa_qkv_tc(self, x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
									  q_id, q_off, out_q_id, out_q_off, k_id, k_off, v_id, v_off,
									  B, T, C, H, eps_bits, q_bthd, fuse_rope, is_bf16=False):
		N = B * T
		rc_id, rc_off = (rope_cos.storage.ptr.buffer_id, rope_cos.storage.ptr.offset) if fuse_rope else (0, 0)
		rs_id, rs_off = (rope_sin.storage.ptr.buffer_id, rope_sin.storage.ptr.offset) if fuse_rope else (0, 0)
		xq_fp8 = ((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15)
		w_fp8 = ((C * C + 15) & ~15) + ((((C >> 7) * (C >> 7)) * 4 + 15) & ~15)
		if getattr(self, "use_gemm", "fp32") == "fp8" and (C & 127) == 0 and xq_fp8 + 3 * w_fp8 <= 8 * N * C:
			wq_base = q_off + xq_fp8
			wq_id, wq_off = wq.storage.ptr.buffer_id, wq.storage.ptr.offset
			wk_id, wk_off = wk.storage.ptr.buffer_id, wk.storage.ptr.offset
			wv_id, wv_off = wv.storage.ptr.buffer_id, wv.storage.ptr.offset
			w_in_b = C * C * (2 if is_bf16 else 4)
			qw_ld = C | 0x80000000 | (0x40000000 if is_bf16 else 0)
			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x.storage.ptr.buffer_id, 0, q_id], [x.storage.ptr.offset, 0, q_off],
				[N, C | (0x28000000 if is_bf16 else 0x08000000), eps_bits], (N + 3) // 4, 1, 1, 128)
			if wq_id == wk_id == wv_id and wk_off == wq_off + w_in_b and wv_off == wk_off + w_in_b:
				self.ctx.dispatch("fp16_quant_colwise_kernel",
					[wq_id, q_id, q_id], [wq_off, wq_base, wq_base + ((C * C + 15) & ~15)],
					[C, C, qw_ld], C >> 7, C >> 7, 3, 256)
			else:
				for idx, (wid, woff) in enumerate(((wq_id, wq_off), (wk_id, wk_off), (wv_id, wv_off))):
					wb = wq_base + idx * w_fp8
					self.ctx.dispatch("fp16_quant_colwise_kernel",
						[wid, q_id, q_id], [woff, wb, wb + ((C * C + 15) & ~15)],
						[C, C, qw_ld], C >> 7, C >> 7, 1, 256)
			self.ctx.dispatch("fused_rms_fa_qkv_tc_128_kernel",
				[q_id, q_id, bq.storage.ptr.buffer_id, q_id, bk.storage.ptr.buffer_id, q_id, bv.storage.ptr.buffer_id,
				 out_q_id, k_id, v_id, rc_id, rs_id],
				[q_off, wq_base, bq.storage.ptr.offset, wq_base + w_fp8, bk.storage.ptr.offset, wq_base + 2 * w_fp8, bv.storage.ptr.offset,
				 out_q_off, k_off, v_off, rc_off, rs_off],
				[B, T, C, H, q_bthd | (12 if is_bf16 else 8)], (C + 127) // 128, (N + 127) // 128, 3, 256, 49152)
			return
		if is_bf16:
			x_id, x_off = x.storage.ptr.buffer_id, x.storage.ptr.offset
			wq_id, wq_off = wq.storage.ptr.buffer_id, wq.storage.ptr.offset
			wk_id, wk_off = wk.storage.ptr.buffer_id, wk.storage.ptr.offset
			wv_id, wv_off = wv.storage.ptr.buffer_id, wv.storage.ptr.offset
			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x_id, 0, q_id], [x_off, 0, q_off],
				[N, C | 0x30000000, eps_bits], (N + 3) // 4, 1, 1, 128)
			self.ctx.dispatch("fused_rms_fa_qkv_tc_128_kernel",
				[q_id, wq_id, bq.storage.ptr.buffer_id, wk_id, bk.storage.ptr.buffer_id, wv_id, bv.storage.ptr.buffer_id,
				 out_q_id, k_id, v_id, rc_id, rs_id],
				[q_off, wq_off, bq.storage.ptr.offset, wk_off, bk.storage.ptr.offset, wv_off, bv.storage.ptr.offset,
				 out_q_off, k_off, v_off, rc_off, rs_off],
				[B, T, C, H, q_bthd | 4], (C + 127) // 128, (N + 127) // 128, 3, 256, 49152)
			return
		xq_bytes = (N * C * 2 + 15) & ~15
		sx_bytes = (N * 4 + 15) & ~15
		wq_bytes = (C * C * 2 + 15) & ~15
		w_slot = wq_bytes + ((C * 4 + 15) & ~15)
		wq_base = q_off + xq_bytes + sx_bytes
		q_blocks = ((N + 7) // 8) + 3 * ((C + 15) // 16)
		self.ctx.dispatch("qkv_rmsnorm_quant_kernel",
			[x.storage.ptr.buffer_id, wq.storage.ptr.buffer_id, wk.storage.ptr.buffer_id, wv.storage.ptr.buffer_id, q_id],
			[x.storage.ptr.offset, wq.storage.ptr.offset, wk.storage.ptr.offset, wv.storage.ptr.offset, q_off],
			[N, C, eps_bits], q_blocks, 1, 1, 256)
		self.ctx.dispatch("fused_rms_fa_qkv_tc_128_kernel",
			[q_id, q_id, bq.storage.ptr.buffer_id, q_id, bk.storage.ptr.buffer_id, q_id, bv.storage.ptr.buffer_id,
			 out_q_id, k_id, v_id, rc_id, rs_id],
			[q_off, wq_base, bq.storage.ptr.offset, wq_base + w_slot, bk.storage.ptr.offset, wq_base + 2 * w_slot, bv.storage.ptr.offset,
			 out_q_off, k_off, v_off, rc_off, rs_off],
			[B, T, C, H, q_bthd], (C + 127) // 128, (N + 127) // 128, 3, 256, 32768)

	def _quantize_fp16_tensor(self, src_id, src_off, q_id, pmax_off, q_off, s_off, count, s_len):
		part = min(256, max(1, ((count + 3) // 4 + 255) // 256))
		self.ctx.dispatch("fp16_amax_reduce_kernel",
			[src_id, q_id], [src_off, pmax_off],
			[count], part, 1, 1, 256)
		self.ctx.dispatch("fp16_quant_tensor_kernel",
			[src_id, q_id, q_id, q_id], [src_off, pmax_off, q_off, s_off],
			[count, part, s_len], min(1024, max(1, (max((count + 3) // 4, s_len) + 255) // 256)), 1, 1, 256)

	def _quant_fp8_ab(self, a_id, a_off, b_id, b_off, q_id, q_off, M, N, K,
					  a_bf16=True, b_bf16=True, b_trans=False, b_gz=1, bq_off=None):
		sa_off = q_off + ((M * K + 15) & ~15)
		if bq_off is None:
			bq_off = sa_off + ((((K >> 7) * ((M + 3) & ~3)) * 4 + 15) & ~15)
		sb_off = bq_off + ((N * K + 15) & ~15)
		r, c = (N, K // b_gz) if b_trans else (K, N)
		if a_id:
			self.ctx.dispatch("fp16_quant_tensor_kernel",
				[a_id, 0, q_id, q_id], [a_off, 0, q_off, sa_off],
				[M, 0, K | 0x80000000 | (0x40000000 if a_bf16 else 0)], K >> 7, (M + 63) // 64, 1, 256)
		self.ctx.dispatch("fp16_quant_colwise_kernel",
			[b_id, q_id, q_id], [b_off, bq_off, sb_off],
			[r, c, c | 0x80000000 | (0x40000000 if b_bf16 else 0) | (0x20000000 if b_trans else 0)],
			r >> 7, c >> 7, b_gz, 256)
		return q_id, q_off, q_id, bq_off, q_id, sa_off, q_id, sb_off
	
	def cuda_gather_forward(self, inputs, outputs, scratch=None):
		indices, weight = inputs[0], inputs[1]
		out = outputs[0]

		if out.grad is not None and weight.requires_grad:
			if not getattr(self, "accumulate_parameter_grads", False):
				self.fill_storage(weight.grad.storage, 0.0)

		rows = prod(indices.shape)
		C = weight.shape[-1]
		out_bf16 = np.dtype(out.storage.dtype) == np.dtype(np.uint16)
		vec_step = 8 if out_bf16 else 4
		vec4 = int(C % vec_step == 0 and weight.storage.ptr.offset % 16 == 0 and out.storage.ptr.offset % 16 == 0)
		cols_work = (C // vec_step) if vec4 else C
		c_arg = (C | 0x80000000) if out_bf16 else C
		self.ctx.dispatch("gather_forward_kernel",
			[indices.storage.ptr.buffer_id, weight.storage.ptr.buffer_id, out.storage.ptr.buffer_id],
			[indices.storage.ptr.offset, weight.storage.ptr.offset, out.storage.ptr.offset],
			[rows, c_arg, vec4],
			(cols_work + 255) // 256, min(rows, 65535), 1, 256)

	def cuda_gather_backward(self, inputs, outputs, scratch=None):
		indices, weight = inputs[0], inputs[1]
		out = outputs[0]
		if out.grad is None or not weight.requires_grad:
			return
		rows = prod(indices.shape)
		C = weight.shape[-1]
		buf_ids = [indices.storage.ptr.buffer_id, out.grad.storage.ptr.buffer_id, weight.grad.storage.ptr.buffer_id]
		offsets = [indices.storage.ptr.offset, out.grad.storage.ptr.offset, weight.grad.storage.ptr.offset]
		g_bf16 = int(np.dtype(out.grad.storage.dtype) == np.dtype(np.uint16))
		out_bf16 = int(np.dtype(weight.grad.storage.dtype) == np.dtype(np.uint16)) | (g_bf16 << 1)
		self.ctx.dispatch("gather_backward_kernel",
			buf_ids, offsets, [rows, C, out_bf16],
			(C + 255) // 256, min(rows, 65535), 1, 256)

	@staticmethod
	def _add_broadcast_mod(x, y, out):
		if x.shape == y.shape:
			return 0
		if x.shape == out.shape:
			if len(y.shape) == 2 or (len(y.shape) == 3 and y.shape[0] == 1) or (len(y.shape) == 4 and y.shape[0] == 1 and y.shape[1] == 1):
				return out.shape[-2] * out.shape[-1]
			if len(y.shape) == 1 or (len(y.shape) == 3 and y.shape[0] == 1 and y.shape[1] == 1) or (len(y.shape) == 4 and y.shape[0] == 1 and y.shape[1] == 1 and y.shape[2] == 1):
				return out.shape[-1]
		raise RuntimeError(f"Unsupported Add shape: x.shape={x.shape}, y.shape={y.shape}")

	def bind_add_forward(self, node):
		x0, y0 = node.inputs[0], node.inputs[1]
		out0 = node.outputs[0]
		numel = prod(out0.shape)
		mod_y = self._add_broadcast_mod(x0, y0, out0)

		def _fwd(inputs, outputs, scratch=None):
			x, y, out = inputs[0], inputs[1], outputs[0]
			x_bf16 = int(np.dtype(x.storage.dtype) == np.dtype(np.uint16))
			y_bf16 = int(np.dtype(y.storage.dtype) == np.dtype(np.uint16))
			o_bf16 = int(np.dtype(out.storage.dtype) == np.dtype(np.uint16))
			if x_bf16 or y_bf16 or o_bf16:
				vec8 = int(
					x_bf16 and y_bf16 and o_bf16
					and numel % 8 == 0
					and (mod_y == 0 or mod_y % 8 == 0)
					and x.storage.ptr.offset % 16 == 0
					and y.storage.ptr.offset % 16 == 0
					and out.storage.ptr.offset % 16 == 0
				)
				vec4 = (x_bf16 << 1) | (y_bf16 << 2) | (o_bf16 << 3) | (vec8 << 4)
				n_work = (numel >> 3) if vec8 else numel
			else:
				vec4 = int(
					numel % 4 == 0
					and (mod_y == 0 or mod_y % 4 == 0)
					and x.storage.ptr.offset % 16 == 0
					and y.storage.ptr.offset % 16 == 0
					and out.storage.ptr.offset % 16 == 0
				)
				n_work = (numel >> 2) if vec4 else numel
			self.ctx.dispatch("add_forward_kernel",
				[x.storage.ptr.buffer_id, y.storage.ptr.buffer_id, out.storage.ptr.buffer_id],
				[x.storage.ptr.offset, y.storage.ptr.offset, out.storage.ptr.offset],
				[numel, mod_y, vec4], (n_work + 255) // 256, 1, 1, 256)
		return _fwd

	def bind_add_backward(self, node):
		x0, y0 = node.inputs[0], node.inputs[1]
		out0 = node.outputs[0]
		numel = prod(out0.shape)
		mod_y = self._add_broadcast_mod(x0, y0, out0)

		def _bwd(inputs, outputs, scratch=None):
			out = outputs[0]
			if out.grad is None:
				return
			x, y = inputs[0], inputs[1]
			accumulate = bool(getattr(self, "accumulate_parameter_grads", False))

			g_bf16 = int(np.dtype(out.grad.storage.dtype) == np.dtype(np.uint16))
			do_x = x.requires_grad
			accum_x = int(x.op is None and accumulate)
			dx_bf16 = int(do_x and np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
			if (do_x and not accum_x and dx_bf16 == g_bf16
					and x.grad.storage.ptr.buffer_id == out.grad.storage.ptr.buffer_id
					and x.grad.storage.ptr.offset == out.grad.storage.ptr.offset):
				do_x = False

			if mod_y == 0:
				do_y = y.requires_grad
				accum_y = int(y.op is None and accumulate)
				dy_bf16 = int(do_y and np.dtype(y.grad.storage.dtype) == np.dtype(np.uint16))
				if (do_y and not accum_y and dy_bf16 == g_bf16
						and y.grad.storage.ptr.buffer_id == out.grad.storage.ptr.buffer_id
						and y.grad.storage.ptr.offset == out.grad.storage.ptr.offset):
					do_y = False
				if not do_x and not do_y:
					return
				buf_dx = x.grad.storage.ptr.buffer_id if do_x else 0
				off_dx = x.grad.storage.ptr.offset if do_x else 0
				buf_dy = y.grad.storage.ptr.buffer_id if do_y else 0
				off_dy = y.grad.storage.ptr.offset if do_y else 0
				if g_bf16:
					vec8 = int(
						(not do_x or dx_bf16) and (not do_y or dy_bf16)
						and numel % 8 == 0
						and out.grad.storage.ptr.offset % 16 == 0
						and (off_dx % 16 == 0 if do_x else True)
						and (off_dy % 16 == 0 if do_y else True)
					)
					vec4 = 2 | (4 if vec8 else 0)
					n_work = (numel >> 3) if vec8 else numel
				else:
					vec4 = int(
						not dx_bf16 and not dy_bf16
						and numel % 4 == 0
						and out.grad.storage.ptr.offset % 16 == 0
						and (off_dx % 16 == 0 if do_x else True)
						and (off_dy % 16 == 0 if do_y else True)
					)
					n_work = (numel >> 2) if vec4 else numel
				self.ctx.dispatch("add_residual_backward_kernel",
					[out.grad.storage.ptr.buffer_id, buf_dx, buf_dy],
					[out.grad.storage.ptr.offset, off_dx, off_dy],
					[numel, vec4, accum_x, accum_y, dx_bf16, dy_bf16],
					(n_work + 255) // 256, 1, 1, 256)
				return

			if do_x:
				off_dx = x.grad.storage.ptr.offset
				if g_bf16:
					vec8 = int(dx_bf16 and numel % 8 == 0 and out.grad.storage.ptr.offset % 16 == 0 and off_dx % 16 == 0)
					vec4 = 2 | (4 if vec8 else 0)
					n_work = (numel >> 3) if vec8 else numel
				else:
					vec4 = int(not dx_bf16 and numel % 4 == 0 and out.grad.storage.ptr.offset % 16 == 0 and off_dx % 16 == 0)
					n_work = (numel >> 2) if vec4 else numel
				self.ctx.dispatch("add_residual_backward_kernel",
					[out.grad.storage.ptr.buffer_id, x.grad.storage.ptr.buffer_id, 0],
					[out.grad.storage.ptr.offset, off_dx, 0],
					[numel, vec4, accum_x, 0, dx_bf16, 0],
					(n_work + 255) // 256, 1, 1, 256)

			if y.requires_grad:
				rows_y = numel // mod_y
				accum_y = int(y.op is None and accumulate)
				dy_bf16 = int(np.dtype(y.grad.storage.dtype) == np.dtype(np.uint16)) | (g_bf16 << 1)
				self.ctx.dispatch("bias_grad_reduce_kernel",
					[out.grad.storage.ptr.buffer_id, y.grad.storage.ptr.buffer_id],
					[out.grad.storage.ptr.offset, y.grad.storage.ptr.offset],
					[rows_y, mod_y, accum_y, dy_bf16], (mod_y + 7) // 8, 1, 1, 256)
		return _bwd

	def cuda_fused_linear_add_forward(self, inputs, outputs, scratch=None):
		x, act, w, b = inputs
		out = outputs[0]
		M = prod(x.shape[:-1])
		K = act.shape[-1]
		N = w.shape[-1]
		b_id = b.storage.ptr.buffer_id if b is not None else 0
		b_off = b.storage.ptr.offset if b is not None else 0
		fwd_conf = scratch.gemm_configs["fwd"]
		use_bf16 = bool(getattr(self, "use_bf16", False))
		fp8_fla = (fwd_conf["bk"] == 128)
		if use_bf16 or fp8_fla:
			x_id, x_off = x.storage.ptr.buffer_id, x.storage.ptr.offset
			act_id, act_off = act.storage.ptr.buffer_id, act.storage.ptr.offset
			w_id, w_off = w.storage.ptr.buffer_id, w.storage.ptr.offset
			if fp8_fla:
				q_buf = scratch["gemm_quant"]
				act_id, act_off, w_id, w_off, _, _, _, _ = self._quant_fp8_ab(
					act_id, act_off, w_id, w_off, q_buf.ptr.buffer_id, q_buf.ptr.offset, M, N, K, use_bf16, use_bf16)
			out_bf16 = int(np.dtype(out.storage.dtype) == np.dtype(np.uint16))
			flags = (fwd_conf["swizzle_cfg"] << 2) | (0x80000000 if use_bf16 else 0) | (0x40000000 if out_bf16 else 0) | (0x10000000 if fp8_fla else 0)
			self.ctx.dispatch(fwd_conf["kernel"],
				[x_id, act_id, w_id, b_id, out.storage.ptr.buffer_id],
				[x_off, act_off, w_off, b_off, out.storage.ptr.offset],
				[M, N, K, flags],
				fwd_conf["grid_x"], fwd_conf["grid_y"], fwd_conf["grid_z"], fwd_conf["block_x"], 49152 if fp8_fla else fwd_conf["smem_bytes"])
			return
		self.ctx.dispatch(fwd_conf["kernel"],
			[x.storage.ptr.buffer_id, act.storage.ptr.buffer_id, w.storage.ptr.buffer_id, b_id, out.storage.ptr.buffer_id],
			[x.storage.ptr.offset, act.storage.ptr.offset, w.storage.ptr.offset, b_off, out.storage.ptr.offset],
			[M, N, K, fwd_conf["swizzle_cfg"] << 2] if fwd_conf["smem_bytes"] > 0 else [M, N, K],
			fwd_conf["grid_x"], fwd_conf["grid_y"], fwd_conf["grid_z"], fwd_conf["block_x"], fwd_conf["smem_bytes"])

	def cuda_fused_linear_add_backward(self, inputs, outputs, scratch=None):
		x, act, w, b = inputs
		out = outputs[0]
		if out.grad is None:
			return
		M = prod(x.shape[:-1])
		K = act.shape[-1]
		N = w.shape[-1]
		accumulate = int(bool(getattr(self, "accumulate_parameter_grads", False)))
		use_bf16 = bool(getattr(self, "use_bf16", False))
		g_bf16 = int(np.dtype(out.grad.storage.dtype) == np.dtype(np.uint16))

		# 1. dW = act^T [K, M] @ dO [M, N]
		fa_o_ready = False
		fa_stats = self._fa_stats_map.get(id(act)) if (act.op is not None and act.op.op.op_name == "FusedRMSNormFlashAttention") else None
		if act.op is not None and act.op.op.op_name == "FusedRMSNormFlashAttention":
			if id(act) in self._recomputed_attention_cache:
				self._recomputed_attention_cache.remove(id(act))
				act_storage = act.grad.storage
				fa_o_ready = True
			elif w.requires_grad:
				act_storage = act.grad.storage
				fa_xn = scratch["fa_xnorm"] if "fa_xnorm" in scratch._views else None
				self.cuda_recompute_fused_rms_fa(act, scratch["fa_k"], scratch["fa_v"], act_storage, fa_xn,
					lse_buf=fa_stats[0] if fa_stats is not None else None)
				fa_o_ready = True
		else:
			act_storage = act.storage

		if w.requires_grad:
			dw_bf16 = int(np.dtype(w.grad.storage.dtype) == np.dtype(np.uint16))
			dw_conf = scratch.gemm_configs["dw"]
			if dw_conf["use_ws"]:
				ws_buf = scratch["fa_v"] if (act.op is not None and act.op.op.op_name == "FusedRMSNormFlashAttention") else scratch["dw_split"]
				ws_id, ws_off = ws_buf.ptr.buffer_id, ws_buf.ptr.offset
			else:
				ws_id, ws_off = 0, 0
			if use_bf16:
				a_id, a_off = act_storage.ptr.buffer_id, act_storage.ptr.offset
				do_id, do_off = out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset
				self._dispatch_hgemm(dw_conf, a_id, a_off, do_id, do_off, 0, 0, 0, 0,
					w.grad.storage.ptr.buffer_id, w.grad.storage.ptr.offset,
					K, N, M, accum=accumulate, out_bf16=dw_bf16, ws_id=ws_id, ws_off=ws_off, is_bf16=True)
			else:
				self._dispatch_gemm(dw_conf,
					act_storage.ptr.buffer_id, act_storage.ptr.offset,
					out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset,
					w.grad.storage.ptr.buffer_id, w.grad.storage.ptr.offset,
					K, N, M, accum=accumulate, out_bf16=dw_bf16, ws_id=ws_id, ws_off=ws_off)

		# 2. dx = dO
		if x.requires_grad:
			numel = prod(x.shape)
			accum_x = int(x.op is None and bool(accumulate))
			dx_bf16 = int(np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
			same_buf = (dx_bf16 == g_bf16 and out.grad.storage.ptr.buffer_id == x.grad.storage.ptr.buffer_id and out.grad.storage.ptr.offset == x.grad.storage.ptr.offset)
			if not (x.is_contiguous and not accum_x and same_buf):
				contig = int(bool(x.is_contiguous))
				if g_bf16 or dx_bf16:
					vec4 = int(contig and g_bf16 and dx_bf16 and numel % 8 == 0 and out.grad.storage.ptr.offset % 16 == 0 and x.grad.storage.ptr.offset % 16 == 0)
					n_work = (numel >> 3) if vec4 else numel
					x_grad_off = x.grad.storage.ptr.offset if contig else (x.grad.storage.ptr.offset + x.offset * (2 if dx_bf16 else 4))
					accum_arg = accum_x | (g_bf16 << 1) | (dx_bf16 << 2)
				else:
					vec4 = int(contig and numel % 4 == 0 and out.grad.storage.ptr.offset % 16 == 0 and x.grad.storage.ptr.offset % 16 == 0)
					n_work = (numel >> 2) if vec4 else numel
					x_grad_off = x.grad.storage.ptr.offset if contig else (x.grad.storage.ptr.offset + x.offset * 4)
					accum_arg = accum_x
				shape4 = ([1] * (4 - x.ndim) + list(x.shape))[-4:]
				strides4 = ([0] * (4 - x.ndim) + list(x.strides))[-4:]
				self.ctx.dispatch("linear_add_dx_backward_kernel",
					[out.grad.storage.ptr.buffer_id, x.grad.storage.ptr.buffer_id],
					[out.grad.storage.ptr.offset, x_grad_off],
					[numel, contig, vec4, accum_arg, shape4[1], shape4[2], shape4[3], strides4[0], strides4[1], strides4[2], strides4[3]],
					(n_work + 255) // 256, 1, 1, 256)

		# 3. dAct = dO[M, N] @ W^T[N, K]
		if act.requires_grad:
			accum_act = int(act.op is None and bool(accumulate))
			dact_conf = scratch.gemm_configs["dact"]
			dact_bf16 = int(np.dtype(act.grad.storage.dtype) == np.dtype(np.uint16))
			fa_H = act.op.op.n_head if fa_stats is not None else 0
			fa_D = (act.shape[-1] // fa_H) if fa_H else 0
			fuse_dval = fa_o_ready and not accum_act and fa_stats is not None and (not dact_bf16 or (use_bf16 and fa_D == 64))
			dst_st = scratch["fa_k"] if fuse_dval else act.grad.storage
			fp8_dact = (dact_conf["bk"] == 128)
			if use_bf16 or fp8_dact:
				do_id, do_off = out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset
				w_id, w_off = w.storage.ptr.buffer_id, w.storage.ptr.offset
				q_st = (scratch["gemm_quant"] if "gemm_quant" in scratch._views else scratch["fa_v"]) if fp8_dact else None
				gemm_ab = self._quant_fp8_ab(do_id, do_off, w_id, w_off, q_st.ptr.buffer_id, q_st.ptr.offset, M, K, N, bool(g_bf16), use_bf16, b_trans=True) if fp8_dact else (do_id, do_off, w_id, w_off, 0, 0, 0, 0)
				self._dispatch_hgemm(dact_conf, *gemm_ab, dst_st.ptr.buffer_id, dst_st.ptr.offset,
					M, K, N, accum=accum_act, out_bf16=dact_bf16, is_bf16=use_bf16, is_fp8=fp8_dact)
			else:
				self._dispatch_gemm(dact_conf,
					out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset,
					w.storage.ptr.buffer_id, w.storage.ptr.offset,
					dst_st.ptr.buffer_id, dst_st.ptr.offset,
					M, K, N, accum=accum_act)
			if fuse_dval:
				fa_B, fa_T, fa_C = act.shape
				dval_id, dval_off = fa_stats[1]
				if use_bf16 and fa_D == 64 and dact_bf16:
					c_flags, prep_gx, prep_gy = fa_C | 0x50000000, (fa_T + 31) // 32, fa_B * fa_H
				elif getattr(self, "use_gemm", "fp32") in ("fp16", "fp8") and self._device_info[3] >= 75 and fa_D == 64:
					c_flags, prep_gx, prep_gy = fa_C | 0x90000000, (fa_T + 31) // 32, fa_B * fa_H
				else:
					c_flags, prep_gx, prep_gy = fa_C | 0x10000000, (fa_B * fa_T * fa_H + 3) // 4, 1
				self.ctx.dispatch("flash_attn_bwd_prepare_kernel",
					[act.grad.storage.ptr.buffer_id, dst_st.ptr.buffer_id, dval_id],
					[act.grad.storage.ptr.offset, dst_st.ptr.offset, dval_off],
					[fa_B, fa_H, fa_T, c_flags], prep_gx, prep_gy, 1, 128)
				self._recomputed_fa_stats.add(id(act))

		# 4. db = sum(dO, axis=0)
		if b is not None and b.requires_grad:
			accum_b = int(b.op is None and bool(accumulate))
			db_bf16 = int(np.dtype(b.grad.storage.dtype) == np.dtype(np.uint16)) | (g_bf16 << 1)
			self.ctx.dispatch("bias_grad_reduce_kernel",
				[out.grad.storage.ptr.buffer_id, b.grad.storage.ptr.buffer_id],
				[out.grad.storage.ptr.offset, b.grad.storage.ptr.offset],
				[M, N, accum_b, db_bf16], (N + 7) // 8, 1, 1, 256)

	def cuda_fused_rmsnorm_mlp_forward(self, inputs, outputs, scratch=None):
		if len(inputs) == 3:
			x, wgu, wdown = inputs
			norm_weight = None
		elif len(inputs) == 4:
			x, norm_weight, wgu, wdown = inputs
		out = outputs[0]

		N = prod(x.shape[:-1])
		C = x.shape[-1]
		H = wgu.shape[-1] // 2
		eps_bits = f32_bits(out.op.op.eps)
		use_gemm = getattr(self, "use_gemm", "fp32")
		use_bf16 = bool(getattr(self, "use_bf16", False))
		use_fp16_gemm = (not use_bf16) and (use_gemm in ("fp16", "fp8"))
		hidden = scratch["hidden"]
		out_conf = scratch.gemm_configs["out"]
		fp8_out = (out_conf["bk"] == 128)

		gamma_id = norm_weight.storage.ptr.buffer_id if norm_weight is not None else 0
		gamma_off = norm_weight.storage.ptr.offset if norm_weight is not None else 0

		fp8_wgu = (use_gemm == "fp8") and (C & 127) == 0 and (H & 127) == 0
		if fp8_wgu or use_fp16_gemm:
			H2 = H * 2
			q_buf = scratch["gemm_quant"] if "gemm_quant" in scratch._views else scratch["gu"]
			q_id, xq_off = q_buf.ptr.buffer_id, q_buf.ptr.offset
			eb = 1 if fp8_wgu else 2
			sx_len = ((C >> 7) * ((N + 3) & ~3)) if fp8_wgu else N
			sx_off = xq_off + ((N * C * eb + 15) & ~15)
			wgu_q_off = sx_off + ((sx_len * 4 + 15) & ~15)
			swgu_off = wgu_q_off + ((C * H2 * eb + 15) & ~15)
			rms_c = (C | 0x08000000 | (0x20000000 if use_bf16 else 0)) if fp8_wgu else (C | 0x80000000)
			qw_ld = (H2 | 0x80000000 | (0x40000000 if use_bf16 else 0)) if fp8_wgu else H2
			qw_gx, qw_gy = (C >> 7, H2 >> 7) if fp8_wgu else ((H2 + 15) // 16, 1)
			wgu_h = (H | (0xC0000000 if use_bf16 else (0x60000000 if fp8_out else 0x40000000))) if fp8_wgu else H

			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x.storage.ptr.buffer_id, gamma_id, q_id],
				[x.storage.ptr.offset, gamma_off, xq_off],
				[N, rms_c, eps_bits], (N + 3) // 4, 1, 1, 128)
			self.ctx.dispatch("fp16_quant_colwise_kernel",
				[wgu.storage.ptr.buffer_id, q_id, q_id],
				[wgu.storage.ptr.offset, wgu_q_off, swgu_off],
				[C, H2, qw_ld], qw_gx, qw_gy, 1, 256)
			self.ctx.dispatch("fused_wgu_swiglu_tc_h16_kernel",
				[q_id, q_id, hidden.ptr.buffer_id, 0],
				[xq_off, wgu_q_off, hidden.ptr.offset, 0],
				[N, wgu_h, C], (H + 63) // 64, (N + 127) // 128, 1, 256, 49152 if fp8_wgu else 32768)

		if use_bf16:
			out_bf16 = int(np.dtype(out.storage.dtype) == np.dtype(np.uint16))
			if not fp8_wgu:
				self.ctx.dispatch("rmsnorm_forward_kernel",
					[x.storage.ptr.buffer_id, gamma_id, out.storage.ptr.buffer_id],
					[x.storage.ptr.offset, gamma_off, out.storage.ptr.offset],
					[N, C | 0x30000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				self.ctx.dispatch("fused_wgu_swiglu_tc_h16_kernel",
					[out.storage.ptr.buffer_id, wgu.storage.ptr.buffer_id, hidden.ptr.buffer_id, 0],
					[out.storage.ptr.offset, wgu.storage.ptr.offset, hidden.ptr.offset, 0],
					[N, H | 0x80000000, C], (H + 63) // 64, (N + 127) // 128, 1, 256, 49152)
			gemm_ab = self._quant_fp8_ab(hidden.ptr.buffer_id, hidden.ptr.offset, wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset, q_id, xq_off, N, C, H) if fp8_out else (hidden.ptr.buffer_id, hidden.ptr.offset, wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset, 0, 0, 0, 0)  # <--- 修改
			self._dispatch_hgemm(out_conf, *gemm_ab,
				out.storage.ptr.buffer_id, out.storage.ptr.offset,
				N, C, H, accum=0, out_bf16=out_bf16, is_bf16=True, is_fp8=fp8_out)
			return

		if use_fp16_gemm:
			if fp8_out:
				gemm_ab = self._quant_fp8_ab(hidden.ptr.buffer_id, hidden.ptr.offset, wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset, q_id, xq_off, N, C, H, False, False)
				self._dispatch_hgemm(out_conf, *gemm_ab,
					out.storage.ptr.buffer_id, out.storage.ptr.offset,
					N, C, H, accum=0, is_fp8=True)
				return
			sb_off = xq_off + ((H * C * 2 + 15) & ~15)
			self.ctx.dispatch("fp16_quant_colwise_kernel",
				[wdown.storage.ptr.buffer_id, q_id, q_id],
				[wdown.storage.ptr.offset, xq_off, sb_off],
				[H, C, C], (C + 15) // 16, 1, 1, 256)
			self._dispatch_hgemm(out_conf,
				hidden.ptr.buffer_id, hidden.ptr.offset,
				q_id, xq_off, 0, 0, q_id, sb_off,
				out.storage.ptr.buffer_id, out.storage.ptr.offset,
				N, C, H, accum=0)
			return

		if not fp8_wgu:
			# 1. X_norm = RMSNorm(x) -> out.storage
			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x.storage.ptr.buffer_id, gamma_id, out.storage.ptr.buffer_id],
				[x.storage.ptr.offset, gamma_off, out.storage.ptr.offset],
				[N, C, eps_bits], (N+3)//4, 1, 1, 128)

			# 2. HIDDEN = SiLU(X_norm @ W_gate) * (X_norm @ W_up) -> hidden
			self.ctx.dispatch("fused_wgu_swiglu_128_kernel",
				[out.storage.ptr.buffer_id, wgu.storage.ptr.buffer_id, hidden.ptr.buffer_id],
				[out.storage.ptr.offset, wgu.storage.ptr.offset, hidden.ptr.offset],
				[N, H, C], (H+63)//64, (N + 127) // 128, 1, 256)

		# 3. OUT = HIDDEN @ Wdown -> out.storage
		self._dispatch_gemm(out_conf,
			hidden.ptr.buffer_id, hidden.ptr.offset,
			wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset,
			out.storage.ptr.buffer_id, out.storage.ptr.offset,
			N, C, H, accum=0)

	def cuda_fused_rmsnorm_mlp_backward(self, inputs, outputs, scratch=None):
		if len(inputs) == 3:
			x, wgu, wdown = inputs
			norm_weight = None
		elif len(inputs) == 4:
			x, norm_weight, wgu, wdown = inputs
		out = outputs[0]
		if out.grad is None:
			return
		need_dgamma = norm_weight is not None and norm_weight.requires_grad
		if not (x.requires_grad or wgu.requires_grad or wdown.requires_grad or need_dgamma):
			return

		N = prod(x.shape[:-1])
		C = x.shape[-1]
		H2 = wgu.shape[-1]
		H = H2 // 2
		eps_bits = f32_bits(out.op.op.eps)
		accumulate = int(bool(getattr(self, "accumulate_parameter_grads", False)))
		use_gemm = getattr(self, "use_gemm", "fp32")
		use_fp16_gemm = use_gemm in ("fp16", "fp8")

		gu = scratch["gu"]
		hidden = scratch["hidden"]
		gamma_id = norm_weight.storage.ptr.buffer_id if norm_weight is not None else 0
		gamma_off = norm_weight.storage.ptr.offset if norm_weight is not None else 0

		fla_node = x.op
		recompute_fla = (
			fla_node is not None
			and fla_node.op.op_name == "FusedLinearAdd"
			and len(fla_node.inputs) == 4
			and fla_node.inputs[1].op is not None
			and fla_node.inputs[1].op.op.op_name == "FusedRMSNormFlashAttention"
		)
		use_bf16 = bool(getattr(self, "use_bf16", False))
		if use_bf16:
			if recompute_fla:
				if H < 2 * C:
					raise RuntimeError(f"MLP scratch too small for FA recompute: C={C}, H={H}")
				x_in, attn_out, proj_w, proj_b = fla_node.inputs
				fa_lse, fa_qkv = None, None
				if attn_out.grad is not None and attn_out.grad.storage is not None:
					fa_out_id, fa_out_off = attn_out.grad.storage.ptr.buffer_id, attn_out.grad.storage.ptr.offset
					self._recomputed_attention_cache.add(id(attn_out))
					fa_stats = self._fa_stats_map.get(id(attn_out))
					fa_lse = fa_stats[0] if fa_stats is not None else None
					fa_qkv = self._fa_qkv_map.get(id(attn_out))
				else:
					fa_out_id, fa_out_off = gu.ptr.buffer_id, gu.ptr.offset + 6 * N * C
				if fa_qkv is not None:
					qkv_step = (N * C * 2 + 63) & ~63
					k_buf = fa_qkv
					v_buf = (fa_qkv[0], fa_qkv[1] + qkv_step)
					q_buf = (fa_qkv[0], fa_qkv[1] + 2 * qkv_step)
					r_buf = (fa_qkv[0], fa_qkv[1] + 3 * qkv_step) if getattr(attn_out.op.op, "qk_norm", False) else None
				else:
					k_buf = (gu.ptr.buffer_id, gu.ptr.offset)
					v_buf = (gu.ptr.buffer_id, gu.ptr.offset + N * C * 4)
					q_buf = None
					r_buf = None
				self.cuda_recompute_fused_rms_fa(attn_out,
					k_buf, v_buf, (fa_out_id, fa_out_off), (hidden.ptr.buffer_id, hidden.ptr.offset), fa_lse, q_buf, r_buf)
				if fa_qkv is not None:
					self._recomputed_fa_qkv.add(id(attn_out))
				b_id = proj_b.storage.ptr.buffer_id if proj_b is not None else 0
				b_off = proj_b.storage.ptr.offset if proj_b is not None else 0
				xin_id, xin_off = x_in.storage.ptr.buffer_id, x_in.storage.ptr.offset
				pw_id, pw_off = proj_w.storage.ptr.buffer_id, proj_w.storage.ptr.offset
				x_id, x_off = hidden.ptr.buffer_id, hidden.ptr.offset
				work_id, work_off = hidden.ptr.buffer_id, hidden.ptr.offset + ((N * C * 2 + 63) & ~63)
				rfla_conf = scratch.gemm_configs["recompute_fla"]
				fp8_rfla = (rfla_conf["bk"] == 128)
				if fp8_rfla:
					fa_out_id, fa_out_off, pw_id, pw_off, _, _, _, _ = self._quant_fp8_ab(fa_out_id, fa_out_off, pw_id, pw_off, work_id, work_off, N, C, C)
				self.ctx.dispatch(rfla_conf["kernel"],
					[xin_id, fa_out_id, pw_id, b_id, x_id],
					[xin_off, fa_out_off, pw_off, b_off, x_off],
					[N, C, C, (rfla_conf["swizzle_cfg"] << 2) | (0xD0000000 if fp8_rfla else 0xC0000000)],
					rfla_conf["grid_x"], rfla_conf["grid_y"], rfla_conf["grid_z"], rfla_conf["block_x"], rfla_conf["smem_bytes"])
			else:
				x_id, x_off = x.storage.ptr.buffer_id, x.storage.ptr.offset
				work_id, work_off = hidden.ptr.buffer_id, hidden.ptr.offset

			h_tile, _, keep_xn, fuse_gu_swiglu = scratch.gemm_configs["mlp_bf16_shape"]
			need_bwd_gu = bool(wgu.requires_grad or x.requires_grad or need_dgamma)
			fp8_wgu = (use_gemm == "fp8") and fuse_gu_swiglu and (C & 127) == 0 and (H & 127) == 0
			xn_bytes = (N * C * 2 + 63) & ~63
			wgu_q_off = work_off + ((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15)
			xn_cap = max(xn_bytes, (wgu_q_off - work_off + ((C * H2 + 15) & ~15) + (((C >> 7) * (H2 >> 7) * 4 + 15) & ~15) + 63) & ~63) if fp8_wgu else xn_bytes
			xn_off = work_off
			sub_off = (work_off + xn_cap) if keep_xn else work_off
			do_id, do_off = out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset
			wgu_id, wgu_off = wgu.storage.ptr.buffer_id, wgu.storage.ptr.offset
			wdown_id, wdown_off = wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset

			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x_id, gamma_id, work_id], [x_off, gamma_off, xn_off],
				[N, C | (0x28000000 if fp8_wgu else 0x30000000), eps_bits], (N + 3) // 4, 1, 1, 128)
			if fp8_wgu:
				self.ctx.dispatch("fp16_quant_colwise_kernel",
					[wgu_id, work_id, work_id], [wgu_off, wgu_q_off, wgu_q_off + ((C * H2 + 15) & ~15)],
					[C, H2, H2 | 0xC0000000], C >> 7, H2 >> 7, 1, 256)
			if fuse_gu_swiglu:
				gu_out_id = gu.ptr.buffer_id if need_bwd_gu else 0
				gu_out_off = gu.ptr.offset if need_bwd_gu else 0
				self.ctx.dispatch("fused_wgu_swiglu_tc_h16_kernel",
					[work_id, work_id if fp8_wgu else wgu_id, work_id, gu_out_id],
					[xn_off, wgu_q_off if fp8_wgu else wgu_off, sub_off, gu_out_off],
					[N, H | (0xC0000000 if fp8_wgu else 0x80000000), C], (H + 63) // 64, (N + 127) // 128, 1, 256, 49152)
				dwdown_bf16 = int(np.dtype(wdown.grad.storage.dtype) == np.dtype(np.uint16))
				self._dispatch_hgemm(scratch.gemm_configs[("dwdown", H)],
					work_id, sub_off, do_id, do_off, 0, 0, 0, 0,
					wdown.grad.storage.ptr.buffer_id, wdown.grad.storage.ptr.offset,
					H, C, N, accum=accumulate, out_bf16=dwdown_bf16,
					ws_id=work_id, ws_off=sub_off + ((N * H * 2 + 15) & ~15), is_bf16=True)
			else:
				self._dispatch_hgemm(scratch.gemm_configs["gu"],
					work_id, xn_off, wgu_id, wgu_off, 0, 0, 0, 0,
					gu.ptr.buffer_id, gu.ptr.offset, N, H2, C, accum=0, out_bf16=1, is_bf16=True)
				if wdown.requires_grad:
					dwdown_bf16 = int(np.dtype(wdown.grad.storage.dtype) == np.dtype(np.uint16))
					dwdown_itemsize = 2 if dwdown_bf16 else 4
					for h0 in range(0, H, h_tile):
						h_sub = min(h_tile, H - h0)
						gu_off = gu.ptr.offset + h0 * 2
						sw_v4 = (H & 3) == 0 and (h_sub & 3) == 0 and (gu_off & 7) == 0 and (sub_off & 7) == 0
						self.ctx.dispatch("swiglu_forward_kernel",
							[gu.ptr.buffer_id, work_id], [gu_off, sub_off],
							[N, H, h_sub | 0x40000000], (((h_sub >> 2) if sw_v4 else h_sub) + 255) // 256, min(N, 1024), 1, 256)
						self._dispatch_hgemm(scratch.gemm_configs[("dwdown", h_sub)],
							work_id, sub_off, do_id, do_off, 0, 0, 0, 0,
							wdown.grad.storage.ptr.buffer_id, wdown.grad.storage.ptr.offset + h0 * C * dwdown_itemsize,
							h_sub, C, N, accum=accumulate, out_bf16=dwdown_bf16,
							ws_id=work_id, ws_off=sub_off + ((N * h_sub * 2 + 15) & ~15), is_bf16=True)

			if not need_bwd_gu:
				return

			dh_conf = scratch.gemm_configs["dhidden"]
			fp8_dh = (dh_conf["bk"] == 128)
			dxn_conf = scratch.gemm_configs.get("dx_norm")
			fp8_dxn = bool(dxn_conf is not None and dxn_conf["bk"] == 128)
			dh_qb = (((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15) + ((H * C + 15) & ~15) + (((H >> 7) * (C >> 7) * 4 + 15) & ~15) + 63) & ~63
			dxn_a_qb = (((N * H2 + 15) & ~15) + (((H2 >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15) + 63) & ~63
			dxn_b_qb = (((C * H2 + 15) & ~15) + (((C >> 7) * (H2 >> 7) * 4 + 15) & ~15) + 63) & ~63
			dgu_q_base = max(dxn_b_qb, dh_qb if fp8_dh else 0)
			work_rem = hidden.nbytes - (work_off - hidden.ptr.offset)
			dxn_chunk = N if (dgu_q_base + dxn_a_qb + xn_bytes <= work_rem) else min(N, 4864)
			inv_b = ((dxn_chunk * 4 + 63) & ~63) if (dxn_chunk < N and need_dgamma) else 0
			fuse_dgu = (fp8_dxn and not (wgu.requires_grad and scratch.gemm_configs["dwgu"]["use_ws"])
				and not (keep_xn and not fp8_wgu and wgu.requires_grad)
				and (dgu_q_base + dxn_a_qb + ((dxn_chunk * C * 2 + 63) & ~63) + inv_b <= work_rem))
			dh_qoff = sub_off if (fp8_dh and keep_xn and not fp8_wgu and wgu.requires_grad) else work_off
			dh_ab = self._quant_fp8_ab(do_id, do_off, wdown_id, wdown_off, work_id, dh_qoff, N, H, C, np.dtype(out.grad.storage.dtype) == np.dtype(np.uint16), True, b_trans=True) if fp8_dh else (do_id, do_off, wdown_id, wdown_off, 0, 0, 0, 0)
			if fuse_dgu:
				dh_ab = (*dh_ab[:6], work_id, work_off + dgu_q_base)
			self._dispatch_hgemm(dh_conf, *dh_ab, gu.ptr.buffer_id, gu.ptr.offset, N, H, C, accum=0, out_bf16=6 if fuse_dgu else 2, is_bf16=True, is_fp8=fp8_dh)

			if fuse_dgu:
				dx_id = x.grad.storage.ptr.buffer_id if x.requires_grad else 0
				dx_off = x.grad.storage.ptr.offset if x.requires_grad else 0
				dx_bf16 = int(x.requires_grad and np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
				accum_x = int(x.op is not None or bool(accumulate)) | 2 | (dx_bf16 << 2) | 8
				dxn_ab = self._quant_fp8_ab(0, 0, wgu_id, wgu_off, work_id, work_off + dgu_q_base, N, C, H2, b_trans=True, bq_off=work_off)
				dxn_off = work_off + dgu_q_base + dxn_a_qb
				inv_off = work_off if dxn_chunk == N else (dxn_off + ((dxn_chunk * C * 2 + 63) & ~63))
				for r0 in range(0, N, dxn_chunk):
					mr = min(dxn_chunk, N - r0)
					sub_ab = (dxn_ab[0], dxn_ab[1] + r0 * H2, dxn_ab[2], dxn_ab[3], dxn_ab[4], dxn_ab[5] + r0 * 4, dxn_ab[6], dxn_ab[7])
					self._dispatch_hgemm(dxn_conf if mr == N else scratch.gemm_configs[("dx_norm", mr)],
						*sub_ab, work_id, dxn_off, mr, C, H2, accum=0, lda=N, out_bf16=1, is_bf16=True, is_fp8=True)
					self.ctx.dispatch("rmsnorm_backward_kernel",
						[x_id, work_id, gamma_id, dx_id, work_id if need_dgamma else 0],
						[x_off + r0 * C * 2, dxn_off, gamma_off, (dx_off + r0 * C * (2 if dx_bf16 else 4)) if x.requires_grad else 0, inv_off if need_dgamma else 0],
						[mr, C, eps_bits, accum_x], (mr + 3) // 4, 1, 1, 128)
					if need_dgamma:
						accum_g = int((r0 > 0) or (norm_weight.op is None and bool(accumulate)))
						dg_bf16 = int(np.dtype(norm_weight.grad.storage.dtype) == np.dtype(np.uint16)) | 2 | 4
						self.ctx.dispatch("rmsnorm_dgamma_kernel",
							[x_id, work_id, work_id, norm_weight.grad.storage.ptr.buffer_id],
							[x_off + r0 * C * 2, dxn_off, inv_off, norm_weight.grad.storage.ptr.offset],
							[mr, C, accum_g, dg_bf16], (C + 7) // 8, 1, 1, 256)

			if wgu.requires_grad:
				dwgu_bf16 = int(np.dtype(wgu.grad.storage.dtype) == np.dtype(np.uint16))
				if fp8_wgu or not keep_xn:
					self.ctx.dispatch("rmsnorm_forward_kernel",
						[x_id, gamma_id, work_id], [x_off, gamma_off, xn_off],
						[N, C | 0x30000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				self._dispatch_hgemm(scratch.gemm_configs["dwgu"],
					work_id, xn_off, gu.ptr.buffer_id, gu.ptr.offset, 0, 0, 0, 0,
					wgu.grad.storage.ptr.buffer_id, wgu.grad.storage.ptr.offset,
					C, H2, N, accum=accumulate, out_bf16=dwgu_bf16,
					ws_id=work_id, ws_off=sub_off if keep_xn else (work_off + xn_bytes), is_bf16=True)

			if (x.requires_grad or need_dgamma) and not fuse_dgu:
				dxn_id, dxn_off = (gu.ptr.buffer_id, gu.ptr.offset) if fp8_dxn else (work_id, work_off)
				inv_buf_id, inv_buf_off = (work_id, work_off) if fp8_dxn else (gu.ptr.buffer_id, gu.ptr.offset)
				dxn_ab = self._quant_fp8_ab(gu.ptr.buffer_id, gu.ptr.offset, wgu_id, wgu_off, work_id, work_off, N, C, H2, b_trans=True) if fp8_dxn else (gu.ptr.buffer_id, gu.ptr.offset, wgu_id, wgu_off, 0, 0, 0, 0)
				self._dispatch_hgemm(dxn_conf, *dxn_ab, dxn_id, dxn_off, N, C, H2, accum=0, out_bf16=int(fp8_dxn), is_bf16=True, is_fp8=fp8_dxn)
				dx_id = x.grad.storage.ptr.buffer_id if x.requires_grad else 0
				dx_off = x.grad.storage.ptr.offset if x.requires_grad else 0
				inv_id = inv_buf_id if need_dgamma else 0
				inv_off = inv_buf_off if need_dgamma else 0
				dx_bf16 = int(x.requires_grad and np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
				accum_x = int(x.op is not None or bool(accumulate)) | 2 | (dx_bf16 << 2) | (8 if fp8_dxn else 0)
				self.ctx.dispatch("rmsnorm_backward_kernel",
					[x_id, dxn_id, gamma_id, dx_id, inv_id],
					[x_off, dxn_off, gamma_off, dx_off, inv_off],
					[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)
				if need_dgamma:
					accum_g = int(norm_weight.op is None and bool(accumulate))
					dg_bf16 = int(np.dtype(norm_weight.grad.storage.dtype) == np.dtype(np.uint16)) | 2 | (4 if fp8_dxn else 0)
					self.ctx.dispatch("rmsnorm_dgamma_kernel",
						[x_id, dxn_id, inv_buf_id, norm_weight.grad.storage.ptr.buffer_id],
						[x_off, dxn_off, inv_buf_off, norm_weight.grad.storage.ptr.offset],
						[N, C, accum_g, dg_bf16], (C + 7) // 8, 1, 1, 256)
			return

		if recompute_fla:
			if H < 2*C:
				raise RuntimeError(f"MLP scratch too small for FA recompute: C={C}, H={H}")
			x_in, attn_out, proj_w, proj_b = fla_node.inputs
			x_nbytes = N * C * 4
			fa_lse = None
			if attn_out.grad is not None and attn_out.grad.storage is not None:
				fa_out_id, fa_out_off = attn_out.grad.storage.ptr.buffer_id, attn_out.grad.storage.ptr.offset
				self._recomputed_attention_cache.add(id(attn_out))
				fa_stats = self._fa_stats_map.get(id(attn_out))
				fa_lse = fa_stats[0] if fa_stats is not None else None
			else:
				fa_out_id, fa_out_off = gu.ptr.buffer_id, gu.ptr.offset + 2 * x_nbytes
			qkv_qb = ((N * C * 2 + 15) & ~15) + ((N * 4 + 15) & ~15) + 3 * (((C * C * 2 + 15) & ~15) + ((C * 4 + 15) & ~15))
			fa_xn = scratch["gemm_quant"] if (use_fp16_gemm and "gemm_quant" in scratch._views and hidden.nbytes < qkv_qb) else hidden
			self.cuda_recompute_fused_rms_fa(attn_out,
				(gu.ptr.buffer_id, gu.ptr.offset),
				(gu.ptr.buffer_id, gu.ptr.offset + x_nbytes),
				(fa_out_id, fa_out_off), (fa_xn.ptr.buffer_id, fa_xn.ptr.offset), fa_lse)
			b_id = proj_b.storage.ptr.buffer_id if proj_b is not None else 0
			b_off = proj_b.storage.ptr.offset if proj_b is not None else 0
			x_id, x_off = hidden.ptr.buffer_id, hidden.ptr.offset
			work_id, work_off = hidden.ptr.buffer_id, hidden.ptr.offset + x_nbytes
			work_floats = hidden.nbytes // 4 - N * C
			rfla_conf = scratch.gemm_configs["recompute_fla"]
			fp8_rfla = (rfla_conf["bk"] == 128)
			pw_id, pw_off = proj_w.storage.ptr.buffer_id, proj_w.storage.ptr.offset
			if fp8_rfla:
				fa_out_id, fa_out_off, pw_id, pw_off, _, _, _, _ = self._quant_fp8_ab(fa_out_id, fa_out_off, pw_id, pw_off, work_id, work_off, N, C, C, False, False)
			self.ctx.dispatch(rfla_conf["kernel"],
				[x_in.storage.ptr.buffer_id, fa_out_id, pw_id, b_id, x_id],
				[x_in.storage.ptr.offset, fa_out_off, pw_off, b_off, x_off],
				[N, C, C, (rfla_conf["swizzle_cfg"] << 2) | (0x10000000 if fp8_rfla else 0)] if rfla_conf["smem_bytes"] > 0 else [N, C, C],
				rfla_conf["grid_x"], rfla_conf["grid_y"], rfla_conf["grid_z"],
				rfla_conf["block_x"], rfla_conf["smem_bytes"])
		else:
			x_id, x_off = x.storage.ptr.buffer_id, x.storage.ptr.offset
			work_id, work_off = hidden.ptr.buffer_id, hidden.ptr.offset
			work_floats = N * H

		if use_fp16_gemm:
			h_tile, chunk_rows, work_cap = scratch.gemm_configs["mlp_hgemm_shape"]
			xq_bytes = (N * C * 2 + 15) & ~15
			q_buf = scratch["gemm_quant"] if "gemm_quant" in scratch._views else None
			q_id, q_base = (q_buf.ptr.buffer_id, q_buf.ptr.offset) if q_buf is not None else (work_id, work_off)
			xq_off = q_base + work_cap - xq_bytes
			sx_off = q_base + work_cap
			sz_off = sx_off + ((N * 4 + 15) & ~15)
			sdgu_off = sz_off + ((C * 4 + 15) & ~15)
			swgu_off = sdgu_off + ((N * 4 + 15) & ~15)
			wgu_q_off = swgu_off + ((max(H2, C) * 4 + 15) & ~15)

		# 1. 重算 X_norm -> hidden [N, C]（不借用 x.grad，保护残差梯度）
		self.ctx.dispatch("rmsnorm_forward_kernel",
			[x_id, gamma_id, q_id if use_fp16_gemm else work_id],
			[x_off, gamma_off, xq_off if use_fp16_gemm else work_off],
			[N, C | (0x80000000 if use_fp16_gemm else 0), eps_bits], (N + 3) // 4, 1, 1, 128)

		# 2. 重算 GU = X_norm @ Wgu -> gu [N, 2H]
		gu_conf = scratch.gemm_configs["gu"]
		if use_fp16_gemm:
			self._quantize_fp16_tensor(
				wgu.storage.ptr.buffer_id, wgu.storage.ptr.offset,
				q_id, q_base, wgu_q_off, swgu_off, C * H2, max(H2, C))
			self._dispatch_hgemm(gu_conf,
				q_id, xq_off, q_id, wgu_q_off, q_id, sx_off, q_id, swgu_off,
				gu.ptr.buffer_id, gu.ptr.offset, N, H2, C, accum=0)
		else:
			self._dispatch_gemm(gu_conf,
				work_id, work_off,
				wgu.storage.ptr.buffer_id, wgu.storage.ptr.offset,
				gu.ptr.buffer_id, gu.ptr.offset,
				N, H2, C, accum=0)

		# 3. dWdown = HIDDEN^T @ dOUT（支持 FP32/BF16 直接累加写出）
		if wdown.requires_grad:
			dwdown_bf16 = int(np.dtype(wdown.grad.storage.dtype) == np.dtype(np.uint16))
			dwdown_itemsize = 2 if dwdown_bf16 else 4
			if not use_fp16_gemm:
				h_tile = min(H, work_floats // N)
			for h0 in range(0, H, h_tile):
				h_sub = min(h_tile, H - h0)
				gu_off = gu.ptr.offset + h0 * 4
				sw_f4 = (H & 3) == 0 and (h_sub & 3) == 0 and (gu_off & 15) == 0 and (work_off & 15) == 0
				self.ctx.dispatch("swiglu_forward_kernel",
					[gu.ptr.buffer_id, work_id],
					[gu_off, work_off],
					[N, H, h_sub], (((h_sub >> 2) if sw_f4 else h_sub) + 255) // 256, min(N, 1024), 1, 256)
				dw_conf = scratch.gemm_configs[("dwdown", h_sub)]
				self._dispatch_gemm(dw_conf,
					work_id, work_off,
					out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset,
					wdown.grad.storage.ptr.buffer_id, wdown.grad.storage.ptr.offset + h0 * C * dwdown_itemsize,
					h_sub, C, N, accum=accumulate, out_bf16=dwdown_bf16,
					ws_id=work_id, ws_off=work_off + N * h_sub * 4)

		if not (wgu.requires_grad or x.requires_grad or need_dgamma):
			return

		# 4 & 5. 按行分块计算 dHidden = dOUT @ Wdown^T 并原地更新 gu -> dGU [N, 2H]
		if not use_fp16_gemm:
			chunk_rows = max(1, work_floats // H)
		for r0 in range(0, N, chunk_rows):
			rows = min(chunk_rows, N - r0)
			gu_r_off = gu.ptr.offset + r0 * H2 * 4
			dh_conf = scratch.gemm_configs[("dhidden", rows)]
			self._dispatch_gemm(dh_conf,
				out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset + r0 * C * 4,
				wdown.storage.ptr.buffer_id, wdown.storage.ptr.offset,
				work_id, work_off,
				rows, H, C, accum=0)
			if use_fp16_gemm:
				self.ctx.dispatch("swiglu_backward_h16_kernel",
					[gu.ptr.buffer_id, work_id, q_id],
					[gu_r_off, work_off, sdgu_off + r0 * 4],
					[rows, H], rows, 1, 1, 256)
			else:
				sw_bwd_f4 = (H & 3) == 0 and (gu_r_off & 15) == 0 and (work_off & 15) == 0
				self.ctx.dispatch("swiglu_backward_inplace_kernel",
					[gu.ptr.buffer_id, work_id],
					[gu_r_off, work_off],
					[rows, H], (((H >> 2) if sw_bwd_f4 else H) + 256 - 1) // 256, min(rows, 1024), 1, 256)

		# 6. dWgu = X_norm^T @ dGU（直接读取常驻的 x_id/x_off，无需二次重算 FA）
		if wgu.requires_grad:
			dwgu_bf16 = int(np.dtype(wgu.grad.storage.dtype) == np.dtype(np.uint16))
			dwgu_conf = scratch.gemm_configs["dwgu"]
			if use_fp16_gemm:
				self.ctx.dispatch("swiglu_backward_h16_kernel",
					[q_id, q_id, q_id], [sx_off, sdgu_off, sz_off],
					[N, C | 0x80000000], 1, 1, 1, 256)
				self.ctx.dispatch("rmsnorm_forward_kernel",
					[x_id, gamma_id, q_id],
					[x_off, gamma_off, xq_off],
					[N, C | 0xC0000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				self._dispatch_hgemm(dwgu_conf,
					q_id, xq_off, gu.ptr.buffer_id, gu.ptr.offset, q_id, sz_off, 0, 0,
					wgu.grad.storage.ptr.buffer_id, wgu.grad.storage.ptr.offset,
					C, H2, N, accum=accumulate, ldb=2 * H2, out_bf16=dwgu_bf16,
					ws_id=q_id, ws_off=q_base)
			else:
				self.ctx.dispatch("rmsnorm_forward_kernel",
					[x_id, gamma_id, work_id],
					[x_off, gamma_off, work_off],
					[N, C, eps_bits], (N + 3) // 4, 1, 1, 128)
				self._dispatch_gemm(dwgu_conf,
					work_id, work_off,
					gu.ptr.buffer_id, gu.ptr.offset,
					wgu.grad.storage.ptr.buffer_id, wgu.grad.storage.ptr.offset,
					C, H2, N, accum=accumulate, out_bf16=dwgu_bf16,
					ws_id=work_id, ws_off=work_off + N * C * 4)

		# 7. dX_norm = dGU @ Wgu^T -> work_buf [N, C]，随后执行 RMSNorm 反向累加至 x.grad
		if x.requires_grad or need_dgamma:
			dx_conf = scratch.gemm_configs["dx_norm"]
			if use_fp16_gemm:
				self._dispatch_hgemm(dx_conf,
					gu.ptr.buffer_id, gu.ptr.offset, q_id, wgu_q_off, q_id, sdgu_off, q_id, swgu_off,
					work_id, work_off, N, C, H2, accum=0, lda=2 * H2)
			else:
				self._dispatch_gemm(dx_conf,
					gu.ptr.buffer_id, gu.ptr.offset,
					wgu.storage.ptr.buffer_id, wgu.storage.ptr.offset,
					work_id, work_off,
					N, C, H2, accum=0)

			dx_id = x.grad.storage.ptr.buffer_id if x.requires_grad else 0
			dx_off = x.grad.storage.ptr.offset if x.requires_grad else 0
			inv_id = gu.ptr.buffer_id if need_dgamma else 0
			inv_off = gu.ptr.offset if need_dgamma else 0
			accum_x = int(x.op is not None or bool(accumulate))
			self.ctx.dispatch("rmsnorm_backward_kernel",
				[x_id, work_id, gamma_id, dx_id, inv_id],
				[x_off, work_off, gamma_off, dx_off, inv_off],
				[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)

			if need_dgamma:
				accum_g = int(norm_weight.op is None and bool(accumulate))
				dg_bf16 = int(np.dtype(norm_weight.grad.storage.dtype) == np.dtype(np.uint16))
				self.ctx.dispatch("rmsnorm_dgamma_kernel",
					[x_id, work_id, gu.ptr.buffer_id, norm_weight.grad.storage.ptr.buffer_id],
					[x_off, work_off, gu.ptr.offset, norm_weight.grad.storage.ptr.offset],
					[N, C, accum_g, dg_bf16], (C + 7) // 8, 1, 1, 256)

	def cuda_recompute_fused_rms_fa(self, act, k_buf, v_buf, out_buf, xnorm_buf=None, lse_buf=None, q_buf=None, r_buf=None):
		self._recomputed_fa_stats.discard(id(act))
		self._recomputed_fa_qkv.discard(id(act))
		x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin = act.op.inputs
		B, T, C = x.shape
		H = act.op.op.n_head
		D = C // H
		N = B * T
		is_causal = int(bool(act.op.op.is_causal))
		eps_bits = f32_bits(act.op.op.eps)
		qk_norm = bool(getattr(act.op.op, "qk_norm", False))
		r_id, r_off = r_buf if (qk_norm and r_buf is not None) else (0, 0)
		total_pairs = N*H*(D // 2)
		out_id, out_off = out_buf if isinstance(out_buf, tuple) else (out_buf.ptr.buffer_id, out_buf.ptr.offset)
		k_id, k_off = k_buf if isinstance(k_buf, tuple) else (k_buf.ptr.buffer_id, k_buf.ptr.offset)
		v_id, v_off = v_buf if isinstance(v_buf, tuple) else (v_buf.ptr.buffer_id, v_buf.ptr.offset)
		lse_id, lse_off = lse_buf if lse_buf is not None else (0, 0)
		write_lse = 1 if lse_buf is not None else 0
		if bool(getattr(self, "use_bf16", False)) and D == 64 and xnorm_buf is not None:
			q_id, q_off = q_buf if q_buf is not None else (k_id, k_off + N * C * 2)
			xn_id, xn_off = xnorm_buf if isinstance(xnorm_buf, tuple) else (xnorm_buf.ptr.buffer_id, xnorm_buf.ptr.offset)
			self._dispatch_fused_rms_fa_qkv_tc(
				x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
				xn_id, xn_off, q_id, q_off, k_id, k_off, v_id, v_off,
				B, T, C, H, eps_bits, 2, True, is_bf16=True)
			if qk_norm:
				self.ctx.dispatch("qk_rmsnorm_kernel",
					[q_id, k_id, 0, 0, r_id], [q_off, k_off, 0, 0, r_off],
					[B, H, T, D, eps_bits, 1], (N * H + 7) // 8, 2, 1, 256)
			self.ctx.dispatch("flash_attn_fwd_tc_kernel",
				[q_id, k_id, v_id, out_id, lse_id],
				[q_off, k_off, v_off, out_off, lse_off],
				[B, H, T, C, is_causal, write_lse, 2 | 4 | 8],
				(T + 63) // 64, B * H, 1, 128)
			return
		use_gemm = getattr(self, "use_gemm", "fp32")
		fp8_qkv = (use_gemm == "fp8") and (C & 127) == 0 and xnorm_buf is not None and (
			((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15)
			+ 3 * (((C * C + 15) & ~15) + ((((C >> 7) * (C >> 7)) * 4 + 15) & ~15)) <= 8 * N * C)
		use_tc_fa = (use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75 and D == 64
		use_tc_qkv = fp8_qkv or ((use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75 and xnorm_buf is not None)
		qkv_fp16 = use_tc_qkv and use_tc_fa
		q_id, q_off = (k_id, k_off + N * C * 2) if qkv_fp16 else (out_id, out_off)
		q_flag = 2 if qkv_fp16 else 1
		fuse_rope = use_tc_qkv and D == 64
		if use_tc_qkv:
			xn_id, xn_off = xnorm_buf if isinstance(xnorm_buf, tuple) else (xnorm_buf.ptr.buffer_id, xnorm_buf.ptr.offset)
			self._dispatch_fused_rms_fa_qkv_tc(
				x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
				xn_id, xn_off, q_id, q_off, k_id, k_off, v_id, v_off,
				B, T, C, H, eps_bits, q_flag, fuse_rope)
		else:
			self.ctx.dispatch("fused_rms_fa_qkv_128_kernel",
				[x.storage.ptr.buffer_id, wq.storage.ptr.buffer_id, bq.storage.ptr.buffer_id,
				 wk.storage.ptr.buffer_id, bk.storage.ptr.buffer_id, wv.storage.ptr.buffer_id, bv.storage.ptr.buffer_id,
				 out_id, k_id, v_id],
				[x.storage.ptr.offset, wq.storage.ptr.offset, bq.storage.ptr.offset,
				 wk.storage.ptr.offset, bk.storage.ptr.offset, wv.storage.ptr.offset, bv.storage.ptr.offset,
				 out_off, k_off, v_off],
				[B, T, C, H, eps_bits, 1], (C + 127) // 128, (N + 127) // 128, 3, 256)

		if not fuse_rope:
			self.ctx.dispatch("rope_qk_inplace_kernel",
				[out_id, k_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
				[out_off, k_off, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
				[B, H, T, D, 2], (total_pairs + 255) // 256, 1, 1, 256)
		if qk_norm:
			self.ctx.dispatch("qk_rmsnorm_kernel",
				[q_id, k_id, 0, 0, r_id], [q_off, k_off, 0, 0, r_off],
				[B, H, T, D, eps_bits, 2 if qkv_fp16 else 0], (N * H + 7) // 8, 2, 1, 256)

		self.ctx.dispatch("flash_attn_fwd_tc_kernel" if use_tc_fa else "flash_attn_fwd_kernel",
			[q_id, k_id, v_id, out_id, lse_id],
			[q_off, k_off, v_off, out_off, lse_off],
			[B, H, T, C, is_causal, write_lse, q_flag],
			(T + 63) // 64 if use_tc_fa else (T + 31) // 32, B * H, 1, 128 if use_tc_fa else 256)

	def cuda_fused_rms_fa_forward(self, inputs, outputs, scratch=None):
		x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin = inputs
		out = outputs[0]
		self._recomputed_attention_cache.discard(id(out))
		self._recomputed_fa_stats.discard(id(out))
		self._recomputed_fa_qkv.discard(id(out))
		B, T, C = x.shape
		H = out.op.op.n_head
		D = C // H
		N = B * T
		is_causal = int(bool(out.op.op.is_causal))
		eps_bits = f32_bits(out.op.op.eps)
		qk_norm = bool(getattr(out.op.op, "qk_norm", False))
		total_pairs = N*H*(D//2)
		q, k, v = scratch["q"], scratch["k"], scratch["v"]

		if bool(getattr(self, "use_bf16", False)) and D == 64:
			out_bf16 = int(np.dtype(out.storage.dtype) == np.dtype(np.uint16))
			q_buf = scratch["gemm_quant"] if (scratch is not None and "gemm_quant" in scratch._views) else out.storage
			self._dispatch_fused_rms_fa_qkv_tc(
				x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
				q_buf.ptr.buffer_id, q_buf.ptr.offset,
				q.ptr.buffer_id, q.ptr.offset, k.ptr.buffer_id, k.ptr.offset, v.ptr.buffer_id, v.ptr.offset,
				B, T, C, H, eps_bits, 2, True, is_bf16=True)
			if qk_norm:
				self.ctx.dispatch("qk_rmsnorm_kernel",
					[q.ptr.buffer_id, k.ptr.buffer_id, 0, 0, 0],
					[q.ptr.offset, k.ptr.offset, 0, 0, 0],
					[B, H, T, D, eps_bits, 1], (N * H + 7) // 8, 2, 1, 256)
			self.ctx.dispatch("flash_attn_fwd_tc_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id, out.storage.ptr.buffer_id, 0],
				[q.ptr.offset, k.ptr.offset, v.ptr.offset, out.storage.ptr.offset, 0],
				[B, H, T, C, is_causal, 0, 2 | 4 | (8 if out_bf16 else 0)],
				(T + 63) // 64, B * H, 1, 128)
			return
		use_gemm = getattr(self, "use_gemm", "fp32")
		fp8_qkv = (use_gemm == "fp8") and (C & 127) == 0 and (
			((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15)
			+ 3 * (((C * C + 15) & ~15) + ((((C >> 7) * (C >> 7)) * 4 + 15) & ~15)) <= 8 * N * C)
		use_tc_fa = (use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75 and D == 64
		use_tc_qkv = fp8_qkv or ((use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75)
		q_flag = 2 if (use_tc_qkv and use_tc_fa) else 0
		fuse_rope = use_tc_qkv and D == 64
		if use_tc_qkv:
			q_buf = scratch["gemm_quant"] if (scratch is not None and "gemm_quant" in scratch._views) else out.storage
			self._dispatch_fused_rms_fa_qkv_tc(
				x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
				q_buf.ptr.buffer_id, q_buf.ptr.offset,
				q.ptr.buffer_id, q.ptr.offset, k.ptr.buffer_id, k.ptr.offset, v.ptr.buffer_id, v.ptr.offset,
				B, T, C, H, eps_bits, q_flag, fuse_rope)
		else:
			self.ctx.dispatch("fused_rms_fa_qkv_128_kernel",
				[x.storage.ptr.buffer_id, wq.storage.ptr.buffer_id, bq.storage.ptr.buffer_id,
				 wk.storage.ptr.buffer_id, bk.storage.ptr.buffer_id, wv.storage.ptr.buffer_id, bv.storage.ptr.buffer_id,
				 q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id],
				[x.storage.ptr.offset, wq.storage.ptr.offset, bq.storage.ptr.offset,
				 wk.storage.ptr.offset, bk.storage.ptr.offset, wv.storage.ptr.offset, bv.storage.ptr.offset,
				 q.ptr.offset, k.ptr.offset, v.ptr.offset],
				[B, T, C, H, eps_bits, 0], (C + 127) // 128, (N + 127) // 128, 3, 256)

		if not fuse_rope:
			self.ctx.dispatch("rope_qk_inplace_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
				[q.ptr.offset, k.ptr.offset, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
				[B, H, T, D, 0], (total_pairs + 255) // 256, 1, 1, 256)
		if qk_norm:
			self.ctx.dispatch("qk_rmsnorm_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, 0, 0, 0],
				[q.ptr.offset, k.ptr.offset, 0, 0, 0],
				[B, H, T, D, eps_bits, 2 if q_flag == 2 else 0], (N * H + 7) // 8, 2, 1, 256)

		self.ctx.dispatch("flash_attn_fwd_tc_kernel" if use_tc_fa else "flash_attn_fwd_kernel",
			[q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id, out.storage.ptr.buffer_id, 0],
			[q.ptr.offset, k.ptr.offset, v.ptr.offset, out.storage.ptr.offset, 0],
			[B, H, T, C, is_causal, 0, q_flag],
			(T + 63) // 64 if use_tc_fa else (T + 31) // 32, B * H, 1, 128 if use_tc_fa else 256)

	def cuda_fused_rms_fa_backward(self, inputs, outputs, scratch=None):
		x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin = inputs
		out = outputs[0]
		if out.grad is None:
			return
		if not any(t.requires_grad for t in (x, wq, bq, wk, bk, wv, bv)):
			return

		B, T, C = x.shape
		H = out.op.op.n_head
		D = C // H
		N = B * T
		is_causal = int(bool(out.op.op.is_causal))
		eps_bits = f32_bits(out.op.op.eps)
		accumulate = int(bool(getattr(self, "accumulate_parameter_grads", False)))
		total_pairs = N * H * (D // 2)

		q, k, v = scratch["q"], scratch["k"], scratch["v"]
		dq, dk, dv = scratch["dq"], scratch["dk"], scratch["dv"]
		lse, d_val = scratch["lse"], scratch["d_val"]
		fa_stats = self._fa_stats_map.get(id(out))
		has_fa_stats = (id(out) in self._recomputed_fa_stats) and (fa_stats is not None)
		if has_fa_stats:
			self._recomputed_fa_stats.remove(id(out))
			(lse_id, lse_off), (dval_id, dval_off) = fa_stats

		fa_qkv = self._fa_qkv_map.get(id(out))
		has_fa_qkv = (id(out) in self._recomputed_fa_qkv) and (fa_qkv is not None)
		if has_fa_qkv:
			self._recomputed_fa_qkv.remove(id(out))

		use_gemm = getattr(self, "use_gemm", "fp32")
		fp8_qkv = (use_gemm == "fp8") and (C & 127) == 0 and (
			((N * C + 15) & ~15) + (((C >> 7) * ((N + 3) & ~3) * 4 + 15) & ~15)
			+ 3 * (((C * C + 15) & ~15) + ((((C >> 7) * (C >> 7)) * 4 + 15) & ~15)) <= 8 * N * C)
		qk_norm = bool(getattr(out.op.op, "qk_norm", False))
		if bool(getattr(self, "use_bf16", False)) and D == 64:
			qkv_step = (N * C * 2 + 63) & ~63
			xn_id, xn_off = dq.ptr.buffer_id, dq.ptr.offset + qkv_step
			if has_fa_qkv:
				k_id, k_off = fa_qkv
				v_id, v_off = k_id, k_off + qkv_step
				q_id, q_off = k_id, k_off + 2 * qkv_step
				r_id, r_off = (k_id, k_off + 3 * qkv_step) if qk_norm else (0, 0)
			else:
				q_id, q_off = q.ptr.buffer_id, q.ptr.offset
				k_id, k_off = k.ptr.buffer_id, k.ptr.offset
				v_id, v_off = v.ptr.buffer_id, v.ptr.offset
				r_id, r_off = (q.ptr.buffer_id, q.ptr.offset + qkv_step) if qk_norm else (0, 0)
				self._dispatch_fused_rms_fa_qkv_tc(
					x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
					dq.ptr.buffer_id, dq.ptr.offset if fp8_qkv else xn_off,
					q_id, q_off, k_id, k_off, v_id, v_off,
					B, T, C, H, eps_bits, 2, True, is_bf16=True)
				if qk_norm:
					self.ctx.dispatch("qk_rmsnorm_kernel",
						[q_id, k_id, 0, 0, r_id], [q_off, k_off, 0, 0, r_off],
						[B, H, T, D, eps_bits, 1], (N * H + 7) // 8, 2, 1, 256)
			do_id, do_off = out.grad.storage.ptr.buffer_id, out.grad.storage.ptr.offset
			if has_fa_stats:
				bwd_lse_id, bwd_lse_off = lse_id, lse_off
				bwd_dval_id, bwd_dval_off = dval_id, dval_off
			else:
				self.ctx.dispatch("flash_attn_fwd_tc_kernel",
					[q_id, k_id, v_id, dk.ptr.buffer_id, lse.ptr.buffer_id],
					[q_off, k_off, v_off, dk.ptr.offset, lse.ptr.offset],
					[B, H, T, C, is_causal, 1, 2 | 4 | 8],
					(T + 63) // 64, B * H, 1, 128)
				self.ctx.dispatch("flash_attn_bwd_prepare_kernel",
					[dk.ptr.buffer_id, do_id, d_val.ptr.buffer_id],
					[dk.ptr.offset, do_off, d_val.ptr.offset],
					[B, H, T, C | 0x40000000], (T + 31) // 32, B * H, 1, 128)
				bwd_lse_id, bwd_lse_off = lse.ptr.buffer_id, lse.ptr.offset
				bwd_dval_id, bwd_dval_off = d_val.ptr.buffer_id, d_val.ptr.offset
			w_cc_bytes = C * C * 2
			dqkv_id, dqkv_off = k.ptr.buffer_id, k.ptr.offset
			db_off = dqkv_off + ((N * 3 * C * 2 + 15) & ~15)
			dqkv_q_off = db_off + ((3 * C * 4 + 63) & ~63)
			fa_dx_qb = (((N * 3 * C + 15) & ~15) + (((3 * (C >> 7) * ((N + 3) & ~3)) * 4 + 15) & ~15)
				+ ((3 * C * C + 15) & ~15) + (((3 * (C >> 7) * (C >> 7)) * 4 + 15) & ~15) + 63) & ~63
			can_3c = (x.requires_grad and (C & 31) == 0
				and wq.storage.ptr.buffer_id == wk.storage.ptr.buffer_id == wv.storage.ptr.buffer_id
				and wk.storage.ptr.offset == wq.storage.ptr.offset + w_cc_bytes
				and wv.storage.ptr.offset == wk.storage.ptr.offset + w_cc_bytes)
			fuse_dqkv = (can_3c and (has_fa_qkv or fp8_qkv) and scratch.gemm_configs["dx_norm_3c"]["bk"] == 128
				and dqkv_q_off + fa_dx_qb <= xn_off)
			dq_bwd_off = xn_off if fuse_dqkv else dq.ptr.offset
			self.ctx.dispatch("flash_attn_bwd_tc_kernel",
				[q_id, k_id, v_id, do_id,
				 dq.ptr.buffer_id, dk.ptr.buffer_id, dv.ptr.buffer_id, bwd_lse_id, bwd_dval_id],
				[q_off, k_off, v_off, do_off,
				 dq_bwd_off, dk.ptr.offset, dv.ptr.offset, bwd_lse_off, bwd_dval_off],
				[B, H, T, C, is_causal | 2], (T + 63) // 64, B * H, 2, 128)
			if qk_norm:
				self.ctx.dispatch("qk_rmsnorm_kernel",
					[dq.ptr.buffer_id, dk.ptr.buffer_id, q_id, k_id, r_id],
					[dq_bwd_off, dk.ptr.offset, q_off, k_off, r_off],
					[B, H, T, D, eps_bits, 1 | 4], (N * H + 7) // 8, 2, 1, 256)

			need_db = any(b.requires_grad for b in (bq, bk, bv))
			need_dw = any(w.requires_grad for w in (wq, wk, wv))
			if need_db:
				self.ctx.memset_zero(dqkv_id, db_off, 3 * C * 4)
			proj_stride_u16 = (dk.ptr.offset - dq_bwd_off) // 2
			self.ctx.dispatch("rope_qk_inplace_kernel",
				[dq.ptr.buffer_id, dqkv_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
				[dq_bwd_off, dqkv_off, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
				[B, H, T, proj_stride_u16, (4 if need_db else 3) | 8 | 16 | (32 if fuse_dqkv else 0)], (N + 15) // 16 if fuse_dqkv else (N + 7) // 8, 1, 1, 256)

			if need_db:
				for idx, bias in enumerate((bq, bk, bv)):
					if bias.requires_grad:
						accum_b = int(bias.op is None and bool(accumulate))
						db_bf16 = int(np.dtype(bias.grad.storage.dtype) == np.dtype(np.uint16))
						vb = int((C % 4 == 0) and not db_bf16 and (bias.grad.storage.ptr.offset % 16 == 0))
						nw = (C >> 2) if vb else C
						self.ctx.dispatch("add_residual_backward_kernel",
							[dqkv_id, bias.grad.storage.ptr.buffer_id, 0],
							[db_off + idx * C * 4, bias.grad.storage.ptr.offset, 0],
							[C, vb, accum_b, 0, db_bf16, 0], (nw + 255) // 256, 1, 1, 256)

			x_id, x_off = x.storage.ptr.buffer_id, x.storage.ptr.offset
			if fuse_dqkv:
				fa_ab = self._quant_fp8_ab(0, 0, wq.storage.ptr.buffer_id, wq.storage.ptr.offset, dqkv_id, dqkv_q_off, N, C, 3 * C, b_trans=True, b_gz=3)
				self._dispatch_hgemm(scratch.gemm_configs["dx_norm_3c"], *fa_ab, dk.ptr.buffer_id, dk.ptr.offset, N, C, 3 * C, accum=0, out_bf16=1, is_bf16=True, is_fp8=True)
				dx_bf16 = int(np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
				accum_x = int(x.op is not None or bool(accumulate)) | 2 | (dx_bf16 << 2) | 8
				self.ctx.dispatch("rmsnorm_backward_kernel",
					[x_id, dk.ptr.buffer_id, 0, x.grad.storage.ptr.buffer_id, 0],
					[x_off, dk.ptr.offset, 0, x.grad.storage.ptr.offset, 0],
					[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)
			if need_dw:
				if has_fa_qkv or fp8_qkv:
					self.ctx.dispatch("rmsnorm_forward_kernel",
						[x_id, 0, xn_id], [x_off, 0, xn_off],
						[N, C | 0x30000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				dw_bf16 = int(np.dtype(wq.grad.storage.dtype) == np.dtype(np.uint16)) if wq.requires_grad else 0
				cc_bytes = C * C * (2 if dw_bf16 else 4)
				if (wq.requires_grad and wk.requires_grad and wv.requires_grad and (C & 127) == 0
						and dw_bf16 == int(np.dtype(wk.grad.storage.dtype) == np.dtype(np.uint16)) == int(np.dtype(wv.grad.storage.dtype) == np.dtype(np.uint16))
						and wq.grad.storage.ptr.buffer_id == wk.grad.storage.ptr.buffer_id == wv.grad.storage.ptr.buffer_id
						and wk.grad.storage.ptr.offset == wq.grad.storage.ptr.offset + cc_bytes
						and wv.grad.storage.ptr.offset == wk.grad.storage.ptr.offset + cc_bytes):
					self._dispatch_hgemm(scratch.gemm_configs["dw_hgemm_3c"],
						xn_id, xn_off, dqkv_id, dqkv_off, 0, 0, 0, 0,
						wq.grad.storage.ptr.buffer_id, wq.grad.storage.ptr.offset,
						C, 3 * C, N, accum=accumulate, out_bf16=dw_bf16 | 2,
						ws_id=dk.ptr.buffer_id, ws_off=dk.ptr.offset, is_bf16=True)
				else:
					dw_conf = scratch.gemm_configs["dw_hgemm"]
					for idx, weight in enumerate((wq, wk, wv)):
						if weight.requires_grad:
							w_bf16 = int(np.dtype(weight.grad.storage.dtype) == np.dtype(np.uint16))
							self._dispatch_hgemm(dw_conf,
								xn_id, xn_off, dqkv_id, dqkv_off + idx * C * 2, 0, 0, 0, 0,
								weight.grad.storage.ptr.buffer_id, weight.grad.storage.ptr.offset,
								C, C, N, accum=accumulate, ldb=3 * C, out_bf16=w_bf16,
								ws_id=dk.ptr.buffer_id, ws_off=dk.ptr.offset, is_bf16=True)

			if x.requires_grad and not fuse_dqkv:
				dxn_id, dxn_off = dq.ptr.buffer_id, dq.ptr.offset
				if can_3c:
					dx_conf = scratch.gemm_configs["dx_norm_3c"]
					if dx_conf["bk"] == 128:
						dxn_id, dxn_off = k.ptr.buffer_id, k.ptr.offset
						fa_ab = self._quant_fp8_ab(dqkv_id, dqkv_off, wq.storage.ptr.buffer_id, wq.storage.ptr.offset, dq.ptr.buffer_id, dq.ptr.offset, N, C, 3 * C, b_trans=True, b_gz=3)
						self._dispatch_hgemm(dx_conf, *fa_ab, dxn_id, dxn_off, N, C, 3 * C, accum=0, out_bf16=0, is_bf16=True, is_fp8=True)
					else:
						self._dispatch_hgemm(dx_conf,
							dqkv_id, dqkv_off, wq.storage.ptr.buffer_id, wq.storage.ptr.offset, 0, 0, 0, 0,
							dxn_id, dxn_off, N, C, 3 * C, accum=0, lda=3 * C, ldb=C, out_bf16=0, is_bf16=True)
				else:
					dx_conf = scratch.gemm_configs["dx_norm"]
					for idx, weight in enumerate((wq, wk, wv)):
						w_id, w_off = weight.storage.ptr.buffer_id, weight.storage.ptr.offset
						self._dispatch_hgemm(dx_conf,
							dqkv_id, dqkv_off + idx * C * 2, w_id, w_off, 0, 0, 0, 0,
							dxn_id, dxn_off, N, C, C, accum=int(idx > 0), lda=3 * C, out_bf16=0, is_bf16=True)
				dx_bf16 = int(np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
				accum_x = int(x.op is not None or bool(accumulate)) | 2 | (dx_bf16 << 2)
				self.ctx.dispatch("rmsnorm_backward_kernel",
					[x_id, dxn_id, 0, x.grad.storage.ptr.buffer_id, 0],
					[x_off, dxn_off, 0, x.grad.storage.ptr.offset, 0],
					[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)
			return

		# 1. 重算 Q, K, V 及前向 RoPE
		use_tc_qkv = fp8_qkv or ((use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75)
		fuse_rope = use_tc_qkv and D == 64
		if use_tc_qkv:
			q_buf = scratch["gemm_quant"] if (scratch is not None and "gemm_quant" in scratch._views) else (dq if fp8_qkv else dk)
			self._dispatch_fused_rms_fa_qkv_tc(
				x, wq, bq, wk, bk, wv, bv, rope_cos, rope_sin,
				q_buf.ptr.buffer_id, q_buf.ptr.offset,
				q.ptr.buffer_id, q.ptr.offset, k.ptr.buffer_id, k.ptr.offset, v.ptr.buffer_id, v.ptr.offset,
				B, T, C, H, eps_bits, 0, fuse_rope)
		else:
			self.ctx.dispatch("fused_rms_fa_qkv_128_kernel",
				[x.storage.ptr.buffer_id, wq.storage.ptr.buffer_id, bq.storage.ptr.buffer_id,
				 wk.storage.ptr.buffer_id, bk.storage.ptr.buffer_id, wv.storage.ptr.buffer_id, bv.storage.ptr.buffer_id,
				 q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id],
				[x.storage.ptr.offset, wq.storage.ptr.offset, bq.storage.ptr.offset,
				 wk.storage.ptr.offset, bk.storage.ptr.offset, wv.storage.ptr.offset, bv.storage.ptr.offset,
				 q.ptr.offset, k.ptr.offset, v.ptr.offset],
				[B, T, C, H, eps_bits, 0], (C + 127) // 128, (N + 127) // 128, 3, 256)

		if not fuse_rope:
			self.ctx.dispatch("rope_qk_inplace_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
				[q.ptr.offset, k.ptr.offset, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
				[B, H, T, D, 0], (total_pairs + 255) // 256, 1, 1, 256)
		if qk_norm:
			qk_r = scratch["qk_r"]
			self.ctx.dispatch("qk_rmsnorm_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, 0, 0, qk_r.ptr.buffer_id],
				[q.ptr.offset, k.ptr.offset, 0, 0, qk_r.ptr.offset],
				[B, H, T, D, eps_bits, 0], (N * H + 7) // 8, 2, 1, 256)

		# 2. 重算 O（复用 dk）与 LSE，计算 d_val = sum(O * dO)
		use_tc_fa = (use_gemm in ("fp16", "fp8")) and self._device_info[3] >= 75 and D == 64
		if has_fa_stats:
			bwd_lse_id, bwd_lse_off = lse_id, lse_off
			if use_tc_fa:
				self.ctx.dispatch("flash_attn_bwd_prepare_kernel",
					[dval_id, out.grad.storage.ptr.buffer_id, d_val.ptr.buffer_id],
					[dval_off, out.grad.storage.ptr.offset, d_val.ptr.offset],
					[B, H, T, C | 0xA0000000], (T + 31) // 32, B * H, 1, 128)
				bwd_dval_id, bwd_dval_off = d_val.ptr.buffer_id, d_val.ptr.offset
			else:
				bwd_dval_id, bwd_dval_off = dval_id, dval_off
		else:
			self.ctx.dispatch("flash_attn_fwd_tc_kernel" if use_tc_fa else "flash_attn_fwd_kernel",
				[q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id, dk.ptr.buffer_id, lse.ptr.buffer_id],
				[q.ptr.offset, k.ptr.offset, v.ptr.offset, dk.ptr.offset, lse.ptr.offset],
				[B, H, T, C, is_causal, 1, 0],
				(T + 63) // 64 if use_tc_fa else (T + 31) // 32, B * H, 1, 128 if use_tc_fa else 256)
			if use_tc_fa:
				self.ctx.dispatch("flash_attn_bwd_prepare_kernel",
					[dk.ptr.buffer_id, out.grad.storage.ptr.buffer_id, d_val.ptr.buffer_id],
					[dk.ptr.offset, out.grad.storage.ptr.offset, d_val.ptr.offset],
					[B, H, T, C | 0x80000000], (T + 31) // 32, B * H, 1, 128)
			else:
				self.ctx.dispatch("flash_attn_bwd_prepare_kernel",
					[dk.ptr.buffer_id, out.grad.storage.ptr.buffer_id, d_val.ptr.buffer_id],
					[dk.ptr.offset, out.grad.storage.ptr.offset, d_val.ptr.offset],
					[B, H, T, C], (N * H + 3) // 4, 1, 1, 128)
			bwd_lse_id, bwd_lse_off = lse.ptr.buffer_id, lse.ptr.offset
			bwd_dval_id, bwd_dval_off = d_val.ptr.buffer_id, d_val.ptr.offset

		# 3. 注意力反向写出紧凑 [B, T, C] 布局的 dQ_rot, dK_rot, dV，并原地执行反向 RoPE
		bwd_gz = 1 if D == 64 else 2
		if bwd_gz == 1:
			self.ctx.memset_zero(dq.ptr.buffer_id, dq.ptr.offset, N * C * 4)
		self.ctx.dispatch("flash_attn_bwd_tc_kernel" if use_tc_fa else "flash_attn_bwd_kernel",
			[q.ptr.buffer_id, k.ptr.buffer_id, v.ptr.buffer_id, out.grad.storage.ptr.buffer_id,
			 dq.ptr.buffer_id, dk.ptr.buffer_id, dv.ptr.buffer_id, bwd_lse_id, bwd_dval_id],
			[q.ptr.offset, k.ptr.offset, v.ptr.offset, out.grad.storage.ptr.offset,
			 dq.ptr.offset, dk.ptr.offset, dv.ptr.offset, bwd_lse_off, bwd_dval_off],
			[B, H, T, C, is_causal], 
			(T + 63) // 64 if use_tc_fa else (T + 31) // 32, B * H, bwd_gz, 128 if use_tc_fa else 256)
		if qk_norm:
			self.ctx.dispatch("qk_rmsnorm_kernel",
				[dq.ptr.buffer_id, dk.ptr.buffer_id, q.ptr.buffer_id, k.ptr.buffer_id, qk_r.ptr.buffer_id],
				[dq.ptr.offset, dk.ptr.offset, q.ptr.offset, k.ptr.offset, qk_r.ptr.offset],
				[B, H, T, D, eps_bits, 4], (N * H + 7) // 8, 2, 1, 256)

		if use_tc_fa:
			need_db = any(b.requires_grad for b in (bq, bk, bv))
			need_dw = any(w.requires_grad for w in (wq, wk, wv))
			dqkv_id, dqkv_off = k.ptr.buffer_id, k.ptr.offset
			dqkv_bytes = (N * 3 * C * 2 + 15) & ~15
			sd_bytes = (N * 4 + 15) & ~15
			sd_off = dqkv_off + dqkv_bytes
			db_off = sd_off + sd_bytes
			if need_db:
				self.ctx.memset_zero(dqkv_id, db_off, 3 * C * 4)
			proj_stride_f32 = (dk.ptr.offset - dq.ptr.offset) // 4
			self.ctx.dispatch("rope_qk_inplace_kernel",
				[dq.ptr.buffer_id, dqkv_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
				[dq.ptr.offset, dqkv_off, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
				[B, H, T, proj_stride_f32, 4 if need_db else 3], (N + 7) // 8, 1, 1, 256)

			if need_db:
				for idx, bias in enumerate((bq, bk, bv)):
					if bias.requires_grad:
						accum_b = int(bias.op is None and bool(accumulate))
						db_bf16 = int(np.dtype(bias.grad.storage.dtype) == np.dtype(np.uint16))
						vb = int((C % 4 == 0) and not db_bf16 and (bias.grad.storage.ptr.offset % 16 == 0))
						nw = (C >> 2) if vb else C
						self.ctx.dispatch("add_residual_backward_kernel",
							[dqkv_id, bias.grad.storage.ptr.buffer_id, 0],
							[db_off + idx * C * 4, bias.grad.storage.ptr.offset, 0],
							[C, vb, accum_b, 0, db_bf16, 0], (nw + 255) // 256, 1, 1, 256)

			q_id, q_base = q_buf.ptr.buffer_id, q_buf.ptr.offset
			sx_off = q_base + ((N * C * 2 + 15) & ~15)
			sz_off = sx_off + ((N * 4 + 15) & ~15)
			wqkv_off = sz_off + ((C * 4 + 15) & ~15)
			sw_qkv_off = wqkv_off + ((C * 3 * C * 2 + 15) & ~15)

			if need_dw:
				if fp8_qkv:
					self.ctx.dispatch("rmsnorm_forward_kernel",
						[x.storage.ptr.buffer_id, 0, q_id],
						[x.storage.ptr.offset, 0, q_base],
						[N, C | 0x80000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				self.ctx.dispatch("swiglu_backward_h16_kernel",
					[q_id, dqkv_id, q_id], [sx_off, sd_off, sz_off],
					[N, C | 0x80000000], 1, 1, 1, 256)
				self.ctx.dispatch("rmsnorm_forward_kernel",
					[x.storage.ptr.buffer_id, 0, q_id],
					[x.storage.ptr.offset, 0, q_base],
					[N, C | 0xC0000000, eps_bits], (N + 3) // 4, 1, 1, 128)
				dw_bf16 = int(np.dtype(wq.grad.storage.dtype) == np.dtype(np.uint16)) if wq.requires_grad else 0
				cc_bytes = C * C * (2 if dw_bf16 else 4)
				if (wq.requires_grad and wk.requires_grad and wv.requires_grad and (C & 127) == 0
						and dw_bf16 == int(np.dtype(wk.grad.storage.dtype) == np.dtype(np.uint16)) == int(np.dtype(wv.grad.storage.dtype) == np.dtype(np.uint16))
						and wq.grad.storage.ptr.buffer_id == wk.grad.storage.ptr.buffer_id == wv.grad.storage.ptr.buffer_id
						and wk.grad.storage.ptr.offset == wq.grad.storage.ptr.offset + cc_bytes
						and wv.grad.storage.ptr.offset == wk.grad.storage.ptr.offset + cc_bytes):
					self._dispatch_hgemm(scratch.gemm_configs["dw_hgemm_3c"],
						q_id, q_base, dqkv_id, dqkv_off, q_id, sz_off, 0, 0,
						wq.grad.storage.ptr.buffer_id, wq.grad.storage.ptr.offset,
						C, 3 * C, N, accum=accumulate, out_bf16=dw_bf16 | 2,
						ws_id=dq.ptr.buffer_id, ws_off=dq.ptr.offset)
				else:
					dw_conf = scratch.gemm_configs["dw_hgemm"]
					for idx, weight in enumerate((wq, wk, wv)):
						if weight.requires_grad:
							w_bf16 = int(np.dtype(weight.grad.storage.dtype) == np.dtype(np.uint16))
							self._dispatch_hgemm(dw_conf,
								q_id, q_base, dqkv_id, dqkv_off + idx * C * 2, q_id, sz_off, 0, 0,
								weight.grad.storage.ptr.buffer_id, weight.grad.storage.ptr.offset,
								C, C, N, accum=accumulate, ldb=3 * C, out_bf16=w_bf16,
								ws_id=dq.ptr.buffer_id, ws_off=dq.ptr.offset)

			if x.requires_grad:
				self.ctx.dispatch("qkv_rmsnorm_quant_kernel",
					[0, wq.storage.ptr.buffer_id, wk.storage.ptr.buffer_id, wv.storage.ptr.buffer_id, q_id],
					[0, wq.storage.ptr.offset, wk.storage.ptr.offset, wv.storage.ptr.offset, wqkv_off],
					[N, C | 0x80000000, 0], (C + 7) // 8, 1, 1, 256)
				dx_conf = scratch.gemm_configs["dx_norm_3c"]
				self._dispatch_hgemm(dx_conf,
					dqkv_id, dqkv_off, q_id, wqkv_off, dqkv_id, sd_off, q_id, sw_qkv_off,
					q.ptr.buffer_id, q.ptr.offset, N, C, 3 * C, accum=0)
				accum_x = int(x.op is not None or bool(accumulate))
				self.ctx.dispatch("rmsnorm_backward_kernel",
					[x.storage.ptr.buffer_id, q.ptr.buffer_id, 0, x.grad.storage.ptr.buffer_id, 0],
					[x.storage.ptr.offset, q.ptr.offset, 0, x.grad.storage.ptr.offset, 0],
					[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)
			return
		self.ctx.dispatch("rope_qk_inplace_kernel",
			[dq.ptr.buffer_id, dk.ptr.buffer_id, rope_cos.storage.ptr.buffer_id, rope_sin.storage.ptr.buffer_id],
			[dq.ptr.offset, dk.ptr.offset, rope_cos.storage.ptr.offset, rope_sin.storage.ptr.offset],
			[B, H, T, D, 1], (total_pairs + 255) // 256, 1, 1, 256)

		# 4. 复用 q 暂存 X_norm，直接复用 cuda_sgemm_tn_kernel 计算 FP32/BF16 dWq, dWk, dWv
		if wq.requires_grad or wk.requires_grad or wv.requires_grad:
			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x.storage.ptr.buffer_id, 0, q.ptr.buffer_id],
				[x.storage.ptr.offset, 0, q.ptr.offset],
				[N, C, eps_bits], (N + 3) // 4, 1, 1, 128)
			dw_conf = scratch.gemm_configs["dw"]
			for weight, dproj in ((wq, dq), (wk, dk), (wv, dv)):
				if weight.requires_grad:
					dw_bf16 = int(np.dtype(weight.grad.storage.dtype) == np.dtype(np.uint16))
					self._dispatch_gemm(dw_conf,
						q.ptr.buffer_id, q.ptr.offset,
						dproj.ptr.buffer_id, dproj.ptr.offset,
						weight.grad.storage.ptr.buffer_id, weight.grad.storage.ptr.offset,
						C, C, N, accum=accumulate, out_bf16=dw_bf16,
						ws_id=k.ptr.buffer_id, ws_off=k.ptr.offset)

		# 5. 直接复用 bias_grad_reduce_kernel 计算 FP32/BF16 dbq, dbk, dbv
		for bias, dproj in ((bq, dq), (bk, dk), (bv, dv)):
			if bias.requires_grad:
				accum_b = int(bias.op is None and bool(accumulate))
				db_bf16 = int(np.dtype(bias.grad.storage.dtype) == np.dtype(np.uint16))
				self.ctx.dispatch("bias_grad_reduce_kernel",
					[dproj.ptr.buffer_id, bias.grad.storage.ptr.buffer_id],
					[dproj.ptr.offset, bias.grad.storage.ptr.offset],
					[N, C, accum_b, db_bf16], (C + 7) // 8, 1, 1, 256)

		# 6. 复用 k 累加 dX_norm = dQ@Wq^T + dK@Wk^T + dV@Wv^T，并经 rmsnorm_backward_kernel 写入 x.grad
		if x.requires_grad:
			dx_conf = scratch.gemm_configs["dx_norm"]
			for accum_flag, (dproj, weight) in enumerate(((dq, wq), (dk, wk), (dv, wv))):
				self._dispatch_gemm(dx_conf,
					dproj.ptr.buffer_id, dproj.ptr.offset,
					weight.storage.ptr.buffer_id, weight.storage.ptr.offset,
					k.ptr.buffer_id, k.ptr.offset,
					N, C, C, accum=int(accum_flag > 0))
			accum_x = int(x.op is not None or bool(accumulate))
			self.ctx.dispatch("rmsnorm_backward_kernel",
				[x.storage.ptr.buffer_id, k.ptr.buffer_id, 0, x.grad.storage.ptr.buffer_id, 0],
				[x.storage.ptr.offset, k.ptr.offset, 0, x.grad.storage.ptr.offset, 0],
				[N, C, eps_bits, accum_x], (N + 3) // 4, 1, 1, 128)

	def cuda_fused_linear_ce_forward(self, inputs, outputs, scratch=None):
		x, w, targets = inputs[0], inputs[1], inputs[2]
		row_scale = inputs[3] if len(inputs) > 3 else None
		out_loss = outputs[0]

		N = prod(x.shape[:-1])
		C = x.shape[-1]
		V = w.shape[0]
		row_loss = scratch["row_loss"]
		lse = scratch["lse"]
		logits = scratch["logits"]
		chunk_rows = min(logits.shape[0], N)
		itemsize = np.dtype(x.dtype).itemsize

		accumulate = bool(getattr(self, "accumulate_parameter_grads", False))
		grad_scale = float(getattr(self, "grad_scale", 1.0))
		need_grad = (out_loss.grad is not None) and (x.requires_grad or w.requires_grad)
		dw_bf16 = need_grad and w.requires_grad and np.dtype(w.grad.storage.dtype) == np.dtype(np.uint16)
		dw_fp32 = scratch["dw_fp32"] if (dw_bf16 and N > chunk_rows and scratch.gemm_configs.get("has_dw_fp32")) else None
		defer_dw_bf16 = dw_bf16 and (N > chunk_rows) and (dw_fp32 is None)

		if row_scale is None:
			scale_bits = f32_bits(grad_scale / float(N))
			rs_id, rs_off = 0, 0
		else:
			scale_bits = f32_bits(grad_scale)
			rs_id, rs_off = row_scale.storage.ptr.buffer_id, row_scale.storage.ptr.offset
		ignore_bits = int(out_loss.op.op.ignore_index) & 0xFFFFFFFF
		use_bf16 = bool(getattr(self, "use_bf16", False))
		use_fp16_gemm = (not use_bf16) and (getattr(self, "use_gemm", "fp32") in ("fp16", "fp8"))
		x_itemsize = np.dtype(x.storage.dtype).itemsize
		w_itemsize = np.dtype(w.storage.dtype).itemsize
		dx_bf16 = int(x.requires_grad and np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
		dx_itemsize = 2 if dx_bf16 else itemsize
		if use_fp16_gemm:
			q_buf = scratch["gemm_quant"]
			q_id = q_buf.ptr.buffer_id
			pmax_off = q_buf.ptr.offset
			xq_off = pmax_off + 1024
			wq_off = xq_off + ((chunk_rows * C * 2 + 15) & ~15)
			sx_off = wq_off + ((V * C * 2 + 15) & ~15)
			sw_off = sx_off + ((max(chunk_rows, C) * 4 + 15) & ~15)
			sdl_off = sw_off + ((max(V, C) * 4 + 15) & ~15)
			w_cnt, w_sw_len = V * C, max(V, C)
			w_part = min(256, max(1, ((w_cnt + 3) // 4 + 255) // 256))
			self.ctx.dispatch("fp16_amax_reduce_kernel",
				[w.storage.ptr.buffer_id, q_id], [w.storage.ptr.offset, pmax_off],
				[w_cnt], w_part, 1, 1, 256)
			self.ctx.dispatch("fp16_quant_tensor_kernel",
				[w.storage.ptr.buffer_id, q_id, q_id, q_id],
				[w.storage.ptr.offset, pmax_off, wq_off, sw_off],
				[w_cnt, w_part, w_sw_len], min(1024, max(1, (max((w_cnt + 3) // 4, w_sw_len) + 255) // 256)), 1, 1, 256)
			if need_grad:
				sdl_len = max(chunk_rows, V)
				sdl_bits = f32_bits(grad_scale / (float(N) * 16384.0))
				self.ctx.dispatch("fill_scalar_kernel2", [q_id], [sdl_off], [sdl_len, sdl_bits, 4], (sdl_len + 255) // 256, 1, 1, 256)

		ce_block_x = scratch.gemm_configs["ce_block_x"]
		for row_base in range(0, N, chunk_rows):
			rows = min(chunk_rows, N - row_base)
			x_off = x.storage.ptr.offset + row_base * C * x_itemsize

			# 1. logits = X_chunk [rows, C] @ W^T [V, C]
			logits_conf = scratch.gemm_configs[("logits", rows)]
			if use_bf16:
				self._dispatch_hgemm(logits_conf,
					x.storage.ptr.buffer_id, x_off, w.storage.ptr.buffer_id, w.storage.ptr.offset, 0, 0, 0, 0,
					logits.ptr.buffer_id, logits.ptr.offset,
					rows, V, C, accum=0, out_bf16=0, is_bf16=True)
			elif use_fp16_gemm:
				x_cnt, x_sx_len = rows * C, max(rows, C)
				x_part = min(256, max(1, ((x_cnt + 3) // 4 + 255) // 256))
				self.ctx.dispatch("fp16_amax_reduce_kernel",
					[x.storage.ptr.buffer_id, q_id], [x_off, pmax_off],
					[x_cnt], x_part, 1, 1, 256)
				self.ctx.dispatch("fp16_quant_tensor_kernel",
					[x.storage.ptr.buffer_id, q_id, q_id, q_id],
					[x_off, pmax_off, xq_off, sx_off],
					[x_cnt, x_part, x_sx_len], min(1024, max(1, (max((x_cnt + 3) // 4, x_sx_len) + 255) // 256)), 1, 1, 256)
				self._dispatch_hgemm(logits_conf,
					q_id, xq_off, q_id, wq_off, q_id, sx_off, q_id, sw_off,
					logits.ptr.buffer_id, logits.ptr.offset,
					rows, V, C, accum=0)
			else:
				self._dispatch_gemm(logits_conf,
					x.storage.ptr.buffer_id, x_off,
					w.storage.ptr.buffer_id, w.storage.ptr.offset,
					logits.ptr.buffer_id, logits.ptr.offset,
					rows, V, C, accum=0)

			# 2. 单趟在线归约 row_loss / lse，并在需要梯度时原地覆写 dlogits
			ng_flag = int(need_grad) | (4 if use_bf16 else (int(use_fp16_gemm) << 1))
			self.ctx.dispatch("fused_linear_ce_logits_to_dlogits_kernel",
				[logits.ptr.buffer_id, targets.storage.ptr.buffer_id, row_loss.ptr.buffer_id, lse.ptr.buffer_id, rs_id],
				[logits.ptr.offset, targets.storage.ptr.offset, row_loss.ptr.offset, lse.ptr.offset, rs_off],
				[rows, V, row_base, N, scale_bits, ng_flag, ignore_bits, 0],
				rows, 1, 1, ce_block_x)

			if not need_grad:
				continue

			# 3. dX_chunk = dlogits [rows, V] @ W [V, C]
			if x.requires_grad:
				dx_off = x.grad.storage.ptr.offset + row_base * C * dx_itemsize
				accum_x = int(x.op is None and accumulate)
				dx_conf = scratch.gemm_configs[("dx", rows)]
				if use_bf16:
					dx_ws = dx_conf["use_ws"]
					self._dispatch_hgemm(dx_conf,
						logits.ptr.buffer_id, logits.ptr.offset, w.storage.ptr.buffer_id, w.storage.ptr.offset,
						0, 0, 0, 0,
						x.grad.storage.ptr.buffer_id, dx_off,
						rows, C, V, accum=accum_x, ldc=(V if dx_ws else 0), lda=2 * V, out_bf16=dx_bf16,
						ws_id=(logits.ptr.buffer_id if dx_ws else 0), ws_off=(logits.ptr.offset + 2 * V if dx_ws else 0), is_bf16=True)
				elif use_fp16_gemm:
					self._dispatch_hgemm(dx_conf,
						logits.ptr.buffer_id, logits.ptr.offset, q_id, wq_off,
						q_id, sdl_off, q_id, sw_off,
						x.grad.storage.ptr.buffer_id, dx_off,
						rows, C, V, accum=accum_x, lda=2 * V)
				else:
					self._dispatch_gemm(dx_conf,
						logits.ptr.buffer_id, logits.ptr.offset,
						w.storage.ptr.buffer_id, w.storage.ptr.offset,
						x.grad.storage.ptr.buffer_id, dx_off,
						rows, C, V, accum=accum_x)

			# 4. dW += dlogits^T [V, rows] @ X_chunk [rows, C]
			# FP32 或单分块 BF16 直接寄存器级一次写出；仅多分块 BF16 延迟至二阶段保证全 N 行 FP32 累加精度
			if w.requires_grad and not defer_dw_bf16:
				dw_dst = dw_fp32 if dw_fp32 is not None else w.grad.storage
				accum_w = int((row_base != 0) if dw_fp32 is not None else (accumulate or row_base != 0))
				dw_conf = scratch.gemm_configs[("dw", rows)]
				out_bf16 = int(dw_bf16 and dw_fp32 is None)
				if use_bf16:
					self._dispatch_hgemm(dw_conf,
						logits.ptr.buffer_id, logits.ptr.offset, x.storage.ptr.buffer_id, x_off,
						0, 0, 0, 0,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, lda=2 * V, out_bf16=out_bf16, is_bf16=True)
				elif use_fp16_gemm:
					self._dispatch_hgemm(dw_conf,
						logits.ptr.buffer_id, logits.ptr.offset, q_id, xq_off,
						q_id, sdl_off, q_id, sx_off,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, lda=2 * V, out_bf16=out_bf16)
				else:
					self._dispatch_gemm(dw_conf,
						logits.ptr.buffer_id, logits.ptr.offset,
						x.storage.ptr.buffer_id, x_off,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, out_bf16=out_bf16)

		# 5. 归约所有 token 的 row_loss 输出标量 loss
		self.ctx.dispatch("fused_linear_ce_reduce_kernel",
			[row_loss.ptr.buffer_id, out_loss.storage.ptr.buffer_id],
			[row_loss.ptr.offset, out_loss.storage.ptr.offset],
			[N], 1, 1, 1, 256)

		if dw_fp32 is not None:
			dw_count = V * C
			n_dw = (dw_count >> 2) if (dw_count & 3) == 0 else dw_count
			self.ctx.dispatch("fp32_to_bf16_accum_kernel",
				[dw_fp32.ptr.buffer_id, w.grad.storage.ptr.buffer_id],
				[dw_fp32.ptr.offset, w.grad.storage.ptr.offset],
				[dw_count, int(accumulate)], (n_dw + 255) // 256, 1, 1, 256)

		if not defer_dw_bf16:
			return

		# 6. 多分块 BF16 权重梯度：复用 logits 缓冲区前部存 dlogits_tile、后部存 FP32 dw_tile，全 N 行累加后单次转 BF16
		tile_rows, tile_v = scratch.gemm_configs["ce_tile_shape"]
		dw_off = logits.ptr.offset + (2 if use_bf16 else 1) * tile_rows * tile_v * 4

		for vocab_base in range(0, V, tile_v):
			cols = min(tile_v, V - vocab_base)
			w_off = w.storage.ptr.offset + vocab_base * C * w_itemsize
			for row_base in range(0, N, tile_rows):
				rows = min(tile_rows, N - row_base)
				x_off = x.storage.ptr.offset + row_base * C * x_itemsize

				lt_conf = scratch.gemm_configs[("logits_tile", rows, cols)]
				count = rows * cols
				dt_conf = scratch.gemm_configs[("dw_tile", cols, rows)]
				if use_bf16:
					self._dispatch_hgemm(lt_conf,
						x.storage.ptr.buffer_id, x_off, w.storage.ptr.buffer_id, w_off, 0, 0, 0, 0,
						logits.ptr.buffer_id, logits.ptr.offset,
						rows, cols, C, accum=0, out_bf16=0, is_bf16=True)
					self.ctx.dispatch("ce_tile_logits_to_dlogits_kernel",
						[logits.ptr.buffer_id, lse.ptr.buffer_id, targets.storage.ptr.buffer_id, rs_id],
						[logits.ptr.offset, lse.ptr.offset, targets.storage.ptr.offset, rs_off],
						[rows | 0x80000000, cols, vocab_base, V, row_base, scale_bits, ignore_bits, 0],
						(count + 255) // 256, 1, 1, 256)
					self._dispatch_hgemm(dt_conf,
						logits.ptr.buffer_id, logits.ptr.offset + count * 4,
						x.storage.ptr.buffer_id, x_off, 0, 0, 0, 0,
						logits.ptr.buffer_id, dw_off,
						cols, C, rows, accum=int(row_base != 0), out_bf16=0, is_bf16=True)
				else:
					self._dispatch_gemm(lt_conf,
						x.storage.ptr.buffer_id, x_off,
						w.storage.ptr.buffer_id, w_off,
						logits.ptr.buffer_id, logits.ptr.offset,
						rows, cols, C, accum=0)
					self.ctx.dispatch("ce_tile_logits_to_dlogits_kernel",
						[logits.ptr.buffer_id, lse.ptr.buffer_id, targets.storage.ptr.buffer_id, rs_id],
						[logits.ptr.offset, lse.ptr.offset, targets.storage.ptr.offset, rs_off],
						[rows, cols, vocab_base, V, row_base, scale_bits, ignore_bits, 0],
						(count + 255) // 256, 1, 1, 256)
					self._dispatch_gemm(dt_conf,
						logits.ptr.buffer_id, logits.ptr.offset,
						x.storage.ptr.buffer_id, x_off,
						logits.ptr.buffer_id, dw_off,
						cols, C, rows, accum=int(row_base != 0), out_bf16=0)

			dw_count = cols * C
			n_dw = (dw_count >> 2) if (dw_count & 3) == 0 else dw_count
			self.ctx.dispatch("fp32_to_bf16_accum_kernel",
				[logits.ptr.buffer_id, w.grad.storage.ptr.buffer_id],
				[dw_off, w.grad.storage.ptr.offset + vocab_base * C * 2],
				[dw_count, int(accumulate)], (n_dw + 255) // 256, 1, 1, 256)

	def cuda_fused_linear_ce_backward(self, inputs, outputs, scratch=None):
		return


	def cuda_fused_rmsnorm_linear_ce_forward(self, inputs, outputs, scratch=None):
		x, w, norm_weight, targets = inputs[:4]
		row_scale = inputs[4] if len(inputs) > 4 else None
		out_loss = outputs[0]
		op = out_loss.op.op

		N = prod(x.shape[:-1])
		C = x.shape[-1]
		V = w.shape[0]
		row_loss = scratch["row_loss"]
		lse = scratch["lse"]
		logits = scratch["logits"]
		work_id = logits.ptr.buffer_id
		work_base = logits.ptr.offset
		macro_rows = scratch.gemm_configs["ce_macro_rows"]
		sub_map = scratch.gemm_configs["ce_subchunks"]
		use_xg_xnorm = bool(scratch.gemm_configs["ce_use_xg_xnorm"])
		ce_block_x = scratch.gemm_configs["ce_block_x"]

		accumulate = bool(getattr(self, "accumulate_parameter_grads", False))
		grad_scale = float(getattr(self, "grad_scale", 1.0))
		eval_no_grad = bool(getattr(self, "_eval_no_grad", False))
		need_dxn = bool(x.requires_grad or norm_weight.requires_grad)
		need_grad = (not eval_no_grad) and (out_loss.grad is not None) and (need_dxn or w.requires_grad)
		dw_bf16 = need_grad and w.requires_grad and np.dtype(w.grad.storage.dtype) == np.dtype(np.uint16)
		dw_fp32 = scratch["dw_fp32"] if (dw_bf16 and N > macro_rows and scratch.gemm_configs.get("has_dw_fp32")) else None
		defer_dw_bf16 = dw_bf16 and (N > macro_rows) and (dw_fp32 is None)

		if row_scale is None:
			scale_bits = f32_bits(grad_scale / float(N))
			rs_id, rs_off = 0, 0
		else:
			scale_bits = f32_bits(grad_scale)
			rs_id, rs_off = row_scale.storage.ptr.buffer_id, row_scale.storage.ptr.offset
		eps_bits = f32_bits(op.eps)
		ignore_bits = int(op.ignore_index) & 0xFFFFFFFF
		z_bits = f32_bits(op.z_loss)

		use_bf16 = bool(getattr(self, "use_bf16", False))
		use_fp16_gemm = (not use_bf16) and (getattr(self, "use_gemm", "fp32") in ("fp16", "fp8"))
		use_tc16 = bool(use_bf16 or use_fp16_gemm)
		xn_eb = 2 if use_bf16 else 4
		dl_ld = (V + 7) & ~7
		x_itemsize = np.dtype(x.storage.dtype).itemsize
		w_itemsize = np.dtype(w.storage.dtype).itemsize
		dx_bf16 = int(x.requires_grad and np.dtype(x.grad.storage.dtype) == np.dtype(np.uint16))
		dx_itemsize = 2 if dx_bf16 else 4
		gamma_id, gamma_off = norm_weight.storage.ptr.buffer_id, norm_weight.storage.ptr.offset

		if use_fp16_gemm:
			q_buf = scratch["gemm_quant"]
			q_id = q_buf.ptr.buffer_id
			pmax_off = q_buf.ptr.offset
			xq_off = pmax_off + 1024
			wq_off = xq_off + ((macro_rows * C * 2 + 15) & ~15)
			sx_off = wq_off + ((V * C * 2 + 15) & ~15)
			sw_off = sx_off + ((max(macro_rows, C) * 4 + 15) & ~15)
			sdl_off = sw_off + ((max(V, C) * 4 + 15) & ~15)
			self._quantize_fp16_tensor(w.storage.ptr.buffer_id, w.storage.ptr.offset, q_id, pmax_off, wq_off, sw_off, V * C, max(V, C))
			if need_grad:
				sdl_len = max(macro_rows, V)
				sdl_bits = f32_bits(grad_scale / (float(N) * 16384.0))
				self.ctx.dispatch("fill_scalar_kernel2", [q_id], [sdl_off], [sdl_len, sdl_bits, 4], (sdl_len + 255) // 256, 1, 1, 256)

		lse_id = lse.ptr.buffer_id if defer_dw_bf16 else 0
		lse_off = lse.ptr.offset if defer_dw_bf16 else 0
		ng_flag = (1 | (8 if use_tc16 else 0) | (4 if use_bf16 else (2 if use_fp16_gemm else 0))) if need_grad else 0

		for row_base in range(0, N, macro_rows):
			rows = min(macro_rows, N - row_base)
			x_off = x.storage.ptr.offset + row_base * C * x_itemsize
			if use_xg_xnorm and need_grad:
				xn_id = x.grad.storage.ptr.buffer_id
				xn_off = x.grad.storage.ptr.offset + row_base * C * dx_itemsize
				dl_base = work_base
			else:
				xn_id = work_id
				xn_off = work_base
				dl_base = work_base + ((rows * C * xn_eb + 63) & ~63)

			# 1. 宏分块单趟计算 X_norm = RMSNorm(X_macro, gamma)
			self.ctx.dispatch("rmsnorm_forward_kernel",
				[x.storage.ptr.buffer_id, gamma_id, xn_id],
				[x_off, gamma_off, xn_off],
				[rows, C | (0x30000000 if use_bf16 else 0), eps_bits], (rows + 3) // 4, 1, 1, 128)
			if use_fp16_gemm:
				self._quantize_fp16_tensor(xn_id, xn_off, q_id, pmax_off, xq_off, sx_off, rows * C, max(rows, C))

			# 2. L2 常驻子分块计算 FP32 logits_sub 并无竞争紧凑拼装为 16-bit dlogits [rows, V] (lda = V)
			sub_r0 = 0
			lg_off = (dl_base + ((rows * dl_ld * 2 + 63) & ~63)) if (need_grad and use_tc16) else dl_base
			for sr in sub_map[rows]:
				lg_off = (dl_base + (sub_r0 + sr) * dl_ld * 2) if (need_grad and use_tc16) else dl_base
				logits_conf = scratch.gemm_configs[("logits", sr)]
				if use_bf16:
					self._dispatch_hgemm(logits_conf,
						xn_id, xn_off + sub_r0 * C * 2, w.storage.ptr.buffer_id, w.storage.ptr.offset, 0, 0, 0, 0,
						work_id, lg_off, sr, V, C, accum=0, out_bf16=0, is_bf16=True)
				elif use_fp16_gemm:
					self._dispatch_hgemm(logits_conf,
						q_id, xq_off + sub_r0 * C * 2, q_id, wq_off, q_id, sx_off + sub_r0 * 4, q_id, sw_off,
						work_id, lg_off, sr, V, C, accum=0)
				else:
					self._dispatch_gemm(logits_conf,
						xn_id, xn_off + sub_r0 * C * 4, w.storage.ptr.buffer_id, w.storage.ptr.offset,
						work_id, lg_off, sr, V, C, accum=0)

				self.ctx.dispatch("fused_linear_ce_logits_to_dlogits_kernel",
					[work_id, targets.storage.ptr.buffer_id, row_loss.ptr.buffer_id, lse_id, rs_id],
					[lg_off, targets.storage.ptr.offset, row_loss.ptr.offset, lse_off, rs_off],
					[sr, V, row_base + sub_r0, N, scale_bits, ng_flag, ignore_bits, z_bits],
					sr, 1, 1, ce_block_x)
				sub_r0 += sr

			if not need_grad:
				continue

			# 3. 趁紧凑 dlogits [rows, V] 仍常驻 L4 48MiB L2，优先执行 dX_norm = dlogits @ W
			if need_dxn:
				dxn_off = dl_base + ((rows * (dl_ld * 2 if use_tc16 else V * 4) + 63) & ~63)
				inv_off = dxn_off + ((rows * C * xn_eb + 63) & ~63)
				ws_off = inv_off + ((rows * 4 + 63) & ~63)
				dx_conf = scratch.gemm_configs[("dx", rows)]
				if use_bf16:
					dx_ws = dx_conf["use_ws"]
					self._dispatch_hgemm(dx_conf,
						work_id, dl_base, w.storage.ptr.buffer_id, w.storage.ptr.offset, 0, 0, 0, 0,
						work_id, dxn_off, rows, C, V, accum=0, lda=dl_ld, out_bf16=1,
						ws_id=(work_id if dx_ws else 0), ws_off=(ws_off if dx_ws else 0), is_bf16=True)
				elif use_fp16_gemm:
					self._dispatch_hgemm(dx_conf,
						work_id, dl_base, q_id, wq_off, q_id, sdl_off, q_id, sw_off,
						work_id, dxn_off, rows, C, V, accum=0, lda=dl_ld)
				else:
					self._dispatch_gemm(dx_conf,
						work_id, dl_base, w.storage.ptr.buffer_id, w.storage.ptr.offset,
						work_id, dxn_off, rows, C, V, accum=0)

			# 4. dW += dlogits^T [V, rows] @ X_norm [rows, C]（宏分块聚合降低 31.25% dw_fp32 流式读写）
			if w.requires_grad and not defer_dw_bf16:
				dw_dst = dw_fp32 if dw_fp32 is not None else w.grad.storage
				accum_w = int((row_base != 0) if dw_fp32 is not None else (accumulate or row_base != 0))
				dw_conf = scratch.gemm_configs[("dw", rows)]
				out_bf16 = int(dw_bf16 and dw_fp32 is None)
				if use_bf16:
					self._dispatch_hgemm(dw_conf,
						work_id, dl_base, xn_id, xn_off, 0, 0, 0, 0,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, lda=dl_ld, out_bf16=out_bf16, is_bf16=True)
				elif use_fp16_gemm:
					self._dispatch_hgemm(dw_conf,
						work_id, dl_base, q_id, xq_off, q_id, sdl_off, q_id, sx_off,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, lda=dl_ld, out_bf16=out_bf16)
				else:
					self._dispatch_gemm(dw_conf,
						work_id, dl_base, xn_id, xn_off,
						dw_dst.ptr.buffer_id, dw_dst.ptr.offset,
						V, C, rows, accum=accum_w, out_bf16=out_bf16)

			# 5. RMSNorm 反向写回 x.grad（覆写借用的 x_norm），并复用寄存器写出的 inv_rms 归约 dGamma
			if need_dxn:
				dx_id = x.grad.storage.ptr.buffer_id if x.requires_grad else 0
				dx_off = (x.grad.storage.ptr.offset + row_base * C * dx_itemsize) if x.requires_grad else 0
				accum_x = int(x.requires_grad and x.op is None and accumulate) | (dx_bf16 << 2) | (10 if use_bf16 else 0)
				self.ctx.dispatch("rmsnorm_backward_kernel",
					[x.storage.ptr.buffer_id, work_id, gamma_id, dx_id, work_id if norm_weight.requires_grad else 0],
					[x_off, dxn_off, gamma_off, dx_off, inv_off if norm_weight.requires_grad else 0],
					[rows, C, eps_bits, accum_x], (rows + 3) // 4, 1, 1, 128)
				if norm_weight.requires_grad:
					accum_g = int((row_base != 0) or (norm_weight.op is None and accumulate))
					dg_bf16 = int(np.dtype(norm_weight.grad.storage.dtype) == np.dtype(np.uint16)) | (6 if use_bf16 else 0)
					self.ctx.dispatch("rmsnorm_dgamma_kernel",
						[x.storage.ptr.buffer_id, work_id, work_id, norm_weight.grad.storage.ptr.buffer_id],
						[x_off, dxn_off, inv_off, norm_weight.grad.storage.ptr.offset],
						[rows, C, accum_g, dg_bf16], (C + 7) // 8, 1, 1, 256)

		# 6. 归约所有 token 的 row_loss 输出标量 loss，并在启用 dw_fp32 时单次转回 BF16
		self.ctx.dispatch("fused_linear_ce_reduce_kernel",
			[row_loss.ptr.buffer_id, out_loss.storage.ptr.buffer_id],
			[row_loss.ptr.offset, out_loss.storage.ptr.offset],
			[N], 1, 1, 1, 256)

		if dw_fp32 is not None:
			dw_count = V * C
			n_dw = (dw_count >> 2) if (dw_count & 3) == 0 else dw_count
			self.ctx.dispatch("fp32_to_bf16_accum_kernel",
				[dw_fp32.ptr.buffer_id, w.grad.storage.ptr.buffer_id],
				[dw_fp32.ptr.offset, w.grad.storage.ptr.offset],
				[dw_count, int(accumulate)], (n_dw + 255) // 256, 1, 1, 256)

		if not defer_dw_bf16:
			return

		# 7. 无 dw_fp32 槽位时的二阶段 BF16 dW 分块回退（重算分块 X_norm + 复用 lse 与 Z-loss）
		tile_rows, tile_v = scratch.gemm_configs["ce_tile_shape"]
		xn_tile_off = work_base
		lt_off = work_base + ((tile_rows * C * xn_eb + 63) & ~63)
		dw_off = lt_off + (2 if use_bf16 else 1) * tile_rows * tile_v * 4

		for vocab_base in range(0, V, tile_v):
			cols = min(tile_v, V - vocab_base)
			w_off = w.storage.ptr.offset + vocab_base * C * w_itemsize
			for row_base in range(0, N, tile_rows):
				rows = min(tile_rows, N - row_base)
				x_off = x.storage.ptr.offset + row_base * C * x_itemsize
				self.ctx.dispatch("rmsnorm_forward_kernel",
					[x.storage.ptr.buffer_id, gamma_id, work_id],
					[x_off, gamma_off, xn_tile_off],
					[rows, C | (0x30000000 if use_bf16 else 0), eps_bits], (rows + 3) // 4, 1, 1, 128)
				lt_conf = scratch.gemm_configs[("logits_tile", rows, cols)]
				dt_conf = scratch.gemm_configs[("dw_tile", cols, rows)]
				count = rows * cols
				if use_bf16:
					self._dispatch_hgemm(lt_conf,
						work_id, xn_tile_off, w.storage.ptr.buffer_id, w_off, 0, 0, 0, 0,
						work_id, lt_off, rows, cols, C, accum=0, out_bf16=0, is_bf16=True)
					self.ctx.dispatch("ce_tile_logits_to_dlogits_kernel",
						[work_id, lse.ptr.buffer_id, targets.storage.ptr.buffer_id, rs_id],
						[lt_off, lse.ptr.offset, targets.storage.ptr.offset, rs_off],
						[rows | 0x80000000, cols, vocab_base, V, row_base, scale_bits, ignore_bits, z_bits],
						(count + 255) // 256, 1, 1, 256)
					self._dispatch_hgemm(dt_conf,
						work_id, lt_off + count * 4, work_id, xn_tile_off, 0, 0, 0, 0,
						work_id, dw_off, cols, C, rows, accum=int(row_base != 0), out_bf16=0, is_bf16=True)
				else:
					self._dispatch_gemm(lt_conf,
						work_id, xn_tile_off, w.storage.ptr.buffer_id, w_off,
						work_id, lt_off, rows, cols, C, accum=0)
					self.ctx.dispatch("ce_tile_logits_to_dlogits_kernel",
						[work_id, lse.ptr.buffer_id, targets.storage.ptr.buffer_id, rs_id],
						[lt_off, lse.ptr.offset, targets.storage.ptr.offset, rs_off],
						[rows, cols, vocab_base, V, row_base, scale_bits, ignore_bits, z_bits],
						(count + 255) // 256, 1, 1, 256)
					self._dispatch_gemm(dt_conf,
						work_id, lt_off, work_id, xn_tile_off,
						work_id, dw_off, cols, C, rows, accum=int(row_base != 0), out_bf16=0)

			dw_count = cols * C
			n_dw = (dw_count >> 2) if (dw_count & 3) == 0 else dw_count
			self.ctx.dispatch("fp32_to_bf16_accum_kernel",
				[work_id, w.grad.storage.ptr.buffer_id],
				[dw_off, w.grad.storage.ptr.offset + vocab_base * C * 2],
				[dw_count, int(accumulate)], (n_dw + 255) // 256, 1, 1, 256)

	def cuda_fused_rmsnorm_linear_ce_backward(self, inputs, outputs, scratch=None):
		return

	def grad_norm_sq(self, g_storage, partial, numel):
		numel = int(numel)
		if numel <= 0:
			return
		grad_bf16 = int(np.dtype(g_storage.dtype) == np.dtype(np.uint16))
		n_groups = min(int(prod(partial.shape)), (numel + 255) // 256)
		self.ctx.dispatch("grad_norm_sq_kernel",
			[g_storage.ptr.buffer_id, partial.ptr.buffer_id],
			[g_storage.ptr.offset, partial.ptr.offset],
			[numel, grad_bf16], n_groups, 1, 1, 256)

	def adamw_step(self, p_storage, g_storage, m_storage, v_storage, tmp_storage,
				   lr, lr_t, b1, b2, eps, weight_decay, numel=None, decay_numel=None,
				   grad_scale=1.0, lr_bc1=None, inv_sqrt_bc2=1.0):
		self._rollout_cache_dirty = True
		if numel is None:
			numel = prod(p_storage.shape)
		if decay_numel is None:
			decay_numel = numel if weight_decay != 0.0 else 0
		numel = int(numel)
		decay_numel = int(decay_numel)
		if numel <= 0:
			return

		decay_factor = 1.0 - float(lr) * float(weight_decay)
		update_lr = lr_t if lr_bc1 is None else lr_bc1
		p_bf16 = int(np.dtype(p_storage.dtype) == np.dtype(np.uint16))
		grad_bf16 = int(np.dtype(g_storage.dtype) == np.dtype(np.uint16))
		p_align = 8 if p_bf16 else 16
		g_align = 8 if grad_bf16 else 16
		vec4 = int(
			p_storage.ptr.offset % p_align == 0
			and m_storage.ptr.offset % 16 == 0
			and v_storage.ptr.offset % 16 == 0
			and g_storage.ptr.offset % g_align == 0
		)
		if p_bf16:
			self._sr_step = (self._sr_step + 1) & 0x7FFFFFFF
			vec4 |= ((self._sr_step * 2654435761) & 0x7FFFFFFF) << 1
		n_vec = (numel + 3) // 4
		self.ctx.dispatch("adamw_step_kernel",
			[p_storage.ptr.buffer_id, g_storage.ptr.buffer_id, m_storage.ptr.buffer_id, v_storage.ptr.buffer_id],
			[p_storage.ptr.offset, g_storage.ptr.offset, m_storage.ptr.offset, v_storage.ptr.offset],
			[f32_bits(decay_factor), f32_bits(update_lr), f32_bits(b1), f32_bits(b2), f32_bits(eps),
			 numel, decay_numel, f32_bits(grad_scale), f32_bits(inv_sqrt_bc2), grad_bf16 | (p_bf16 << 1), vec4],
			(n_vec + 255) // 256, 1, 1, 256)

	def adamw8bit_step(self, p, g, qm, qv, absmax_m, absmax_v, qmap_m, qmap_v,
					   lr, lr_bc1, inv_sqrt_bc2, b1, b2, eps, weight_decay,
					   numel, decay_numel, first_step, grad_scale=1.0):
		self._rollout_cache_dirty = True
		numel = int(numel)
		if numel <= 0:
			return
		p_bf16 = int(np.dtype(p.dtype) == np.dtype(np.uint16))
		grad_bf16 = int(np.dtype(g.dtype) == np.dtype(np.uint16)) | (p_bf16 << 1)
		if p_bf16:
			self._sr_step = (self._sr_step + 1) & 0x3FFFFFFF
			grad_bf16 |= ((self._sr_step * 2654435761) & 0x3FFFFFFF) << 2
		self.ctx.dispatch("adamw8bit_step_kernel",
			[p.ptr.buffer_id, g.ptr.buffer_id, qm.ptr.buffer_id, qv.ptr.buffer_id,
			 absmax_m.ptr.buffer_id, absmax_v.ptr.buffer_id, qmap_m.ptr.buffer_id, qmap_v.ptr.buffer_id],
			[p.ptr.offset, g.ptr.offset, qm.ptr.offset, qv.ptr.offset,
			 absmax_m.ptr.offset, absmax_v.ptr.offset, qmap_m.ptr.offset, qmap_v.ptr.offset],
			[f32_bits(1.0 - float(lr) * float(weight_decay)), f32_bits(lr_bc1),
			 f32_bits(b1), f32_bits(b2), f32_bits(eps),
			 numel, int(decay_numel), int(bool(first_step)),
			 f32_bits(inv_sqrt_bc2), grad_bf16, f32_bits(grad_scale)],
			(numel + 255) // 256, 1, 1, 256)

	@staticmethod
	def _mini_v_group_count(numel, block_elems, cols, head_cols):
		import operator
		try:
			numel, block_elems, cols, head_cols = (operator.index(x) for x in (numel, block_elems, cols, head_cols))
		except TypeError as exc:
			raise TypeError("AdamW-mini dimensions must be integers") from exc
		if not 0 < numel <= 0xFFFFFF00:
			raise ValueError("invalid AdamW-mini numel")
		if not 0 < block_elems <= numel:
			raise ValueError("invalid AdamW-mini block_elems")
		if not 0 < cols <= numel:
			raise ValueError("invalid AdamW-mini cols")
		if not 0 <= head_cols <= cols:
			raise ValueError("invalid AdamW-mini head_cols")
		if head_cols:
			if numel % cols or cols % head_cols or block_elems != (numel // cols) * head_cols:
				raise ValueError("invalid AdamW-mini head grouping")
			return cols // head_cols
		return (numel + block_elems - 1) // block_elems

	def mini_update_v(self, g, v, b2, numel, block_elems, *, cols, head_cols, first_step, grad_scale=1.0):
		n_v_blocks = self._mini_v_group_count(numel, block_elems, cols, head_cols)
		grad_dtype = np.dtype(g.dtype)
		grad_bf16 = int(grad_dtype == np.dtype(np.uint16))
		if g.nbytes < numel * grad_dtype.itemsize or v.nbytes < n_v_blocks * 4:
			raise ValueError("AdamW-mini gradient/v storage is too small")
		if head_cols == 0 and block_elems == 1:
			grid_x = (numel + 255) // 256
		elif head_cols == 1:
			grid_x = (cols + 7) // 8
		else:
			grid_x = n_v_blocks
		self.ctx.dispatch("mini_update_v_kernel",
			[g.ptr.buffer_id, v.ptr.buffer_id],
			[g.ptr.offset, v.ptr.offset],
			[f32_bits(b2), f32_bits(grad_scale), int(numel), int(block_elems),
			 int(cols), int(head_cols), int(bool(first_step)), grad_bf16],
			grid_x, 1, 1, 256)

	def adamw_mini8bit_step(self, p, g, m, meta, v, lr, lr_bc1, inv_sqrt_bc2, b1, eps, weight_decay,
							numel, decay_numel, block_elems, *, cols, head_cols, first_step, seed,
							stochastic_round, transpose_m, quantized, grad_scale=1.0):
		self._rollout_cache_dirty = True
		self._mini_v_group_count(numel, block_elems, cols, head_cols)
		if not 0 <= decay_numel <= numel:
			raise ValueError("invalid decay_numel")
		if transpose_m and numel % cols:
			raise ValueError("Invalid transposed matrix shape")
		if quantized and meta is None:
			raise ValueError("quantized AdamW-mini requires metadata storage")

		p_bf16 = int(np.dtype(p.dtype) == np.dtype(np.uint16))
		grad_bf16 = int(np.dtype(g.dtype) == np.dtype(np.uint16)) | (p_bf16 << 1)
		sr_seed = int(seed) & 0xFFFFFFFF
		if p_bf16 and sr_seed == 0:
			self._sr_step = (self._sr_step + 1) & 0x7FFFFFFF
			sr_seed = (self._sr_step * 2654435761) & 0xFFFFFFFF
		meta_id = meta.ptr.buffer_id if meta is not None else 0
		meta_off = meta.ptr.offset if meta is not None else 0
		self.ctx.dispatch("adamw_mini8bit_step_kernel",
			[p.ptr.buffer_id, g.ptr.buffer_id, m.ptr.buffer_id, meta_id, v.ptr.buffer_id],
			[p.ptr.offset, g.ptr.offset, m.ptr.offset, meta_off, v.ptr.offset],
			[f32_bits(1.0 - float(lr) * float(weight_decay)), f32_bits(lr_bc1), f32_bits(inv_sqrt_bc2),
			 f32_bits(b1), f32_bits(eps), f32_bits(grad_scale),
			 int(numel), int(decay_numel), int(block_elems), int(cols), int(head_cols),
			 int(bool(first_step)), sr_seed, int(bool(stochastic_round)),
			 int(bool(transpose_m)), int(bool(quantized)), grad_bf16],
			(int(numel) + 255) // 256, 1, 1, 256)