
import numpy as np
import math

FP16_QUANT_BUDGET_BYTES = 4 * 1024 * 1024

def is_power_of_2(n):
	return ((n & (n - 1)) == 0) and n != 0

def next_power_of_2(n: int) -> int:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    return 1 << (n - 1).bit_length()

def _align_up(n, align):
	return (n + align - 1) // align * align

def fp16_gemm_k_tile(M, N, K, budget_bytes=FP16_QUANT_BUDGET_BYTES):
	meta = _align_up(M*4, 16) + _align_up(N*4, 16)
	avail = max(0, budget_bytes - meta - 32)
	max_k = max(32, (avail // (2*(M+N)*32))*32)
	if K <= max_k:
		return K
	n_chunks = (K + max_k - 1) // max_k
	return _align_up((K + n_chunks - 1) // n_chunks, 32)

def build_fp16_k_tile_configs(M, N, K, a_transpose=False, b_transpose=False, budget_bytes=FP16_QUANT_BUDGET_BYTES):
	if a_transpose:
		kt = fp16_gemm_k_tile(M, N, K, budget_bytes)
		kt_sizes = sorted({min(kt, K-k0) for k0 in range(0, K, kt)})
		q_bytes = _align_up(M*kt*2, 16) + _align_up(N*kt*2, 16) + _align_up(M*4, 16) + _align_up(N*4, 16)
		return {
			"dtype": "fp16",
			"tile_dim": "k",
			"k_tile": kt,
			"quant_bytes": q_bytes,
			"a_transpose": a_transpose,
			"b_transpose": b_transpose,
			"sub_configs": {
				k_sub: get_fp16_gemm_config(M=M, N=N, K=k_sub, a_transpose=a_transpose, b_transpose=b_transpose, dtype="fp16")
				for k_sub in kt_sizes
			},
		}
	b_full = _align_up(N*K*2, 16) + _align_up(N*4, 16)
	per_row = K*2 + 4
	if b_full <= budget_bytes // 2:
		nt = N
	else:
		max_n = max(64, ((budget_bytes // 2 - 32) // per_row // 64) * 64)
		n_chunks = (N + max_n - 1)  // max_n
		nt = min(N, _align_up((N+n_chunks-1) // n_chunks, 64))

	b_bytes = _align_up(nt*K*2, 16) + _align_up(nt*4, 16)
	avail_a = max(0, budget_bytes - b_bytes - 32)
	max_m = max(64, (avail_a // per_row // 64) * 64)
	if M <= max_m:
		mt = M
	else:
		m_chunks = (M + max_m - 1) // max_m
		mt = min(M, _align_up((M + m_chunks - 1) // m_chunks, 64))
	q_bytes = _align_up(mt*K*2, 16) + _align_up(nt*K*2, 16) + _align_up(mt*4, 16) + _align_up(nt*4, 16)
	m_sizes = sorted({min(mt, M - m0) for m0 in range(0, M, mt)})
	n_sizes = sorted({min(nt, N - n0) for n0 in range(0, N, nt)})
	return {
		"dtype": "fp16",
		"tile_dim": "mn",
		"m_tile": mt,
		"n_tile": nt,
		"quant_bytes": q_bytes,
		"a_transpose": False,
		"b_transpose": b_transpose,
		"sub_configs": {
			(m_sub, n_sub): get_fp16_gemm_config(M=m_sub, N=n_sub, K=K, a_transpose=False, b_transpose=b_transpose, dtype="fp16", ldd=N)
			for m_sub in m_sizes
			for n_sub in n_sizes
		},
	}

def get_fp16_gemm_config(M, N, K, with_accum=False, a_transpose=False, b_transpose=False, dtype="fp16", 
						lda=None, ldb=None, ldd=None):
	tm, tn, tk = (M+15)//16, (N+15)//16, K//16
	splitk_limit = 256 # M1 8核满载仅需64*64线程组(tm*tn=768), 避免dx误入低效splitk
	# can_splitk = ((dtype != "fp16") or (not a_transpose and not b_transpose)) and (ldd is None or ldd == N)
	if dtype == "fp16":
		can_splitk = (not a_transpose and not b_transpose)
	else:
		can_splitk = (M % 32 == 0 and N % 32 == 0) and (
			(not a_transpose and not b_transpose)
			or ((a_transpose != b_transpose) and K % 16 == 0))
	can_splitk = can_splitk and (ldd is None or ldd == N)
	if can_splitk and tm*tn<splitk_limit and tk >= 8 and K > max(M, N):
		tm, tn = (M+31)//32, (N+31)//32
		tk = K/16
		# bm = 32 if dtype == "fp16" else (16 if M < 40 else 32)
		# bn = 32 if dtype == "fp16" else (16 if N < 40 else 32)
		bm, bn = 32, 32
		bk = 16
		wm, wn = 2, 2
		max_k_pow2 = 1 << ((K // bk).bit_length() - 1)
		split_k_partitions = min(next_power_of_2(max(2, int(tk / (tm * tn)))), 32, max_k_pow2)
		split_k_partition_stride = M*N
		gemm_k_iters = (K//bk)//split_k_partitions
		split_k_partition_size = gemm_k_iters * bk
		mn_aligned = (M % bm == 0) and (N % bn == 0)
		k_aligned = K % bk == 0
		lda = (M if a_transpose else K) if lda is None else lda
		ldb = (K if b_transpose else N) if ldb is None else ldb
		ldd = N if ldd is None else ldd
		tn2, tm2 = (N + bn - 1) // bn, (M + bm - 1) // bm
		grid_x = tn2
		grid_y = tm2
		grid_z = split_k_partitions

		return dict(is_splitk=True, a_transpose=a_transpose, b_transpose=b_transpose, dtype=dtype,
					mn_aligned=mn_aligned, k_aligned=k_aligned,
					bm=bm, bn=bn, bk=bk, wm=wm, wn=2,
					tm=tm2, tn=tn2, lda=lda, ldb=ldb, ldd=ldd,
					split_k_partitions=split_k_partitions,
					split_k_partition_size=split_k_partition_size,
					split_k_partition_stride=split_k_partition_stride,
					k_iter_aligned=gemm_k_iters,
					grid_x=grid_x, grid_y=grid_y, grid_z=grid_z)
	else:
		if dtype == "fp16":
			bm, bn, bk = 64, 64, 32
		elif M >= 64:
			bm, bn, bk = 64, 64, 16
		else:
			bm, bn, bk = 32, 64, 16

		wm, wn = 2, 2
		tn, tm = (N+bn-1)//bn, (M+bm-1)//bm 
		m_aligned = int(M % bm == 0)
		n_aligned = int(N % bn == 0)
		k_aligned = int(K % bk == 0)
		gemm_k_iters = K // bk
		# swizzle_log = 0
		swizzle_log = 3 if (tm >= 8 and tn >= 8) else (2 if (tm>=4 and tn>=4) else (1 if (tm>=2 and tn>=4) else 0))
		sw = 1 << swizzle_log
		lda = (M if a_transpose else K) if lda is None else lda
		ldb = (K if b_transpose else N) if ldb is None else ldb
		ldd = N if ldd is None else ldd
		grid_x = tn * sw
		grid_y = (tm + sw - 1) // sw
		grid_z = 1

		return dict(is_splitk=False, a_transpose=a_transpose, b_transpose=b_transpose, dtype=dtype,
					mn_aligned=False, m_aligned=m_aligned, n_aligned=n_aligned, k_aligned=k_aligned,
					bm=bm, bn=bn, bk=bk, wm=wm, wn=2,
					tm=tm, tn=tn, swizzle_log=swizzle_log,
					lda=lda, ldb=ldb, ldd=ldd,
					k_iter_aligned=gemm_k_iters,
					grid_x=grid_x, grid_y=grid_y, grid_z=grid_z)

def fp16_gemm_kernel_name(cfg, with_accum, prefix=None):
	prefix = prefix or cfg.get("dtype", "fp16")
	if cfg["is_splitk"]:
		# 仅支持累加, 不支持覆盖
		return (f"{prefix}_gemm_splitk_"
				+ ("t" if cfg['a_transpose'] else "n")
				+ ("t" if cfg['b_transpose'] else "n")
				+ ("t" if cfg['mn_aligned'] else "n" if cfg["is_splitk"] else "")
				+ ("t" if cfg['k_aligned'] else "n" if cfg["is_splitk"] else "")
				+ "_" +
				f"bm{int(cfg['bm'])}_"
				f"bn{int(cfg['bn'])}_"
				f"bk{int(cfg['bk'])}_"
				f"wm{int(cfg['wm'])}_"
				f"wn{int(cfg['wn'])}"
			)
	return (f"{prefix}_gemm_"
			+ ("t" if cfg['a_transpose'] else "n")
			+ ("t" if cfg['b_transpose'] else "n")
			+ "_" +
			f"bm{int(cfg['bm'])}_"
			f"bn{int(cfg['bn'])}_"
			f"bk{int(cfg['bk'])}_"
			f"wm{int(cfg['wm'])}_"
			f"wn{int(cfg['wn'])}_"
			f"a{int(bool(with_accum))}"
		)

def _select_l2_swizzle(M, N, K_sub, bm, bn, l2_bytes, wave_slots=1, k_win=64, elem_bytes=4):
	grid_m = max(1, (M + bm - 1) // bm)
	grid_n = max(1, (N + bn - 1) // bn)
	l2_budget = max(262144, int(l2_bytes * 0.75))
	k_ws = min(K_sub, max(16, k_win))
	a_tot = M * K_sub * elem_bytes
	b_tot = N * K_sub * elem_bytes
	waves = (grid_m * grid_n + wave_slots - 1) // wave_slots
	best_cost = None
	best_hbm = a_tot + b_tot
	best_cfg = 8

	for group_on_n in (0, 1):
		for g in (1, 2, 4, 8, 16):
			if group_on_n == 0:
				g_m = min(g, grid_m)
				act_m = min(grid_m, max(g_m, (wave_slots + grid_n - 1) // grid_n))
				act_n = min(grid_n, (wave_slots + g_m - 1) // g_m)
				wave_ws = (min(M, act_m * bm) + min(N, act_n * bn)) * k_ws * elem_bytes
				a_grp = min(M, g_m * bm) * K_sub * elem_bytes
				if a_tot + b_tot <= l2_budget:
					hbm_bytes = a_tot + b_tot
				elif a_grp <= l2_budget and wave_ws <= l2_budget:
					hbm_bytes = a_tot + ((grid_m + g_m - 1) // g_m) * b_tot
				else:
					hbm_bytes = 2.0 * a_tot + ((grid_m + g_m - 1) // g_m) * b_tot
			else:
				g_n = min(g, grid_n)
				act_n = min(grid_n, max(g_n, (wave_slots + grid_m - 1) // grid_m))
				act_m = min(grid_m, (wave_slots + g_n - 1) // g_n)
				wave_ws = (min(N, act_n * bn) + min(M, act_m * bm)) * k_ws * elem_bytes
				b_grp = min(N, g_n * bn) * K_sub * elem_bytes
				if a_tot + b_tot <= l2_budget:
					hbm_bytes = a_tot + b_tot
				elif b_grp <= l2_budget and wave_ws <= l2_budget:
					hbm_bytes = b_tot + ((grid_n + g_n - 1) // g_n) * a_tot
				else:
					hbm_bytes = 2.0 * b_tot + ((grid_n + g_n - 1) // g_n) * a_tot
			cost = hbm_bytes + 0.25 * wave_ws * waves
			if best_cost is None or cost < best_cost:
				best_cost = cost
				best_hbm = hbm_bytes
				best_cfg = g | (group_on_n << 5)
	return best_cfg, best_hbm


def get_cuda_gemm_config(M, N, K, a_transpose=False, b_transpose=False, device_info=1,
	                     *, max_ws_splits=1, fused_linear_add=False, use_gemm="fp32", prequant_fp16=False, ldc=None,
						 use_bf16=False, out_bf16=False, prequant_fp8=False):
	if a_transpose and b_transpose:
		raise ValueError("cuda_sgemm does not support TT layout")
	if isinstance(device_info, tuple):
		num_sms, l2_bytes, smem_per_sm, arch = device_info
	else:
		num_sms, l2_bytes, smem_per_sm, arch = int(device_info), 4 * 1024 * 1024, 102400, 80
	num_sms = max(1, int(num_sms))
	bf16_tc = bool(use_bf16) and (arch >= 80)
	can_tc16 = bf16_tc or ((use_gemm in ("fp16", "fp8")) and (arch >= 75))
	can_fp8 = (use_gemm == "fp8") and (arch >= 89) and (not a_transpose) and ((int(out_bf16 or 0) & 2) == 0) and ((N & 127) == 0) and ((K & 127) == 0) and (ldc is None or ldc == N)
	can_fp32 = (not bf16_tc) and (not prequant_fp16)
	prequant_16 = bf16_tc or bool(prequant_fp16)
	max_thds_sm = 1024 if arch == 75 else (1536 if arch in (86, 87, 89) else 2048)
	drv_smem = 1024 if arch >= 80 else 0
	max_block_smem = max(49152, smem_per_sm - drv_smem)
	fmas_per_sm = 64.0 if arch <= 80 else 128.0
	l2_bw = min(64.0 * num_sms, 6144.0) if (arch == 80 or arch >= 90) else (32.0 * num_sms)
	hbm_bw = (12.0 if (arch == 80 or arch >= 90) else (4.0 if arch == 89 else 6.0)) * num_sms
	mode = "tn" if a_transpose else ("nt" if b_transpose else "nn")

	candidates = (
		([("128_", 128, 128, 128, 384, 8, 128, 2)] if can_fp8 else [])
		+ ([("128_", 128, 128, 16, 384, 8, 128, 1)] if can_tc16 else [])
		+ ([
			("128_",    128, 128, 16, 384, 8, 128, 0),
			("128x64_", 128,  64, 16, 256, 4, 128, 0),
			("64x128_",  64, 128, 16, 256, 4, 128, 0),
			("",         64,  64,  8, 256, 8,  72, 0),
		] if can_fp32 else [])
	)

	if fused_linear_add or (ldc is not None and ldc != N):
		split_candidates = (1,)
	elif a_transpose or out_bf16:
		max_sp = min(8, int(max_ws_splits), K // 256) if K >= 512 else 1
		split_candidates = tuple(s for s in (1, 2, 4, 8) if s <= max(1, max_sp))
	else:
		max_sp = min(8, K // 256) if K >= 1024 else 1
		split_candidates = tuple(s for s in (1, 2, 4, 8) if s <= max(1, max_sp))

	mn_bytes = max(1, M * N) * 4.0
	best = None
	for suffix, bm, bn, bk, threads, math_warps, regs_est, tc_mode in candidates:
		if (not prequant_16) and suffix and (M < 32 or N < 32) and (M < bm and N < bn):
			continue
		is_fp8_cand = (tc_mode == 2)
		use_tc_cand = (tc_mode > 0)
		use_hgemm = bool(is_fp8_cand or (tc_mode == 1 and (bf16_tc or (prequant_fp16 and not fused_linear_add))))
		if not is_fp8_cand and (use_hgemm or (fused_linear_add and bf16_tc)):
			bk = 32
		elif suffix and arch < 80 and not use_tc_cand:
			bk = 8
		grid_m = max(1, (M + bm - 1) // bm)
		grid_n = max(1, (N + bn - 1) // bn)
		total_kt = max(1, (K + bk - 1) // bk)
		threads_eff = (math_warps * 32) if (suffix and (arch < 80 or use_tc_cand)) else threads

		if suffix:
			smem_ab = (bm + bn) * bk * 4
			if arch >= 80 and not use_tc_cand:
				max_ctas = max(1, min(max_thds_sm // threads, 65536 // (threads * regs_est)))
				residency_plans = []
				for ctas_per_sm in range(1, max_ctas + 1):
					smem_cap = min(max_block_smem, (smem_per_sm // ctas_per_sm) - drv_smem)
					cs_full = bm * bn * 4
					st_full = min(8, (smem_cap - cs_full - 256) // smem_ab)
					if st_full >= 4 or (st_full >= 3 and bm * bn < 16384):
						residency_plans.append((ctas_per_sm, st_full, 0, cs_full + 256 + st_full * smem_ab))
					else:
						cs_half = (bm // 2) * bn * 4
						st_half = min(8, (smem_cap - cs_half - 256) // smem_ab)
						if st_half >= 3:
							residency_plans.append((ctas_per_sm, st_half, 1, cs_half + 256 + st_half * smem_ab))
			elif use_tc_cand:
				if use_hgemm or (fused_linear_add and bf16_tc):
					smem_2s = 49152 if (bf16_tc or is_fp8_cand) else 32768
				else:
					sa_u16 = (16 * (bm + 8)) if a_transpose else (bm * 24)
					sb_u16 = (bn * 24) if b_transpose else (16 * (bn + 8))
					smem_2s = 2 * (sa_u16 + sb_u16) * 2 + 64
				ctas_lt80 = max(1, min(2, max_thds_sm // threads_eff, 65536 // (threads_eff * 128), smem_per_sm // (smem_2s + drv_smem)))
				residency_plans = [(ctas_lt80, 3 if (bf16_tc or is_fp8_cand) else 2, 0, smem_2s)]
			else:
				pad_a = 0 if a_transpose else 4
				pad_b = 4 if b_transpose else 0
				smem_2s = 2 * ((bm + pad_a) + (bn + pad_b)) * bk * 4
				ctas_lt80 = max(1, min(2, max_thds_sm // threads_eff, 65536 // (threads_eff * 128), smem_per_sm // smem_2s))
				residency_plans = [(ctas_lt80, 2, 0, smem_2s)]
		else:
			smem_static = 8704 + drv_smem
			ctas_static = max(1, min(3, max_thds_sm // threads, 65536 // (threads * regs_est), smem_per_sm // smem_static))
			residency_plans = [(ctas_static, 2, 0, 0)]

		wn_sz = 64 if suffix else 16
		tc_eb = 1.0 if is_fp8_cand else 2.0
		smem_k_bytes = (((bm + bn) + bm * (bn // 32) + bn * (bm // 64)) * tc_eb) if use_tc_cand else (((bm + bn) + bm * (bn // wn_sz) + bn * (bm // 32)) * 4.0)
		fmas_eff = (1024.0 if is_fp8_cand else 512.0) if use_tc_cand else fmas_per_sm

		for ctas_per_sm, num_stages, half_cs, smem_bytes in residency_plans:
			wave_slots = num_sms * ctas_per_sm
			stage_eff = (1.0 if num_stages >= 4 else (0.98 if num_stages == 3 else 0.94)) if suffix else 0.76
			full_warps = ctas_per_sm * math_warps
			eff_full = (1.0 if full_warps >= 8 else 0.86) if arch >= 80 else (1.0 if full_warps >= 16 else (0.90 if full_warps >= 8 else 0.80))

			for split_k in split_candidates:
				if not suffix and (a_transpose or out_bf16) and split_k > 1:
					continue
				if split_k > 1 and total_kt < split_k * 4:
					continue
				total_tiles = grid_m * grid_n * split_k
				tiles_per_sm = (total_tiles + num_sms - 1) // num_sms
				k_pad = ((total_kt + split_k - 1) // split_k) * bk
				k_sub = (K + split_k - 1) // split_k

				eb = 1.0 if is_fp8_cand else (2.0 if (use_hgemm or (fused_linear_add and bf16_tc)) else 4.0)
				swz_base, hbm_ab = _select_l2_swizzle(
					M, N, k_sub, bm, bn, l2_bytes,
					max(1, wave_slots // split_k), bk * num_stages, elem_bytes=int(eb)
				)

				full_w, rem_t = divmod(tiles_per_sm, ctas_per_sm)
				rem_warps = rem_t * math_warps
				eff_rem = (1.0 if (rem_warps >= 16 or (not use_tc_cand and rem_warps >= 8)) else (0.92 if rem_warps >= 8 else 0.86)) if arch >= 80 else (1.0 if rem_warps >= 16 else (0.90 if rem_warps >= 8 else 0.80))
				eff_tiles = full_w * (ctas_per_sm / eff_full) + (rem_t / eff_rem if rem_t else 0.0)
				t_math = eff_tiles * (bm * bn * k_pad) / (fmas_eff * stage_eff)

				t_smem_main = tiles_per_sm * k_pad * smem_k_bytes / 128.0
				t_smem_epi = (tiles_per_sm * (2.0 * bm * bn * 4.0) * (1.08 if half_cs else 1.0) / 128.0) if (suffix and arch >= 80 and not use_tc_cand) else 0.0
				t_l2_main = (total_tiles * k_pad * (bm + bn) * eb) / l2_bw
				t_hbm_main = (hbm_ab * split_k if split_k > 1 else hbm_ab) / hbm_bw

				t_quant = 0.0
				if is_fp8_cand:
					ab_elems = M * K + N * K
					in_eb = 2.0 if bf16_tc else 4.0
					hbm_q_bw = (2.2 * num_sms) if arch == 89 else hbm_bw
					qb_w = (total_kt * grid_n + num_sms - 1) // num_sms
					t_qb = max(qb_w * 3500.0, (N * K * (in_eb + 1.02)) / l2_bw, (N * K * in_eb) / hbm_q_bw) + 12000.0
					if prequant_fp8:
						t_quant = t_qb
						if ab_elems * 1.04 <= 0.75 * l2_bytes:
							t_hbm_main = 0.0
					else:
						qa_w = (((M + 63) // 64) * total_kt + num_sms - 1) // num_sms
						l2_fit = (M * K * in_eb + ab_elems * 1.04 <= 0.82 * l2_bytes)
						a_hbm = (M * K * in_eb) if l2_fit else (M * K * (in_eb + 1.04))
						t_qa = max(qa_w * 1400.0, (M * K * (in_eb + 1.04)) / l2_bw, a_hbm / hbm_q_bw) + 14000.0
						t_quant = t_qa + t_qb
						t_hbm_main = 0.0 if l2_fit else ((ab_elems * 1.04) / hbm_q_bw)
					out_eb = 2.0 if (bf16_tc and ((int(out_bf16 or 0) & 1) or fused_linear_add)) else 4.0
					cd_hbm = ((2.0 * out_eb) if fused_linear_add else out_eb) * max(1, M * N) / hbm_q_bw
					if cd_hbm > t_math:
						t_quant += min(2.0 * t_math, cd_hbm) - t_math
				
				cd_bytes = (2.0 if fused_linear_add else 1.0) * mn_bytes
				if split_k == 1:
					t_epi_mem = max((total_tiles * bm * bn * 4.0) / l2_bw, cd_bytes / hbm_bw)
					t_splitk = 0.0
				elif a_transpose or out_bf16:
					ws_bytes = split_k * mn_bytes
					ws_l2_ok = ((ws_bytes + mn_bytes) <= l2_bytes * 0.75) if (total_tiles <= wave_slots) else ((hbm_ab * split_k + ws_bytes) <= l2_bytes * 0.75)
					ws_hbm = 0.0 if (bf16_tc and ws_l2_ok) else ws_bytes
					t_epi_mem = max(ws_bytes / l2_bw, ws_hbm / hbm_bw)
					t_splitk = max((ws_bytes + mn_bytes) / l2_bw, (ws_hbm + mn_bytes) / hbm_bw) + 2500.0
				else:
					atom_bytes = 2.0 * split_k * mn_bytes * (1.0 + 0.15 * (split_k - 1))
					t_epi_mem = max(atom_bytes / l2_bw, atom_bytes / hbm_bw)
					t_splitk = (mn_bytes / hbm_bw) + 1800.0

				t_epi = max(t_smem_epi, t_epi_mem)
				if suffix:
					t_pro = bk * (bm + bn) * eb / 128.0
					if arch >= 80 and not use_tc_cand:
						sm_waves = max(1, (tiles_per_sm + ctas_per_sm - 1) // ctas_per_sm)
						epi_ov = (sm_waves - 1) / sm_waves
						score = (
							t_pro
							+ max(t_math, t_smem_main + t_smem_epi * epi_ov, t_l2_main, t_hbm_main + t_epi_mem * epi_ov)
							+ t_epi / sm_waves
							+ t_splitk
							+ 0.02 * (t_smem_main + t_l2_main)
						)
					else:
						score = t_quant + t_pro + max(t_math, t_smem_main, t_l2_main, t_hbm_main) + t_epi + t_splitk + 0.02 * (t_smem_main + t_l2_main)
					sk_log2 = split_k.bit_length() - 1
					swz_cfg = swz_base | (half_cs << 6) | (num_stages << 8) | (sk_log2 << 12) | (int(use_tc_cand) << 15)
					gx, gy, gz = (min(total_tiles, wave_slots), 1, 1) if (arch >= 80 and not use_tc_cand) else (grid_n, grid_m, split_k)
				else:
					score = max(t_math, t_smem_main, t_l2_main, t_hbm_main) + t_epi + t_splitk + 0.02 * (t_smem_main + t_l2_main)
					swz_cfg = 0
					gx, gy, gz = grid_n, grid_m, split_k

				if best is None or score < best[0]:
					tc_tag = "tc_" if (use_tc_cand and suffix == "128_") else ""
					if fused_linear_add:
						kname = "fused_linear_add_fp8_128_kernel" if is_fp8_cand else (f"fused_linear_add_{tc_tag}{suffix}kernel" if suffix else "fused_linear_add_forward_kernel")
					elif use_hgemm:
						kname = "cuda_hgemm_fp8_128_kernel" if is_fp8_cand else f"cuda_hgemm_{mode}_tc_128_kernel"
					else:
						kname = f"cuda_sgemm_{mode}_{tc_tag}{suffix}kernel"
					best = (score, dict(
						kernel=kname,
						bm=bm,
						bn=bn,
						bk=bk,
						block_x=threads_eff,
						smem_bytes=smem_bytes,
						split_k=split_k,
						use_ws=bool((a_transpose or out_bf16) and split_k > 1),
						swizzle_cfg=swz_cfg,
						grid_x=gx,
						grid_y=gy,
						grid_z=gz,
					))
	return best[1]
