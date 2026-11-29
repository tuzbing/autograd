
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



def _select_l2_swizzle(M, N, K_sub, bm, bn, l2_bytes):
	grid_m = (M + bm - 1) // bm
	grid_n = (N + bn - 1) // bn
	l2_budget = max(262144, int(l2_bytes * 0.75))
	best_cost = None
	best_cfg = 8

	for group_on_n in (0, 1):
		for g in (4, 8, 16):
			if group_on_n == 0:
				g_eff = min(g, grid_m)
				a_grp = g_eff * bm * K_sub * 4
				b_tot = N * K_sub * 4
				sweeps = 1 if (a_grp + b_tot <= l2_budget) else ((grid_m + g_eff - 1) // g_eff)
				spill = 2.0 if a_grp > l2_budget else 1.0
				hbm_bytes = spill * M * K_sub * 4 + sweeps * b_tot
			else:
				g_eff = min(g, grid_n)
				b_grp = g_eff * bn * K_sub * 4
				a_tot = M * K_sub * 4
				sweeps = 1 if (b_grp + a_tot <= l2_budget) else ((grid_n + g_eff - 1) // g_eff)
				spill = 2.0 if b_grp > l2_budget else 1.0
				hbm_bytes = spill * N * K_sub * 4 + sweeps * a_tot
			if best_cost is None or hbm_bytes < best_cost:
				best_cost = hbm_bytes
				best_cfg = g | (group_on_n << 5)
	return best_cfg, best_cost

def get_cuda_gemm_config(M, N, K, a_transpose=False, b_transpose=False, device_info=1,
						 *, max_ws_splits=1, fused_linear_add=False):
	if a_transpose and b_transpose:
		raise ValueError("cuda_sgemm does not support TT layout")
	if isinstance(device_info, tuple):
		num_sms, l2_bytes, smem_per_sm, arch = device_info
	else:
		num_sms, l2_bytes, smem_per_sm, arch = int(device_info), 4*1024*1024, 65536, 80
	num_sms = max(1, int(num_sms))
	max_thds_sm = 1024 if arch == 75 else (1536 if arch in (86, 87, 89) else 2048)
	drv_smem = 1024 if arch >= 80 else 0
	mode = "tn" if a_transpose else ("nt" if b_transpose else "nn")

	# (suffix, bm, bn, bk, threads, smem_bytes, regs_est, tile_factor)
	candidates = [
		("128_",    128, 128, 16, 256, 49152, 124, 1.00),
		("128x64_", 128,  64, 16, 128, 36864, 124, 1.04),
		("64x128_",  64, 128, 16, 128, 36864, 124, 1.04),
		("",         64,  64,  8, 256,     0,  72, 1.38),
	]

	if fused_linear_add:
		split_candidates = (1,)
	elif a_transpose:
		max_sp = min(8, int(max_ws_splits), K // 512) if K >= 1024 else 1
		split_candidates = tuple(s for s in (1, 2, 4, 8) if s <= max(1, max_sp))
	else:
		max_sp = min(8, K // 512) if K >= 2048 else 1
		split_candidates = tuple(s for s in (1, 2, 4, 8) if s <= max(1, max_sp))

	best = None
	for suffix, bm, bn, bk, threads, smem_bytes, regs_est, tile_factor in candidates:
		if suffix and (M < 32 or N < 32) and (M < bm and N < bn):
			continue
		smem_eff = (smem_bytes + drv_smem) if smem_bytes > 0 else (12288 + drv_smem)
		if smem_eff > smem_per_sm:
			continue
		ctas_per_sm = max(1, min(
			smem_per_sm // smem_eff,
			65536 // (threads * regs_est),
			max_thds_sm // threads,
		))
		wave_cap = num_sms * ctas_per_sm
		grid_m = (M + bm - 1) // bm
		grid_n = (N + bn - 1) // bn
		pad_ratio = (grid_m * bm * grid_n * bn) / float(max(1, M * N))

		for split_k in split_candidates:
			if not suffix and a_transpose and split_k > 1:
				continue
			total_kt = (K + bk - 1) // bk
			if split_k > 1 and total_kt < split_k * 8:
				continue
			total_ctas = grid_m * grid_n * split_k
			waves = (total_ctas + wave_cap - 1) // wave_cap
			wave_eff = total_ctas / float(waves * wave_cap)

			k_sub = (K + split_k - 1) // split_k
			swz_cfg, hbm_bytes = _select_l2_swizzle(M, N, k_sub, bm, bn, l2_bytes)

			compute_score = (pad_ratio * tile_factor) / wave_eff
			red_penalty = 0.0
			if split_k > 1:
				red_ratio = (split_k * M * N * 2.0) / float(max(1, M * N * K))
				red_penalty = red_ratio * (16.0 if a_transpose else 28.0)
			mem_tiebreak = hbm_bytes / float(max(1, 2 * M * N * K)) * 0.15
			score = compute_score + red_penalty + mem_tiebreak

			if best is None or score < best[0]:
				if fused_linear_add:
					kname = f"fused_linear_add_{suffix}kernel" if suffix else "fused_linear_add_forward_kernel"
				else:
					kname = f"cuda_sgemm_{mode}_{suffix}kernel"
				best = (score, dict(
					kernel=kname,
					bm=bm,
					bn=bn,
					bk=bk,
					block_x=threads,
					smem_bytes=smem_bytes if suffix else 0,
					split_k=split_k,
					use_ws=bool(a_transpose and split_k > 1),
					swizzle_cfg=swz_cfg if suffix else 0,
				))
	return best[1]
