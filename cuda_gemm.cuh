#pragma once
#include <cstdint>

// swizzle_cfg: bit[0..4] = group_sz (0 默认取 8), bit[5] = group_on_n (0: 按 M 分组扫 N; 1: 按 N 分组扫 M)
__device__ __forceinline__ void gemm_swizzle_cta_cfg(
    uint32_t bx, uint32_t by, uint32_t grid_x, uint32_t grid_y,
    uint32_t swizzle_cfg, uint32_t& pid_m, uint32_t& pid_n
) {
    const uint32_t group_sz = (swizzle_cfg & 31u) ? (swizzle_cfg & 31u) : 8u;
    const bool group_on_n = ((swizzle_cfg >> 5) & 1u) != 0u;
    const uint32_t pid = by * grid_x + bx;
    if (!group_on_n) {
        const uint32_t num_pid_in_group = group_sz * grid_x;
        const uint32_t group_id = pid / num_pid_in_group;
        const uint32_t first_pid_m = group_id * group_sz;
        const uint32_t group_size_m = min(grid_y - first_pid_m, group_sz);
        const uint32_t in_group = pid % num_pid_in_group;
        pid_m = first_pid_m + (in_group % group_size_m);
        pid_n = in_group / group_size_m;
    } else {
        const uint32_t num_pid_in_group = group_sz * grid_y;
        const uint32_t group_id = pid / num_pid_in_group;
        const uint32_t first_pid_n = group_id * group_sz;
        const uint32_t group_size_n = min(grid_x - first_pid_n, group_sz);
        const uint32_t in_group = pid % num_pid_in_group;
        pid_n = first_pid_n + (in_group % group_size_n);
        pid_m = in_group / group_size_n;
    }
}

template <uint32_t GROUP_M = 8u>
__device__ __forceinline__ void gemm_swizzle_cta(
    uint32_t bx, uint32_t by, uint32_t grid_x, uint32_t grid_y,
    uint32_t& pid_m, uint32_t& pid_n
) {
    gemm_swizzle_cta_cfg(bx, by, grid_x, grid_y, GROUP_M, pid_m, pid_n);
}

__device__ __forceinline__ void cp_async_cg_16B(float4* smem_ptr, const float* gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32), "l"(gmem_ptr), "r"(src_bytes));
#else
    *smem_ptr = pred ? *reinterpret_cast<const float4*>(gmem_ptr) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kKeepStages>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kKeepStages));
#endif
}

// K-major [DIM][16] 零 Padding XOR Swizzle：写入 (8 行 x 4 float4) 与读取 (lane_m=0..7 / lane_n=0..3) 均零 Bank 冲突
__device__ __forceinline__ uint32_t swizzle_kmajor_f4(uint32_t row, uint32_t c4) {
    return ((row << 2) + c4) ^ ((row >> 2) & 7u);
}

__device__ __forceinline__ void gemm_fma_8x8_1d(
    float acc[8][8], const float av[8], const float bv[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
    }
}

__device__ __forceinline__ void gemm_fma_8x8(
    float acc[8][8],
    const float4& fa0, const float4& fa1,
    const float4& fb0, const float4& fb1
) {
    const float av[8] = {fa0.x, fa0.y, fa0.z, fa0.w, fa1.x, fa1.y, fa1.z, fa1.w};
    const float bv[8] = {fb0.x, fb0.y, fb0.z, fb0.w, fb1.x, fb1.y, fb1.z, fb1.w};
    gemm_fma_8x8_1d(acc, av, bv);
}

template <uint32_t BM, uint32_t BN, uint32_t BK, uint32_t STAGES,
          bool kTransA, bool kTransB, bool kFusedLinearAdd>
__device__ __forceinline__ void cuda_sgemm_pipe_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* res,
    const float* __restrict__ bias,
    void* C_out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t flags, uint32_t out_bf16
) {
    static_assert(BK == 16u && STAGES == 3u, "cuda_sgemm_pipe_impl expects BK=16, STAGES=3");
    constexpr uint32_t WARPS_M = BM / 64u;
    constexpr uint32_t WARPS_N = BN / 32u;
    constexpr uint32_t THREADS = WARPS_M * WARPS_N * 32u;
    constexpr uint32_t A_VEC4S = (BM * BK) / 4u;
    constexpr uint32_t B_VEC4S = (BN * BK) / 4u;
    constexpr uint32_t A_ITERS = A_VEC4S / THREADS;
    constexpr uint32_t B_ITERS = B_VEC4S / THREADS;

    const uint32_t accumulate = flags & 1u;
    const bool splitk_workspace = ((flags >> 1) & 1u) != 0u && (gridDim.z > 1u);
    const uint32_t swizzle_cfg = flags >> 2;

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_cfg, pid_m, pid_n);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_n = pid_n * BN;
    if (block_m >= M || block_n >= N) return;

    const uint32_t total_kt = (K + BK - 1u) / BK;
    uint32_t kt_start = 0u;
    uint32_t kt_end = total_kt;
    if (gridDim.z > 1u) {
        const uint32_t per_split = (total_kt + gridDim.z - 1u) / gridDim.z;
        kt_start = blockIdx.z * per_split;
        kt_end = min(total_kt, kt_start + per_split);
    }
    if (kt_start >= kt_end && !splitk_workspace) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id / WARPS_N) * 64u;
    const uint32_t warp_n = (warp_id % WARPS_N) * 32u;
    const uint32_t m0 = warp_m + (lane >> 2) * 4u;
    const uint32_t m1 = m0 + 32u;
    const uint32_t n0 = warp_n + (lane & 3u) * 4u;
    const uint32_t n1 = n0 + 16u;

    extern __shared__ __align__(16) float smem_pipe_buf[];
    float4* As4 = reinterpret_cast<float4*>(smem_pipe_buf);
    float4* Bs4 = As4 + STAGES * A_VEC4S;

    const bool vec_a = kTransA
        ? (((M & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u))
        : (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u));
    const bool vec_b = kTransB
        ? (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u))
        : (((N & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u));

    auto issue_stage = [&](uint32_t stage, uint32_t k0) {
        float4* a_dst_base = As4 + stage * A_VEC4S;
        #pragma unroll
        for (uint32_t it = 0u; it < A_ITERS; ++it) {
            const uint32_t idx4 = tid + it * THREADS;
            if constexpr (!kTransA) {
                const uint32_t r = idx4 >> 2;
                const uint32_t c4 = idx4 & 3u;
                const uint32_t gm = block_m + r;
                const uint32_t gk = k0 + c4 * 4u;
                float4* dst = &a_dst_base[swizzle_kmajor_f4(r, c4)];
                if (vec_a) {
                    const bool pred = (gm < M) && (gk < K);
                    cp_async_cg_16B(dst, pred ? (A + size_t(gm) * K + gk) : A, pred);
                } else {
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gm < M) {
                        const size_t base = size_t(gm) * K;
                        v = make_float4(
                            (gk + 0u < K) ? A[base + gk + 0u] : 0.0f,
                            (gk + 1u < K) ? A[base + gk + 1u] : 0.0f,
                            (gk + 2u < K) ? A[base + gk + 2u] : 0.0f,
                            (gk + 3u < K) ? A[base + gk + 3u] : 0.0f);
                    }
                    *dst = v;
                }
            } else {
                constexpr uint32_t M_V4 = BM / 4u;
                const uint32_t kk = idx4 / M_V4;
                const uint32_t m_v4 = idx4 % M_V4;
                const uint32_t gk = k0 + kk;
                const uint32_t gm = block_m + m_v4 * 4u;
                float4* dst = &a_dst_base[idx4];
                if (vec_a) {
                    const bool pred = (gk < K) && (gm < M);
                    cp_async_cg_16B(dst, pred ? (A + size_t(gk) * M + gm) : A, pred);
                } else {
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gk < K) {
                        const size_t base = size_t(gk) * M;
                        v = make_float4(
                            (gm + 0u < M) ? A[base + gm + 0u] : 0.0f,
                            (gm + 1u < M) ? A[base + gm + 1u] : 0.0f,
                            (gm + 2u < M) ? A[base + gm + 2u] : 0.0f,
                            (gm + 3u < M) ? A[base + gm + 3u] : 0.0f);
                    }
                    *dst = v;
                }
            }
        }

        float4* b_dst_base = Bs4 + stage * B_VEC4S;
        #pragma unroll
        for (uint32_t it = 0u; it < B_ITERS; ++it) {
            const uint32_t idx4 = tid + it * THREADS;
            if constexpr (!kTransB) {
                constexpr uint32_t N_V4 = BN / 4u;
                const uint32_t kk = idx4 / N_V4;
                const uint32_t n_v4 = idx4 % N_V4;
                const uint32_t gk = k0 + kk;
                const uint32_t gn = block_n + n_v4 * 4u;
                float4* dst = &b_dst_base[idx4];
                if (vec_b) {
                    const bool pred = (gk < K) && (gn < N);
                    cp_async_cg_16B(dst, pred ? (B + size_t(gk) * N + gn) : B, pred);
                } else {
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gk < K) {
                        const size_t base = size_t(gk) * N;
                        v = make_float4(
                            (gn + 0u < N) ? B[base + gn + 0u] : 0.0f,
                            (gn + 1u < N) ? B[base + gn + 1u] : 0.0f,
                            (gn + 2u < N) ? B[base + gn + 2u] : 0.0f,
                            (gn + 3u < N) ? B[base + gn + 3u] : 0.0f);
                    }
                    *dst = v;
                }
            } else {
                const uint32_t r = idx4 >> 2;
                const uint32_t c4 = idx4 & 3u;
                const uint32_t gn = block_n + r;
                const uint32_t gk = k0 + c4 * 4u;
                float4* dst = &b_dst_base[swizzle_kmajor_f4(r, c4)];
                if (vec_b) {
                    const bool pred = (gn < N) && (gk < K);
                    cp_async_cg_16B(dst, pred ? (B + size_t(gn) * K + gk) : B, pred);
                } else {
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gn < N) {
                        const size_t base = size_t(gn) * K;
                        v = make_float4(
                            (gk + 0u < K) ? B[base + gk + 0u] : 0.0f,
                            (gk + 1u < K) ? B[base + gk + 1u] : 0.0f,
                            (gk + 2u < K) ? B[base + gk + 2u] : 0.0f,
                            (gk + 3u < K) ? B[base + gk + 3u] : 0.0f);
                    }
                    *dst = v;
                }
            }
        }
    };

    auto load_frag_a_pair = [&](uint32_t stage, int k2, float ae[8], float ao[8]) {
        const float4* base_s = As4 + stage * A_VEC4S;
        if constexpr (!kTransA) {
            const uint32_t c4 = uint32_t(k2) >> 1;
            const uint32_t half = uint32_t(k2) & 1u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = (i < 4) ? (m0 + uint32_t(i)) : (m1 + uint32_t(i - 4));
                const float2 v = reinterpret_cast<const float2*>(&base_s[swizzle_kmajor_f4(row, c4)])[half];
                ae[i] = v.x;
                ao[i] = v.y;
            }
        } else {
            constexpr uint32_t M_V4 = BM / 4u;
            const uint32_t kk0 = uint32_t(k2) * 2u;
            const uint32_t kk1 = kk0 + 1u;
            const float4 fa0_e = base_s[kk0 * M_V4 + (m0 >> 2)];
            const float4 fa1_e = base_s[kk0 * M_V4 + (m1 >> 2)];
            const float4 fa0_o = base_s[kk1 * M_V4 + (m0 >> 2)];
            const float4 fa1_o = base_s[kk1 * M_V4 + (m1 >> 2)];
            ae[0] = fa0_e.x; ae[1] = fa0_e.y; ae[2] = fa0_e.z; ae[3] = fa0_e.w;
            ae[4] = fa1_e.x; ae[5] = fa1_e.y; ae[6] = fa1_e.z; ae[7] = fa1_e.w;
            ao[0] = fa0_o.x; ao[1] = fa0_o.y; ao[2] = fa0_o.z; ao[3] = fa0_o.w;
            ao[4] = fa1_o.x; ao[5] = fa1_o.y; ao[6] = fa1_o.z; ao[7] = fa1_o.w;
        }
    };

    auto load_frag_b_pair = [&](uint32_t stage, int k2, float be[8], float bo[8]) {
        const float4* base_s = Bs4 + stage * B_VEC4S;
        if constexpr (!kTransB) {
            constexpr uint32_t N_V4 = BN / 4u;
            const uint32_t kk0 = uint32_t(k2) * 2u;
            const uint32_t kk1 = kk0 + 1u;
            const float4 fb0_e = base_s[kk0 * N_V4 + (n0 >> 2)];
            const float4 fb1_e = base_s[kk0 * N_V4 + (n1 >> 2)];
            const float4 fb0_o = base_s[kk1 * N_V4 + (n0 >> 2)];
            const float4 fb1_o = base_s[kk1 * N_V4 + (n1 >> 2)];
            be[0] = fb0_e.x; be[1] = fb0_e.y; be[2] = fb0_e.z; be[3] = fb0_e.w;
            be[4] = fb1_e.x; be[5] = fb1_e.y; be[6] = fb1_e.z; be[7] = fb1_e.w;
            bo[0] = fb0_o.x; bo[1] = fb0_o.y; bo[2] = fb0_o.z; bo[3] = fb0_o.w;
            bo[4] = fb1_o.x; bo[5] = fb1_o.y; bo[6] = fb1_o.z; bo[7] = fb1_o.w;
        } else {
            const uint32_t c4 = uint32_t(k2) >> 1;
            const uint32_t half = uint32_t(k2) & 1u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t col = (j < 4) ? (n0 + uint32_t(j)) : (n1 + uint32_t(j - 4));
                const float2 v = reinterpret_cast<const float2*>(&base_s[swizzle_kmajor_f4(col, c4)])[half];
                be[j] = v.x;
                bo[j] = v.y;
            }
        }
    };

    float acc[8][8] = {0.0f};

    if (kt_start < kt_end) {
        const uint32_t num_kt = kt_end - kt_start;
        issue_stage(0u, kt_start * BK);
        cp_async_commit();
        if (num_kt > 1u) {
            issue_stage(1u, (kt_start + 1u) * BK);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (uint32_t step = 0u; step < num_kt; ++step) {
            const uint32_t read_stage = step % STAGES;
            const uint32_t prefetch_step = step + 2u;
            if (prefetch_step < num_kt) {
                issue_stage(prefetch_step % STAGES, (kt_start + prefetch_step) * BK);
                cp_async_commit();
            }

            float a_even[8], a_odd[8];
            float b_even[8], b_odd[8];
            load_frag_a_pair(read_stage, 0, a_even, a_odd);
            load_frag_b_pair(read_stage, 0, b_even, b_odd);

            #pragma unroll
            for (int k2 = 0; k2 < int(BK / 2u); ++k2) {
                gemm_fma_8x8_1d(acc, a_even, b_even);

                float next_a_even[8], next_a_odd[8];
                float next_b_even[8], next_b_odd[8];
                if (k2 + 1 < int(BK / 2u)) {
                    load_frag_a_pair(read_stage, k2 + 1, next_a_even, next_a_odd);
                    load_frag_b_pair(read_stage, k2 + 1, next_b_even, next_b_odd);
                }

                gemm_fma_8x8_1d(acc, a_odd, b_odd);

                if (k2 + 1 < int(BK / 2u)) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a_even[i] = next_a_even[i];
                        a_odd[i]  = next_a_odd[i];
                        b_even[i] = next_b_even[i];
                        b_odd[i]  = next_b_odd[i];
                    }
                }
            }

            if (step + 1u < num_kt) {
                if (prefetch_step < num_kt) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();
            }
        }
        cp_async_wait<0>();
    }

    float bias_reg[8] = {0.0f};
    if constexpr (kFusedLinearAdd) {
        if (bias) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t c0 = block_n + n0 + uint32_t(j);
                uint32_t c1 = block_n + n1 + uint32_t(j);
                bias_reg[j]     = (c0 < N) ? __ldg(&bias[c0]) : 0.0f;
                bias_reg[j + 4] = (c1 < N) ? __ldg(&bias[c1]) : 0.0f;
            }
        }
    }

    void* c_ptr = splitk_workspace
        ? static_cast<void*>(static_cast<float*>(C_out) + size_t(blockIdx.z) * M * N)
        : C_out;
    const uint32_t eff_accum = splitk_workspace ? 0u : accumulate;
    const uint32_t eff_bf16  = splitk_workspace ? 0u : out_bf16;
    const bool split_k_atomic = (gridDim.z > 1u) && !splitk_workspace;
    const bool vec_c = !eff_bf16 && !split_k_atomic && ((N & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(c_ptr) & 15u) == 0u) &&
                       (!kFusedLinearAdd || ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u));

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = block_m + ((i < 4) ? (m0 + uint32_t(i)) : (m1 + uint32_t(i - 4)));
        if (row >= M) continue;
        const size_t row_base = size_t(row) * N;

        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t col_base = block_n + ((q == 0) ? n0 : n1);
            const int jb = q * 4;
            if (vec_c && col_base + 4u <= N) {
                float4 v4 = make_float4(acc[i][jb], acc[i][jb + 1], acc[i][jb + 2], acc[i][jb + 3]);
                float* dst = static_cast<float*>(c_ptr) + row_base + col_base;
                if constexpr (kFusedLinearAdd) {
                    float4 r4 = *reinterpret_cast<const float4*>(res + row_base + col_base);
                    v4 = make_float4(
                        v4.x + r4.x + bias_reg[jb],     v4.y + r4.y + bias_reg[jb + 1],
                        v4.z + r4.z + bias_reg[jb + 2], v4.w + r4.w + bias_reg[jb + 3]);
                } else if (eff_accum) {
                    float4 p4 = *reinterpret_cast<const float4*>(dst);
                    v4 = make_float4(v4.x + p4.x, v4.y + p4.y, v4.z + p4.z, v4.w + p4.w);
                }
                *reinterpret_cast<float4*>(dst) = v4;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t col = col_base + uint32_t(j);
                    if (col >= N) continue;
                    const size_t idx = row_base + col;
                    float val = acc[i][jb + j];
                    if constexpr (kFusedLinearAdd) {
                        static_cast<float*>(c_ptr)[idx] = val + res[idx] + bias_reg[jb + j];
                    } else if (split_k_atomic) {
                        atomicAdd(static_cast<float*>(c_ptr) + idx, val);
                    } else if (eff_bf16) {
                        uint16_t* dst = static_cast<uint16_t*>(c_ptr);
                        if (eff_accum) val += bf16_to_float(dst[idx]);
                        dst[idx] = float_to_bf16_rne(val);
                    } else {
                        float* dst = static_cast<float*>(c_ptr);
                        dst[idx] = eff_accum ? (dst[idx] + val) : val;
                    }
                }
            }
        }
    }
}

template <bool kTransA, bool kTransB, bool kFusedLinearAdd>
__device__ __forceinline__ void cuda_sgemm_64x64x8_impl(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* res,
    const float* __restrict__ bias,
    void* C_out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t accumulate, uint32_t out_bf16
) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 8u;
    constexpr uint32_t PAD = 4u; // 68 stride: (4*68)%32=16 零 Bank 冲突

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta<8u>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, pid_m, pid_n);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_n = pid_n * BN;
    if (block_m >= M || block_n >= N) return;

    const uint32_t total_kt = (K + BK - 1u) / BK;
    uint32_t kt_start = 0u;
    uint32_t kt_end = total_kt;
    if (gridDim.z > 1u) {
        const uint32_t per_split = (total_kt + gridDim.z - 1u) / gridDim.z;
        kt_start = blockIdx.z * per_split;
        kt_end = min(total_kt, kt_start + per_split);
    }
    if (kt_start >= kt_end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp_id >> 2) * 32u + (lane >> 2) * 4u;
    const uint32_t n0 = (warp_id & 3u) * 16u + (lane & 3u) * 4u;

    __shared__ alignas(16) float As[2][BK][BM + PAD];
    __shared__ alignas(16) float Bs[2][BK][BN + PAD];

    const bool vec_a = kTransA
        ? (((M & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u))
        : (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u));
    const bool vec_b = kTransB
        ? (((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u))
        : (((N & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u));

    auto load_ab = [&](uint32_t k0) -> float4 {
        if (tid < 128u) {
            if constexpr (!kTransA) {
                const uint32_t r = tid >> 1;
                const uint32_t c = (tid & 1u) * 4u;
                const uint32_t gm = block_m + r;
                const uint32_t gk = k0 + c;
                if (gm >= M) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t base = size_t(gm) * K;
                if (vec_a && gk + 4u <= K) return *reinterpret_cast<const float4*>(A + base + gk);
                return make_float4(
                    (gk + 0u < K) ? A[base + gk + 0u] : 0.0f,
                    (gk + 1u < K) ? A[base + gk + 1u] : 0.0f,
                    (gk + 2u < K) ? A[base + gk + 2u] : 0.0f,
                    (gk + 3u < K) ? A[base + gk + 3u] : 0.0f);
            } else {
                const uint32_t r = tid >> 4;
                const uint32_t c = (tid & 15u) * 4u;
                const uint32_t gk = k0 + r;
                const uint32_t gm = block_m + c;
                if (gk >= K) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t base = size_t(gk) * M;
                if (vec_a && gm + 4u <= M) return *reinterpret_cast<const float4*>(A + base + gm);
                return make_float4(
                    (gm + 0u < M) ? A[base + gm + 0u] : 0.0f,
                    (gm + 1u < M) ? A[base + gm + 1u] : 0.0f,
                    (gm + 2u < M) ? A[base + gm + 2u] : 0.0f,
                    (gm + 3u < M) ? A[base + gm + 3u] : 0.0f);
            }
        } else {
            const uint32_t ltid = tid - 128u;
            if constexpr (!kTransB) {
                const uint32_t r = ltid >> 4;
                const uint32_t c = (ltid & 15u) * 4u;
                const uint32_t gk = k0 + r;
                const uint32_t gn = block_n + c;
                if (gk >= K) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t base = size_t(gk) * N;
                if (vec_b && gn + 4u <= N) return *reinterpret_cast<const float4*>(B + base + gn);
                return make_float4(
                    (gn + 0u < N) ? B[base + gn + 0u] : 0.0f,
                    (gn + 1u < N) ? B[base + gn + 1u] : 0.0f,
                    (gn + 2u < N) ? B[base + gn + 2u] : 0.0f,
                    (gn + 3u < N) ? B[base + gn + 3u] : 0.0f);
            } else {
                const uint32_t r = ltid >> 1;
                const uint32_t c = (ltid & 1u) * 4u;
                const uint32_t gn = block_n + r;
                const uint32_t gk = k0 + c;
                if (gn >= N) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const size_t base = size_t(gn) * K;
                if (vec_b && gk + 4u <= K) return *reinterpret_cast<const float4*>(B + base + gk);
                return make_float4(
                    (gk + 0u < K) ? B[base + gk + 0u] : 0.0f,
                    (gk + 1u < K) ? B[base + gk + 1u] : 0.0f,
                    (gk + 2u < K) ? B[base + gk + 2u] : 0.0f,
                    (gk + 3u < K) ? B[base + gk + 3u] : 0.0f);
            }
        }
    };

    auto store_ab = [&](uint32_t stage, const float4& v) {
        if (tid < 128u) {
            if constexpr (!kTransA) {
                const uint32_t r = tid >> 1;
                const uint32_t c = (tid & 1u) * 4u;
                As[stage][c + 0u][r] = v.x;
                As[stage][c + 1u][r] = v.y;
                As[stage][c + 2u][r] = v.z;
                As[stage][c + 3u][r] = v.w;
            } else {
                *reinterpret_cast<float4*>(&As[stage][tid >> 4][(tid & 15u) * 4u]) = v;
            }
        } else {
            const uint32_t ltid = tid - 128u;
            if constexpr (!kTransB) {
                *reinterpret_cast<float4*>(&Bs[stage][ltid >> 4][(ltid & 15u) * 4u]) = v;
            } else {
                const uint32_t r = ltid >> 1;
                const uint32_t c = (ltid & 1u) * 4u;
                Bs[stage][c + 0u][r] = v.x;
                Bs[stage][c + 1u][r] = v.y;
                Bs[stage][c + 2u][r] = v.z;
                Bs[stage][c + 3u][r] = v.w;
            }
        }
    };

    float acc[4][4] = {0.0f};
    float4 ldg_v = load_ab(kt_start * BK);
    store_ab(0u, ldg_v);
    __syncthreads();

    uint32_t read_stage = 0u;
    for (uint32_t kt = kt_start; kt < kt_end; ++kt) {
        const uint32_t next_kt = kt + 1u;
        if (next_kt < kt_end) {
            ldg_v = load_ab(next_kt * BK);
        }

        float4 fa[2], fb[2];
        fa[0] = *reinterpret_cast<const float4*>(&As[read_stage][0][m0]);
        fb[0] = *reinterpret_cast<const float4*>(&Bs[read_stage][0][n0]);

        #pragma unroll
        for (int kk = 0; kk < int(BK); ++kk) {
            if (kk + 1 < int(BK)) {
                const int rn = (kk + 1) & 1;
                fa[rn] = *reinterpret_cast<const float4*>(&As[read_stage][kk + 1][m0]);
                fb[rn] = *reinterpret_cast<const float4*>(&Bs[read_stage][kk + 1][n0]);
            }
            const int rc = kk & 1;
            const float av[4] = {fa[rc].x, fa[rc].y, fa[rc].z, fa[rc].w};
            const float bv[4] = {fb[rc].x, fb[rc].y, fb[rc].z, fb[rc].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if (next_kt < kt_end) {
            const uint32_t write_stage = read_stage ^ 1u;
            store_ab(write_stage, ldg_v);
            __syncthreads();
            read_stage = write_stage;
        }
    }

    float bias_reg[4] = {0.0f};
    if constexpr (kFusedLinearAdd) {
        if (bias) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t col = block_n + n0 + uint32_t(j);
                bias_reg[j] = (col < N) ? __ldg(&bias[col]) : 0.0f;
            }
        }
    }

    const bool split_k_atomic = (gridDim.z > 1u);
    const bool vec_c = !out_bf16 && !split_k_atomic && ((N & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(C_out) & 15u) == 0u) &&
                       (!kFusedLinearAdd || ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u));

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t row = block_m + m0 + uint32_t(i);
        if (row >= M) continue;
        const size_t row_base = size_t(row) * N;
        const uint32_t col_base = block_n + n0;

        if (vec_c && col_base + 4u <= N) {
            float4 v4 = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            float* dst = static_cast<float*>(C_out) + row_base + col_base;
            if constexpr (kFusedLinearAdd) {
                float4 r4 = *reinterpret_cast<const float4*>(res + row_base + col_base);
                v4 = make_float4(
                    v4.x + r4.x + bias_reg[0], v4.y + r4.y + bias_reg[1],
                    v4.z + r4.z + bias_reg[2], v4.w + r4.w + bias_reg[3]);
            } else if (accumulate) {
                float4 p4 = *reinterpret_cast<const float4*>(dst);
                v4 = make_float4(v4.x + p4.x, v4.y + p4.y, v4.z + p4.z, v4.w + p4.w);
            }
            *reinterpret_cast<float4*>(dst) = v4;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t col = col_base + uint32_t(j);
                if (col >= N) continue;
                const size_t idx = row_base + col;
                float val = acc[i][j];
                if constexpr (kFusedLinearAdd) {
                    static_cast<float*>(C_out)[idx] = val + res[idx] + bias_reg[j];
                } else if (split_k_atomic) {
                    atomicAdd(static_cast<float*>(C_out) + idx, val);
                } else if (out_bf16) {
                    uint16_t* dst = static_cast<uint16_t*>(C_out);
                    if (accumulate) val += bf16_to_float(dst[idx]);
                    dst[idx] = float_to_bf16_rne(val);
                } else {
                    float* dst = static_cast<float*>(C_out);
                    dst[idx] = accumulate ? (dst[idx] + val) : val;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256) void cuda_sgemm_nn_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, 3u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(256) void cuda_sgemm_nt_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, 3u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(256) void cuda_sgemm_tn_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, 3u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_nn_128x64_kernel( // <--- 新增：补齐缺失的 3 个 128x64 内核
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, 3u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_nt_128x64_kernel( // <--- 新增
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, 3u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_tn_128x64_kernel( // <--- 新增
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, 3u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_nn_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, 3u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_nt_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, 3u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(128, 2) void cuda_sgemm_tn_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, 3u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
}

__global__ __launch_bounds__(256, 3) void cuda_sgemm_nn_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate
) {
    cuda_sgemm_64x64x8_impl<false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, accumulate, 0u);
}

__global__ __launch_bounds__(256, 3) void cuda_sgemm_nt_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate
) {
    cuda_sgemm_64x64x8_impl<false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, accumulate, 0u);
}

__global__ __launch_bounds__(256, 3) void cuda_sgemm_tn_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t accumulate, uint32_t out_bf16
) {
    cuda_sgemm_64x64x8_impl<true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, accumulate, out_bf16);
}