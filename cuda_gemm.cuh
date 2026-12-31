#pragma once
#include <cstdint>
#include <cuda_fp16.h>

#if defined(__CUDACC__) && (__CUDACC_VER_MAJOR__ >= 12 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp8.h>
#endif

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

__device__ __forceinline__ void cp_async_cg_16B_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
#else
    *reinterpret_cast<float4*>(smem_ptr) = pred
        ? *reinterpret_cast<const float4*>(gmem_ptr)
        : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ float4 ldg_cg_float4(const float* ptr) {
#if __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const float4*>(ptr));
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

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t expected) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(expected) : "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("{\n\t .reg .b64 st;\n\t mbarrier.arrive.shared.b64 st, [%0];\n\t }\n" :: "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t phase) {
#if __CUDA_ARCH__ >= 900
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t done = 0u;
    while (!done) {
        asm volatile(
            "{\n\t .reg .pred p;\n\t"
            "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n\t"
            "selp.b32 %0, 1, 0, p;\n\t }\n"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    }
#elif __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t done = 0u;
    while (!done) {
        asm volatile(
            "{\n\t .reg .pred p;\n\t"
            "mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\t"
            "selp.b32 %0, 1, 0, p;\n\t }\n"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
        if (!done) __nanosleep(32u);
    }
#endif
}

// MN-major [BK][DIM_VEC] 与 K-major [DIM][4] 零 Padding 零 Bank 冲突映射
__device__ __forceinline__ uint32_t swz_mnmajor_f4(uint32_t k_loc, uint32_t vec_idx, uint32_t dim_vec) {
    return k_loc * dim_vec + (vec_idx ^ (k_loc & 7u));
}

__device__ __forceinline__ uint32_t swz_kmajor_f4(uint32_t idx, uint32_t c4) {
    return ((idx << 2) ^ ((idx >> 2) & 4u)) | (c4 ^ (((idx >> 1) ^ (idx >> 2)) & 3u));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void tc_ldmatrix_x4_addr(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tc_ldmatrix_x4_trans_addr(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void tc_sts_v2(uint32_t addr, const uint2& v) {
    asm volatile(
        "st.shared.v2.b32 [%0], {%1, %2};\n"
        :: "r"(addr), "r"(v.x), "r"(v.y) : "memory"
    );
}

__device__ __forceinline__ void tc_ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    tc_ldmatrix_x4_addr(r, static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)));
}

__device__ __forceinline__ void tc_ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    tc_ldmatrix_x4_trans_addr(r, static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)));
}

__device__ __forceinline__ void tc_mma_m16n8k8(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

template <bool IS_BF16>
__device__ __forceinline__ void tc_mma_m16n8k8_t(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) 
{
    if constexpr (IS_BF16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(b0)
        );
#else
        (void)d; (void)a0; (void)a1; (void)b0;
#endif
    } else {
        tc_mma_m16n8k8(d, a0, a1, b0);
    }
}

__device__ __forceinline__ void cp_async_cg_16B(uint32_t smem_u32, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32), "l"(gmem_ptr) : "memory");
#else
    (void)smem_u32; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void tc_mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t tc_pack_e4m3x4(const float4& v, float inv_s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
    return (lo & 0xffffu) | (hi << 16);
#else
    (void)v; (void)inv_s;
    return 0u;
#endif
}

__device__ __forceinline__ void tc_mma_m16n8k32_e4m3(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t tc_f4_amax_bits(const float4& v) {
    uint32_t m0 = max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu);
    uint32_t m1 = max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu);
    return max(m0, m1);
}

__device__ __forceinline__ int tc_exp_shift(uint32_t max_bits) {
    const uint32_t exp_u = max_bits >> 23;
    if (exp_u == 0u || exp_u == 255u) return 0;
    const int s = 141 - static_cast<int>(exp_u);
    return s < -60 ? -60 : (s > 60 ? 60 : s);
}

__device__ __forceinline__ uint2 tc_pack_half4(const float4& v, float s) {
    const __half2 h0 = __floats2half2_rn(v.x * s, v.y * s);
    const __half2 h1 = __floats2half2_rn(v.z * s, v.w * s);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ int tc_exp_shift_hr(uint32_t max_bits) {
    const int s = 136 - static_cast<int>(max_bits >> 23);
    return s < -60 ? -60 : (s > 60 ? 60 : s);
}

__device__ __forceinline__ void tc_decode_scale_thresh(int s, float& scale, uint32_t& thresh) {
    scale  = (s == 127 || s < -60) ? 0.0f : __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
    thresh = (s == 127) ? 0x007fffffu : ((s <= -60) ? 0xffffffffu : (static_cast<uint32_t>(142 - s) << 23));
}

template <uint32_t NUM_WARPS>
__device__ __forceinline__ float tc_update_scale_state(
    uint32_t& state, uint32_t ua, uint32_t ub, uint32_t* s_max_u,
    uint32_t warp_id, uint32_t lane_id
) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        ua = max(ua, __shfl_xor_sync(0xffffffffu, ua, mask));
        ub = max(ub, __shfl_xor_sync(0xffffffffu, ub, mask));
    }
    if (lane_id == 0u) {
        s_max_u[warp_id]             = ua;
        s_max_u[NUM_WARPS + warp_id] = ub;
    }
    __syncthreads();

    uint32_t max_a = s_max_u[0], max_b = s_max_u[NUM_WARPS];
    #pragma unroll
    for (uint32_t w = 1u; w < NUM_WARPS; ++w) {
        max_a = max(max_a, s_max_u[w]);
        max_b = max(max_b, s_max_u[NUM_WARPS + w]);
    }

    int sa        = static_cast<int>(static_cast<int8_t>(state & 0xffu));
    int sb        = static_cast<int>(static_cast<int8_t>((state >> 8) & 0xffu));
    int cur_shift = static_cast<int>(static_cast<int16_t>(state >> 16));

    float dummy_s;
    uint32_t thresh_a, thresh_b;
    tc_decode_scale_thresh(sa, dummy_s, thresh_a);
    tc_decode_scale_thresh(sb, dummy_s, thresh_b);
    (void)dummy_s;

    const uint32_t exp_a = max_a >> 23;
    const uint32_t exp_b = max_b >> 23;
    if (max_a > thresh_a) sa = (exp_a == 255u) ? -61 : tc_exp_shift_hr(max_a);
    if (max_b > thresh_b) sb = (exp_b == 255u) ? -61 : tc_exp_shift_hr(max_b);

    float rescale = 1.0f;
    if (sa != 127 && sb != 127 && sa >= -60 && sb >= -60) {
        const int new_cs = sa + sb;
        if (cur_shift != 32767 && new_cs != cur_shift) {
            const int diff = new_cs - cur_shift;
            rescale = (diff <= -126) ? 0.0f : __uint_as_float(static_cast<uint32_t>(127 + diff) << 23);
        }
        cur_shift = new_cs;
    }

    state = static_cast<uint32_t>(static_cast<uint8_t>(sa))
          | (static_cast<uint32_t>(static_cast<uint8_t>(sb)) << 8)
          | (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(cur_shift))) << 16);
    return rescale;
}

template <uint32_t NUM_WARPS>
__device__ __forceinline__ void tc_recalibrate_state(
    uint32_t& state, float (&acc)[4][4][4],
    uint32_t ua, uint32_t ub, uint32_t* s_max_u,
    uint32_t warp_id, uint32_t lane_id
) {
    const float rescale = tc_update_scale_state<NUM_WARPS>(state, ua, ub, s_max_u, warp_id, lane_id);
    if (rescale != 1.0f) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mi][nj][r] *= rescale;
    }
}

template <uint32_t BM, uint32_t BN, bool A_TRANS, bool B_TRANS>
struct TcSm75Ops {
    static constexpr uint32_t BK_TC       = 16u;
    static constexpr uint32_t WARPS_M_TC  = BM / 64u;
    static constexpr uint32_t WARPS_N_TC  = BN / 32u;
    static constexpr uint32_t MATH_WARPS  = WARPS_M_TC * WARPS_N_TC;
    static constexpr uint32_t MATH_THREADS = MATH_WARPS * 32u;
    static constexpr uint32_t BM_VEC      = BM / 4u;
    static constexpr uint32_t BN_VEC      = BN / 4u;
    static constexpr uint32_t A_LDG       = (BM * BK_TC / 4u) / MATH_THREADS;
    static constexpr uint32_t B_LDG       = (BN * BK_TC / 4u) / MATH_THREADS;
    static constexpr uint32_t AS_STRIDE   = A_TRANS ? (BM + 8u) : 24u;
    static constexpr uint32_t BS_STRIDE   = B_TRANS ? 24u : (BN + 8u);
    static constexpr uint32_t STAGE_A_U16 = A_TRANS ? (BK_TC * AS_STRIDE) : (BM * AS_STRIDE);
    static constexpr uint32_t STAGE_B_U16 = B_TRANS ? (BN * BS_STRIDE) : (BK_TC * BS_STRIDE);
    static constexpr uint32_t A_STS_STEP  = 2u * (A_TRANS ? ((MATH_THREADS / BM_VEC) * AS_STRIDE) : ((MATH_THREADS >> 2) * AS_STRIDE));
    static constexpr uint32_t B_STS_STEP  = 2u * (B_TRANS ? ((MATH_THREADS >> 2) * BS_STRIDE) : ((MATH_THREADS / BN_VEC) * BS_STRIDE));

    static __device__ __forceinline__ void write_ab_smem(
        uint32_t ws, uint32_t a_sts_base, uint32_t b_sts_base,
        const float4 (&ldg_a)[A_LDG], const float4 (&ldg_b)[B_LDG],
        float scale_a, float scale_b
    ) {
        const uint32_t as_w = a_sts_base + ws * (2u * STAGE_A_U16);
        const uint32_t bs_w = b_sts_base + ws * (2u * STAGE_B_U16);
        #pragma unroll
        for (uint32_t it = 0u; it < A_LDG; ++it)
            tc_sts_v2(as_w + it * A_STS_STEP, tc_pack_half4(ldg_a[it], scale_a));
        #pragma unroll
        for (uint32_t it = 0u; it < B_LDG; ++it)
            tc_sts_v2(bs_w + it * B_STS_STEP, tc_pack_half4(ldg_b[it], scale_b));
    }

    static __device__ __forceinline__ void pack_and_store_smem(
        uint32_t ws, bool is_init, uint32_t a_sts_base, uint32_t b_sts_base,
        const float4 (&ldg_a)[A_LDG], const float4 (&ldg_b)[B_LDG],
        uint32_t& scale_state, float (&acc)[4][4][4], uint32_t* s_max_u
    ) {
        uint32_t ua = 0u, ub = 0u;
        #pragma unroll
        for (uint32_t it = 0u; it < A_LDG; ++it) ua = max(ua, tc_f4_amax_bits(ldg_a[it]));
        #pragma unroll
        for (uint32_t it = 0u; it < B_LDG; ++it) ub = max(ub, tc_f4_amax_bits(ldg_b[it]));

        float scale_a, scale_b;
        uint32_t thresh_a, thresh_b;
        if (is_init) {
            (void)tc_update_scale_state<MATH_WARPS>(
                scale_state, ua, ub, s_max_u, threadIdx.x >> 5, threadIdx.x & 31u);
            tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>(scale_state & 0xffu)), scale_a, thresh_a);
            tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>((scale_state >> 8) & 0xffu)), scale_b, thresh_b);
            write_ab_smem(ws, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_a, scale_b);
            __syncthreads();
        } else {
            tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>(scale_state & 0xffu)), scale_a, thresh_a);
            tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>((scale_state >> 8) & 0xffu)), scale_b, thresh_b);
            write_ab_smem(ws, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_a, scale_b);
            if (__syncthreads_or((ua > thresh_a) || (ub > thresh_b))) {
                tc_recalibrate_state<MATH_WARPS>(
                    scale_state, acc, ua, ub, s_max_u, threadIdx.x >> 5, threadIdx.x & 31u);
                tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>(scale_state & 0xffu)), scale_a, thresh_a);
                tc_decode_scale_thresh(static_cast<int>(static_cast<int8_t>((scale_state >> 8) & 0xffu)), scale_b, thresh_b);
                write_ab_smem(ws, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_a, scale_b);
                __syncthreads();
            }
        }
    }

    static __device__ __forceinline__ void load_frag_b(uint32_t bs_r, uint32_t ks, uint32_t (&fb)[4]) {
        constexpr uint32_t B_KS_BYTES = 2u * (B_TRANS ? 8u : (8u * BS_STRIDE));
        if constexpr (B_TRANS) tc_ldmatrix_x4_addr(fb, bs_r + ks * B_KS_BYTES);
        else                   tc_ldmatrix_x4_trans_addr(fb, bs_r + ks * B_KS_BYTES);
    }

    static __device__ __forceinline__ void load_frag_a(uint32_t as_r, uint32_t mp, uint32_t ks, uint32_t (&fa)[4]) {
        constexpr uint32_t A_MP_BYTES = 2u * (A_TRANS ? 32u : (32u * AS_STRIDE));
        constexpr uint32_t A_KS_BYTES = 2u * (A_TRANS ? (8u * AS_STRIDE) : 8u);
        if constexpr (!A_TRANS) tc_ldmatrix_x4_addr(fa, as_r + mp * A_MP_BYTES + ks * A_KS_BYTES);
        else                    tc_ldmatrix_x4_trans_addr(fa, as_r + mp * A_MP_BYTES + ks * A_KS_BYTES);
    }

    static __device__ __forceinline__ void compute_stage(
        uint32_t rs, uint32_t a_lds_base, uint32_t b_lds_base, float (&acc)[4][4][4]
    ) {
        const uint32_t as_r = a_lds_base + rs * (2u * STAGE_A_U16);
        const uint32_t bs_r = b_lds_base + rs * (2u * STAGE_B_U16);

        uint32_t fb0[4], fb1[4], fa[4];
        load_frag_b(bs_r, 0u, fb0);
        load_frag_a(as_r, 0u, 0u, fa);
        load_frag_b(bs_r, 1u, fb1);
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                tc_mma_m16n8k8(acc[ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb0[nj]);

        load_frag_a(as_r, 1u, 0u, fa);
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                tc_mma_m16n8k8(acc[2 + ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb0[nj]);

        load_frag_a(as_r, 0u, 1u, fa);
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                tc_mma_m16n8k8(acc[ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb1[nj]);

        load_frag_a(as_r, 1u, 1u, fa);
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj)
                tc_mma_m16n8k8(acc[2 + ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb1[nj]);
    }

    static __device__ __forceinline__ void fetch_next_ab(
        const float*& a_ptr, const float*& b_ptr,
        uint32_t M, uint32_t N, uint32_t K,
        float4 (&ldg_a)[A_LDG], float4 (&ldg_b)[B_LDG]
    ) {
        if constexpr (A_TRANS) {
            #pragma unroll
            for (uint32_t it = 0u; it < A_LDG; ++it) {
                ldg_a[it] = __ldg(reinterpret_cast<const float4*>(a_ptr));
                a_ptr += size_t(MATH_THREADS / BM_VEC) * M;
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < A_LDG; ++it)
                ldg_a[it] = __ldg(reinterpret_cast<const float4*>(a_ptr + size_t(it * (MATH_THREADS >> 2)) * K));
            a_ptr += BK_TC;
        }
        if constexpr (!B_TRANS) {
            #pragma unroll
            for (uint32_t it = 0u; it < B_LDG; ++it) {
                ldg_b[it] = __ldg(reinterpret_cast<const float4*>(b_ptr));
                b_ptr += size_t(MATH_THREADS / BN_VEC) * N;
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < B_LDG; ++it)
                ldg_b[it] = __ldg(reinterpret_cast<const float4*>(b_ptr + size_t(it * (MATH_THREADS >> 2)) * K));
            b_ptr += BK_TC;
        }
    }

    static __device__ __forceinline__ void load_ab_slow(
        uint32_t kt, uint32_t k_end, uint32_t block_m, uint32_t block_n,
        const float* __restrict__ A, const float* __restrict__ B,
        uint32_t M, uint32_t N, uint32_t K, bool a_vec_ok, bool b_vec_ok,
        float4 (&ldg_a)[A_LDG], float4 (&ldg_b)[B_LDG]
    ) {
        const uint32_t t = threadIdx.x;
        #pragma unroll
        for (uint32_t it = 0u; it < A_LDG; ++it) {
            const uint32_t lin = t + it * MATH_THREADS;
            if constexpr (A_TRANS) {
                const uint32_t gk = kt + lin / BM_VEC, gm = block_m + (lin % BM_VEC) * 4u;
                const size_t base = size_t(gk) * M + gm;
                ldg_a[it] = (gk < k_end)
                    ? ((a_vec_ok && gm + 4u <= M)
                        ? __ldg(reinterpret_cast<const float4*>(A + base))
                        : make_float4(
                            (gm + 0u < M) ? A[base + 0u] : 0.f,
                            (gm + 1u < M) ? A[base + 1u] : 0.f,
                            (gm + 2u < M) ? A[base + 2u] : 0.f,
                            (gm + 3u < M) ? A[base + 3u] : 0.f))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                const uint32_t gm = block_m + (lin >> 2), gk = kt + ((lin & 3u) << 2);
                const size_t base = size_t(gm) * K + gk;
                ldg_a[it] = (gm < M)
                    ? ((a_vec_ok && gk + 4u <= k_end)
                        ? __ldg(reinterpret_cast<const float4*>(A + base))
                        : make_float4(
                            (gk + 0u < k_end) ? A[base + 0u] : 0.f,
                            (gk + 1u < k_end) ? A[base + 1u] : 0.f,
                            (gk + 2u < k_end) ? A[base + 2u] : 0.f,
                            (gk + 3u < k_end) ? A[base + 3u] : 0.f))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        #pragma unroll
        for (uint32_t it = 0u; it < B_LDG; ++it) {
            const uint32_t lin = t + it * MATH_THREADS;
            if constexpr (!B_TRANS) {
                const uint32_t gk = kt + lin / BN_VEC, gn = block_n + (lin % BN_VEC) * 4u;
                const size_t base = size_t(gk) * N + gn;
                ldg_b[it] = (gk < k_end)
                    ? ((b_vec_ok && gn + 4u <= N)
                        ? __ldg(reinterpret_cast<const float4*>(B + base))
                        : make_float4(
                            (gn + 0u < N) ? B[base + 0u] : 0.f,
                            (gn + 1u < N) ? B[base + 1u] : 0.f,
                            (gn + 2u < N) ? B[base + 2u] : 0.f,
                            (gn + 3u < N) ? B[base + 3u] : 0.f))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                const uint32_t gn = block_n + (lin >> 2), gk = kt + ((lin & 3u) << 2);
                const size_t base = size_t(gn) * K + gk;
                ldg_b[it] = (gn < N)
                    ? ((b_vec_ok && gk + 4u <= k_end)
                        ? __ldg(reinterpret_cast<const float4*>(B + base))
                        : make_float4(
                            (gk + 0u < k_end) ? B[base + 0u] : 0.f,
                            (gk + 1u < k_end) ? B[base + 1u] : 0.f,
                            (gk + 2u < k_end) ? B[base + 2u] : 0.f,
                            (gk + 3u < k_end) ? B[base + 3u] : 0.f))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }
};

template <uint32_t BM, uint32_t BN, bool A_TRANS, bool B_TRANS, bool FUSED_ADD>
__device__ __forceinline__ void cuda_tc_fp16_sm75_impl(
    const float* __restrict__ A, const float* __restrict__ B,
    const float* res, const float* __restrict__ bias,
    void* C_out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    constexpr uint32_t BK_TC          = 16u;
    constexpr uint32_t WARPS_M_TC     = BM / 64u;
    constexpr uint32_t WARPS_N_TC     = BN / 32u;
    constexpr uint32_t MATH_WARPS     = WARPS_M_TC * WARPS_N_TC;
    constexpr uint32_t MATH_THREADS   = MATH_WARPS * 32u;
    constexpr uint32_t BM_VEC         = BM / 4u;
    constexpr uint32_t BN_VEC         = BN / 4u;
    constexpr uint32_t A_LDG          = (BM * BK_TC / 4u) / MATH_THREADS;
    constexpr uint32_t B_LDG          = (BN * BK_TC / 4u) / MATH_THREADS;
    constexpr uint32_t AS_STRIDE      = A_TRANS ? (BM + 8u) : 24u;
    constexpr uint32_t BS_STRIDE      = B_TRANS ? 24u : (BN + 8u);
    constexpr uint32_t STAGE_A_U16    = A_TRANS ? (BK_TC * AS_STRIDE) : (BM * AS_STRIDE);
    constexpr uint32_t STAGE_B_U16    = B_TRANS ? (BN * BS_STRIDE) : (BK_TC * BS_STRIDE);
    constexpr uint32_t SMAX_OFF_BYTES = 4u * (STAGE_A_U16 + STAGE_B_U16);

    if (threadIdx.x >= MATH_THREADS) return;
    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];

    float acc[4][4][4]   = {0.f};
    uint32_t scale_state = 0x7fff7f7fu;

    {
        const uint32_t tid = threadIdx.x;
        uint32_t pid_m, pid_n;
        gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, flags >> 2, pid_m, pid_n);
        const uint32_t block_m      = pid_m * BM;
        const uint32_t block_n      = pid_n * BN;
        const uint32_t total_kt     = (K + BK_TC - 1u) / BK_TC;
        const uint32_t kt_per_split = (total_kt + gridDim.z - 1u) / gridDim.z;
        const uint32_t k_start      = blockIdx.z * kt_per_split * BK_TC;
        const uint32_t k_end        = min(K, k_start + kt_per_split * BK_TC);
        if (block_m >= M || block_n >= N || k_start >= k_end) return;

        const uint32_t smem_u32    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_bytes_raw));
        const uint32_t warp_id     = tid >> 5;
        const uint32_t lane_id     = tid & 31u;
        const uint32_t warp_m_base = (warp_id / WARPS_N_TC) * 64u;
        const uint32_t warp_n_base = (warp_id % WARPS_N_TC) * 32u;

        const uint32_t a_sts_base = smem_u32 + 2u * (A_TRANS
            ? ((tid / BM_VEC) * AS_STRIDE + (tid % BM_VEC) * 4u)
            : ((tid >> 2) * AS_STRIDE + ((tid & 3u) << 2)));
        const uint32_t b_sts_base = smem_u32 + 2u * (2u * STAGE_A_U16 + (B_TRANS
            ? ((tid >> 2) * BS_STRIDE + ((tid & 3u) << 2))
            : ((tid / BN_VEC) * BS_STRIDE + (tid % BN_VEC) * 4u)));
        const uint32_t a_lds_base = smem_u32 + 2u * (A_TRANS
            ? ((lane_id & 7u) * AS_STRIDE + warp_m_base + (lane_id & 24u))
            : ((warp_m_base + lane_id) * AS_STRIDE));
        const uint32_t b_lds_base = smem_u32 + 2u * (2u * STAGE_A_U16 + (B_TRANS
            ? ((warp_n_base + lane_id) * BS_STRIDE)
            : ((lane_id & 7u) * BS_STRIDE + warp_n_base + (lane_id & 24u))));

        const bool a_vec_ok  = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && (((A_TRANS ? M : K) & 3u) == 0u);
        const bool b_vec_ok  = ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) && (((B_TRANS ? K : N) & 3u) == 0u);
        const bool full_tile = a_vec_ok && b_vec_ok && (block_m + BM <= M) && (block_n + BN <= N) && (((k_end - k_start) & 15u) == 0u);

        float4 ldg_a[A_LDG], ldg_b[B_LDG];
        using Ops = TcSm75Ops<BM, BN, A_TRANS, B_TRANS>;
        uint32_t* const s_max_u = reinterpret_cast<uint32_t*>(smem_bytes_raw + SMAX_OFF_BYTES);

        if (full_tile) {
            const float* a_ptr = A_TRANS
                ? (A + size_t(k_start + tid / BM_VEC) * M + block_m + (tid % BM_VEC) * 4u)
                : (A + size_t(block_m + (tid >> 2)) * K + k_start + ((tid & 3u) << 2));
            const float* b_ptr = (!B_TRANS)
                ? (B + size_t(k_start + tid / BN_VEC) * N + block_n + (tid % BN_VEC) * 4u)
                : (B + size_t(block_n + (tid >> 2)) * K + k_start + ((tid & 3u) << 2));

            uint32_t rem = (k_end - k_start) >> 4;
            Ops::fetch_next_ab(a_ptr, b_ptr, M, N, K, ldg_a, ldg_b);
            Ops::pack_and_store_smem(0u, true, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_state, acc, s_max_u);

            uint32_t stg = 0u;
            for (; rem > 0u; --rem) {
                const bool has_next = (rem > 1u);
                if (has_next) Ops::fetch_next_ab(a_ptr, b_ptr, M, N, K, ldg_a, ldg_b);
                Ops::compute_stage(stg, a_lds_base, b_lds_base, acc);
                if (has_next) {
                    stg ^= 1u;
                    Ops::pack_and_store_smem(stg, false, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_state, acc, s_max_u);
                }
            }
        } else {
            Ops::load_ab_slow(k_start, k_end, block_m, block_n, A, B, M, N, K, a_vec_ok, b_vec_ok, ldg_a, ldg_b);
            Ops::pack_and_store_smem(0u, true, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_state, acc, s_max_u);

            uint32_t stg = 0u;
            for (uint32_t kt = k_start; kt < k_end; kt += BK_TC) {
                const uint32_t next_kt = kt + BK_TC;
                const bool has_next = (next_kt < k_end);
                if (has_next) Ops::load_ab_slow(next_kt, k_end, block_m, block_n, A, B, M, N, K, a_vec_ok, b_vec_ok, ldg_a, ldg_b);
                Ops::compute_stage(stg, a_lds_base, b_lds_base, acc);
                if (has_next) {
                    stg ^= 1u;
                    Ops::pack_and_store_smem(stg, false, a_sts_base, b_sts_base, ldg_a, ldg_b, scale_state, acc, s_max_u);
                }
            }
        }
    }

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, flags >> 2, pid_m, pid_n);
    const uint32_t block_m     = pid_m * BM;
    const uint32_t block_n     = pid_n * BN;
    const uint32_t tid_epi     = threadIdx.x;
    const uint32_t warp_id     = tid_epi >> 5;
    const uint32_t lane_id     = tid_epi & 31u;
    const uint32_t warp_m_base = (warp_id / WARPS_N_TC) * 64u;
    const uint32_t warp_n_base = (warp_id % WARPS_N_TC) * 32u;

    const int cur_shift     = static_cast<int>(static_cast<int16_t>(scale_state >> 16));
    const float final_inv   = (cur_shift != 32767)
        ? __uint_as_float(static_cast<uint32_t>(127 - cur_shift) << 23)
        : 0.f;
    const bool accumulate   = (flags & 1u) != 0u;
    const bool use_ws       = ((flags >> 1) & 1u) != 0u;
    const bool split_atomic = (gridDim.z > 1u) && !use_ws;
    const bool n_div2       = ((N & 1u) == 0u);
    const bool c_align8     = ((reinterpret_cast<uintptr_t>(C_out) & 7u) == 0u);
    const bool c_align4     = ((reinterpret_cast<uintptr_t>(C_out) & 3u) == 0u);
    const bool res_align8   = !FUSED_ADD || ((reinterpret_cast<uintptr_t>(res) & 7u) == 0u);
    const bool bias_align8  = !FUSED_ADD || !bias || ((reinterpret_cast<uintptr_t>(bias) & 7u) == 0u);

    const uint32_t gid        = lane_id >> 2;
    const uint32_t tid_in_grp = lane_id & 3u;
    float2 bias_reg[4]        = {make_float2(0.f, 0.f), make_float2(0.f, 0.f),
                                 make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
    if constexpr (FUSED_ADD) {
        if (bias) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                if (gn < N) {
                    if (n_div2 && bias_align8 && gn + 2u <= N) {
                        bias_reg[nj] = *reinterpret_cast<const float2*>(bias + gn);
                    } else {
                        bias_reg[nj] = make_float2(
                            __ldg(&bias[gn]),
                            (gn + 1u < N) ? __ldg(&bias[gn + 1u]) : 0.f);
                    }
                }
            }
        }
    }

    const size_t ws_base = use_ws ? (size_t(blockIdx.z) * size_t(M) * size_t(N)) : 0u;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t gm = block_m + warp_m_base + uint32_t(mi) * 16u + gid + uint32_t(rh) * 8u;
            if (gm < M) {
                const int rb = rh * 2;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                    if (gn < N) {
                        const bool full_col2 = (gn + 2u <= N);
                        const float2 v2      = make_float2(acc[mi][nj][rb] * final_inv, acc[mi][nj][rb + 1] * final_inv);
                        const size_t row_off = size_t(gm) * N + gn;

                        if constexpr (FUSED_ADD) {
                            if (n_div2 && c_align8 && res_align8 && full_col2) {
                                const float2 r2 = *reinterpret_cast<const float2*>(res + row_off);
                                const float2 b2 = bias_reg[nj];
                                *reinterpret_cast<float2*>(static_cast<float*>(C_out) + row_off) =
                                    make_float2(v2.x + r2.x + b2.x, v2.y + r2.y + b2.y);
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                const float bs[2] = {bias_reg[nj].x, bias_reg[nj].y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j)
                                    if (gn + j < N) static_cast<float*>(C_out)[row_off + j] = vs[j] + res[row_off + j] + bs[j];
                            }
                        } else if (use_ws) {
                            float* dst = static_cast<float*>(C_out) + ws_base + row_off;
                            if (n_div2 && c_align8 && full_col2) {
                                *reinterpret_cast<float2*>(dst) = v2;
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j)
                                    if (gn + j < N) dst[j] = vs[j];
                            }
                        } else if (split_atomic) {
                            float* dst = static_cast<float*>(C_out) + row_off;
                            const float vs[2] = {v2.x, v2.y};
                            #pragma unroll
                            for (uint32_t j = 0u; j < 2u; ++j)
                                if (gn + j < N) atomicAdd(dst + j, vs[j]);
                        } else if (out_bf16) {
                            uint16_t* dst = static_cast<uint16_t*>(C_out) + row_off;
                            if (n_div2 && c_align4 && full_col2) {
                                float x0 = v2.x, x1 = v2.y;
                                if (accumulate) {
                                    const uint32_t p = *reinterpret_cast<const uint32_t*>(dst);
                                    x0 += bf16_to_float(uint16_t(p & 0xffffu));
                                    x1 += bf16_to_float(uint16_t(p >> 16));
                                }
                                *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(x0, x1);
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j) {
                                    if (gn + j < N) {
                                        float val = vs[j];
                                        if (accumulate) val += bf16_to_float(dst[j]);
                                        dst[j] = float_to_bf16_rne(val);
                                    }
                                }
                            }
                        } else {
                            float* dst = static_cast<float*>(C_out) + row_off;
                            if (n_div2 && c_align8 && full_col2) {
                                if (accumulate) {
                                    const float2 p2 = *reinterpret_cast<const float2*>(dst);
                                    *reinterpret_cast<float2*>(dst) = make_float2(v2.x + p2.x, v2.y + p2.y);
                                } else {
                                    *reinterpret_cast<float2*>(dst) = v2;
                                }
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j)
                                    if (gn + j < N) dst[j] = accumulate ? (dst[j] + vs[j]) : vs[j];
                            }
                        }
                    }
                }
            }
        }
        if (mi < 3) asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
    }
}

__device__ __forceinline__ uint32_t swz_h_kmajor_u4(uint32_t r, uint32_t c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

__device__ __forceinline__ uint32_t swz_h_mnmajor_u4(uint32_t k, uint32_t c16) {
    return (k << 4) | (c16 ^ (k & 7u));
}

__device__ __forceinline__ void tc_sts_v4(uint32_t addr, const uint4& v) {
    asm volatile(
        "st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
        :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"
    );
}

template <uint32_t BM, uint32_t BN, bool A_TRANS, bool B_TRANS, bool IS_BF16 = false, bool IS_FP8 = false, bool FUSE_DGU_FP8 = false>
__device__ __forceinline__ void cuda_hgemm_tc_sm75_impl(
    const __half* __restrict__ A, const __half* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb,
    void* C_out, uint32_t M, uint32_t N, uint32_t K,
    uint32_t flags, uint32_t out_bf16, uint32_t ldc = 0u, uint32_t lda = 0u, uint32_t ldb = 0u,
    uint8_t* smem_override = nullptr, uint32_t pid_m_in = ~0u, uint32_t pid_n_in = ~0u,
    const uint16_t* __restrict__ residual_bf16 = nullptr, const float* __restrict__ bias = nullptr
) {
    constexpr uint32_t BK_H         = 32u;
    constexpr uint32_t WARPS_M_TC   = BM / 64u;
    constexpr uint32_t WARPS_N_TC   = BN / 32u;
    constexpr uint32_t MATH_WARPS   = WARPS_M_TC * WARPS_N_TC;
    constexpr uint32_t MATH_THREADS = MATH_WARPS * 32u;
    constexpr uint32_t BM_U4        = BM / 8u;
    constexpr uint32_t BN_U4        = BN / 8u;
    constexpr uint32_t STAGE_A_U4   = (BM * BK_H) / 8u; // 512 uint4 = 8 KB
    constexpr uint32_t STAGE_B_U4   = (BN * BK_H) / 8u; // 512 uint4 = 8 KB
    constexpr uint32_t A_LDG        = STAGE_A_U4 / MATH_THREADS; // 2
    constexpr uint32_t B_LDG        = STAGE_B_U4 / MATH_THREADS; // 2

    if (threadIdx.x >= MATH_THREADS) return;
    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];
    uint8_t* const smem_ptr = smem_override ? smem_override : smem_bytes_raw;
    float acc[4][4][4] = {0.f};
    {
        const uint32_t tid = threadIdx.x;
        uint32_t pid_m = pid_m_in, pid_n = pid_n_in;
        if (pid_m == ~0u) gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, (flags & 0x0fffffffu) >> 2, pid_m, pid_n);
        const uint32_t block_m      = pid_m * BM;
        const uint32_t block_n      = pid_n * BN;
        constexpr uint32_t BK_STEP  = IS_FP8 ? 128u : BK_H;
        const uint32_t total_kt     = (K + BK_STEP - 1u) / BK_STEP;
        const uint32_t kt_per_split = (total_kt + gridDim.z - 1u) / gridDim.z;
        const uint32_t k_start      = blockIdx.z * kt_per_split * BK_STEP;
        const uint32_t k_end        = min(K, k_start + kt_per_split * BK_STEP);
        if (block_m >= M || block_n >= N || (k_start >= k_end && ((flags & 2u) == 0u))) return;

        const uint32_t smem_u32    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        const uint32_t warp_id     = tid >> 5;
        const uint32_t lane_id     = tid & 31u;
        const uint32_t warp_m_base = (warp_id / WARPS_N_TC) * 64u;
        const uint32_t warp_n_base = (warp_id % WARPS_N_TC) * 32u;
        const uint32_t a_stride      = IS_FP8 ? K : (lda ? lda : (A_TRANS ? M : K));
        const uint32_t b_stride      = ldb ? ldb : ((B_TRANS || IS_FP8) ? K : N);
        const bool b_block_stack     = B_TRANS && (ldb > 0u) && (ldb < K) && ((ldb & 31u) == 0u);
        const bool a_vec_ok  = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && ((a_stride & 7u) == 0u);
        const bool b_vec_ok  = ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) && ((b_stride & 7u) == 0u) && (!b_block_stack || ((size_t(N) * b_stride) & 7u) == 0u);
        const bool full_tile = (k_start < k_end) && a_vec_ok && b_vec_ok && (block_m + BM <= M) && (block_n + BN <= N) && (((k_end - k_start) & 31u) == 0u);

        constexpr uint32_t NUM_STAGES = (IS_BF16 || IS_FP8) ? 3u : 2u;
        const uint32_t a_sts_base = smem_u32 + ((A_TRANS
            ? swz_h_mnmajor_u4(tid / BM_U4, tid % BM_U4)
            : swz_h_kmajor_u4(tid >> 2, tid & 3u)) << 4);
        const uint32_t b_sts_base = smem_u32 + (NUM_STAGES * STAGE_A_U4 * 16u) + (((B_TRANS || IS_FP8)
            ? swz_h_kmajor_u4(tid >> 2, tid & 3u)
            : swz_h_mnmajor_u4(tid / BN_U4, tid % BN_U4)) << 4);
        const uint32_t a_lds_off = ((IS_BF16 || IS_FP8)
            ? (A_TRANS
                ? swz_h_mnmajor_u4(((lane_id >> 4) << 3) | (lane_id & 7u), (warp_m_base >> 3) | ((lane_id >> 3) & 1u))
                : swz_h_kmajor_u4(warp_m_base + (lane_id & 15u), lane_id >> 4))
            : (A_TRANS
                ? swz_h_mnmajor_u4(lane_id & 7u, (warp_m_base >> 3) + (lane_id >> 3))
                : swz_h_kmajor_u4(warp_m_base + lane_id, 0u))) << 4;
        const uint32_t b_lds_off = ((B_TRANS || IS_FP8)
            ? swz_h_kmajor_u4(warp_n_base + lane_id, 0u)
            : swz_h_mnmajor_u4(lane_id & 7u, (warp_n_base >> 3) + (lane_id >> 3))) << 4;

        auto compute_stage = [&](uint32_t rs) {
            const uint32_t as_r = smem_u32 + rs * (STAGE_A_U4 * 16u);
            const uint32_t bs_r = smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs * STAGE_B_U4) * 16u;
            if constexpr (IS_BF16) {
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    uint32_t fb0[4], fb1[4], fa[2][4];
                    if constexpr (B_TRANS) {
                        tc_ldmatrix_x4_addr(fb0, bs_r + (b_lds_off ^ ((ki * 2u) * 16u)));
                        tc_ldmatrix_x4_addr(fb1, bs_r + (b_lds_off ^ ((ki * 2u + 1u) * 16u)));
                    } else {
                        tc_ldmatrix_x4_trans_addr(fb0, bs_r + b_lds_off + (ki * 2u) * 2048u);
                        tc_ldmatrix_x4_trans_addr(fb1, bs_r + b_lds_off + (ki * 2u + 1u) * 2048u);
                    }
                    if constexpr (!A_TRANS) {
                        tc_ldmatrix_x4_addr(fa[0], as_r + (a_lds_off ^ (ki * 32u)));
                    } else {
                        tc_ldmatrix_x4_trans_addr(fa[0], as_r + a_lds_off + ki * 4096u);
                    }
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < 3u) {
                            if constexpr (!A_TRANS) {
                                tc_ldmatrix_x4_addr(fa[(mi + 1u) & 1u], as_r + (a_lds_off ^ (ki * 32u)) + (mi + 1u) * 1024u);
                            } else {
                                tc_ldmatrix_x4_trans_addr(fa[(mi + 1u) & 1u], as_r + (a_lds_off ^ ((mi + 1u) * 32u)) + ki * 4096u);
                            }
                        }
                        const uint32_t (&ca)[4] = fa[mi & 1u];
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k16_bf16(acc[mi][nj], ca[0], ca[1], ca[2], ca[3], fb0[nj], fb1[nj]);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    uint32_t fb[4], fa[4];
                    if constexpr (B_TRANS) {
                        tc_ldmatrix_x4_addr(fb, bs_r + (b_lds_off ^ (ks * 16u)));
                    } else {
                        tc_ldmatrix_x4_trans_addr(fb, bs_r + b_lds_off + ks * 2048u);
                    }
                    if constexpr (!A_TRANS) {
                        tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)));
                    } else {
                        tc_ldmatrix_x4_trans_addr(fa, as_r + a_lds_off + ks * 2048u);
                    }
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                    if constexpr (!A_TRANS) {
                        tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)) + 2048u);
                    } else {
                        tc_ldmatrix_x4_trans_addr(fa, as_r + (a_lds_off ^ 64u) + ks * 2048u);
                    }
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[2 + ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                }
            }
        };

        if constexpr (IS_FP8) {
            (void)compute_stage;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            static_assert(!A_TRANS && BM == 128u && BN == 128u, "FP8 128x128");
            const uint32_t num_hi = (k_start < k_end) ? ((k_end - k_start) >> 6) : 0u;
            if (num_hi > 0u) {
                const uint8_t* a_u8   = reinterpret_cast<const uint8_t*>(A);
                const uint8_t* b_u8   = reinterpret_cast<const uint8_t*>(B);
                const uint32_t kb_beg = k_start >> 7, m_str = ((lda ? lda : M) + 3u) & ~3u;
                const uint32_t swz_u4 = swz_h_kmajor_u4(tid >> 2, tid & 3u);
                uint4* const smem_u4  = reinterpret_cast<uint4*>(smem_ptr);
                const uint32_t r_ld   = tid >> 2, c_b = (tid & 3u) << 4;
                const uint32_t gm_ld0 = block_m + r_ld, gm_ld1 = gm_ld0 + 64u;
                const uint32_t gn_ld0 = block_n + r_ld, gn_ld1 = gn_ld0 + 64u;
                const bool pa0 = (gm_ld0 < M), pa1 = (gm_ld1 < M);
                const bool pb0 = (gn_ld0 < N), pb1 = (gn_ld1 < N);
                const uint8_t* a_r0  = a_u8 + (pa0 ? size_t(gm_ld0) * a_stride : 0u) + k_start + c_b;
                const uint8_t* a_r1  = a_u8 + (pa1 ? size_t(gm_ld1) * a_stride : 0u) + k_start + c_b;
                const uint8_t* b_r0  = b_u8 + (pb0 ? size_t(gn_ld0) * b_stride : 0u) + k_start + c_b;
                const uint8_t* b_r1  = b_u8 + (pb1 ? size_t(gn_ld1) * b_stride : 0u) + k_start + c_b;
                const float* sfa_beg = sa + size_t(kb_beg) * m_str;
                const float* sfb_n   = sb + size_t(block_n >> 7) * (b_stride >> 7) + kb_beg;
                auto issue_half = [&](uint32_t ws, uint32_t hi) {
                    const size_t ko = size_t(hi) << 6;
                    uint4* as_p = smem_u4 + ws * STAGE_A_U4 + swz_u4;
                    uint4* bs_p = smem_u4 + (NUM_STAGES * STAGE_A_U4 + ws * STAGE_B_U4) + swz_u4;
                    cp_async_cg_16B_pred(as_p,        a_r0 + ko, pa0);
                    cp_async_cg_16B_pred(as_p + 256u, a_r1 + ko, pa1);
                    cp_async_cg_16B_pred(bs_p,        b_r0 + ko, pb0);
                    cp_async_cg_16B_pred(bs_p + 256u, b_r1 + ko, pb1);
                };
                issue_half(0u, 0u);
                cp_async_commit();
                if (num_hi > 1u) issue_half(1u, 1u);
                cp_async_commit();
                cp_async_wait<1>();
                __syncthreads();
                uint32_t rs = 0u, ws = 2u;
                for (uint32_t hi = 0u; hi < num_hi; ++hi) {
                    if (hi + 2u < num_hi) {
                        issue_half(ws, hi + 2u);
                        ws = (ws == 2u) ? 0u : (ws + 1u);
                    }
                    cp_async_commit();
                    const uint32_t kb    = hi >> 1;
                    const float sb_k     = __ldg(&sfb_n[kb]);
                    const float* sfa_k   = sfa_beg + size_t(kb) * m_str;
                    const uint32_t as_r  = smem_u32 + rs * (STAGE_A_U4 * 16u);
                    const uint32_t bs_r  = smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs * STAGE_B_U4) * 16u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        float t_acc[4][4] = {0.f};
                        #pragma unroll
                        for (uint32_t ki = 0u; ki < 2u; ++ki) {
                            uint32_t fa[4], fb0[4], fb1[4];
                            tc_ldmatrix_x4_addr(fb0, bs_r + (b_lds_off ^ ((ki * 2u) * 16u)));
                            tc_ldmatrix_x4_addr(fb1, bs_r + (b_lds_off ^ ((ki * 2u + 1u) * 16u)));
                            tc_ldmatrix_x4_addr(fa,  as_r + (a_lds_off ^ (ki * 32u)) + mi * 1024u);
                            #pragma unroll
                            for (int nj = 0; nj < 4; ++nj)
                                tc_mma_m16n8k32_e4m3(t_acc[nj], fa[0], fa[1], fa[2], fa[3], fb0[nj], fb1[nj]);
                        }
                        const uint32_t gm0 = block_m + warp_m_base + mi * 16u + (lane_id >> 2);
                        const float sc0 = ((gm0 < M) ? __ldg(&sfa_k[gm0]) : 0.0f) * sb_k;
                        const float sc1 = ((gm0 + 8u < M) ? __ldg(&sfa_k[gm0 + 8u]) : 0.0f) * sb_k;
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            acc[mi][nj][0] = __fmaf_rn(t_acc[nj][0], sc0, acc[mi][nj][0]);
                            acc[mi][nj][1] = __fmaf_rn(t_acc[nj][1], sc0, acc[mi][nj][1]);
                            acc[mi][nj][2] = __fmaf_rn(t_acc[nj][2], sc1, acc[mi][nj][2]);
                            acc[mi][nj][3] = __fmaf_rn(t_acc[nj][3], sc1, acc[mi][nj][3]);
                        }
                    }
                    if (hi + 1u < num_hi) {
                        rs = (rs == 2u) ? 0u : (rs + 1u);
                        cp_async_wait<1>();
                        __syncthreads();
                    }
                }
                cp_async_wait<0>();
            }
#endif
        } else if (full_tile) {
            uint32_t b_col = b_block_stack ? (k_start % b_stride) : 0u;
            const size_t b_mat_jump = size_t(N - 1u) * b_stride;
            const __half* a_ptr = A_TRANS
                ? (A + size_t(k_start + tid / BM_U4) * a_stride + block_m + (tid % BM_U4) * 8u)
                : (A + size_t(block_m + (tid >> 2)) * a_stride + k_start + ((tid & 3u) << 3));
            const __half* b_ptr = (!B_TRANS)
                ? (B + size_t(k_start + tid / BN_U4) * b_stride + block_n + (tid % BN_U4) * 8u)
                : (B + (b_block_stack
                    ? (size_t(k_start / b_stride) * size_t(N) * b_stride + size_t(block_n + (tid >> 2)) * b_stride + b_col)
                    : (size_t(block_n + (tid >> 2)) * b_stride + k_start)) + ((tid & 3u) << 3));
            if constexpr (IS_BF16) {
                auto issue_stage = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    if constexpr (A_TRANS) {
                        #pragma unroll
                        for (uint32_t it = 0u; it < A_LDG; ++it) {
                            cp_async_cg_16B(as_w + it * (MATH_THREADS * 16u), a_ptr);
                            a_ptr += size_t(MATH_THREADS / BM_U4) * a_stride;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t it = 0u; it < A_LDG; ++it)
                            cp_async_cg_16B(as_w + it * (MATH_THREADS * 16u), a_ptr + size_t(it * (MATH_THREADS >> 2)) * a_stride);
                        a_ptr += BK_H;
                    }
                    if constexpr (!B_TRANS) {
                        #pragma unroll
                        for (uint32_t it = 0u; it < B_LDG; ++it) {
                            cp_async_cg_16B(bs_w + it * (MATH_THREADS * 16u), b_ptr);
                            b_ptr += size_t(MATH_THREADS / BN_U4) * b_stride;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t it = 0u; it < B_LDG; ++it)
                            cp_async_cg_16B(bs_w + it * (MATH_THREADS * 16u), b_ptr + size_t(it * (MATH_THREADS >> 2)) * b_stride);
                        b_ptr += BK_H;
                        if (b_block_stack) { b_col += BK_H; if (b_col == b_stride) { b_col = 0u; b_ptr += b_mat_jump; } }
                    }
                };
                const uint32_t num_kt = (k_end - k_start) >> 5;
                issue_stage(0u);
                cp_async_commit();
                if (num_kt > 1u) issue_stage(1u);
                cp_async_commit();
                cp_async_wait<1>();
                __syncthreads();

                uint32_t rs = 0u, ws = 2u;
                for (uint32_t kt_idx = 0u; kt_idx < num_kt; ++kt_idx) {
                    if (kt_idx + 2u < num_kt) {
                        issue_stage(ws);
                        ws = (ws == 2u) ? 0u : (ws + 1u);
                    }
                    cp_async_commit();
                    compute_stage(rs);
                    if (kt_idx + 1u < num_kt) {
                        rs = (rs == 2u) ? 0u : (rs + 1u);
                        cp_async_wait<1>();
                        __syncthreads();
                    }
                }
                cp_async_wait<0>();
            } else {
                uint4 ldg_a[A_LDG], ldg_b[B_LDG];
                auto fetch_next_ab = [&]() {
                    if constexpr (A_TRANS) {
                        #pragma unroll
                        for (uint32_t it = 0u; it < A_LDG; ++it) {
                            ldg_a[it] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
                            a_ptr += size_t(MATH_THREADS / BM_U4) * a_stride;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t it = 0u; it < A_LDG; ++it)
                            ldg_a[it] = __ldg(reinterpret_cast<const uint4*>(a_ptr + size_t(it * (MATH_THREADS >> 2)) * a_stride));
                        a_ptr += BK_H;
                    }
                    if constexpr (!B_TRANS) {
                        #pragma unroll
                        for (uint32_t it = 0u; it < B_LDG; ++it) {
                            ldg_b[it] = __ldg(reinterpret_cast<const uint4*>(b_ptr));
                            b_ptr += size_t(MATH_THREADS / BN_U4) * b_stride;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t it = 0u; it < B_LDG; ++it)
                            ldg_b[it] = __ldg(reinterpret_cast<const uint4*>(b_ptr + size_t(it * (MATH_THREADS >> 2)) * b_stride));
                        b_ptr += BK_H;
                        if (b_block_stack) { b_col += BK_H; if (b_col == b_stride) { b_col = 0u; b_ptr += b_mat_jump; } }
                    }
                };
                auto store_ab_smem = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    #pragma unroll
                    for (uint32_t it = 0u; it < A_LDG; ++it)
                        tc_sts_v4(as_w + it * (MATH_THREADS * 16u), ldg_a[it]);
                    #pragma unroll
                    for (uint32_t it = 0u; it < B_LDG; ++it)
                        tc_sts_v4(bs_w + it * (MATH_THREADS * 16u), ldg_b[it]);
                };

                fetch_next_ab();
                store_ab_smem(0u);
                __syncthreads();

                uint32_t stg = 0u;
                for (uint32_t rem = (k_end - k_start) >> 5; rem > 0u; --rem) {
                    const bool has_next = (rem > 1u);
                    if (has_next) fetch_next_ab();
                    compute_stage(stg);
                    if (has_next) {
                        stg ^= 1u;
                        store_ab_smem(stg);
                        __syncthreads();
                    }
                }
            }
        } else {
            union Half8U4 { uint4 u4; __half h[8]; };
            for (uint32_t kt = k_start; kt < k_end; kt += BK_H) {
                {
                    const uint32_t t = threadIdx.x;
                    #pragma unroll
                    for (uint32_t it = 0u; it < A_LDG; ++it) {
                        const uint32_t lin = t + it * MATH_THREADS;
                        uint4 va;
                        if constexpr (A_TRANS) {
                            const uint32_t gk = kt + lin / BM_U4, gm = block_m + (lin % BM_U4) * 8u;
                            const size_t base = size_t(gk) * a_stride + gm;
                            if (a_vec_ok && gk < k_end && gm + 8u <= M) {
                                va = __ldg(reinterpret_cast<const uint4*>(A + base));
                            } else {
                                Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                                if (gk < k_end) {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) if (gm + j < M) tmp.h[j] = A[base + j];
                                }
                                va = tmp.u4;
                            }
                        } else {
                            const uint32_t gm = block_m + (lin >> 2), gk = kt + ((lin & 3u) << 3);
                            const size_t base = size_t(gm) * a_stride + gk;
                            if (a_vec_ok && gm < M && gk + 8u <= k_end) {
                                va = __ldg(reinterpret_cast<const uint4*>(A + base));
                            } else {
                                Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                                if (gm < M) {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) if (gk + j < k_end) tmp.h[j] = A[base + j];
                                }
                                va = tmp.u4;
                            }
                        }
                        tc_sts_v4(a_sts_base + it * (MATH_THREADS * 16u), va);
                    }
                    #pragma unroll
                    for (uint32_t it = 0u; it < B_LDG; ++it) {
                        const uint32_t lin = t + it * MATH_THREADS;
                        uint4 vb;
                        if constexpr (!B_TRANS) {
                            const uint32_t gk = kt + lin / BN_U4, gn = block_n + (lin % BN_U4) * 8u;
                            const size_t base = size_t(gk) * b_stride + gn;
                            if (b_vec_ok && gk < k_end && gn + 8u <= N) {
                                vb = __ldg(reinterpret_cast<const uint4*>(B + base));
                            } else {
                                Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                                if (gk < k_end) {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) if (gn + j < N) tmp.h[j] = B[base + j];
                                }
                                vb = tmp.u4;
                            }
                        } else {
                            const uint32_t gn = block_n + (lin >> 2), gk = kt + ((lin & 3u) << 3);
                            const size_t base = b_block_stack
                                ? (size_t(gk / b_stride) * size_t(N) * b_stride + size_t(gn) * b_stride + (gk % b_stride))
                                : (size_t(gn) * b_stride + gk);
                            if (b_vec_ok && gn < N && gk + 8u <= k_end) {
                                vb = __ldg(reinterpret_cast<const uint4*>(B + base));
                            } else {
                                Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                                if (gn < N) {
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) if (gk + j < k_end) tmp.h[j] = B[base + j];
                                }
                                vb = tmp.u4;
                            }
                        }
                        tc_sts_v4(b_sts_base + it * (MATH_THREADS * 16u), vb);
                    }
                }
                __syncthreads();
                compute_stage(0u);
                __syncthreads();
            }
        }
    }

    // 尾声反量化：acc * sa[gm] * sb[gn] -> FP32 / BF16 写出
    uint32_t pid_m = pid_m_in, pid_n = pid_n_in;
    if (pid_m == ~0u) gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, (flags & 0x0fffffffu) >> 2, pid_m, pid_n);
    const uint32_t block_m     = pid_m * BM;
    uint32_t block_n           = pid_n * BN;
    if (block_m >= M || block_n >= N) return;
    const uint32_t tid_epi     = threadIdx.x;
    const uint32_t warp_id     = tid_epi >> 5;
    const uint32_t lane_id     = tid_epi & 31u;
    const uint32_t warp_m_base = (warp_id / WARPS_N_TC) * 64u;
    const uint32_t warp_n_base = (warp_id % WARPS_N_TC) * 32u;
    const uint32_t gid         = lane_id >> 2;
    const uint32_t tid_in_grp  = lane_id & 3u;

    const bool accumulate      = (flags & 1u) != 0u;
    const bool use_ws          = ((flags >> 1) & 1u) != 0u;
    const bool split_atomic    = (gridDim.z > 1u) && !use_ws;
    const bool split_3proj     = (A_TRANS && !B_TRANS) && ((out_bf16 & 2u) != 0u);
    const bool fuse_swiglu_bwd = (!A_TRANS && B_TRANS && (IS_BF16 || (IS_FP8 && ((flags & 0x80000000u) != 0u)))) && ((flags & 0x20000000u) != 0u);
    if constexpr (IS_BF16 || IS_FP8) {
        out_bf16 = (out_bf16 & 1u) | ((flags >> 30) & 1u);
    } else {
        out_bf16 &= 1u;
    }

    float2 sb_reg[4] = {make_float2(1.f, 1.f), make_float2(1.f, 1.f),
                        make_float2(1.f, 1.f), make_float2(1.f, 1.f)};
    if constexpr (!IS_BF16 && !IS_FP8) {
        if (sb) {
            const bool sb_align8 = ((reinterpret_cast<uintptr_t>(sb) & 7u) == 0u) && ((N & 1u) == 0u);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                if (gn < N) {
                    sb_reg[nj] = (sb_align8 && gn + 2u <= N)
                        ? __ldg(reinterpret_cast<const float2*>(sb + gn))
                        : make_float2(__ldg(&sb[gn]), (gn + 1u < N) ? __ldg(&sb[gn + 1u]) : 0.f);
                }
            }
        }
    }

    float2 bias_reg[4] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f),
                          make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
    if constexpr (IS_BF16 || IS_FP8) {
        if (bias) {
            const bool b_align8 = ((reinterpret_cast<uintptr_t>(bias) & 7u) == 0u) && ((N & 1u) == 0u);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                if (gn < N) {
                    bias_reg[nj] = (b_align8 && gn + 2u <= N)
                        ? __ldg(reinterpret_cast<const float2*>(bias + gn))
                        : make_float2(__ldg(&bias[gn]), (gn + 1u < N) ? __ldg(&bias[gn + 1u]) : 0.f);
                }
            }
        }
    }

    const bool strided_ws = use_ws && !split_3proj && (ldc > N);
    const size_t ws_base = use_ws ? (strided_ws ? (size_t(blockIdx.z) * size_t(N)) : (size_t(blockIdx.z) * size_t(M) * size_t(N))) : 0u;
    if (split_3proj) {
        const uint32_t proj_id = block_n / M;
        block_n -= proj_id * M;
        N = M;
        ldc = M;
        C_out = static_cast<uint8_t*>(C_out) + size_t(proj_id) * size_t(M) * size_t(M) * ((out_bf16 && !use_ws) ? 2u : 4u);
    }
    const uint32_t c_stride = ldc ? ldc : N;
    const bool c_div2       = ((c_stride & 1u) == 0u);
    const bool c_align8     = ((reinterpret_cast<uintptr_t>(C_out) & 7u) == 0u);
    const bool c_align4     = ((reinterpret_cast<uintptr_t>(C_out) & 3u) == 0u);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
if constexpr (FUSE_DGU_FP8) {
        static_assert(!A_TRANS && B_TRANS && IS_BF16 && !IS_FP8, "FUSE_DGU_FP8");
        constexpr uint32_t SM_LD = 132u;
        uint8_t* dgu_q  = reinterpret_cast<uint8_t*>(const_cast<float*>(sb));
        float* dgu_sfa  = reinterpret_cast<float*>(dgu_q + ((size_t(M) * (2u * N) + 15u) & ~size_t(15u)));
        uint16_t* sm_dg = reinterpret_cast<uint16_t*>(smem_ptr);
        uint16_t* sm_du = sm_dg + 64u * SM_LD;
        float2* sm_max  = reinterpret_cast<float2*>(sm_du + 64u * SM_LD);
        const uint32_t wm = warp_id >> 2, wn = warp_id & 3u, m_str = (M + 3u) & ~3u;
        const uint32_t kb_g = block_n >> 7, kb_u = (N + block_n) >> 7;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            #pragma unroll
            for (int mo = 0; mo < 2; ++mo) {
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const uint32_t r_loc = wm * 32u + uint32_t(mo) * 16u + uint32_t(rh) * 8u + gid;
                    const uint32_t gm    = block_m + uint32_t(p) * 32u + warp_m_base + uint32_t(mo) * 16u + uint32_t(rh) * 8u + gid;
                    const int rb         = rh * 2;
                    float mg = 0.f, mu = 0.f;
                    if (gm < M) {
                        uint16_t* row_g = static_cast<uint16_t*>(C_out) + size_t(gm) * (size_t(N) * 2u);
                        const uint16_t* row_u = row_g + N;
                        uint32_t pg[4], pu[4];
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                            pg[nj] = __ldg(reinterpret_cast<const uint32_t*>(row_g + gn));
                            pu[nj] = __ldg(reinterpret_cast<const uint32_t*>(row_u + gn));
                        }
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            const uint32_t c_loc = warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                            const uint32_t gn    = block_n + c_loc;
                            const float g0 = bf16_to_float(uint16_t(pg[nj] & 0xffffu)), g1 = bf16_to_float(uint16_t(pg[nj] >> 16));
                            const float u0 = bf16_to_float(uint16_t(pu[nj] & 0xffffu)), u1 = bf16_to_float(uint16_t(pu[nj] >> 16));
                            const float s0 = 1.0f / (1.0f + expf(-g0)), s1 = 1.0f / (1.0f + expf(-g1));
                            const float ax = (p == 0) ? acc[mo][nj][rb]     : acc[2 + mo][nj][rb];
                            const float ay = (p == 0) ? acc[mo][nj][rb + 1] : acc[2 + mo][nj][rb + 1];
                            const float vx = ax + bias_reg[nj].x, vy = ay + bias_reg[nj].y;
                            const uint32_t b_dg = pack_bf16x2(vx * u0 * (s0 * (1.0f + g0 * (1.0f - s0))), vy * u1 * (s1 * (1.0f + g1 * (1.0f - s1))));
                            const uint32_t b_du = pack_bf16x2(vx * (g0 * s0), vy * (g1 * s1));
                            __stcs(reinterpret_cast<uint32_t*>(row_g + gn),     b_dg);
                            __stcs(reinterpret_cast<uint32_t*>(row_g + N + gn), b_du);
                            *reinterpret_cast<uint32_t*>(&sm_dg[r_loc * SM_LD + c_loc]) = b_dg;
                            *reinterpret_cast<uint32_t*>(&sm_du[r_loc * SM_LD + c_loc]) = b_du;
                            mg = fmaxf(mg, fmaxf(fabsf(bf16_to_float(uint16_t(b_dg & 0xffffu))), fabsf(bf16_to_float(uint16_t(b_dg >> 16)))));
                            mu = fmaxf(mu, fmaxf(fabsf(bf16_to_float(uint16_t(b_du & 0xffffu))), fabsf(bf16_to_float(uint16_t(b_du >> 16)))));
                        }
                    }
                    mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 1));
                    mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, 2));
                    mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, 1));
                    mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, 2));
                    if (tid_in_grp == 0u) sm_max[r_loc * 4u + wn] = make_float2(mg, mu);
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t rs = 0u; rs < 8u; ++rs) {
                const uint32_t r_loc = warp_id * 8u + rs;
                const uint32_t gm    = block_m + (r_loc >> 5) * 64u + uint32_t(p) * 32u + (r_loc & 31u);
                if (gm < M) {
                    const float2 m0 = sm_max[r_loc * 4u],      m1 = sm_max[r_loc * 4u + 1u];
                    const float2 m2 = sm_max[r_loc * 4u + 2u], m3 = sm_max[r_loc * 4u + 3u];
                    const float bg = fmaxf(fmaxf(m0.x, m1.x), fmaxf(m2.x, m3.x));
                    const float bu = fmaxf(fmaxf(m0.y, m1.y), fmaxf(m2.y, m3.y));
                    float ig = 0.f, iu = 0.f;
                    if (lane_id == 0u) {
                        dgu_sfa[size_t(kb_g) * m_str + gm] = fmaxf(bg, 1e-4f) * (1.0f / 448.0f);
                        dgu_sfa[size_t(kb_u) * m_str + gm] = fmaxf(bu, 1e-4f) * (1.0f / 448.0f);
                        ig = (bg > 1e-4f) ? __fdiv_rn(448.0f, bg) : 4480000.0f;
                        iu = (bu > 1e-4f) ? __fdiv_rn(448.0f, bu) : 4480000.0f;
                    }
                    ig = __shfl_sync(0xffffffffu, ig, 0);
                    iu = __shfl_sync(0xffffffffu, iu, 0);
                    const uint2 rg = *reinterpret_cast<const uint2*>(&sm_dg[r_loc * SM_LD + (lane_id << 2)]);
                    const uint2 ru = *reinterpret_cast<const uint2*>(&sm_du[r_loc * SM_LD + (lane_id << 2)]);
                    uint8_t* q_row = dgu_q + size_t(gm) * (2u * N) + block_n;
                    reinterpret_cast<uint32_t*>(q_row)[lane_id]     = tc_pack_e4m3x4(unpack_bf16x4(rg), ig);
                    reinterpret_cast<uint32_t*>(q_row + N)[lane_id] = tc_pack_e4m3x4(unpack_bf16x4(ru), iu);
                }
            }
            if (p == 0) __syncthreads();
        }
        return;
    }
#endif

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t gm = block_m + warp_m_base + uint32_t(mi) * 16u + gid + uint32_t(rh) * 8u;
            if (gm < M) {
                float row_s = 1.f;
                if constexpr (!IS_BF16 && !IS_FP8) {
                    if (sa) row_s = __ldg(&sa[gm]);
                }
                const int rb = rh * 2;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t gn = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_in_grp << 1);
                    if (gn < N) {
                        const bool full_col2 = (gn + 2u <= N);
                        float2 v2;
                        if constexpr (IS_BF16 || IS_FP8) {
                            v2 = make_float2(acc[mi][nj][rb] + bias_reg[nj].x,
                                             acc[mi][nj][rb + 1] + bias_reg[nj].y);
                        } else {
                            v2 = make_float2(acc[mi][nj][rb] * (row_s * sb_reg[nj].x),
                                             acc[mi][nj][rb + 1] * (row_s * sb_reg[nj].y));
                        }
                        const size_t row_off = size_t(gm) * ((use_ws && !strided_ws) ? size_t(N) : size_t(c_stride)) + gn;
                        if constexpr (IS_BF16 || IS_FP8) {
                            if (residual_bf16) {
                                if (IS_BF16 || ((flags & 0x80000000u) != 0u)) {
                                    const uint16_t* rp = residual_bf16 + row_off;
                                    if (c_div2 && ((reinterpret_cast<uintptr_t>(residual_bf16) & 3u) == 0u) && full_col2) {
                                        const uint32_t pr = __ldg(reinterpret_cast<const uint32_t*>(rp));
                                        v2.x += bf16_to_float(uint16_t(pr & 0xffffu));
                                        v2.y += bf16_to_float(uint16_t(pr >> 16));
                                    } else {
                                        v2.x += bf16_to_float(__ldg(&rp[0]));
                                        if (gn + 1u < N) v2.y += bf16_to_float(__ldg(&rp[1]));
                                    }
                                } else {
                                    const float* rp = reinterpret_cast<const float*>(residual_bf16) + row_off;
                                    if (c_div2 && ((reinterpret_cast<uintptr_t>(rp) & 7u) == 0u) && full_col2) {
                                        const float2 r2 = __ldg(reinterpret_cast<const float2*>(rp));
                                        v2.x += r2.x; v2.y += r2.y;
                                    } else {
                                        v2.x += __ldg(&rp[0]);
                                        if (gn + 1u < N) v2.y += __ldg(&rp[1]);
                                    }
                                }
                            }
                        }

                        if constexpr (!A_TRANS && B_TRANS && (IS_BF16 || IS_FP8)) {
                            if (fuse_swiglu_bwd) {
                                uint16_t* gu_g = static_cast<uint16_t*>(C_out) + size_t(gm) * (size_t(N) * 2u) + gn;
                                uint16_t* gu_u = gu_g + N;
                                if (((N & 1u) == 0u) && c_align4 && full_col2) {
                                    const uint32_t pg = *reinterpret_cast<const uint32_t*>(gu_g);
                                    const uint32_t pu = *reinterpret_cast<const uint32_t*>(gu_u);
                                    const float g0 = bf16_to_float(uint16_t(pg & 0xffffu));
                                    const float g1 = bf16_to_float(uint16_t(pg >> 16));
                                    const float u0 = bf16_to_float(uint16_t(pu & 0xffffu));
                                    const float u1 = bf16_to_float(uint16_t(pu >> 16));
                                    const float sig0 = 1.0f / (1.0f + expf(-g0));
                                    const float sig1 = 1.0f / (1.0f + expf(-g1));
                                    *reinterpret_cast<uint32_t*>(gu_g) = pack_bf16x2(
                                        v2.x * u0 * (sig0 * (1.0f + g0 * (1.0f - sig0))),
                                        v2.y * u1 * (sig1 * (1.0f + g1 * (1.0f - sig1))));
                                    *reinterpret_cast<uint32_t*>(gu_u) = pack_bf16x2(v2.x * (g0 * sig0), v2.y * (g1 * sig1));
                                } else {
                                    const float dhs[2] = {v2.x, v2.y};
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 2u; ++j) {
                                        if (gn + j < N) {
                                            const float g = bf16_to_float(gu_g[j]);
                                            const float u = bf16_to_float(gu_u[j]);
                                            const float sig = 1.0f / (1.0f + expf(-g));
                                            gu_g[j] = float_to_bf16_rne(dhs[j] * u * (sig * (1.0f + g * (1.0f - sig))));
                                            gu_u[j] = float_to_bf16_rne(dhs[j] * (g * sig));
                                        }
                                    }
                                }
                                continue;
                            }
                        }

                        if (use_ws) {
                            float* dst = static_cast<float*>(C_out) + ws_base + row_off;
                            if (((N & 1u) == 0u) && (!strided_ws || c_div2) && c_align8 && full_col2) *reinterpret_cast<float2*>(dst) = v2;
                            else { dst[0] = v2.x; if (gn + 1u < N) dst[1] = v2.y; }
                        } else if (split_atomic) {
                            float* dst = static_cast<float*>(C_out) + row_off;
                            atomicAdd(dst, v2.x);
                            if (gn + 1u < N) atomicAdd(dst + 1, v2.y);
                        } else if (out_bf16) {
                            uint16_t* dst = static_cast<uint16_t*>(C_out) + row_off;
                            if (c_div2 && c_align4 && full_col2) {
                                float x0 = v2.x, x1 = v2.y;
                                if (accumulate) {
                                    const uint32_t p = *reinterpret_cast<const uint32_t*>(dst);
                                    x0 += bf16_to_float(uint16_t(p & 0xffffu));
                                    x1 += bf16_to_float(uint16_t(p >> 16));
                                }
                                *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(x0, x1);
                            } else {
                                float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j) {
                                    if (gn + j < N) {
                                        float val = vs[j] + (accumulate ? bf16_to_float(dst[j]) : 0.f);
                                        dst[j] = float_to_bf16_rne(val);
                                    }
                                }
                            }
                        } else {
                            float* dst = static_cast<float*>(C_out) + row_off;
                            if (c_div2 && c_align8 && full_col2) {
                                if (accumulate) {
                                    const float2 p2 = *reinterpret_cast<const float2*>(dst);
                                    *reinterpret_cast<float2*>(dst) = make_float2(v2.x + p2.x, v2.y + p2.y);
                                } else {
                                    *reinterpret_cast<float2*>(dst) = v2;
                                }
                            } else {
                                dst[0] = accumulate ? (dst[0] + v2.x) : v2.x;
                                if (gn + 1u < N) dst[1] = accumulate ? (dst[1] + v2.y) : v2.y;
                            }
                        }
                    }
                }
            }
        }
        if (mi < 3) asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
    }
}
#endif

template <uint32_t BM, uint32_t BN, uint32_t BK, bool A_TRANS, bool B_TRANS, bool FUSED_ADD>
__device__ __forceinline__ void cuda_sgemm_pipe_impl(
    const float* __restrict__ A, const float* __restrict__ B,
    const float* res, const float* __restrict__ bias,
    void* C_out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
#if __CUDA_ARCH__ >= 800
    static_assert((BM == 128u || BM == 64u) && (BN == 128u || BN == 64u) && BK == 16u, "WS tile spec");
    if (M == 0u || N == 0u || K == 0u) return;

    constexpr uint32_t WARPS_M      = BM / 32u;
    constexpr uint32_t WARPS_N      = BN / 64u;
    constexpr uint32_t MATH_WARPS   = WARPS_M * WARPS_N;   // 8 (128x128) 或 4 (128x64 / 64x128)
    constexpr uint32_t LOAD_WARPS   = 2u;
    constexpr uint32_t EPI_WARPS    = 2u;
    constexpr uint32_t MATH_THREADS = MATH_WARPS * 32u;    // 256 或 128
    constexpr uint32_t LOAD_THREADS = LOAD_WARPS * 32u;    // 64
    constexpr uint32_t EPI_THREADS  = EPI_WARPS * 32u;     // 64
    constexpr uint32_t BM_VEC       = BM / 4u;
    constexpr uint32_t BN_VEC       = BN / 4u;
    constexpr uint32_t STAGE_A_F4   = (BM * BK) / 4u;
    constexpr uint32_t STAGE_B_F4   = (BN * BK) / 4u;
    constexpr uint32_t STAGE_AB_F4  = STAGE_A_F4 + STAGE_B_F4;

    const uint32_t swz_cfg    = flags >> 2;
    const bool half_cs        = ((swz_cfg >> 6) & 1u) != 0u;
    const uint32_t raw_stages = (swz_cfg >> 8) & 15u;
    const uint32_t num_stages = (raw_stages >= 2u) ? raw_stages : 3u;
    const bool persistent     = (gridDim.y == 1u && gridDim.z == 1u);
    const uint32_t split_k    = persistent ? (1u << ((swz_cfg >> 12) & 3u)) : gridDim.z;

    const uint32_t cs_rows      = half_cs ? (BM >> 1) : BM;
    const uint32_t epi_passes   = half_cs ? 2u : 1u;

    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];
    float4* smem_f4         = reinterpret_cast<float4*>(smem_bytes_raw);
    float4* Cs_v4           = smem_f4;
    float4* ab_base         = smem_f4 + cs_rows * BN_VEC;
    uint64_t* mbar_base     = reinterpret_cast<uint64_t*>(ab_base + num_stages * STAGE_AB_F4);
    uint64_t* full_bar      = mbar_base;
    uint64_t* empty_bar     = mbar_base + 8;
    uint64_t* epi_full_bar  = mbar_base + 16;
    uint64_t* epi_empty_bar = mbar_base + 17;

    const uint32_t tid     = threadIdx.x;
    const uint32_t lane_id = tid & 31u;

    if (tid == 0u) {
        for (uint32_t s = 0u; s < num_stages; ++s) {
            mbar_init(&full_bar[s], LOAD_THREADS);
            mbar_init(&empty_bar[s], MATH_WARPS);
        }
        mbar_init(epi_full_bar, MATH_WARPS);
        mbar_init(epi_empty_bar, EPI_WARPS);
    }
    __syncthreads();

    auto next_tile = [&](uint32_t& iter, uint32_t& block_m, uint32_t& block_n,
                         uint32_t& split_id, uint32_t& k_start, uint32_t& k_end) -> bool {
        const uint32_t grid_m       = (M + BM - 1u) / BM;
        const uint32_t grid_n       = (N + BN - 1u) / BN;
        const uint32_t mn_tiles     = grid_m * grid_n;
        const uint32_t total_tiles  = mn_tiles * split_k;
        const uint32_t total_kt     = (K + BK - 1u) / BK;
        const uint32_t kt_per_split = (total_kt + split_k - 1u) / split_k;
        uint32_t pid_m, pid_n;
        if (persistent) {
            const uint32_t tile_id = blockIdx.x + (iter++) * gridDim.x;
            if (tile_id >= total_tiles) return false;
            split_id = tile_id / mn_tiles;
            const uint32_t mn_pid = tile_id % mn_tiles;
            gemm_swizzle_cta_cfg(mn_pid, 0u, grid_n, grid_m, swz_cfg, pid_m, pid_n);
        } else {
            if (iter++ > 0u) return false;
            split_id = blockIdx.z;
            gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swz_cfg, pid_m, pid_n);
        }
        block_m = pid_m * BM;
        block_n = pid_n * BN;
        k_start = split_id * kt_per_split * BK;
        k_end   = min(K, k_start + kt_per_split * BK);
        return true;
    };

    if (tid < MATH_THREADS) {
        // ==================== 线程组 1：FP32 计算组 (Math Group) ====================
        const uint32_t warp_id = tid >> 5;
        const uint32_t warp_m  = (WARPS_N == 2u) ? (warp_id >> 1) : warp_id;
        const uint32_t warp_n  = (WARPS_N == 2u) ? (warp_id & 1u) : 0u;
        const uint32_t lane_m  = ((lane_id & 16u) >> 3) | ((lane_id & 4u) >> 2);
        const uint32_t lane_n  = ((lane_id & 8u) >> 1) | (lane_id & 3u);

        const uint32_t m_vec0 = (warp_m << 3) | lane_m;
        const uint32_t m_vec1 = m_vec0 | 4u;
        const uint32_t n_vec0 = (warp_n << 4) | lane_n;
        const uint32_t n_vec1 = n_vec0 | 8u;

        uint32_t stg = 0u, phase = 0u, epi_phase = 0u, iter = 0u;
        uint32_t block_m, block_n, split_id, k_start, k_end;

        while (next_tile(iter, block_m, block_n, split_id, k_start, k_end)) {
            if (block_m >= M || block_n >= N || k_start >= k_end) continue;

            uint32_t rem_kt = (k_end - k_start + BK - 1u) / BK;
            float acc[8][8] = {0.f};
            for (; rem_kt > 0u; --rem_kt) {
                mbar_wait_parity(&full_bar[stg], phase);
                const float4* As_stg = ab_base + stg * STAGE_AB_F4;
                const float4* Bs_stg = As_stg + STAGE_A_F4;

                if constexpr (A_TRANS && !B_TRANS) {
                    #pragma unroll 1
                    for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
                        const uint32_t kb = c4 << 2;
                        float4 fa[2][2], fb[2][2];
                        fa[0][0] = As_stg[swz_mnmajor_f4(kb, m_vec0, BM_VEC)];
                        fa[0][1] = As_stg[swz_mnmajor_f4(kb, m_vec1, BM_VEC)];
                        fb[0][0] = Bs_stg[swz_mnmajor_f4(kb, n_vec0, BN_VEC)];
                        fb[0][1] = Bs_stg[swz_mnmajor_f4(kb, n_vec1, BN_VEC)];

                        #pragma unroll
                        for (uint32_t sk = 0u; sk < 4u; ++sk) {
                            if (sk < 3u) {
                                const uint32_t nk = kb + sk + 1u;
                                const uint32_t nb = (sk + 1u) & 1u;
                                fa[nb][0] = As_stg[swz_mnmajor_f4(nk, m_vec0, BM_VEC)];
                                fa[nb][1] = As_stg[swz_mnmajor_f4(nk, m_vec1, BM_VEC)];
                                fb[nb][0] = Bs_stg[swz_mnmajor_f4(nk, n_vec0, BN_VEC)];
                                fb[nb][1] = Bs_stg[swz_mnmajor_f4(nk, n_vec1, BN_VEC)];
                            }
                            const uint32_t cb = sk & 1u;
                            const float av[8] = {fa[cb][0].x, fa[cb][0].y, fa[cb][0].z, fa[cb][0].w,
                                                 fa[cb][1].x, fa[cb][1].y, fa[cb][1].z, fa[cb][1].w};
                            const float bv[8] = {fb[cb][0].x, fb[cb][0].y, fb[cb][0].z, fb[cb][0].w,
                                                 fb[cb][1].x, fb[cb][1].y, fb[cb][1].z, fb[cb][1].w};
                            #pragma unroll
                            for (int i = 0; i < 8; ++i)
                                #pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
                        }
                    }
                } else if constexpr (!A_TRANS && !B_TRANS) {
                    #pragma unroll 1
                    for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
                        float4 a0[4], a1[4];
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            a0[r] = As_stg[swz_kmajor_f4((m_vec0 << 2) + r, c4)];
                            a1[r] = As_stg[swz_kmajor_f4((m_vec1 << 2) + r, c4)];
                        }
                        #pragma unroll
                        for (uint32_t sk = 0u; sk < 4u; ++sk) {
                            const uint32_t k = (c4 << 2) + sk;
                            const float4 fb0 = Bs_stg[swz_mnmajor_f4(k, n_vec0, BN_VEC)];
                            const float4 fb1 = Bs_stg[swz_mnmajor_f4(k, n_vec1, BN_VEC)];
                            const float av[8] = {
                                (sk == 0u ? a0[0].x : (sk == 1u ? a0[0].y : (sk == 2u ? a0[0].z : a0[0].w))),
                                (sk == 0u ? a0[1].x : (sk == 1u ? a0[1].y : (sk == 2u ? a0[1].z : a0[1].w))),
                                (sk == 0u ? a0[2].x : (sk == 1u ? a0[2].y : (sk == 2u ? a0[2].z : a0[2].w))),
                                (sk == 0u ? a0[3].x : (sk == 1u ? a0[3].y : (sk == 2u ? a0[3].z : a0[3].w))),
                                (sk == 0u ? a1[0].x : (sk == 1u ? a1[0].y : (sk == 2u ? a1[0].z : a1[0].w))),
                                (sk == 0u ? a1[1].x : (sk == 1u ? a1[1].y : (sk == 2u ? a1[1].z : a1[1].w))),
                                (sk == 0u ? a1[2].x : (sk == 1u ? a1[2].y : (sk == 2u ? a1[2].z : a1[2].w))),
                                (sk == 0u ? a1[3].x : (sk == 1u ? a1[3].y : (sk == 2u ? a1[3].z : a1[3].w)))
                            };
                            const float bv[8] = {fb0.x, fb0.y, fb0.z, fb0.w, fb1.x, fb1.y, fb1.z, fb1.w};
                            #pragma unroll
                            for (int i = 0; i < 8; ++i)
                                #pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
                        }
                    }
                } else { // !A_TRANS && B_TRANS (NT)
                    #pragma unroll 1
                    for (uint32_t c4 = 0u; c4 < 4u; ++c4) {
                        float4 b0[4], b1[4];
                        #pragma unroll
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            b0[r] = Bs_stg[swz_kmajor_f4((n_vec0 << 2) + r, c4)];
                            b1[r] = Bs_stg[swz_kmajor_f4((n_vec1 << 2) + r, c4)];
                        }
                        #pragma unroll
                        for (int half_m = 0; half_m < 2; ++half_m) {
                            const uint32_t mv = half_m ? m_vec1 : m_vec0;
                            float4 ah[4];
                            #pragma unroll
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                ah[r] = As_stg[swz_kmajor_f4((mv << 2) + r, c4)];
                            }
                            const int ib = half_m * 4;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    acc[ib + i][j]     = __fmaf_rn(ah[i].x, b0[j].x, acc[ib + i][j]);
                                    acc[ib + i][j + 4] = __fmaf_rn(ah[i].x, b1[j].x, acc[ib + i][j + 4]);
                                    acc[ib + i][j]     = __fmaf_rn(ah[i].y, b0[j].y, acc[ib + i][j]);
                                    acc[ib + i][j + 4] = __fmaf_rn(ah[i].y, b1[j].y, acc[ib + i][j + 4]);
                                    acc[ib + i][j]     = __fmaf_rn(ah[i].z, b0[j].z, acc[ib + i][j]);
                                    acc[ib + i][j + 4] = __fmaf_rn(ah[i].z, b1[j].z, acc[ib + i][j + 4]);
                                    acc[ib + i][j]     = __fmaf_rn(ah[i].w, b0[j].w, acc[ib + i][j]);
                                    acc[ib + i][j + 4] = __fmaf_rn(ah[i].w, b1[j].w, acc[ib + i][j + 4]);
                                }
                            }
                            if (half_m == 0) asm volatile("" ::: "memory");
                        }
                    }
                }

                __syncwarp();
                if (lane_id == 0u) mbar_arrive(&empty_bar[stg]);
                if (++stg == num_stages) { stg = 0u; phase ^= 1u; }
            }

            // 将累加结果写入 Cs，立即释放计算组切入下一张 Tile 的 FFMA 主循环
            for (uint32_t pass = 0u; pass < epi_passes; ++pass) {
                mbar_wait_parity(epi_empty_bar, epi_phase ^ 1u);
                if (half_cs) {
                    const uint32_t cs_base = (warp_m << 4) | (lane_m << 2);
                    const int ib = int(pass) * 4;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint32_t cr = cs_base + uint32_t(r);
                        Cs_v4[cr * BN_VEC + (n_vec0 ^ (cr & 4u))] = make_float4(acc[ib + r][0], acc[ib + r][1], acc[ib + r][2], acc[ib + r][3]);
                        Cs_v4[cr * BN_VEC + (n_vec1 ^ (cr & 4u))] = make_float4(acc[ib + r][4], acc[ib + r][5], acc[ib + r][6], acc[ib + r][7]);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint32_t cr = (r < 4) ? ((m_vec0 << 2) + uint32_t(r)) : ((m_vec1 << 2) + uint32_t(r - 4));
                        Cs_v4[cr * BN_VEC + (n_vec0 ^ (cr & 4u))] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                        Cs_v4[cr * BN_VEC + (n_vec1 ^ (cr & 4u))] = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                    }
                }
                __syncwarp();
                if (lane_id == 0u) mbar_arrive(epi_full_bar);
                epi_phase ^= 1u;
            }
        }
    } else if (tid < MATH_THREADS + LOAD_THREADS) {
        // ==================== 线程组 2：异步拷贝组 (Producer Load Group) ====================
        constexpr uint32_t A_ITERS = STAGE_A_F4 / LOAD_THREADS;
        constexpr uint32_t B_ITERS = STAGE_B_F4 / LOAD_THREADS;
        const uint32_t ltid   = tid - MATH_THREADS;
        const bool a_vec_ok   = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && (((A_TRANS ? M : K) & 3u) == 0u);
        const bool b_vec_ok   = ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) && (((B_TRANS ? K : N) & 3u) == 0u);

        uint32_t stg = 0u, phase = 0u, iter = 0u;
        uint32_t block_m, block_n, split_id, k_start, k_end;

        while (next_tile(iter, block_m, block_n, split_id, k_start, k_end)) {
            if (block_m >= M || block_n >= N || k_start >= k_end) continue;

            for (uint32_t kt = k_start; kt < k_end; kt += BK) {
                mbar_wait_parity(&empty_bar[stg], phase ^ 1u);
                float4* As_stg = ab_base + stg * STAGE_AB_F4;
                float4* Bs_stg = As_stg + STAGE_A_F4;

                #pragma unroll 2
                for (uint32_t it = 0u; it < A_ITERS; ++it) {
                    const uint32_t lin = ltid + it * LOAD_THREADS;
                    if constexpr (A_TRANS) {
                        const uint32_t k_loc = lin / BM_VEC, m_vec = lin % BM_VEC;
                        const uint32_t gk = kt + k_loc, gm = block_m + (m_vec << 2);
                        float4* dst = &As_stg[swz_mnmajor_f4(k_loc, m_vec, BM_VEC)];
                        if (a_vec_ok) {
                            cp_async_cg_16B(dst, A + size_t(gk) * M + gm, (gk < k_end) && (gm + 4u <= M));
                        } else {
                            float t[4] = {0.f, 0.f, 0.f, 0.f};
                            if (gk < k_end) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j)
                                    if (gm + j < M) t[j] = A[size_t(gk) * M + gm + j];
                            }
                            *dst = make_float4(t[0], t[1], t[2], t[3]);
                        }
                    } else {
                        const uint32_t m_loc = lin >> 2, c4 = lin & 3u;
                        const uint32_t gm = block_m + m_loc, gk = kt + (c4 << 2);
                        float4* dst = &As_stg[swz_kmajor_f4(m_loc, c4)];
                        if (a_vec_ok) {
                            cp_async_cg_16B(dst, A + size_t(gm) * K + gk, (gm < M) && (gk < k_end));
                        } else {
                            float t[4] = {0.f, 0.f, 0.f, 0.f};
                            if (gm < M) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j)
                                    if (gk + j < k_end) t[j] = A[size_t(gm) * K + gk + j];
                            }
                            *dst = make_float4(t[0], t[1], t[2], t[3]);
                        }
                    }
                }

                #pragma unroll 2
                for (uint32_t it = 0u; it < B_ITERS; ++it) {
                    const uint32_t lin = ltid + it * LOAD_THREADS;
                    if constexpr (!B_TRANS) {
                        const uint32_t k_loc = lin / BN_VEC, n_vec = lin % BN_VEC;
                        const uint32_t gk = kt + k_loc, gn = block_n + (n_vec << 2);
                        float4* dst = &Bs_stg[swz_mnmajor_f4(k_loc, n_vec, BN_VEC)];
                        if (b_vec_ok) {
                            cp_async_cg_16B(dst, B + size_t(gk) * N + gn, (gk < k_end) && (gn + 4u <= N));
                        } else {
                            float t[4] = {0.f, 0.f, 0.f, 0.f};
                            if (gk < k_end) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j)
                                    if (gn + j < N) t[j] = B[size_t(gk) * N + gn + j];
                            }
                            *dst = make_float4(t[0], t[1], t[2], t[3]);
                        }
                    } else {
                        const uint32_t n_loc = lin >> 2, c4 = lin & 3u;
                        const uint32_t gn = block_n + n_loc, gk = kt + (c4 << 2);
                        float4* dst = &Bs_stg[swz_kmajor_f4(n_loc, c4)];
                        if (b_vec_ok) {
                            cp_async_cg_16B(dst, B + size_t(gn) * K + gk, (gn < N) && (gk < k_end));
                        } else {
                            float t[4] = {0.f, 0.f, 0.f, 0.f};
                            if (gn < N) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j)
                                    if (gk + j < k_end) t[j] = B[size_t(gn) * K + gk + j];
                            }
                            *dst = make_float4(t[0], t[1], t[2], t[3]);
                        }
                    }
                }

                if (a_vec_ok && b_vec_ok) {
                    cp_async_mbar_arrive(&full_bar[stg]);
                } else {
                    if (a_vec_ok || b_vec_ok) { cp_async_commit_group(); cp_async_wait_all(); }
                    mbar_arrive(&full_bar[stg]);
                }
                if (++stg == num_stages) { stg = 0u; phase ^= 1u; }
            }
        }
    } else {
        // ==================== 线程组 3：写回组 (Epilogue Writeback Group) ====================
        constexpr uint32_t EPI_ROW_STEP = EPI_THREADS / BN_VEC; // 2 (BN=128) 或 4 (BN=64)
        const uint32_t etid      = tid - (MATH_THREADS + LOAD_THREADS);
        const uint32_t epi_r     = etid / BN_VEC;
        const uint32_t n_vec     = etid % BN_VEC;
        const bool accumulate    = (flags & 1u) != 0u;
        const bool use_ws        = ((flags >> 1) & 1u) != 0u;
        const bool split_atomic  = (split_k > 1u) && !use_ws;
        const bool n_div4        = ((N & 3u) == 0u);
        const bool c_align16     = ((reinterpret_cast<uintptr_t>(C_out) & 15u) == 0u);
        const bool c_align8      = ((reinterpret_cast<uintptr_t>(C_out) & 7u) == 0u);
        const bool res_align16   = !FUSED_ADD || ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u);
        const bool bias_align16  = !FUSED_ADD || !bias || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

        uint32_t epi_phase = 0u, iter = 0u;
        uint32_t block_m, block_n, split_id, k_start, k_end;

        while (next_tile(iter, block_m, block_n, split_id, k_start, k_end)) {
            if (block_m >= M || block_n >= N || k_start >= k_end) continue;

            const uint32_t gn    = block_n + (n_vec << 2);
            const bool full_col4 = (gn + 4u <= N);
            float4 bias_v4       = make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (FUSED_ADD) {
                if (bias && gn < N) {
                    if (n_div4 && bias_align16 && full_col4) {
                        bias_v4 = *reinterpret_cast<const float4*>(bias + gn);
                    } else {
                        bias_v4 = make_float4(
                            (gn + 0u < N) ? __ldg(&bias[gn + 0u]) : 0.f,
                            (gn + 1u < N) ? __ldg(&bias[gn + 1u]) : 0.f,
                            (gn + 2u < N) ? __ldg(&bias[gn + 2u]) : 0.f,
                            (gn + 3u < N) ? __ldg(&bias[gn + 3u]) : 0.f);
                    }
                }
            }

            const size_t ws_base = use_ws ? (size_t(split_id) * size_t(M) * size_t(N)) : 0u;

            for (uint32_t pass = 0u; pass < epi_passes; ++pass) {
                mbar_wait_parity(epi_full_bar, epi_phase);

                for (uint32_t cr = epi_r; cr < cs_rows; cr += EPI_ROW_STEP) {
                    const uint32_t in_m = half_cs ? (((cr >> 4) << 5) | (pass << 4) | (cr & 15u)) : cr;
                    const uint32_t gm   = block_m + in_m;
                    if (gm >= M || gn >= N) continue;

                    const float4 v4     = Cs_v4[cr * BN_VEC + (n_vec ^ (cr & 4u))];
                    const size_t row_off = size_t(gm) * N + gn;

                    if constexpr (FUSED_ADD) {
                        if (n_div4 && c_align16 && res_align16 && full_col4) {
                            const float4 r4 = *reinterpret_cast<const float4*>(res + row_off);
                            *reinterpret_cast<float4*>(static_cast<float*>(C_out) + row_off) = make_float4(
                                v4.x + r4.x + bias_v4.x, v4.y + r4.y + bias_v4.y,
                                v4.z + r4.z + bias_v4.z, v4.w + r4.w + bias_v4.w);
                        } else {
                            const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                            const float bs[4] = {bias_v4.x, bias_v4.y, bias_v4.z, bias_v4.w};
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gn + j < N) static_cast<float*>(C_out)[row_off + j] = vs[j] + res[row_off + j] + bs[j];
                        }
                    } else if (use_ws) {
                        float* dst = static_cast<float*>(C_out) + ws_base + row_off;
                        if (n_div4 && c_align16 && full_col4) {
                            *reinterpret_cast<float4*>(dst) = v4;
                        } else {
                            const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gn + j < N) dst[j] = vs[j];
                        }
                    } else if (split_atomic) {
                        float* dst = static_cast<float*>(C_out) + row_off;
                        const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j)
                            if (gn + j < N) atomicAdd(dst + j, vs[j]);
                    } else if (out_bf16) {
                        uint16_t* dst = static_cast<uint16_t*>(C_out) + row_off;
                        if (n_div4 && c_align8 && full_col4) {
                            float x0 = v4.x, x1 = v4.y, x2 = v4.z, x3 = v4.w;
                            if (accumulate) {
                                const uint2 p2 = *reinterpret_cast<const uint2*>(dst);
                                x0 += bf16_to_float(uint16_t(p2.x & 0xffffu));
                                x1 += bf16_to_float(uint16_t(p2.x >> 16));
                                x2 += bf16_to_float(uint16_t(p2.y & 0xffffu));
                                x3 += bf16_to_float(uint16_t(p2.y >> 16));
                            }
                            *reinterpret_cast<uint2*>(dst) = make_uint2(
                                uint32_t(float_to_bf16_rne(x0)) | (uint32_t(float_to_bf16_rne(x1)) << 16),
                                uint32_t(float_to_bf16_rne(x2)) | (uint32_t(float_to_bf16_rne(x3)) << 16));
                        } else {
                            const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                if (gn + j < N) {
                                    float val = vs[j];
                                    if (accumulate) val += bf16_to_float(dst[j]);
                                    dst[j] = float_to_bf16_rne(val);
                                }
                            }
                        }
                    } else {
                        float* dst = static_cast<float*>(C_out) + row_off;
                        if (n_div4 && c_align16 && full_col4) {
                            if (accumulate) {
                                const float4 p4 = *reinterpret_cast<const float4*>(dst);
                                *reinterpret_cast<float4*>(dst) = make_float4(v4.x + p4.x, v4.y + p4.y, v4.z + p4.z, v4.w + p4.w);
                            } else {
                                *reinterpret_cast<float4*>(dst) = v4;
                            }
                        } else {
                            const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gn + j < N) dst[j] = accumulate ? (dst[j] + vs[j]) : vs[j];
                        }
                    }
                }

                __syncwarp();
                if (lane_id == 0u) mbar_arrive(epi_empty_bar);
                epi_phase ^= 1u;
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    // ==================== __CUDA_ARCH__ < 800 (Tesla T4) CUTLASS BMxBNx8 标准双缓冲实现 ====================
    static_assert((BM == 128u || BM == 64u) && (BN == 128u || BN == 64u) && BK == 16u, "T4 tile spec");
    if (M == 0u || N == 0u || K == 0u) return;

    constexpr uint32_t BK_T4        = 8u;                                   
    constexpr uint32_t WARPS_M      = BM / 32u;
    constexpr uint32_t WARPS_N      = BN / 64u;
    constexpr uint32_t MATH_WARPS   = WARPS_M * WARPS_N;   // 8 (128x128) 或 4 (128x64 / 64x128)
    constexpr uint32_t MATH_THREADS = MATH_WARPS * 32u;    // 256 或 128
    constexpr uint32_t PAD_A        = A_TRANS ? 0u : 4u;
    constexpr uint32_t PAD_B        = B_TRANS ? 4u : 0u; 
    constexpr uint32_t AS_STRIDE    = BM + PAD_A;
    constexpr uint32_t BS_STRIDE    = BN + PAD_B;
    constexpr uint32_t STAGE_A_F    = BK_T4 * AS_STRIDE;
    constexpr uint32_t STAGE_B_F    = BK_T4 * BS_STRIDE;
    constexpr uint32_t BM_VEC       = BM / 4u;
    constexpr uint32_t BN_VEC       = BN / 4u;
    constexpr uint32_t A_LDG        = (BM * BK_T4 / 4u) / MATH_THREADS;
    constexpr uint32_t B_LDG        = (BN * BK_T4 / 4u) / MATH_THREADS;

    const uint32_t tid = threadIdx.x;
    if (tid >= MATH_THREADS) return;

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, flags >> 2, pid_m, pid_n);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_n = pid_n * BN;
    if (block_m >= M || block_n >= N) return;

    const uint32_t total_kt     = (K + BK_T4 - 1u) / BK_T4;
    const uint32_t kt_per_split = (total_kt + gridDim.z - 1u) / gridDim.z;
    const uint32_t k_start      = blockIdx.z * kt_per_split * BK_T4;
    const uint32_t k_end        = min(K, k_start + kt_per_split * BK_T4);
    if (k_start >= k_end) return;

    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];
    float* As_base = reinterpret_cast<float*>(smem_bytes_raw);
    float* Bs_base = As_base + 2u * STAGE_A_F;

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t warp_m  = (WARPS_N == 2u) ? (warp_id >> 1) : warp_id;
    const uint32_t warp_n  = (WARPS_N == 2u) ? (warp_id & 1u) : 0u;
    const uint32_t lane_m  = ((lane_id & 16u) >> 3) | ((lane_id & 4u) >> 2);
    const uint32_t lane_n  = ((lane_id & 8u) >> 1) | (lane_id & 3u);

    const uint32_t m_off0 = (warp_m << 5) | (lane_m << 2);
    const uint32_t m_off1 = m_off0 + 16u;
    const uint32_t n_off0 = (warp_n << 6) | (lane_n << 2);
    const uint32_t n_off1 = n_off0 + 32u;

    const bool a_vec_ok  = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && (((A_TRANS ? M : K) & 3u) == 0u);
    const bool b_vec_ok  = ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) && (((B_TRANS ? K : N) & 3u) == 0u);
    const bool full_tile = a_vec_ok && b_vec_ok && (block_m + BM <= M) && (block_n + BN <= N) && (((k_end - k_start) & 7u) == 0u);

    float4 ldg_a[A_LDG], ldg_b[B_LDG];
    float acc[8][8] = {0.f};

    auto store_ab_smem = [&](uint32_t ws) {
        float* As_w = As_base + ws * STAGE_A_F;
        float* Bs_w = Bs_base + ws * STAGE_B_F;
        #pragma unroll
        for (uint32_t it = 0u; it < A_LDG; ++it) {
            const uint32_t lin = tid + it * MATH_THREADS;
            if constexpr (A_TRANS) {
                *reinterpret_cast<float4*>(As_w + (lin / BM_VEC) * AS_STRIDE + (lin % BM_VEC) * 4u) = ldg_a[it];
            } else {
                const uint32_t m_loc = lin >> 1, kb = (lin & 1u) << 2;
                float* dst = As_w + kb * AS_STRIDE + m_loc;
                dst[0u * AS_STRIDE] = ldg_a[it].x;
                dst[1u * AS_STRIDE] = ldg_a[it].y;
                dst[2u * AS_STRIDE] = ldg_a[it].z;
                dst[3u * AS_STRIDE] = ldg_a[it].w;
            }
        }
        #pragma unroll
        for (uint32_t it = 0u; it < B_LDG; ++it) {
            const uint32_t lin = tid + it * MATH_THREADS;
            if constexpr (!B_TRANS) {
                *reinterpret_cast<float4*>(Bs_w + (lin / BN_VEC) * BS_STRIDE + (lin % BN_VEC) * 4u) = ldg_b[it];
            } else {
                const uint32_t n_loc = lin >> 1, kb = (lin & 1u) << 2;
                float* dst = Bs_w + kb * BS_STRIDE + n_loc;
                dst[0u * BS_STRIDE] = ldg_b[it].x;
                dst[1u * BS_STRIDE] = ldg_b[it].y;
                dst[2u * BS_STRIDE] = ldg_b[it].z;
                dst[3u * BS_STRIDE] = ldg_b[it].w;
            }
        }
    };

    auto load_frag = [&](uint32_t rs, uint32_t k_sub, float4 (&af)[2], float4 (&bf)[2]) {
        const float* As_r = As_base + rs * STAGE_A_F + k_sub * AS_STRIDE;
        const float* Bs_r = Bs_base + rs * STAGE_B_F + k_sub * BS_STRIDE;
        af[0] = *reinterpret_cast<const float4*>(As_r + m_off0);
        af[1] = *reinterpret_cast<const float4*>(As_r + m_off1);
        bf[0] = *reinterpret_cast<const float4*>(Bs_r + n_off0);
        bf[1] = *reinterpret_cast<const float4*>(Bs_r + n_off1);
    };

    auto fma_8x8_rn = [](float (&c)[8][8], const float4 (&af)[2], const float4 (&bf)[2]) {
        const float av[8] = {af[0].x, af[0].y, af[0].z, af[0].w, af[1].x, af[1].y, af[1].z, af[1].w};
        const float bv[8] = {bf[0].x, bf[0].y, bf[0].z, bf[0].w, bf[1].x, bf[1].y, bf[1].z, bf[1].w};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                c[i][j] = __fmaf_rn(av[i], bv[j], c[i][j]);
    };

    auto consume_stage = [&](uint32_t& stg, bool has_next, float4 (&fa)[2][2], float4 (&fb)[2][2]) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            load_frag(stg, uint32_t(k + 1), fa[(k + 1) & 1], fb[(k + 1) & 1]);
            fma_8x8_rn(acc, fa[k & 1], fb[k & 1]);
        }
        if (has_next) {
            const uint32_t next_stg = stg ^ 1u;
            store_ab_smem(next_stg);
            __syncthreads();
            stg = next_stg;
            load_frag(stg, 0u, fa[0], fb[0]);
        }
        fma_8x8_rn(acc, fa[1], fb[1]);
    };

    if (full_tile) {
        const float* a_ptr[A_LDG];
        const float* b_ptr[B_LDG];
        const size_t a_step = A_TRANS ? (size_t(BK_T4) * M) : size_t(BK_T4);
        const size_t b_step = B_TRANS ? size_t(BK_T4) : (size_t(BK_T4) * N);
        #pragma unroll
        for (uint32_t it = 0u; it < A_LDG; ++it) {
            const uint32_t lin = tid + it * MATH_THREADS;
            a_ptr[it] = A_TRANS
                ? (A + size_t(k_start + lin / BM_VEC) * M + block_m + (lin % BM_VEC) * 4u)
                : (A + size_t(block_m + (lin >> 1)) * K + k_start + ((lin & 1u) << 2));
            ldg_a[it] = __ldg(reinterpret_cast<const float4*>(a_ptr[it]));
            a_ptr[it] += a_step;
        }
        #pragma unroll
        for (uint32_t it = 0u; it < B_LDG; ++it) {
            const uint32_t lin = tid + it * MATH_THREADS;
            b_ptr[it] = (!B_TRANS)
                ? (B + size_t(k_start + lin / BN_VEC) * N + block_n + (lin % BN_VEC) * 4u)
                : (B + size_t(block_n + (lin >> 1)) * K + k_start + ((lin & 1u) << 2));
            ldg_b[it] = __ldg(reinterpret_cast<const float4*>(b_ptr[it]));
            b_ptr[it] += b_step;
        }
        store_ab_smem(0u);
        __syncthreads();

        float4 fa[2][2], fb[2][2];
        uint32_t stg = 0u;
        load_frag(0u, 0u, fa[0], fb[0]);

        for (uint32_t rem = (k_end - k_start) >> 3; rem > 0u; --rem) {
            const bool has_next = (rem > 1u);
            if (has_next) {
                #pragma unroll
                for (uint32_t it = 0u; it < A_LDG; ++it) {
                    ldg_a[it] = __ldg(reinterpret_cast<const float4*>(a_ptr[it]));
                    a_ptr[it] += a_step;
                }
                #pragma unroll
                for (uint32_t it = 0u; it < B_LDG; ++it) {
                    ldg_b[it] = __ldg(reinterpret_cast<const float4*>(b_ptr[it]));
                    b_ptr[it] += b_step;
                }
            }
            consume_stage(stg, has_next, fa, fb);
        }
    } else {                                                                          // <--- 边界 / 非对齐慢路径（保持 1e-6 严格精度）
        auto load_ab_slow = [&](uint32_t kt) {
            #pragma unroll
            for (uint32_t it = 0u; it < A_LDG; ++it) {
                const uint32_t lin = tid + it * MATH_THREADS;
                if constexpr (A_TRANS) {
                    const uint32_t k_loc = lin / BM_VEC, m_col = (lin % BM_VEC) * 4u;
                    const uint32_t gk = kt + k_loc, gm = block_m + m_col;
                    if (a_vec_ok && gk < k_end && gm + 4u <= M) {
                        ldg_a[it] = __ldg(reinterpret_cast<const float4*>(A + size_t(gk) * M + gm));
                    } else {
                        float t[4] = {0.f, 0.f, 0.f, 0.f};
                        if (gk < k_end) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gm + j < M) t[j] = A[size_t(gk) * M + gm + j];
                        }
                        ldg_a[it] = make_float4(t[0], t[1], t[2], t[3]);
                    }
                } else {
                    const uint32_t m_loc = lin >> 1, k_col = (lin & 1u) << 2;
                    const uint32_t gm = block_m + m_loc, gk = kt + k_col;
                    if (a_vec_ok && gm < M && gk + 4u <= k_end) {
                        ldg_a[it] = __ldg(reinterpret_cast<const float4*>(A + size_t(gm) * K + gk));
                    } else {
                        float t[4] = {0.f, 0.f, 0.f, 0.f};
                        if (gm < M) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gk + j < k_end) t[j] = A[size_t(gm) * K + gk + j];
                        }
                        ldg_a[it] = make_float4(t[0], t[1], t[2], t[3]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t it = 0u; it < B_LDG; ++it) {
                const uint32_t lin = tid + it * MATH_THREADS;
                if constexpr (!B_TRANS) {
                    const uint32_t k_loc = lin / BN_VEC, n_col = (lin % BN_VEC) * 4u;
                    const uint32_t gk = kt + k_loc, gn = block_n + n_col;
                    if (b_vec_ok && gk < k_end && gn + 4u <= N) {
                        ldg_b[it] = __ldg(reinterpret_cast<const float4*>(B + size_t(gk) * N + gn));
                    } else {
                        float t[4] = {0.f, 0.f, 0.f, 0.f};
                        if (gk < k_end) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gn + j < N) t[j] = B[size_t(gk) * N + gn + j];
                        }
                        ldg_b[it] = make_float4(t[0], t[1], t[2], t[3]);
                    }
                } else {
                    const uint32_t n_loc = lin >> 1, k_col = (lin & 1u) << 2;
                    const uint32_t gn = block_n + n_loc, gk = kt + k_col;
                    if (b_vec_ok && gn < N && gk + 4u <= k_end) {
                        ldg_b[it] = __ldg(reinterpret_cast<const float4*>(B + size_t(gn) * K + gk));
                    } else {
                        float t[4] = {0.f, 0.f, 0.f, 0.f};
                        if (gn < N) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j)
                                if (gk + j < k_end) t[j] = B[size_t(gn) * K + gk + j];
                        }
                        ldg_b[it] = make_float4(t[0], t[1], t[2], t[3]);
                    }
                }
            }
        };

        load_ab_slow(k_start);
        store_ab_smem(0u);
        __syncthreads();

        float4 fa[2][2], fb[2][2];
        uint32_t stg = 0u;
        load_frag(0u, 0u, fa[0], fb[0]);

        for (uint32_t kt = k_start; kt < k_end; kt += BK_T4) {
            const uint32_t next_kt = kt + BK_T4;
            const bool has_next = (next_kt < k_end);
            if (has_next) load_ab_slow(next_kt);
            consume_stage(stg, has_next, fa, fb);
        }
    }

    // 零 Cs 中转：直接从寄存器合并 float4 / uint2 写回全局显存
    const bool accumulate   = (flags & 1u) != 0u;
    const bool use_ws       = ((flags >> 1) & 1u) != 0u;
    const bool split_atomic = (gridDim.z > 1u) && !use_ws;
    const bool n_div4       = ((N & 3u) == 0u);
    const bool c_align16    = ((reinterpret_cast<uintptr_t>(C_out) & 15u) == 0u);
    const bool c_align8     = ((reinterpret_cast<uintptr_t>(C_out) & 7u) == 0u);
    const bool res_align16  = !FUSED_ADD || ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u);
    const bool bias_align16 = !FUSED_ADD || !bias || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

    const uint32_t gn_pair[2] = {block_n + n_off0, block_n + n_off1};
    float4 bias_pair[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
    if constexpr (FUSED_ADD) {
        if (bias) {
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint32_t gn = gn_pair[q];
                if (gn < N) {
                    if (n_div4 && bias_align16 && gn + 4u <= N) {
                        bias_pair[q] = *reinterpret_cast<const float4*>(bias + gn);
                    } else {
                        bias_pair[q] = make_float4(
                            (gn + 0u < N) ? __ldg(&bias[gn + 0u]) : 0.f,
                            (gn + 1u < N) ? __ldg(&bias[gn + 1u]) : 0.f,
                            (gn + 2u < N) ? __ldg(&bias[gn + 2u]) : 0.f,
                            (gn + 3u < N) ? __ldg(&bias[gn + 3u]) : 0.f);
                    }
                }
            }
        }
    }

    const size_t ws_base = use_ws ? (size_t(blockIdx.z) * size_t(M) * size_t(N)) : 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t in_m = (r < 4) ? (m_off0 + uint32_t(r)) : (m_off1 + uint32_t(r - 4));
        const uint32_t gm   = block_m + in_m;
        if (gm >= M) continue;

        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t gn = gn_pair[q];
            if (gn >= N) continue;
            const bool full_col4 = (gn + 4u <= N);
            const int jb         = q * 4;
            const float4 v4      = make_float4(acc[r][jb], acc[r][jb + 1], acc[r][jb + 2], acc[r][jb + 3]);
            const size_t row_off = size_t(gm) * N + gn;

            if constexpr (FUSED_ADD) {
                if (n_div4 && c_align16 && res_align16 && full_col4) {
                    const float4 r4 = *reinterpret_cast<const float4*>(res + row_off);
                    const float4 b4 = bias_pair[q];
                    *reinterpret_cast<float4*>(static_cast<float*>(C_out) + row_off) = make_float4(
                        v4.x + r4.x + b4.x, v4.y + r4.y + b4.y,
                        v4.z + r4.z + b4.z, v4.w + r4.w + b4.w);
                } else {
                    const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                    const float bs[4] = {bias_pair[q].x, bias_pair[q].y, bias_pair[q].z, bias_pair[q].w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j)
                        if (gn + j < N) static_cast<float*>(C_out)[row_off + j] = vs[j] + res[row_off + j] + bs[j];
                }
            } else if (use_ws) {
                float* dst = static_cast<float*>(C_out) + ws_base + row_off;
                if (n_div4 && c_align16 && full_col4) {
                    *reinterpret_cast<float4*>(dst) = v4;
                } else {
                    const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j)
                        if (gn + j < N) dst[j] = vs[j];
                }
            } else if (split_atomic) {
                float* dst = static_cast<float*>(C_out) + row_off;
                const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j)
                    if (gn + j < N) atomicAdd(dst + j, vs[j]);
            } else if (out_bf16) {
                uint16_t* dst = static_cast<uint16_t*>(C_out) + row_off;
                if (n_div4 && c_align8 && full_col4) {
                    float x0 = v4.x, x1 = v4.y, x2 = v4.z, x3 = v4.w;
                    if (accumulate) {
                        const uint2 p2 = *reinterpret_cast<const uint2*>(dst);
                        x0 += bf16_to_float(uint16_t(p2.x & 0xffffu));
                        x1 += bf16_to_float(uint16_t(p2.x >> 16));
                        x2 += bf16_to_float(uint16_t(p2.y & 0xffffu));
                        x3 += bf16_to_float(uint16_t(p2.y >> 16));
                    }
                    *reinterpret_cast<uint2*>(dst) = make_uint2(
                        uint32_t(float_to_bf16_rne(x0)) | (uint32_t(float_to_bf16_rne(x1)) << 16),
                        uint32_t(float_to_bf16_rne(x2)) | (uint32_t(float_to_bf16_rne(x3)) << 16));
                } else {
                    const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (gn + j < N) {
                            float val = vs[j];
                            if (accumulate) val += bf16_to_float(dst[j]);
                            dst[j] = float_to_bf16_rne(val);
                        }
                    }
                }
            } else {
                float* dst = static_cast<float*>(C_out) + row_off;
                if (n_div4 && c_align16 && full_col4) {
                    if (accumulate) {
                        const float4 p4 = *reinterpret_cast<const float4*>(dst);
                        *reinterpret_cast<float4*>(dst) = make_float4(v4.x + p4.x, v4.y + p4.y, v4.z + p4.z, v4.w + p4.w);
                    } else {
                        *reinterpret_cast<float4*>(dst) = v4;
                    }
                } else {
                    const float vs[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j)
                        if (gn + j < N) dst[j] = accumulate ? (dst[j] + vs[j]) : vs[j];
                }
            }
        }
    }
#else
    (void)A; (void)B; (void)res; (void)bias; (void)C_out;
    (void)M; (void)N; (void)K; (void)flags; (void)out_bf16;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define SGEMM_128_BOUNDS __launch_bounds__(256, 2)
#define SGEMM_64_BOUNDS  __launch_bounds__(128, 2)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860) && (__CUDA_ARCH__ < 900)
#define SGEMM_128_BOUNDS __launch_bounds__(384, 1)
#define SGEMM_64_BOUNDS  __launch_bounds__(256, 1)
#else
#define SGEMM_128_BOUNDS __launch_bounds__(384, 1)
#define SGEMM_64_BOUNDS  __launch_bounds__(256, 2)
#endif

__global__ SGEMM_128_BOUNDS void cuda_sgemm_nn_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_128_BOUNDS void cuda_sgemm_nt_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_128_BOUNDS void cuda_sgemm_tn_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
}

__global__ __launch_bounds__(256, 2) void cuda_sgemm_nn_tc_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (M > 0u && N > 0u && K > 0u)
        cuda_tc_fp16_sm75_impl<128u, 128u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
#else
    (void)A; (void)B; (void)C_out; (void)M; (void)N; (void)K; (void)flags;
#endif
}

__global__ __launch_bounds__(256, 2) void cuda_sgemm_nt_tc_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (M > 0u && N > 0u && K > 0u)
        cuda_tc_fp16_sm75_impl<128u, 128u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
#else
    (void)A; (void)B; (void)C_out; (void)M; (void)N; (void)K; (void)flags;
#endif
}

__global__ __launch_bounds__(256, 2) void cuda_sgemm_tn_tc_128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (M > 0u && N > 0u && K > 0u)
        cuda_tc_fp16_sm75_impl<128u, 128u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
#else
    (void)A; (void)B; (void)C_out; (void)M; (void)N; (void)K; (void)flags; (void)out_bf16;
#endif
}


__global__ SGEMM_64_BOUNDS void cuda_sgemm_nn_128x64_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_64_BOUNDS void cuda_sgemm_nt_128x64_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_64_BOUNDS void cuda_sgemm_tn_128x64_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
}

__global__ SGEMM_64_BOUNDS void cuda_sgemm_nn_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, false, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_64_BOUNDS void cuda_sgemm_nt_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, false, true, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, 0u);
}

__global__ SGEMM_64_BOUNDS void cuda_sgemm_tn_64x128_kernel(
    const float* __restrict__ A, const float* __restrict__ B, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, true, false, false>(A, B, nullptr, nullptr, C_out, M, N, K, flags, out_bf16);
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

__global__ __launch_bounds__(256, 2) void fp16_quant_colwise_kernel(
    const float* __restrict__ src,
    __half* __restrict__ q_out,
    float* __restrict__ sb_out,
    uint32_t rows, uint32_t cols, uint32_t src_ld
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (src_ld & 0x80000000u) {
        const bool in_bf16   = (src_ld & 0x40000000u) != 0u;
        const bool no_trans  = (src_ld & 0x20000000u) != 0u;
        const uint32_t ld    = src_ld & 0x1fffffffu;
        const uint32_t tid   = threadIdx.x, tx = tid & 31u, ty = tid >> 5;
        const uint32_t k0    = blockIdx.x << 7, n0 = blockIdx.y << 7, z = blockIdx.z;
        const uint32_t gn    = n0 + tx * 4u;
        const size_t z_in4   = (size_t(z) * rows * ld) >> 2;
        const size_t w_slot  = ((size_t(rows) * cols + 15u) & ~size_t(15u))
                             + ((size_t(rows >> 7) * (cols >> 7) * 4u + 15u) & ~size_t(15u));
        const uint2* src_b16 = reinterpret_cast<const uint2*>(src) + z_in4;
        const float4* src_f4 = reinterpret_cast<const float4*>(src) + z_in4;
        if (!no_trans) {
            q_out  = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(q_out) + size_t(z) * w_slot);
            sb_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sb_out) + size_t(z) * w_slot);
        }
        __shared__ float sm_bmax[8];
        __shared__ uint4 sm_tr_u4[128][9];
        uint8_t (*sm_tr)[144] = reinterpret_cast<uint8_t (*)[144]>(sm_tr_u4);
        float4 rv[16];
        float am = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 16u; ++s) {
            const size_t idx4 = ((size_t(k0 + s * 8u + ty) * ld + gn) >> 2);
            float4 v;
            if (in_bf16) {
                const uint2 u = __ldg(&src_b16[idx4]);
                v = make_float4(__uint_as_float((u.x & 0xffffu) << 16), __uint_as_float(u.x & 0xffff0000u),
                                __uint_as_float((u.y & 0xffffu) << 16), __uint_as_float(u.y & 0xffff0000u));
            } else {
                v = __ldg(&src_f4[idx4]);
            }
            rv[s] = v;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
        if (tx == 0u) sm_bmax[ty] = am;
        __syncthreads();
        float bmax = (tid < 8u) ? sm_bmax[tid] : 0.0f;
        if (tid < 32u) {
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, m));
            if (tid == 0u) {
                const float sfb = fmaxf(bmax, 1e-4f) * (1.0f / 448.0f);
                const uint32_t sb_idx = no_trans
                    ? (blockIdx.x * ((cols >> 7) * gridDim.z) + z * (cols >> 7) + blockIdx.y)
                    : (blockIdx.y * (rows >> 7) + blockIdx.x);
                sb_out[sb_idx] = sfb;
                sm_bmax[0] = (bmax > 1e-4f) ? __fdiv_rn(448.0f, bmax) : 4480000.0f;
            }
        }
        __syncthreads();
        const float inv_s = sm_bmax[0];
        if (no_trans) {
            const size_t dst_ld = size_t(cols) * gridDim.z;
            uint8_t* q_u8 = reinterpret_cast<uint8_t*>(q_out) + size_t(z) * cols + gn;
            #pragma unroll
            for (uint32_t s = 0u; s < 16u; ++s)
                *reinterpret_cast<uint32_t*>(q_u8 + size_t(k0 + s * 8u + ty) * dst_ld) = tc_pack_e4m3x4(rv[s], inv_s);
            return;
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 16u; ++s) {
            const uint32_t p = tc_pack_e4m3x4(rv[s], inv_s);
            const uint32_t kl = s * 8u + ty, nl = tx * 4u;
            sm_tr[nl][kl] = uint8_t(p); sm_tr[nl + 1u][kl] = uint8_t(p >> 8);
            sm_tr[nl + 2u][kl] = uint8_t(p >> 16); sm_tr[nl + 3u][kl] = uint8_t(p >> 24);
        }
        __syncthreads();
        const uint32_t r_out = tid >> 3, c_u4 = tid & 7u;
        uint8_t* q_u8 = reinterpret_cast<uint8_t*>(q_out) + k0 + (c_u4 << 4);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i)
            *reinterpret_cast<uint4*>(q_u8 + size_t(n0 + i * 32u + r_out) * rows) =
                sm_tr_u4[i * 32u + r_out][c_u4];
        return;
    }
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (rows == 0u || cols == 0u) return;
    const uint32_t col_base = (gridDim.x - 1u - blockIdx.x) * 16u;
    if (col_base >= cols) return;

    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t sm_max[8][16];
    __shared__ alignas(16) float sm_qs[16];

    const bool vec4 = ((src_ld & 3u) == 0u) && ((cols & 3u) == 0u) && (col_base + 16u <= cols) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(q_out) & 7u) == 0u);

    if (vec4) {
        constexpr uint32_t kRegChunks = 16u;
        const uint32_t tx             = tid & 3u;
        const uint32_t ty             = tid >> 2;
        const uint32_t col4           = (col_base >> 2) + tx;
        const uint32_t src_ld4        = src_ld >> 2;
        const uint32_t dst_ld4        = cols >> 2;
        const float4* src4            = reinterpret_cast<const float4*>(src);
        const uint32_t total_chunks   = (rows + 63u) >> 6;
        const uint32_t reg_chunks     = min(total_chunks, kRegChunks);

        float4 rv[kRegChunks];
        uint32_t am0 = 0u, am1 = 0u, am2 = 0u, am3 = 0u;

        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t r = k * 64u + ty;
            if (r < rows) {
                const float4 v = __ldg(src4 + size_t(r) * src_ld4 + col4);
                rv[k] = v;
                am0 = max(am0, __float_as_uint(v.x) & 0x7fffffffu);
                am1 = max(am1, __float_as_uint(v.y) & 0x7fffffffu);
                am2 = max(am2, __float_as_uint(v.z) & 0x7fffffffu);
                am3 = max(am3, __float_as_uint(v.w) & 0x7fffffffu);
            }
        }
        for (uint32_t r = kRegChunks * 64u + ty; r < rows; r += 64u) {
            const float4 v = __ldg(src4 + size_t(r) * src_ld4 + col4);
            am0 = max(am0, __float_as_uint(v.x) & 0x7fffffffu);
            am1 = max(am1, __float_as_uint(v.y) & 0x7fffffffu);
            am2 = max(am2, __float_as_uint(v.z) & 0x7fffffffu);
            am3 = max(am3, __float_as_uint(v.w) & 0x7fffffffu);
        }

        #pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            am0 = max(am0, __shfl_xor_sync(0xffffffffu, am0, mask));
            am1 = max(am1, __shfl_xor_sync(0xffffffffu, am1, mask));
            am2 = max(am2, __shfl_xor_sync(0xffffffffu, am2, mask));
            am3 = max(am3, __shfl_xor_sync(0xffffffffu, am3, mask));
        }
        if ((tid & 31u) < 4u) {
            const uint32_t w = tid >> 5;
            sm_max[w][tx * 4u + 0u] = am0;
            sm_max[w][tx * 4u + 1u] = am1;
            sm_max[w][tx * 4u + 2u] = am2;
            sm_max[w][tx * 4u + 3u] = am3;
        }
        __syncthreads();
        if (tid < 16u) {
            uint32_t m = sm_max[0][tid];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) m = max(m, sm_max[w][tid]);
            float q_s = 0.0f, inv_s = 0.0f;
            const uint32_t exp_u = m >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(m);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            sm_qs[tid] = q_s;
            sb_out[col_base + tid] = inv_s;
        }
        __syncthreads();

        const float4 qs4 = *reinterpret_cast<const float4*>(&sm_qs[tx * 4u]);
        uint2* dst2      = reinterpret_cast<uint2*>(q_out);

        for (uint32_t k = total_chunks; k > reg_chunks; ) {
            --k;
            const uint32_t r = k * 64u + ty;
            if (r < rows) {
                const float4 v = __ldg(src4 + size_t(r) * src_ld4 + col4);
                const __half2 h0 = __floats2half2_rn(v.x * qs4.x, v.y * qs4.y);
                const __half2 h1 = __floats2half2_rn(v.z * qs4.z, v.w * qs4.w);
                dst2[size_t(r) * dst_ld4 + col4] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t r = k * 64u + ty;
            if (r < rows) {
                const __half2 h0 = __floats2half2_rn(rv[k].x * qs4.x, rv[k].y * qs4.y);
                const __half2 h1 = __floats2half2_rn(rv[k].z * qs4.z, rv[k].w * qs4.w);
                dst2[size_t(r) * dst_ld4 + col4] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
        return;
    }

    const uint32_t tx_s = tid & 15u;
    const uint32_t ty_s = tid >> 4;
    const uint32_t col  = col_base + tx_s;
    uint32_t am = 0u;
    if (col < cols) {
        for (uint32_t r = ty_s; r < rows; r += 16u) {
            am = max(am, __float_as_uint(__ldg(&src[size_t(r) * src_ld + col])) & 0x7fffffffu);
        }
    }
    am = max(am, __shfl_xor_sync(0xffffffffu, am, 16));
    if ((tid & 31u) < 16u) sm_max[tid >> 5][tx_s] = am;
    __syncthreads();
    if (tid < 16u) {
        uint32_t m = sm_max[0][tid];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) m = max(m, sm_max[w][tid]);
        float q_s = 0.0f, inv_s = 0.0f;
        const uint32_t exp_u = m >> 23;
        if (exp_u != 0u && exp_u != 255u) {
            const int s = tc_exp_shift(m);
            q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
            inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
        }
        sm_qs[tid] = q_s;
        if (col_base + tid < cols) sb_out[col_base + tid] = inv_s;
    }
    __syncthreads();
    if (col < cols) {
        const float s = sm_qs[tx_s];
        for (uint32_t r = ty_s; r < rows; r += 16u) {
            q_out[size_t(r) * cols + col] = __float2half_rn(__ldg(&src[size_t(r) * src_ld + col]) * s);
        }
    }
#else
    (void)src; (void)q_out; (void)sb_out; (void)rows; (void)cols; (void)src_ld;
#endif
}

__global__ void fp16_amax_reduce_kernel(                                                     
    const float* __restrict__ src,                                                          
    uint32_t* __restrict__ partial_max,                                                    
    uint32_t count                                                                       
) {                                                                                                    
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)                        
    const uint32_t tid = threadIdx.x;                                                                  
    const uint32_t gid = blockIdx.x * 256u + tid;                                                     
    const uint32_t stride = gridDim.x * 256u;                                                          
    uint32_t amax = 0u;                                                                                
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {                                              
        const uint32_t n4 = count >> 2;                                                               
        const float4* src4 = reinterpret_cast<const float4*>(src);                                    
        for (uint32_t i = gid; i < n4; i += stride) amax = max(amax, tc_f4_amax_bits(__ldg(&src4[i])));
        for (uint32_t c = (n4 << 2) + gid; c < count; c += stride)                               
            amax = max(amax, __float_as_uint(__ldg(&src[c])) & 0x7fffffffu);                     
    } else {                                                                          
        for (uint32_t c = gid; c < count; c += stride)                                          
            amax = max(amax, __float_as_uint(__ldg(&src[c])) & 0x7fffffffu);                     
    }                                                                                             
    #pragma unroll                                                                               
    for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    __shared__ uint32_t smem_max[8];                                                               
    if ((tid & 31u) == 0u) smem_max[tid >> 5] = amax;                                           
    __syncthreads();                                                                         
    if (tid < 32u) {                                                                         
        uint32_t bmax = (tid < 8u) ? smem_max[tid] : 0u;                                        
        #pragma unroll                                                                              
        for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask)); 
        if (tid == 0u) partial_max[blockIdx.x] = bmax;                                        
    }                                                                                         
#else                                                                                           
    (void)src; (void)partial_max; (void)count;                                                 
#endif                                                                                       
}                                                                                                

__global__ void fp16_quant_tensor_kernel(                                                              
    const float* __restrict__ src,                                                                     
    const uint32_t* __restrict__ partial_max,                                                          
    __half* __restrict__ q_out,                                                                        
    float* __restrict__ s_out,                                                                         
    uint32_t count, uint32_t num_partials, uint32_t s_len                                              
) {                                                                                                    
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#if __CUDA_ARCH__ >= 890
    if (s_len & 0x80000000u) {
        const uint32_t K       = s_len & 0x3fffffffu;
        const uint32_t kb      = blockIdx.x;
        const uint32_t row_beg = blockIdx.y * 64u + (threadIdx.x >> 5) * 8u;
        if (row_beg >= count || (kb << 7) >= K) return;
        const bool in_bf16     = (s_len & 0x40000000u) != 0u;
        const uint32_t ld      = num_partials ? num_partials : K;
        const uint32_t lane    = threadIdx.x & 31u;
        const uint32_t r_end   = min(count, row_beg + 8u);
        float* s_kb            = s_out + size_t(kb) * ((count + 3u) & ~3u);
        for (uint32_t row = row_beg; row < r_end; ++row) {
            const size_t base = size_t(row) * ld + (kb << 7) + (lane << 2);
            float4 v;
            if (in_bf16) {
                uint2 raw;
                asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(raw.x), "=r"(raw.y) : "l"(reinterpret_cast<const uint16_t*>(src) + base));
                v = unpack_bf16x4(raw);
            } else {
                asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src + base));
            }
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, mask));
            float inv_s = 0.f;
            if (lane == 0u) {
                s_kb[row] = fmaxf(am, 1e-4f) * (1.0f / 448.0f);
                inv_s = (am > 1e-4f) ? __fdiv_rn(448.0f, am) : 4480000.0f;
            }
            inv_s = __shfl_sync(0xffffffffu, inv_s, 0);
            reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(q_out) + size_t(row) * K)[kb * 32u + lane] =
                tc_pack_e4m3x4(v, inv_s);
        }
        return;
    }
#endif                  
    const uint32_t tid = threadIdx.x;                                                                  
    uint32_t m = (tid < num_partials) ? __ldg(&partial_max[tid]) : 0u;                                 
    #pragma unroll                                                                                    
    for (int mask = 16; mask > 0; mask >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));       
    __shared__ uint32_t smem_max[8];                                                                  
    __shared__ float smem_scale[2];                                                                    
    if ((tid & 31u) == 0u) smem_max[tid >> 5] = m;                                                     
    __syncthreads();                                                                                   
    if (tid < 32u) {                                                                                   
        uint32_t bmax = (tid < 8u) ? smem_max[tid] : 0u;                                              
        #pragma unroll                                                                          
        for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
        if (tid == 0u) {                                                                           
            float q_scale = 0.f, inv_scale = 0.f;                                                 
            const uint32_t exp_u = bmax >> 23;                                                
            if (exp_u != 0u && exp_u != 255u) {                                                    
                const int s = tc_exp_shift(bmax);                                              
                q_scale   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);             
                inv_scale = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);               
            }                                                                                   
            smem_scale[0] = q_scale;                                                     
            smem_scale[1] = inv_scale;                                                   
        }                                                                                      
    }                                                                                           
    __syncthreads();                                                                      

    const float q_s = smem_scale[0];                                                                   
    const float inv_s = smem_scale[1];                                                   
    const uint32_t gid = blockIdx.x * 256u + tid;                                               
    const uint32_t stride = gridDim.x * 256u;                                              
    for (uint32_t i = gid; i < s_len; i += stride) s_out[i] = inv_s;                           

    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(q_out) & 7u) == 0u)) { 
        const uint32_t n4 = count >> 2;                                                   
        const float4* src4 = reinterpret_cast<const float4*>(src);                       
        uint2* q2 = reinterpret_cast<uint2*>(q_out);                                         
        for (uint32_t i = gid; i < n4; i += stride) q2[i] = tc_pack_half4(__ldg(&src4[i]), q_s);  
        for (uint32_t c = (n4 << 2) + gid; c < count; c += stride) q_out[c] = __float2half_rn(__ldg(&src[c]) * q_s);
    } else {                                                                             
        for (uint32_t c = gid; c < count; c += stride) q_out[c] = __float2half_rn(__ldg(&src[c]) * q_s);
    }                                                                                     
#else                                                                                        
    (void)src; (void)partial_max; (void)q_out; (void)s_out;                                
    (void)count; (void)num_partials; (void)s_len;                                  
#endif                                                                                 
}

__global__ __launch_bounds__(256, 2) void cuda_hgemm_fp8_128_kernel(
    const __half* __restrict__ A, const __half* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t ldc, uint32_t lda, uint32_t ldb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (M > 0u && N > 0u && K > 0u)
        cuda_hgemm_tc_sm75_impl<128u, 128u, false, false, false, true>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
#else
    (void)A; (void)B; (void)sa; (void)sb; (void)C_out;
    (void)M; (void)N; (void)K; (void)flags; (void)ldc; (void)lda; (void)ldb;
#endif
}

__global__ __launch_bounds__(256, 2) void cuda_hgemm_dhidden_fp8_128_kernel(
    const __half* __restrict__ A, const __half* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t ldc, uint32_t lda, uint32_t ldb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (M > 0u && N > 0u && K > 0u)
        cuda_hgemm_tc_sm75_impl<128u, 128u, false, true, true, false, true>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
#else
    (void)A; (void)B; (void)sa; (void)sb; (void)C_out;
    (void)M; (void)N; (void)K; (void)flags; (void)ldc; (void)lda; (void)ldb;
#endif
}                                                                                 

__global__ __launch_bounds__(256, 2) void cuda_hgemm_nn_tc_128_kernel(
    const __half* __restrict__ A, const __half* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb, void* C_out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t ldc, uint32_t lda, uint32_t ldb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (M > 0u && N > 0u && K > 0u) {
    #if __CUDA_ARCH__ >= 800
        if (flags & 0x80000000u) {
            cuda_hgemm_tc_sm75_impl<128u, 128u, false, false, true>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
            return;
        }
#endif
        cuda_hgemm_tc_sm75_impl<128u, 128u, false, false>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
    }
#else
    (void)A; (void)B; (void)sa; (void)sb; (void)C_out;
    (void)M; (void)N; (void)K; (void)flags; (void)ldc; (void)lda; (void)ldb;
#endif
}

__global__ __launch_bounds__(256, 2) void cuda_hgemm_nt_tc_128_kernel(              
    const __half* __restrict__ A, const __half* __restrict__ B,                           
    const float* __restrict__ sa, const float* __restrict__ sb, void* C_out,              
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t ldc, uint32_t lda, uint32_t ldb
) {                                                                                          
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)              
    if (M > 0u && N > 0u && K > 0u) {
#if __CUDA_ARCH__ >= 800
        if (flags & 0x80000000u) {
            cuda_hgemm_tc_sm75_impl<128u, 128u, false, true, true>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
            return;
        }
#endif                                                     
        cuda_hgemm_tc_sm75_impl<128u, 128u, false, true>(A, B, sa, sb, C_out, M, N, K, flags, 0u, ldc, lda, ldb);
    }
#else                                                                                 
    (void)A; (void)B; (void)sa; (void)sb; (void)C_out;                           
    (void)M; (void)N; (void)K; (void)flags; (void)ldc; (void)lda; (void)ldb;
#endif                                                                               
}                                                                                            

__global__ __launch_bounds__(256, 2) void cuda_hgemm_tn_tc_128_kernel(                  
    const __half* __restrict__ A, const __half* __restrict__ B,                     
    const float* __restrict__ sa, const float* __restrict__ sb, void* C_out,             
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, uint32_t out_bf16, uint32_t ldc, uint32_t lda, uint32_t ldb
) {                                                                                      
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)    
    if (M > 0u && N > 0u && K > 0u) {
#if __CUDA_ARCH__ >= 800
        if (flags & 0x80000000u) {
            cuda_hgemm_tc_sm75_impl<128u, 128u, true, false, true>(A, B, sa, sb, C_out, M, N, K, flags, out_bf16, ldc, lda, ldb);
            return;
        }
#endif                                         
        cuda_hgemm_tc_sm75_impl<128u, 128u, true, false>(A, B, sa, sb, C_out, M, N, K, flags, out_bf16, ldc, lda, ldb); 
    }
#else                                                                                       
    (void)A; (void)B; (void)sa; (void)sb; (void)C_out;                                     
    (void)M; (void)N; (void)K; (void)flags; (void)out_bf16; (void)ldc; (void)lda; (void)ldb;           
#endif                                                                                           
}                                                                                                   