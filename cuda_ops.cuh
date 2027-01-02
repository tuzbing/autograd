#pragma once
#include <cstdint>

__device__ __forceinline__ float bf16_to_float(uint16_t b) {
	return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16_rne(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(out) : "f"(v));
    return out;
#else
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return uint16_t((bits >> 16) | ((bits & 0x007fffffu) ? 0x0040u : 0u));
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return uint32_t(float_to_bf16_rne(lo)) | (uint32_t(float_to_bf16_rne(hi)) << 16);
#endif
}

__device__ __forceinline__ uint2 pack_bf16x4(const float4& v, float s = 1.0f) {
    return make_uint2(pack_bf16x2(v.x * s, v.y * s), pack_bf16x2(v.z * s, v.w * s));
}

__device__ __forceinline__ float4 unpack_bf16x4(const uint2& u) {
    return make_float4(
        bf16_to_float(uint16_t(u.x & 0xffffu)),
        bf16_to_float(uint16_t(u.x >> 16)),
        bf16_to_float(uint16_t(u.y & 0xffffu)),
        bf16_to_float(uint16_t(u.y >> 16)));
}

__device__ __forceinline__ uint16_t float_to_bf16_sr(float v, uint32_t seed, size_t idx) {
    uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return uint16_t((bits >> 16) | ((bits & 0x007fffffu) ? 0x0040u : 0u));
    }
    const uint32_t x = seed ^ (uint32_t(idx) * 0x9E3779B9u) ^ uint32_t(idx >> 15u);
    const uint32_t state = x * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    const uint32_t r16 = (((word >> 22u) ^ word) >> 16u);
    return uint16_t((bits + r16) >> 16);
}

#include "cuda_gemm.cuh"

__device__ __forceinline__ void atomic_add_bf16(uint16_t* addr, float val) {
    uintptr_t byte_addr = reinterpret_cast<uintptr_t>(addr);
    uint32_t* word_addr = reinterpret_cast<uint32_t*>(byte_addr & ~uintptr_t(3));
    bool is_high = (byte_addr & 2u) != 0u;
    uint32_t old_word = *word_addr;
    uint32_t assumed;
    do {
        assumed = old_word;
        uint16_t old_bf16 = is_high ? uint16_t(assumed >> 16) : uint16_t(assumed & 0xffffu);
        uint16_t new_bf16 = float_to_bf16_rne(bf16_to_float(old_bf16) + val);
        uint32_t new_word = is_high
            ? ((assumed & 0x0000ffffu) | (uint32_t(new_bf16) << 16))
            : ((assumed & 0xffff0000u) | uint32_t(new_bf16));
        old_word = atomicCAS(word_addr, assumed, new_word);
    } while (assumed != old_word);
}

__global__ void fill_scalar_kernel2(uint8_t* out, uint32_t count, uint32_t value_bits, uint32_t itemsize) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    if (itemsize == 4u) {
        reinterpret_cast<uint32_t*>(out)[id] = value_bits;
    } else if (itemsize == 2u) {
        reinterpret_cast<uint16_t*>(out)[id] = static_cast<uint16_t>(value_bits);
    } else if (itemsize == 1u) {
        out[id] = static_cast<uint8_t>(value_bits);
    } else {
        size_t base = size_t(id) * size_t(itemsize);
        for (uint32_t b = 0; b < itemsize; ++b) {
            out[base + b] = static_cast<uint8_t>((value_bits >> (b * 8u)) & 0xffu);
        }
    }
}

__global__ void gather_forward_kernel(
    const int32_t* __restrict__ indices,
    const float* __restrict__ weight,
    float* __restrict__ out,
    uint32_t rows, uint32_t C, uint32_t vec4
) {
    const bool is_bf16 = (C >> 31) != 0u;
    C &= 0x7fffffffu;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
if (is_bf16) {
        if (vec4) {
            const uint32_t c8 = C >> 3;
            if (col >= c8) return;
            for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
                uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
                reinterpret_cast<uint4*>(out)[size_t(row) * c8 + col] =
                    reinterpret_cast<const uint4*>(weight)[size_t(token) * c8 + col];
            }
        } else {
            if (col >= C) return;
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(weight);
            uint16_t* o16 = reinterpret_cast<uint16_t*>(out);
            for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
                uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
                o16[size_t(row) * C + col] = w16[size_t(token) * C + col];
            }
        }
        return;
    }
    if (vec4) {
        uint32_t c4 = C >> 2;
        if (col >= c4) return;
        for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
            uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
            reinterpret_cast<float4*>(out)[size_t(row) * c4 + col] =
                reinterpret_cast<const float4*>(weight)[size_t(token) * c4 + col];
        }
    } else {
        if (col >= C) return;
        for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
            uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
            out[size_t(row) * C + col] = weight[size_t(token) * C + col];
        }
    }
}

__global__ void gather_backward_kernel(
    const int32_t* __restrict__ indices,
    const float* __restrict__ grad_out,
    void* grad_weight,
    uint32_t rows, uint32_t C, uint32_t out_bf16
) {
    const bool g_bf16 = (out_bf16 & 2u) != 0u;
    out_bf16 &= 1u;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) return;
    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(grad_out);
    if (out_bf16) {
        uint16_t* gw = static_cast<uint16_t*>(grad_weight);
        for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
            uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
            float gv = g_bf16 ? bf16_to_float(g16[size_t(row) * C + col]) : grad_out[size_t(row) * C + col];
            atomic_add_bf16(gw + size_t(token) * C + col, gv);
        }
    } else {
        float* gw = static_cast<float*>(grad_weight);
        for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
            uint32_t token = static_cast<uint32_t>(__ldg(&indices[row]));
            float gv = g_bf16 ? bf16_to_float(g16[size_t(row) * C + col]) : grad_out[size_t(row) * C + col];
            atomicAdd(gw + size_t(token) * C + col, gv);
        }
    }
}

__global__ void add_forward_kernel(
    const float* x,
    const float* y,
    float* out,
    uint32_t numel, uint32_t mod_y, uint32_t vec4
) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec4 >> 1) {
        const bool x_bf16 = (vec4 & 2u) != 0u;
        const bool y_bf16 = (vec4 & 4u) != 0u;
        const bool o_bf16 = (vec4 & 8u) != 0u;
        if (vec4 & 16u) {
            const uint32_t n8 = numel >> 3;
            if (id >= n8) return;
            const uint32_t iy8 = mod_y ? (id % (mod_y >> 3)) : id;
            const uint4 ux = reinterpret_cast<const uint4*>(x)[id];
            const uint4 uy = reinterpret_cast<const uint4*>(y)[iy8];
            const float4 fx0 = unpack_bf16x4(make_uint2(ux.x, ux.y));
            const float4 fx1 = unpack_bf16x4(make_uint2(ux.z, ux.w));
            const float4 fy0 = unpack_bf16x4(make_uint2(uy.x, uy.y));
            const float4 fy1 = unpack_bf16x4(make_uint2(uy.z, uy.w));
            const uint2 o0 = pack_bf16x4(make_float4(fx0.x + fy0.x, fx0.y + fy0.y, fx0.z + fy0.z, fx0.w + fy0.w));
            const uint2 o1 = pack_bf16x4(make_float4(fx1.x + fy1.x, fx1.y + fy1.y, fx1.z + fy1.z, fx1.w + fy1.w));
            reinterpret_cast<uint4*>(out)[id] = make_uint4(o0.x, o0.y, o1.x, o1.y);
            return;
        }
        if (id >= numel) return;
        const uint32_t iy = mod_y ? (id % mod_y) : id;
        const float vx = x_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(x)[id]) : x[id];
        const float vy = y_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(y)[iy]) : y[iy];
        if (o_bf16) reinterpret_cast<uint16_t*>(out)[id] = float_to_bf16_rne(vx + vy);
        else out[id] = vx + vy;
        return;
    }
    if (vec4) {
        uint32_t n4 = numel >> 2;
        if (id >= n4) return;
        uint32_t iy4 = mod_y ? (id % (mod_y >> 2)) : id;
        float4 vx = reinterpret_cast<const float4*>(x)[id];
        float4 vy = reinterpret_cast<const float4*>(y)[iy4];
        reinterpret_cast<float4*>(out)[id] = make_float4(
            vx.x + vy.x, vx.y + vy.y, vx.z + vy.z, vx.w + vy.w
        );
    } else {
        if (id >= numel) return;
        uint32_t iy = mod_y ? (id % mod_y) : id;
        out[id] = x[id] + y[iy];
    }
}

__global__ void add_residual_backward_kernel(
    const float* grad_out,
    void* grad_x,
    void* grad_y,
    uint32_t numel, uint32_t vec4,
    uint32_t accum_x, uint32_t accum_y,
    uint32_t dx_bf16, uint32_t dy_bf16
) {
    const bool g_bf16 = (vec4 & 2u) != 0u;
    const bool vec8_bf16 = (vec4 & 4u) != 0u;
    vec4 &= 1u;
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
if (vec8_bf16) {
        const uint32_t n8 = numel >> 3;
        if (id >= n8) return;
        const uint4 gu = reinterpret_cast<const uint4*>(grad_out)[id];
        auto write_bf16_u4 = [&](void* dst_ptr, uint32_t acc_flag) {
            uint4* dst8 = reinterpret_cast<uint4*>(dst_ptr);
            if (!acc_flag) {
                dst8[id] = gu;
            } else {
                const uint4 pu = dst8[id];
                const float4 g0 = unpack_bf16x4(make_uint2(gu.x, gu.y)), g1 = unpack_bf16x4(make_uint2(gu.z, gu.w));
                const float4 p0 = unpack_bf16x4(make_uint2(pu.x, pu.y)), p1 = unpack_bf16x4(make_uint2(pu.z, pu.w));
                const uint2 o0 = pack_bf16x4(make_float4(p0.x + g0.x, p0.y + g0.y, p0.z + g0.z, p0.w + g0.w));
                const uint2 o1 = pack_bf16x4(make_float4(p1.x + g1.x, p1.y + g1.y, p1.z + g1.z, p1.w + g1.w));
                dst8[id] = make_uint4(o0.x, o0.y, o1.x, o1.y);
            }
        };
        if (grad_x) write_bf16_u4(grad_x, accum_x);
        if (grad_y) write_bf16_u4(grad_y, accum_y);
        return;
    }
    if (vec4) {
        uint32_t n4 = numel >> 2;
        if (id >= n4) return;
        float4 g = reinterpret_cast<const float4*>(grad_out)[id];
        if (grad_x) {
            float4* dx4 = reinterpret_cast<float4*>(grad_x);
            if (accum_x) {
                float4 p = dx4[id];
                dx4[id] = make_float4(p.x + g.x, p.y + g.y, p.z + g.z, p.w + g.w);
            } else {
                dx4[id] = g;
            }
        }
        if (grad_y) {
            float4* dy4 = reinterpret_cast<float4*>(grad_y);
            if (accum_y) {
                float4 p = dy4[id];
                dy4[id] = make_float4(p.x + g.x, p.y + g.y, p.z + g.z, p.w + g.w);
            } else {
                dy4[id] = g;
            }
        }
        return;
    }
    if (id >= numel) return;
    float g = g_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(grad_out)[id]) : grad_out[id];
    if (grad_x) {
        if (dx_bf16) {
            uint16_t* dx = static_cast<uint16_t*>(grad_x);
            dx[id] = float_to_bf16_rne(accum_x ? (bf16_to_float(dx[id]) + g) : g);
        } else {
            float* dx = static_cast<float*>(grad_x);
            dx[id] = accum_x ? (dx[id] + g) : g;
        }
    }
    if (grad_y) {
        if (dy_bf16) {
            uint16_t* dy = static_cast<uint16_t*>(grad_y);
            dy[id] = float_to_bf16_rne(accum_y ? (bf16_to_float(dy[id]) + g) : g);
        } else {
            float* dy = static_cast<float*>(grad_y);
            dy[id] = accum_y ? (dy[id] + g) : g;
        }
    }
}

__global__ void linear_add_dx_backward_kernel(
    const float* __restrict__ grad_out,
    float* grad_x,
    uint32_t n, uint32_t contiguous, uint32_t vec4, uint32_t accumulate,
    uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3
) {
    const bool g_bf16 = (accumulate & 2u) != 0u;
    const bool dx_bf16 = (accumulate & 4u) != 0u;
    accumulate &= 1u;
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
if (g_bf16 || dx_bf16) {
        if (contiguous && vec4 && g_bf16 && dx_bf16) {
            const uint32_t n8 = n >> 3;
            if (id >= n8) return;
            const uint4 gu = reinterpret_cast<const uint4*>(grad_out)[id];
            uint4* dst8 = reinterpret_cast<uint4*>(grad_x);
            if (!accumulate) {
                dst8[id] = gu;
            } else {
                const uint4 pu = dst8[id];
                const float4 g0 = unpack_bf16x4(make_uint2(gu.x, gu.y)), g1 = unpack_bf16x4(make_uint2(gu.z, gu.w));
                const float4 p0 = unpack_bf16x4(make_uint2(pu.x, pu.y)), p1 = unpack_bf16x4(make_uint2(pu.z, pu.w));
                const uint2 o0 = pack_bf16x4(make_float4(p0.x + g0.x, p0.y + g0.y, p0.z + g0.z, p0.w + g0.w));
                const uint2 o1 = pack_bf16x4(make_float4(p1.x + g1.x, p1.y + g1.y, p1.z + g1.z, p1.w + g1.w));
                dst8[id] = make_uint4(o0.x, o0.y, o1.x, o1.y);
            }
            return;
        }
        if (id >= n) return;
        size_t dst_idx = id;
        if (!contiguous) {
            uint32_t rem = id;
            uint32_t i3 = rem % d3; rem /= d3;
            uint32_t i2 = rem % d2; rem /= d2;
            uint32_t i1 = rem % d1;
            uint32_t i0 = rem / d1;
            dst_idx = size_t(i0) * s0 + size_t(i1) * s1 + size_t(i2) * s2 + size_t(i3) * s3;
        }
        const float gv = g_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(grad_out)[id]) : grad_out[id];
        if (dx_bf16) {
            uint16_t* dx16 = reinterpret_cast<uint16_t*>(grad_x);
            dx16[dst_idx] = float_to_bf16_rne(accumulate ? (bf16_to_float(dx16[dst_idx]) + gv) : gv);
        } else {
            grad_x[dst_idx] = accumulate ? (grad_x[dst_idx] + gv) : gv;
        }
        return;
    }
    if (contiguous) {
        if (vec4) {
            uint32_t n4 = n >> 2;
            if (id >= n4) return;
            float4 g = reinterpret_cast<const float4*>(grad_out)[id];
            float4* dst4 = reinterpret_cast<float4*>(grad_x);
            if (accumulate) {
                float4 prev = dst4[id];
                dst4[id] = make_float4(prev.x + g.x, prev.y + g.y, prev.z + g.z, prev.w + g.w);
            } else {
                dst4[id] = g;
            }
        } else {
            if (id >= n) return;
            grad_x[id] = accumulate ? (grad_x[id] + grad_out[id]) : grad_out[id];
        }
        return;
    }
    if (id >= n) return;
    uint32_t rem = id;
    uint32_t i3 = rem % d3; rem /= d3;
    uint32_t i2 = rem % d2; rem /= d2;
    uint32_t i1 = rem % d1;
    uint32_t i0 = rem / d1;
    size_t dst_idx = size_t(i0) * s0 + size_t(i1) * s1 + size_t(i2) * s2 + size_t(i3) * s3;
    grad_x[dst_idx] = accumulate ? (grad_x[dst_idx] + grad_out[id]) : grad_out[id];
}

__global__ void bias_grad_reduce_kernel(
    const float* __restrict__ grad_out,
    void* __restrict__ grad_bias,
    uint32_t rows, uint32_t C, uint32_t accumulate, uint32_t out_bf16
) {
    const bool g_bf16 = (out_bf16 & 2u) != 0u;
    out_bf16 &= 1u;
    constexpr uint32_t kCols = 8u;
    constexpr uint32_t kRowStride = 32u;

    uint32_t tid = threadIdx.x;
    uint32_t tx = tid & 7u;
    uint32_t ty = tid >> 3;
    uint32_t col = blockIdx.x * kCols + tx;

    float acc = 0.0f;
    if (col < C) {
        const uint16_t* g16 = reinterpret_cast<const uint16_t*>(grad_out);
        for (uint32_t row = ty; row < rows; row += kRowStride) {
            acc += g_bf16 ? bf16_to_float(g16[size_t(row) * C + col]) : grad_out[size_t(row) * C + col];
        }
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);

    __shared__ float smem[8][kCols];
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane < kCols) smem[warp_id][lane] = acc;
    __syncthreads();

    uint32_t out_col = blockIdx.x * kCols + tid;
    if (tid < kCols && out_col < C) {
        float total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) total += smem[w][tid];
        if (out_bf16) {
            uint16_t* dst = static_cast<uint16_t*>(grad_bias);
            if (accumulate) total += bf16_to_float(dst[out_col]);
            dst[out_col] = float_to_bf16_rne(total);
        } else {
            float* dst = static_cast<float*>(grad_bias);
            dst[out_col] = accumulate ? (dst[out_col] + total) : total;
        }
    }
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    return val;
}

__global__ __launch_bounds__(128, 4) void rmsnorm_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    uint32_t N, uint32_t C, uint32_t eps_bits
) {
    const bool out_fp16 = (C >> 31) != 0u;
    const bool in_row_qs = ((C >> 30) & 1u) != 0u;
    const bool in_bf16 = ((C >> 29) & 1u) != 0u;
    const bool out_bf16 = ((C >> 28) & 1u) != 0u;
    const bool out_fp8 = ((C >> 27) & 1u) != 0u;
    C &= 0x07ffffffu;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= N || C == 0u) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (out_fp8) {
        const float eps = __uint_as_float(eps_bits);
        const uint8_t* x_bytes = reinterpret_cast<const uint8_t*>(x) + size_t(row) * C * (in_bf16 ? 2u : 4u);
        uint8_t* o_u8 = reinterpret_cast<uint8_t*>(out);
        uint32_t* o_row4 = reinterpret_cast<uint32_t*>(o_u8 + size_t(row) * C);
        float* sfa_out = reinterpret_cast<float*>(o_u8 + ((size_t(N) * C + 15u) & ~size_t(15u)));
        const uint32_t m_stride = (N + 3u) & ~3u;
        const uint32_t k_blks = C >> 7;
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        auto ld_x4 = [&](uint32_t i) -> float4 {
            return in_bf16
                ? unpack_bf16x4(__ldg(&reinterpret_cast<const uint2*>(x_bytes)[i]))
                : __ldg(&reinterpret_cast<const float4*>(x_bytes)[i]);
        };
        constexpr uint32_t kRegKb = 6u;
        float4 xv[kRegKb];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint32_t kb = 0u; kb < kRegKb; ++kb) {
            if (kb < k_blks) {
                const uint32_t i = kb * 32u + lane;
                float4 v = ld_x4(i);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                }
                xv[kb] = v;
            }
        }
        for (uint32_t kb = kRegKb; kb < k_blks; ++kb) {
            const float4 v = ld_x4(kb * 32u + lane);
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        for (uint32_t kb = k_blks; kb > kRegKb; ) {
            --kb;
            const uint32_t i = kb * 32u + lane;
            float4 v = ld_x4(i);
            if (gamma) {
                const float4 g = __ldg(&g4[i]);
                v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
            }
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
            const float am_s = am * inv_rms, sfa = fmaxf(am_s, 1e-4f) * (1.0f / 448.0f);
            if (lane == 0u) sfa_out[size_t(kb) * m_stride + row] = sfa;
            o_row4[i] = tc_pack_e4m3x4(v, (am_s > 1e-4f) ? __fdiv_rn(448.0f, am) : (inv_rms * 4480000.0f));
        }
        #pragma unroll
        for (uint32_t kb = 0u; kb < kRegKb; ++kb) {
            if (kb < k_blks) {
                const float4 v = xv[kb];
                float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
                const float am_s = am * inv_rms, sfa = fmaxf(am_s, 1e-4f) * (1.0f / 448.0f);
                if (lane == 0u) sfa_out[size_t(kb) * m_stride + row] = sfa;
                o_row4[kb * 32u + lane] = tc_pack_e4m3x4(v, (am_s > 1e-4f) ? __fdiv_rn(448.0f, am) : (inv_rms * 4480000.0f));
            }
        }
        return;
    }
#else
    (void)out_fp8;
#endif

    if (in_bf16 || out_bf16) {
        const float eps = __uint_as_float(eps_bits);
        const uint8_t* x_bytes = reinterpret_cast<const uint8_t*>(x) + size_t(row) * C * (in_bf16 ? 2u : 4u);
        uint8_t* o_bytes = reinterpret_cast<uint8_t*>(out) + size_t(row) * C * (out_bf16 ? 2u : 4u);
        const bool v4_ok = ((C & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(x_bytes) & (in_bf16 ? 7u : 15u)) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(o_bytes) & (out_bf16 ? 7u : 15u)) == 0u) &&
                           (!gamma || (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u);
        if (v4_ok) {
            constexpr uint32_t kRegC4 = 6u;
            const uint32_t c4 = C >> 2;
            const uint32_t tot_c4 = (c4 + 31u) >> 5;
            const float4* g4 = reinterpret_cast<const float4*>(gamma);
            auto ld_x4 = [&](uint32_t i) -> float4 {
                return in_bf16
                    ? unpack_bf16x4(__ldg(&reinterpret_cast<const uint2*>(x_bytes)[i]))
                    : __ldg(&reinterpret_cast<const float4*>(x_bytes)[i]);
            };
            float4 xv[kRegC4];
            float sum_sq = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < kRegC4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    float4 v = ld_x4(i);
                    sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
                    if (gamma) {
                        const float4 g = __ldg(&g4[i]);
                        v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                    }
                    xv[k] = v;
                }
            }
            for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
                const float4 v = ld_x4(i);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
            const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
            for (uint32_t k = tot_c4; k > kRegC4; ) {
                --k;
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    float4 v = ld_x4(i);
                    if (gamma) {
                        const float4 g = __ldg(&g4[i]);
                        v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                    }
                    if (out_bf16) reinterpret_cast<uint2*>(o_bytes)[i] = pack_bf16x4(v, inv_rms);
                    else reinterpret_cast<float4*>(o_bytes)[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
                }
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kRegC4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    if (out_bf16) reinterpret_cast<uint2*>(o_bytes)[i] = pack_bf16x4(xv[k], inv_rms);
                    else reinterpret_cast<float4*>(o_bytes)[i] = make_float4(xv[k].x * inv_rms, xv[k].y * inv_rms, xv[k].z * inv_rms, xv[k].w * inv_rms);
                }
            }
            return;
        }
        float sum_sq = 0.0f;
        for (uint32_t c = lane; c < C; c += 32u) {
            const float v = in_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(x_bytes)[c])
                                    : reinterpret_cast<const float*>(x_bytes)[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        for (uint32_t c = lane; c < C; c += 32u) {
            const float v = in_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(x_bytes)[c])
                                    : reinterpret_cast<const float*>(x_bytes)[c];
            const float res = v * inv_rms * (gamma ? __ldg(&gamma[c]) : 1.0f);
            if (out_bf16) reinterpret_cast<uint16_t*>(o_bytes)[c] = float_to_bf16_rne(res);
            else reinterpret_cast<float*>(o_bytes)[c] = res;
        }
        return;
    }

    const float* x_row = x + size_t(row) * C;
    float* out_row = out + size_t(row) * C;
    const float eps = __uint_as_float(eps_bits);
    const bool vec4 = ((C & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & (out_fp16 ? 7u : 15u)) == 0u) &&
                      (!gamma || (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (out_fp16 && vec4) {
        constexpr uint32_t kRegC4 = 6u;
        const uint32_t c4         = C >> 2;
        const uint32_t tot_c4     = (c4 + 31u) >> 5;
        const float4* x4          = reinterpret_cast<const float4*>(x_row);
        const float4* g4          = reinterpret_cast<const float4*>(gamma);
        float4 xv[kRegC4];
        float sum_sq  = 0.0f;
        uint32_t amax = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < kRegC4; ++k) {
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                float4 v = __ldg(&x4[i]);
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                }
                xv[k] = v;
                if (!in_row_qs) amax = max(amax, tc_f4_amax_bits(v));
            }
        }
        for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
            float4 v = __ldg(&x4[i]);
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
            if (!in_row_qs) {
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                }
                amax = max(amax, tc_f4_amax_bits(v));
            }
        }
        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        float* sx_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(out) + ((size_t(N) * C * 2u + 15u) & ~size_t(15u)));
        float q_s = 0.0f;
        if (in_row_qs) {
            q_s = __ldg(&sx_out[row]);
        } else {
            amax = __float_as_uint(__uint_as_float(amax) * inv_rms) & 0x7fffffffu;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            float inv_s = 0.0f;
            const uint32_t exp_u = amax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(amax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            if (lane == 0u) sx_out[row] = inv_s;
        }
        uint2* out_u2      = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out) + size_t(row) * C);
        const float s_comb = inv_rms * q_s;
        for (uint32_t k = tot_c4; k > kRegC4; ) {
            --k;
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                float4 v = __ldg(&x4[i]);
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    v = make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w);
                }
                out_u2[i] = tc_pack_half4(v, s_comb);
            }
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kRegC4; ++k) {
            const uint32_t i = lane + k * 32u;
            if (i < c4) out_u2[i] = tc_pack_half4(xv[k], s_comb);
        }
        return;
    }
#endif

    float sum_sq = 0.0f;
    if (vec4) {
        uint32_t c4 = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        for (uint32_t i = lane; i < c4; i += 32u) {
            float4 v = x4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (uint32_t c = lane; c < C; c += 32u) {
            float v = x_row[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (out_fp16) {
        float* sx_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(out) + ((size_t(N) * C * 2u + 15u) & ~size_t(15u)));
        float q_s = 0.0f;
        if (in_row_qs) {
            q_s = __ldg(&sx_out[row]);
        } else {
            uint32_t amax = 0u;
            if (vec4) {
                const uint32_t c4 = C >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(x_row);
                if (gamma) {
                    const float4* g4 = reinterpret_cast<const float4*>(gamma);
                    for (uint32_t i = lane; i < c4; i += 32u) {
                        const float4 v = x4[i], g = __ldg(&g4[i]);
                        amax = max(amax, tc_f4_amax_bits(make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y, v.z * inv_rms * g.z, v.w * inv_rms * g.w)));
                    }
                } else {
                    for (uint32_t i = lane; i < c4; i += 32u) amax = max(amax, tc_f4_amax_bits(x4[i]));
                    amax = __float_as_uint(__uint_as_float(amax) * inv_rms);
                }
            } else {
                for (uint32_t c = lane; c < C; c += 32u) {
                    const float val = x_row[c] * inv_rms * (gamma ? __ldg(&gamma[c]) : 1.0f);
                    amax = max(amax, __float_as_uint(val) & 0x7fffffffu);
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            float inv_s = 0.0f;
            const uint32_t exp_u = amax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(amax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            if (lane == 0u) {
                float* sx_out = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(out) + ((size_t(N) * C * 2u + 15u) & ~size_t(15u)));
                sx_out[row] = inv_s;
            }
        }
        __half* out_h = reinterpret_cast<__half*>(out) + size_t(row) * C;
        const float s_comb = inv_rms * q_s;
        if (vec4) {
            const uint32_t c4 = C >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x_row);
            uint2* out_u2 = reinterpret_cast<uint2*>(out_h);
            if (gamma) {
                const float4* g4 = reinterpret_cast<const float4*>(gamma);
                for (uint32_t i = lane; i < c4; i += 32u) {
                    const float4 v = x4[i], g = __ldg(&g4[i]);
                    out_u2[i] = tc_pack_half4(make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w), s_comb);
                }
            } else {
                for (uint32_t i = lane; i < c4; i += 32u) out_u2[i] = tc_pack_half4(x4[i], s_comb);
            }
        } else {
            for (uint32_t c = lane; c < C; c += 32u)
                out_h[c] = __float2half_rn(x_row[c] * (gamma ? (__ldg(&gamma[c]) * s_comb) : s_comb));
        }
        return;
    }
#endif

    if (vec4) {
        uint32_t c4 = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        if (gamma) {
            const float4* g4 = reinterpret_cast<const float4*>(gamma);
            for (uint32_t i = lane; i < c4; i += 32u) {
                float4 v = x4[i];
                float4 g = __ldg(&g4[i]);
                out4[i] = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y,
                                      v.z * inv_rms * g.z, v.w * inv_rms * g.w);
            }
        } else {
            for (uint32_t i = lane; i < c4; i += 32u) {
                float4 v = x4[i];
                out4[i] = make_float4(v.x * inv_rms, v.y * inv_rms,
                                      v.z * inv_rms, v.w * inv_rms);
            }
        }
    } else if (gamma) {
        for (uint32_t c = lane; c < C; c += 32u) {
            out_row[c] = x_row[c] * inv_rms * __ldg(&gamma[c]);
        }
    } else {
        for (uint32_t c = lane; c < C; c += 32u) {
            out_row[c] = x_row[c] * inv_rms;
        }
    }
}

__global__ void swiglu_forward_kernel(
    const float* __restrict__ gu,
    float* __restrict__ hidden,
    uint32_t N, uint32_t H, uint32_t h_sub
) {
    const bool out_fp16 = (h_sub >> 31) != 0u;
    const bool io_bf16 = ((h_sub >> 30) & 1u) != 0u;
    h_sub &= 0x3fffffffu;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t H2 = size_t(H) * 2u;
if (io_bf16) {
        const uint16_t* gu16 = reinterpret_cast<const uint16_t*>(gu);
        uint16_t* hid16 = reinterpret_cast<uint16_t*>(hidden);
        if (((H & 3u) == 0u) && ((h_sub & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(gu16) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(hid16) & 7u) == 0u)) {
            const uint32_t hs4 = h_sub >> 2;
            if (col >= hs4) return;
            const uint32_t h4 = H >> 2;
            const size_t H2_4 = H2 >> 2;
            const uint2* gu_u2 = reinterpret_cast<const uint2*>(gu16);
            uint2* hid_u2 = reinterpret_cast<uint2*>(hid16);
            for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
                const size_t base4 = size_t(row) * H2_4;
                const float4 g = unpack_bf16x4(__ldg(&gu_u2[base4 + col]));
                const float4 u = unpack_bf16x4(__ldg(&gu_u2[base4 + h4 + col]));
                const float4 v = make_float4(
                    (g.x / (1.0f + expf(-g.x))) * u.x,
                    (g.y / (1.0f + expf(-g.y))) * u.y,
                    (g.z / (1.0f + expf(-g.z))) * u.z,
                    (g.w / (1.0f + expf(-g.w))) * u.w);
                hid_u2[size_t(row) * hs4 + col] = pack_bf16x4(v);
            }
            return;
        }
        if (col >= h_sub) return;
        for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
            const size_t gu_base = size_t(row) * H2;
            const float g = bf16_to_float(gu16[gu_base + col]);
            const float u = bf16_to_float(gu16[gu_base + H + col]);
            hid16[size_t(row) * h_sub + col] = float_to_bf16_rne((g / (1.0f + expf(-g))) * u);
        }
        return;
    }
    if (((H & 3u) == 0u) && ((h_sub & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gu) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hidden) & (out_fp16 ? 7u : 15u)) == 0u)) {
        const uint32_t hs4 = h_sub >> 2;
        if (col >= hs4) return;
        const uint32_t h4 = H >> 2;
        const size_t H2_4 = H2 >> 2;
        const float4* gu4 = reinterpret_cast<const float4*>(gu);
        float4* hid4 = reinterpret_cast<float4*>(hidden);
        uint2* hid_h2 = reinterpret_cast<uint2*>(hidden);
        for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
            const size_t base4 = size_t(row) * H2_4;
            const float4 g = __ldg(&gu4[base4 + col]);
            const float4 u = __ldg(&gu4[base4 + h4 + col]);
            const float4 v = make_float4(
                (g.x * (1.0f / (1.0f + expf(-g.x)))) * u.x,
                (g.y * (1.0f / (1.0f + expf(-g.y)))) * u.y,
                (g.z * (1.0f / (1.0f + expf(-g.z)))) * u.z,
                (g.w * (1.0f / (1.0f + expf(-g.w)))) * u.w);
            if (out_fp16) {
                const __half2 h0 = __floats2half2_rn(v.x, v.y);
                const __half2 h1 = __floats2half2_rn(v.z, v.w);
                hid_h2[size_t(row) * hs4 + col] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1));
            } else {
                hid4[size_t(row) * hs4 + col] = v;
            }
        }
        return;
    }
    if (col >= h_sub) return;
    __half* hid_h = reinterpret_cast<__half*>(hidden);
    for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
        size_t gu_base = size_t(row) * H2;
        float g = gu[gu_base + col];
        float u = gu[gu_base + H + col];
        float sig = 1.0f / (1.0f + expf(-g));
        if (out_fp16) hid_h[size_t(row) * h_sub + col] = __float2half_rn((g * sig) * u);
        else hidden[size_t(row) * h_sub + col] = (g * sig) * u;
    }
}

__global__ void swiglu_backward_inplace_kernel(
    float* __restrict__ gu,
    const float* __restrict__ dhidden,
    uint32_t N, uint32_t H
) {
    const bool gu_bf16 = (H >> 31) != 0u;
    H &= 0x7fffffffu;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t H2 = size_t(H) * 2u;
if (gu_bf16) {
        uint16_t* gu16 = reinterpret_cast<uint16_t*>(gu);
        if (((H & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(gu16) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dhidden) & 15u) == 0u)) {
            const uint32_t h4 = H >> 2;
            if (col >= h4) return;
            const size_t H2_4 = H2 >> 2;
            uint2* gu_u2 = reinterpret_cast<uint2*>(gu16);
            const float4* dh4 = reinterpret_cast<const float4*>(dhidden);
            auto bwd1 = [](float& g_io, float& u_io, float dh) {
                const float g = g_io, u = u_io;
                const float sig = 1.0f / (1.0f + expf(-g));
                g_io = dh * u * (sig * (1.0f + g * (1.0f - sig)));
                u_io = dh * (g * sig);
            };
            for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
                const size_t base4 = size_t(row) * H2_4;
                float4 g = unpack_bf16x4(gu_u2[base4 + col]);
                float4 u = unpack_bf16x4(gu_u2[base4 + h4 + col]);
                const float4 dh = __ldg(&dh4[size_t(row) * h4 + col]);
                bwd1(g.x, u.x, dh.x); bwd1(g.y, u.y, dh.y);
                bwd1(g.z, u.z, dh.z); bwd1(g.w, u.w, dh.w);
                gu_u2[base4 + col] = pack_bf16x4(g);
                gu_u2[base4 + h4 + col] = pack_bf16x4(u);
            }
            return;
        }
        if (col >= H) return;
        for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
            const size_t gu_base = size_t(row) * H2;
            const float g = bf16_to_float(gu16[gu_base + col]);
            const float u = bf16_to_float(gu16[gu_base + H + col]);
            const float dh = dhidden[size_t(row) * H + col];
            const float sig = 1.0f / (1.0f + expf(-g));
            gu16[gu_base + col] = float_to_bf16_rne(dh * u * (sig * (1.0f + g * (1.0f - sig))));
            gu16[gu_base + H + col] = float_to_bf16_rne(dh * (g * sig));
        }
        return;
    }
    if (((H & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gu) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dhidden) & 15u) == 0u)) {
        const uint32_t h4 = H >> 2;
        if (col >= h4) return;
        const size_t H2_4 = H2 >> 2;
        float4* gu4 = reinterpret_cast<float4*>(gu);
        const float4* dh4 = reinterpret_cast<const float4*>(dhidden);
        auto bwd1 = [](float& g_io, float& u_io, float dh) {
            const float g = g_io, u = u_io;
            const float sig = 1.0f / (1.0f + expf(-g));
            const float silu = g * sig;
            const float dsilu = sig * (1.0f + g * (1.0f - sig));
            g_io = dh * u * dsilu;
            u_io = dh * silu;
        };
        for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
            const size_t base4 = size_t(row) * H2_4;
            float4 g = gu4[base4 + col];
            float4 u = gu4[base4 + h4 + col];
            const float4 dh = __ldg(&dh4[size_t(row) * h4 + col]);
            bwd1(g.x, u.x, dh.x);
            bwd1(g.y, u.y, dh.y);
            bwd1(g.z, u.z, dh.z);
            bwd1(g.w, u.w, dh.w);
            gu4[base4 + col] = g;
            gu4[base4 + h4 + col] = u;
        }
        return;
    }
    if (col >= H) return;
    for (uint32_t row = blockIdx.y; row < N; row += gridDim.y) {
        size_t gu_base = size_t(row) * H2;
        float g = gu[gu_base + col];
        float u = gu[gu_base + H + col];
        float dh = dhidden[size_t(row) * H + col];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        gu[gu_base + col] = dh * u * dsilu;
        gu[gu_base + H + col] = dh * silu;
    }
}

__global__ void swiglu_backward_h16_kernel(
    float* __restrict__ gu,
    const float* __restrict__ dhidden,
    float* __restrict__ sdgu,
    uint32_t rows, uint32_t H
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const uint32_t tid = threadIdx.x;
    if (H & 0x80000000u) {
        const uint32_t C = H & 0x7fffffffu;
        uint32_t amax = 0u;
        for (uint32_t i = tid; i < rows; i += 256u) {
            const uint32_t bx = __float_as_uint(gu[i]) & 0x7fffffffu;
            const uint32_t bd = __float_as_uint(__ldg(&dhidden[i])) & 0x7fffffffu;
            if (bx != 0u && bd != 0u) {
                const int ez = min(254, max(1, int(bx >> 23) + int(bd >> 23) - 113));
                amax = max(amax, static_cast<uint32_t>(ez) << 23);
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        __shared__ uint32_t sm_max[8];
        __shared__ float sm_qs[2];
        if ((tid & 31u) == 0u) sm_max[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            uint32_t bmax = (tid < 8u) ? sm_max[tid] : 0u;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
            if (tid == 0u) {
                float q_s = 0.0f, inv_s = 0.0f;
                const uint32_t exp_u = bmax >> 23;
                if (exp_u != 0u && exp_u != 255u) {
                    const int s = tc_exp_shift(bmax);
                    q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                    inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
                }
                sm_qs[0] = q_s;
                sm_qs[1] = inv_s;
            }
        }
        __syncthreads();
        const float q_s = sm_qs[0], inv_s = sm_qs[1];
        for (uint32_t i = tid; i < rows; i += 256u) gu[i] = __ldg(&dhidden[i]) * q_s;
        for (uint32_t c = tid; c < C; c += 256u) sdgu[c] = inv_s;
        return;
    }

    const uint32_t r = blockIdx.x;
    if (r >= rows || H == 0u) return;

    const uint32_t H2 = H * 2u;
    float* gu_row = gu + size_t(r) * H2;
    const float* dh_row = dhidden + size_t(r) * H;
    const bool vec4 = ((H & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(gu_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dh_row) & 15u) == 0u);

    __shared__ uint32_t smem_max[8];
    __shared__ float smem_qscale[1];
    uint32_t amax = 0u;

    if (vec4 && H <= 4096u) {
        const uint32_t h4 = H >> 2;
        const float4* gu4 = reinterpret_cast<const float4*>(gu_row);
        const float4* dh4 = reinterpret_cast<const float4*>(dh_row);
        float4 dg_reg[4], du_reg[4];
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < h4) {
                const float4 g = __ldg(&gu4[i]);
                const float4 u = __ldg(&gu4[h4 + i]);
                const float4 dh = __ldg(&dh4[i]);
                float gv[4] = {g.x, g.y, g.z, g.w};
                float uv[4] = {u.x, u.y, u.z, u.w};
                const float dv[4] = {dh.x, dh.y, dh.z, dh.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sig = 1.0f / (1.0f + expf(-gv[j]));
                    const float silu = gv[j] * sig;
                    const float dsilu = sig * (1.0f + gv[j] * (1.0f - sig));
                    gv[j] = dv[j] * uv[j] * dsilu;
                    uv[j] = dv[j] * silu;
                }
                dg_reg[k] = make_float4(gv[0], gv[1], gv[2], gv[3]);
                du_reg[k] = make_float4(uv[0], uv[1], uv[2], uv[3]);
                amax = max(amax, max(tc_f4_amax_bits(dg_reg[k]), tc_f4_amax_bits(du_reg[k])));
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        if ((tid & 31u) == 0u) smem_max[tid >> 5] = amax;
        __syncthreads();
        if (tid < 32u) {
            uint32_t bmax = (tid < 8u) ? smem_max[tid] : 0u;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
            if (tid == 0u) {
                float q_s = 0.0f, inv_s = 0.0f;
                const uint32_t exp_u = bmax >> 23;
                if (exp_u != 0u && exp_u != 255u) {
                    const int s = tc_exp_shift(bmax);
                    q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                    inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
                }
                smem_qscale[0] = q_s;
                sdgu[r] = inv_s;
            }
        }
        __syncthreads();
        const float q_s = smem_qscale[0];
        uint2* out_u2 = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(gu_row));
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < h4) {
                out_u2[i]      = tc_pack_half4(dg_reg[k], q_s);
                out_u2[h4 + i] = tc_pack_half4(du_reg[k], q_s);
            }
        }
        return;
    }

    if (vec4) {
        const uint32_t h4 = H >> 2;
        float4* gu4 = reinterpret_cast<float4*>(gu_row);
        const float4* dh4 = reinterpret_cast<const float4*>(dh_row);
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 g = gu4[i];
            float4 u = gu4[h4 + i];
            const float4 dh = __ldg(&dh4[i]);
            float gv[4] = {g.x, g.y, g.z, g.w};
            float uv[4] = {u.x, u.y, u.z, u.w};
            const float dv[4] = {dh.x, dh.y, dh.z, dh.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float sig = 1.0f / (1.0f + expf(-gv[k]));
                const float silu = gv[k] * sig;
                const float dsilu = sig * (1.0f + gv[k] * (1.0f - sig));
                gv[k] = dv[k] * uv[k] * dsilu;
                uv[k] = dv[k] * silu;
            }
            const float4 dg = make_float4(gv[0], gv[1], gv[2], gv[3]);
            const float4 du = make_float4(uv[0], uv[1], uv[2], uv[3]);
            gu4[i] = dg;
            gu4[h4 + i] = du;
            amax = max(amax, max(tc_f4_amax_bits(dg), tc_f4_amax_bits(du)));
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            const float g = gu_row[c];
            const float u = gu_row[H + c];
            const float dh = __ldg(&dh_row[c]);
            const float sig = 1.0f / (1.0f + expf(-g));
            const float silu = g * sig;
            const float dsilu = sig * (1.0f + g * (1.0f - sig));
            const float dg = dh * u * dsilu;
            const float du = dh * silu;
            gu_row[c] = dg;
            gu_row[H + c] = du;
            amax = max(amax, max(__float_as_uint(dg) & 0x7fffffffu, __float_as_uint(du) & 0x7fffffffu));
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    if ((tid & 31u) == 0u) smem_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32u) {
        uint32_t bmax = (tid < 8u) ? smem_max[tid] : 0u;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
        if (tid == 0u) {
            float q_s = 0.0f, inv_s = 0.0f;
            const uint32_t exp_u = bmax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(bmax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            smem_qscale[0] = q_s;
            sdgu[r] = inv_s;
        }
    }
    __syncthreads();

    const float q_s = smem_qscale[0];
    __half* out_h = reinterpret_cast<__half*>(gu_row);
    if (vec4) {
        const uint32_t h2_4 = H2 >> 2;
        const float4* gu4 = reinterpret_cast<const float4*>(gu_row);
        uint2* out_u2 = reinterpret_cast<uint2*>(out_h);
        for (uint32_t base_i = 0u; base_i < h2_4; base_i += 256u) {
            const uint32_t i = base_i + tid;
            const float4 v = (i < h2_4) ? gu4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            if (i < h2_4) out_u2[i] = tc_pack_half4(v, q_s);
        }
    } else {
        for (uint32_t base_c = 0u; base_c < H2; base_c += 256u) {
            const uint32_t c = base_c + tid;
            const float v = (c < H2) ? gu_row[c] : 0.0f;
            __syncthreads();
            if (c < H2) out_h[c] = __float2half_rn(v * q_s);
        }
    }
#else
    (void)gu; (void)dhidden; (void)sdgu; (void)rows; (void)H;
#endif
}

__global__ __launch_bounds__(128, 4) void rmsnorm_backward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ d_xnorm,
    const float* __restrict__ gamma,
    float* __restrict__ dx,
    float* __restrict__ inv_rms_out,
    uint32_t N, uint32_t C, uint32_t eps_bits, uint32_t accumulate
) {
    const bool x_bf16 = (accumulate & 2u) != 0u;
    const bool dx_bf16 = (accumulate & 4u) != 0u;
    const bool dy_bf16 = (accumulate & 8u) != 0u;
    accumulate &= 1u;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= N || C == 0u) return;

if (x_bf16 || dx_bf16 || dy_bf16) {
        const float eps = __uint_as_float(eps_bits);
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(x) + size_t(row) * C * (x_bf16 ? 2u : 4u);
        const uint8_t* dyb = reinterpret_cast<const uint8_t*>(d_xnorm) + size_t(row) * C * (dy_bf16 ? 2u : 4u);
        uint8_t* dxb = dx ? (reinterpret_cast<uint8_t*>(dx) + size_t(row) * C * (dx_bf16 ? 2u : 4u)) : nullptr;
        const bool v4_ok = ((C & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(xb) & (x_bf16 ? 7u : 15u)) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dyb) & (dy_bf16 ? 7u : 15u)) == 0u) &&
                           (!gamma || (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u) &&
                           (!dxb || (reinterpret_cast<uintptr_t>(dxb) & (dx_bf16 ? 7u : 15u)) == 0u);
        if (v4_ok) {
            constexpr uint32_t kRegC4 = 6u;
            const uint32_t c4 = C >> 2;
            const uint32_t tot_c4 = (c4 + 31u) >> 5;
            auto ld_x4 = [&](uint32_t i) -> float4 {
                return x_bf16 ? unpack_bf16x4(__ldg(&reinterpret_cast<const uint2*>(xb)[i]))
                              : __ldg(&reinterpret_cast<const float4*>(xb)[i]);
            };
            auto ld_dy4 = [&](uint32_t i) -> float4 {
                return dy_bf16 ? unpack_bf16x4(__ldg(&reinterpret_cast<const uint2*>(dyb)[i]))
                               : __ldg(&reinterpret_cast<const float4*>(dyb)[i]);
            };
            float4 xv[kRegC4];
            float sum_sq = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < kRegC4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    const float4 v = ld_x4(i);
                    xv[k] = v;
                    sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
                }
            }
            for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
                const float4 v = ld_x4(i);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
            const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
            if (inv_rms_out && lane == 0u) inv_rms_out[row] = inv_rms;
            if (!dxb) return;

            const float4* g4 = reinterpret_cast<const float4*>(gamma);
            float4 dyv[kRegC4];
            float sum_dot = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < kRegC4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    float4 dy = ld_dy4(i);
                    if (gamma) {
                        const float4 g = __ldg(&g4[i]);
                        dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
                    }
                    dyv[k] = dy;
                    sum_dot = fmaf(dy.x, xv[k].x * inv_rms, fmaf(dy.y, xv[k].y * inv_rms,
                              fmaf(dy.z, xv[k].z * inv_rms, fmaf(dy.w, xv[k].w * inv_rms, sum_dot))));
                }
            }
            for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
                const float4 v = ld_x4(i);
                float4 dy = ld_dy4(i);
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
                }
                sum_dot = fmaf(dy.x, v.x * inv_rms, fmaf(dy.y, v.y * inv_rms,
                          fmaf(dy.z, v.z * inv_rms, fmaf(dy.w, v.w * inv_rms, sum_dot))));
            }
            const float mean_dot = warp_allreduce_sum(sum_dot) / float(C);
            auto st_dx4 = [&](uint32_t i, float4 res) {
                if (dx_bf16) {
                    uint2* dx2 = reinterpret_cast<uint2*>(dxb);
                    if (accumulate) {
                        const float4 prev = unpack_bf16x4(dx2[i]);
                        res = make_float4(prev.x + res.x, prev.y + res.y, prev.z + res.z, prev.w + res.w);
                    }
                    dx2[i] = pack_bf16x4(res);
                } else {
                    float4* dx4 = reinterpret_cast<float4*>(dxb);
                    if (accumulate) {
                        const float4 prev = dx4[i];
                        res = make_float4(prev.x + res.x, prev.y + res.y, prev.z + res.z, prev.w + res.w);
                    }
                    dx4[i] = res;
                }
            };
            for (uint32_t k = tot_c4; k > kRegC4; ) {
                --k;
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    const float4 v = ld_x4(i);
                    float4 dy = ld_dy4(i);
                    if (gamma) {
                        const float4 g = __ldg(&g4[i]);
                        dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
                    }
                    st_dx4(i, make_float4(
                        inv_rms * (dy.x - (v.x * inv_rms) * mean_dot),
                        inv_rms * (dy.y - (v.y * inv_rms) * mean_dot),
                        inv_rms * (dy.z - (v.z * inv_rms) * mean_dot),
                        inv_rms * (dy.w - (v.w * inv_rms) * mean_dot)));
                }
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kRegC4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    st_dx4(i, make_float4(
                        inv_rms * (dyv[k].x - (xv[k].x * inv_rms) * mean_dot),
                        inv_rms * (dyv[k].y - (xv[k].y * inv_rms) * mean_dot),
                        inv_rms * (dyv[k].z - (xv[k].z * inv_rms) * mean_dot),
                        inv_rms * (dyv[k].w - (xv[k].w * inv_rms) * mean_dot)));
                }
            }
            return;
        }
        float sum_sq = 0.0f;
        for (uint32_t c = lane; c < C; c += 32u) {
            const float v = x_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(xb)[c])
                                   : reinterpret_cast<const float*>(xb)[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        if (inv_rms_out && lane == 0u) inv_rms_out[row] = inv_rms;
        if (!dxb) return;
        float sum_dot = 0.0f;
        for (uint32_t c = lane; c < C; c += 32u) {
            const float v = x_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(xb)[c])
                                   : reinterpret_cast<const float*>(xb)[c];
            const float dy = (dy_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(dyb)[c])
                                      : reinterpret_cast<const float*>(dyb)[c]) * (gamma ? __ldg(&gamma[c]) : 1.0f);
            sum_dot = fmaf(dy, v * inv_rms, sum_dot);
        }
        const float mean_dot = warp_allreduce_sum(sum_dot) / float(C);
        for (uint32_t c = lane; c < C; c += 32u) {
            const float v = x_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(xb)[c])
                                   : reinterpret_cast<const float*>(xb)[c];
            const float dy = (dy_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(dyb)[c])
                                      : reinterpret_cast<const float*>(dyb)[c]) * (gamma ? __ldg(&gamma[c]) : 1.0f);
            const float val = inv_rms * (dy - (v * inv_rms) * mean_dot);
            if (dx_bf16) {
                uint16_t* dx16 = reinterpret_cast<uint16_t*>(dxb);
                dx16[c] = float_to_bf16_rne(accumulate ? (bf16_to_float(dx16[c]) + val) : val);
            } else {
                float* dxf = reinterpret_cast<float*>(dxb);
                dxf[c] = accumulate ? (dxf[c] + val) : val;
            }
        }
        return;
    }

    const float* x_row = x + size_t(row) * C;
    const float* dy_row = d_xnorm + size_t(row) * C;
    const float eps = __uint_as_float(eps_bits);
    const bool vec4 = ((C & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dy_row) & 15u) == 0u) &&
                      (!gamma || (reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u) &&
                      (!dx || (reinterpret_cast<uintptr_t>(dx + size_t(row) * C) & 15u) == 0u);

    if (vec4) {
        constexpr uint32_t kRegC4 = 6u;
        const uint32_t c4         = C >> 2;
        const uint32_t tot_c4     = (c4 + 31u) >> 5;
        const float4* x4          = reinterpret_cast<const float4*>(x_row);
        float4 xv[kRegC4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < kRegC4; ++k) {
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                const float4 v = __ldg(&x4[i]);
                xv[k] = v;
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            }
        }
        for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
            const float4 v = __ldg(&x4[i]);
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }

        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        if (inv_rms_out && lane == 0u) inv_rms_out[row] = inv_rms;
        if (!dx) return;

        const float4* dy4 = reinterpret_cast<const float4*>(dy_row);
        const float4* g4  = reinterpret_cast<const float4*>(gamma);
        float4 dyv[kRegC4];
        float sum_dot = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < kRegC4; ++k) {
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                float4 dy = __ldg(&dy4[i]);
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
                }
                dyv[k] = dy;
                sum_dot = fmaf(dy.x, xv[k].x * inv_rms, sum_dot);
                sum_dot = fmaf(dy.y, xv[k].y * inv_rms, sum_dot);
                sum_dot = fmaf(dy.z, xv[k].z * inv_rms, sum_dot);
                sum_dot = fmaf(dy.w, xv[k].w * inv_rms, sum_dot);
            }
        }
        for (uint32_t i = lane + kRegC4 * 32u; i < c4; i += 32u) {
            const float4 v = __ldg(&x4[i]);
            float4 dy      = __ldg(&dy4[i]);
            if (gamma) {
                const float4 g = __ldg(&g4[i]);
                dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
            }
            sum_dot = fmaf(dy.x, v.x * inv_rms, sum_dot);
            sum_dot = fmaf(dy.y, v.y * inv_rms, sum_dot);
            sum_dot = fmaf(dy.z, v.z * inv_rms, sum_dot);
            sum_dot = fmaf(dy.w, v.w * inv_rms, sum_dot);
        }

        const float mean_dot = warp_allreduce_sum(sum_dot) / float(C);
        float4* dx4          = reinterpret_cast<float4*>(dx + size_t(row) * C);
        for (uint32_t k = tot_c4; k > kRegC4; ) {
            --k;
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                const float4 v = __ldg(&x4[i]);
                float4 dy      = __ldg(&dy4[i]);
                if (gamma) {
                    const float4 g = __ldg(&g4[i]);
                    dy = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
                }
                float4 res = make_float4(
                    inv_rms * (dy.x - (v.x * inv_rms) * mean_dot),
                    inv_rms * (dy.y - (v.y * inv_rms) * mean_dot),
                    inv_rms * (dy.z - (v.z * inv_rms) * mean_dot),
                    inv_rms * (dy.w - (v.w * inv_rms) * mean_dot));
                if (accumulate) {
                    const float4 prev = dx4[i];
                    res = make_float4(prev.x + res.x, prev.y + res.y, prev.z + res.z, prev.w + res.w);
                }
                dx4[i] = res;
            }
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kRegC4; ++k) {
            const uint32_t i = lane + k * 32u;
            if (i < c4) {
                float4 res = make_float4(
                    inv_rms * (dyv[k].x - (xv[k].x * inv_rms) * mean_dot),
                    inv_rms * (dyv[k].y - (xv[k].y * inv_rms) * mean_dot),
                    inv_rms * (dyv[k].z - (xv[k].z * inv_rms) * mean_dot),
                    inv_rms * (dyv[k].w - (xv[k].w * inv_rms) * mean_dot));
                if (accumulate) {
                    const float4 prev = dx4[i];
                    res = make_float4(prev.x + res.x, prev.y + res.y, prev.z + res.z, prev.w + res.w);
                }
                dx4[i] = res;
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint32_t c = lane; c < C; c += 32u) {
        float v = x_row[c];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
    if (inv_rms_out && lane == 0u) inv_rms_out[row] = inv_rms;
    if (!dx) return;

    float sum_dot = 0.0f;
    if (gamma) {
        for (uint32_t c = lane; c < C; c += 32u) {
            sum_dot = fmaf(dy_row[c] * __ldg(&gamma[c]), x_row[c] * inv_rms, sum_dot);
        }
    } else {
        for (uint32_t c = lane; c < C; c += 32u) {
            sum_dot = fmaf(dy_row[c], x_row[c] * inv_rms, sum_dot);
        }
    }
    const float mean_dot = warp_allreduce_sum(sum_dot) / float(C);
    float* dx_row = dx + size_t(row) * C;
    for (uint32_t c = lane; c < C; c += 32u) {
        float dy_val = gamma ? (dy_row[c] * __ldg(&gamma[c])) : dy_row[c];
        float x_hat = x_row[c] * inv_rms;
        float val = inv_rms * (dy_val - x_hat * mean_dot);
        dx_row[c] = accumulate ? (dx_row[c] + val) : val;
    }
}

__global__ void rmsnorm_dgamma_kernel(
    const float* __restrict__ x,
    const float* __restrict__ d_xnorm,
    const float* __restrict__ inv_rms,
    void* __restrict__ dgamma,
    uint32_t rows, uint32_t C, uint32_t accumulate, uint32_t out_bf16
) {
    constexpr uint32_t kCols = 8u;
    constexpr uint32_t kRowStride = 32u;

    uint32_t tid = threadIdx.x;
    uint32_t tx = tid & 7u;
    uint32_t ty = tid >> 3;
    uint32_t col = blockIdx.x * kCols + tx;

    const bool x_bf16 = (out_bf16 & 2u) != 0u;
    const bool dy_bf16 = (out_bf16 & 4u) != 0u;
    out_bf16 &= 1u;
    float acc = 0.0f;
    if (col < C) {
        const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
        const uint16_t* dy16 = reinterpret_cast<const uint16_t*>(d_xnorm);
        for (uint32_t row = ty; row < rows; row += kRowStride) {
            size_t idx = size_t(row) * C + col;
            const float xv = x_bf16 ? bf16_to_float(x16[idx]) : x[idx];
            const float dyv = dy_bf16 ? bf16_to_float(dy16[idx]) : d_xnorm[idx];
            acc = fmaf(dyv, xv * __ldg(&inv_rms[row]), acc);
        }
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);

    __shared__ float smem[8][kCols];
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    if (lane < kCols) smem[warp_id][lane] = acc;
    __syncthreads();

    uint32_t out_col = blockIdx.x * kCols + tid;
    if (tid < kCols && out_col < C) {
        float total = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) total += smem[w][tid];
        if (out_bf16) {
            uint16_t* dst = static_cast<uint16_t*>(dgamma);
            if (accumulate) total += bf16_to_float(dst[out_col]);
            dst[out_col] = float_to_bf16_rne(total);
        } else {
            float* dst = static_cast<float*>(dgamma);
            dst[out_col] = accumulate ? (dst[out_col] + total) : total;
        }
    }
}

__global__ __launch_bounds__(256, 2) void rope_qk_inplace_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    uint32_t B, uint32_t H, uint32_t T, uint32_t D, uint32_t mode
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if ((mode & 8u) != 0u) {
        const uint32_t base_mode = mode & 7u;
        const bool do_db         = (base_mode == 4u);
        const bool dq_bf16       = (mode & 16u) != 0u;
        const uint32_t N         = B * T;
        const uint32_t C         = H * 64u;
        const uint32_t warp_id   = threadIdx.x >> 5;
        const uint32_t lane      = threadIdx.x & 31u;
        const float* dq_ptr      = q;
        const uint16_t* dq16_ptr = reinterpret_cast<const uint16_t*>(q);
        const uint16_t* dk_ptr   = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(q) + size_t(D) * 2u);
        const uint16_t* dv_ptr   = dk_ptr + (((size_t(N) * C * 2u + 63u) & ~size_t(63u)) >> 1);
        uint8_t* out_u8          = reinterpret_cast<uint8_t*>(k);
        uint16_t* dqkv_b         = reinterpret_cast<uint16_t*>(out_u8);
        const size_t db_byte_off = (size_t(N) * 3u * C * 2u + 15u) & ~size_t(15u);
        float* db_fp32           = reinterpret_cast<float*>(out_u8 + db_byte_off);
#if __CUDA_ARCH__ >= 890
        if ((mode & 32u) != 0u) {
            const uint32_t row0 = blockIdx.x * 16u + warp_id * 2u;
            if (row0 >= N || C == 0u) return;
            const bool has_r1      = (row0 + 1u < N);
            const uint32_t m_str   = (N + 3u) & ~3u;
            const uint32_t h_pairs = H >> 1;
            uint8_t* dqkv_q        = out_u8 + db_byte_off + ((size_t(3u) * C * 4u + 63u) & ~size_t(63u));
            float* q_sfa           = reinterpret_cast<float*>(dqkv_q + ((size_t(N) * 3u * C + 15u) & ~size_t(15u)));
            const uint32_t t0      = row0 % T;
            const uint32_t t1      = (t0 + 1u == T) ? 0u : (t0 + 1u);
            const float cr0        = __ldg(&cos_table[size_t(t0) * 32u + lane]);
            const float sr0        = -__ldg(&sin_table[size_t(t0) * 32u + lane]);
            const float cr1        = has_r1 ? __ldg(&cos_table[size_t(t1) * 32u + lane]) : 0.f;
            const float sr1        = has_r1 ? -__ldg(&sin_table[size_t(t1) * 32u + lane]) : 0.f;
            for (uint32_t qp = 0u; qp < h_pairs; ++qp) {
                const size_t ho0 = size_t(qp * 2u) * 64u + lane, ho1 = ho0 + 64u;
                float dbq00 = 0.f, dbq01 = 0.f, dbq10 = 0.f, dbq11 = 0.f;
                float dbk00 = 0.f, dbk01 = 0.f, dbk10 = 0.f, dbk11 = 0.f;
                float dbv00 = 0.f, dbv01 = 0.f, dbv10 = 0.f, dbv11 = 0.f;
                #pragma unroll
                for (uint32_t r = 0u; r < 2u; ++r) {
                    if (r == 1u && !has_r1) continue;
                    const uint32_t row  = row0 + r;
                    const size_t base0  = size_t(row) * C + ho0, base1 = base0 + 64u;
                    const float cr      = (r == 0u) ? cr0 : cr1, sr = (r == 0u) ? sr0 : sr1;
                    const float q00 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[base0])) : __ldg(&dq_ptr[base0]);
                    const float q01 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[base0 + 32u])) : __ldg(&dq_ptr[base0 + 32u]);
                    const float q10 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[base1])) : __ldg(&dq_ptr[base1]);
                    const float q11 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[base1 + 32u])) : __ldg(&dq_ptr[base1 + 32u]);
                    const float k00 = bf16_to_float(__ldg(&dk_ptr[base0])), k01 = bf16_to_float(__ldg(&dk_ptr[base0 + 32u]));
                    const float k10 = bf16_to_float(__ldg(&dk_ptr[base1])), k11 = bf16_to_float(__ldg(&dk_ptr[base1 + 32u]));
                    const float v00 = bf16_to_float(__ldg(&dv_ptr[base0])), v01 = bf16_to_float(__ldg(&dv_ptr[base0 + 32u]));
                    const float v10 = bf16_to_float(__ldg(&dv_ptr[base1])), v11 = bf16_to_float(__ldg(&dv_ptr[base1 + 32u]));
                    const float rq00 = fmaf(q00, cr, q01 * sr), rq01 = fmaf(-q00, sr, q01 * cr);
                    const float rq10 = fmaf(q10, cr, q11 * sr), rq11 = fmaf(-q10, sr, q11 * cr);
                    const float rk00 = fmaf(k00, cr, k01 * sr), rk01 = fmaf(-k00, sr, k01 * cr);
                    const float rk10 = fmaf(k10, cr, k11 * sr), rk11 = fmaf(-k10, sr, k11 * cr);
                    uint16_t* out_row = dqkv_b + size_t(row) * (3u * C);
                    __stcs(&out_row[0u * C + ho0], float_to_bf16_rne(rq00)); __stcs(&out_row[0u * C + ho0 + 32u], float_to_bf16_rne(rq01));
                    __stcs(&out_row[0u * C + ho1], float_to_bf16_rne(rq10)); __stcs(&out_row[0u * C + ho1 + 32u], float_to_bf16_rne(rq11));
                    __stcs(&out_row[1u * C + ho0], float_to_bf16_rne(rk00)); __stcs(&out_row[1u * C + ho0 + 32u], float_to_bf16_rne(rk01));
                    __stcs(&out_row[1u * C + ho1], float_to_bf16_rne(rk10)); __stcs(&out_row[1u * C + ho1 + 32u], float_to_bf16_rne(rk11));
                    __stcs(&out_row[2u * C + ho0], float_to_bf16_rne(v00));  __stcs(&out_row[2u * C + ho0 + 32u], float_to_bf16_rne(v01));
                    __stcs(&out_row[2u * C + ho1], float_to_bf16_rne(v10));  __stcs(&out_row[2u * C + ho1 + 32u], float_to_bf16_rne(v11));
                    float mq = fmaxf(fmaxf(fabsf(rq00), fabsf(rq01)), fmaxf(fabsf(rq10), fabsf(rq11)));
                    float mk = fmaxf(fmaxf(fabsf(rk00), fabsf(rk01)), fmaxf(fabsf(rk10), fabsf(rk11)));
                    float mv = fmaxf(fmaxf(fabsf(v00),  fabsf(v01)),  fmaxf(fabsf(v10),  fabsf(v11)));
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) {
                        mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, m));
                        mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, m));
                        mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, m));
                    }
                    float iq = 0.f, ik = 0.f, iv = 0.f;
                    if (lane == 0u) {
                        q_sfa[size_t(qp) * m_str + row]           = fmaxf(mq, 1e-4f) * (1.0f / 448.0f);
                        q_sfa[size_t(h_pairs + qp) * m_str + row] = fmaxf(mk, 1e-4f) * (1.0f / 448.0f);
                        q_sfa[size_t(H + qp) * m_str + row]       = fmaxf(mv, 1e-4f) * (1.0f / 448.0f);
                        iq = (mq > 1e-4f) ? __fdiv_rn(448.0f, mq) : 4480000.0f;
                        ik = (mk > 1e-4f) ? __fdiv_rn(448.0f, mk) : 4480000.0f;
                        iv = (mv > 1e-4f) ? __fdiv_rn(448.0f, mv) : 4480000.0f;
                    }
                    iq = __shfl_sync(0xffffffffu, iq, 0);
                    ik = __shfl_sync(0xffffffffu, ik, 0);
                    iv = __shfl_sync(0xffffffffu, iv, 0);
                    uint8_t* q_row = dqkv_q + size_t(row) * (3u * C);
                    q_row[0u * C + ho0] = uint8_t(__nv_cvt_float_to_fp8(rq00 * iq, __NV_SATFINITE, __NV_E4M3));
                    q_row[0u * C + ho0 + 32u] = uint8_t(__nv_cvt_float_to_fp8(rq01 * iq, __NV_SATFINITE, __NV_E4M3));
                    q_row[0u * C + ho1] = uint8_t(__nv_cvt_float_to_fp8(rq10 * iq, __NV_SATFINITE, __NV_E4M3));
                    q_row[0u * C + ho1 + 32u] = uint8_t(__nv_cvt_float_to_fp8(rq11 * iq, __NV_SATFINITE, __NV_E4M3));
                    q_row[1u * C + ho0] = uint8_t(__nv_cvt_float_to_fp8(rk00 * ik, __NV_SATFINITE, __NV_E4M3));
                    q_row[1u * C + ho0 + 32u] = uint8_t(__nv_cvt_float_to_fp8(rk01 * ik, __NV_SATFINITE, __NV_E4M3));
                    q_row[1u * C + ho1] = uint8_t(__nv_cvt_float_to_fp8(rk10 * ik, __NV_SATFINITE, __NV_E4M3));
                    q_row[1u * C + ho1 + 32u] = uint8_t(__nv_cvt_float_to_fp8(rk11 * ik, __NV_SATFINITE, __NV_E4M3));
                    q_row[2u * C + ho0] = uint8_t(__nv_cvt_float_to_fp8(v00 * iv, __NV_SATFINITE, __NV_E4M3));
                    q_row[2u * C + ho0 + 32u] = uint8_t(__nv_cvt_float_to_fp8(v01 * iv, __NV_SATFINITE, __NV_E4M3));
                    q_row[2u * C + ho1] = uint8_t(__nv_cvt_float_to_fp8(v10 * iv, __NV_SATFINITE, __NV_E4M3));
                    q_row[2u * C + ho1 + 32u] = uint8_t(__nv_cvt_float_to_fp8(v11 * iv, __NV_SATFINITE, __NV_E4M3));
                    if (do_db) {
                        dbq00 += rq00; dbq01 += rq01; dbq10 += rq10; dbq11 += rq11;
                        dbk00 += rk00; dbk01 += rk01; dbk10 += rk10; dbk11 += rk11;
                        dbv00 += v00;  dbv01 += v01;  dbv10 += v10;  dbv11 += v11;
                    }
                }
                if (do_db) {
                    atomicAdd(&db_fp32[0u * C + ho0], dbq00); atomicAdd(&db_fp32[0u * C + ho0 + 32u], dbq01);
                    atomicAdd(&db_fp32[0u * C + ho1], dbq10); atomicAdd(&db_fp32[0u * C + ho1 + 32u], dbq11);
                    atomicAdd(&db_fp32[1u * C + ho0], dbk00); atomicAdd(&db_fp32[1u * C + ho0 + 32u], dbk01);
                    atomicAdd(&db_fp32[1u * C + ho1], dbk10); atomicAdd(&db_fp32[1u * C + ho1 + 32u], dbk11);
                    atomicAdd(&db_fp32[2u * C + ho0], dbv00); atomicAdd(&db_fp32[2u * C + ho0 + 32u], dbv01);
                    atomicAdd(&db_fp32[2u * C + ho1], dbv10); atomicAdd(&db_fp32[2u * C + ho1 + 32u], dbv11);
                }
            }
            return;
        }
#endif
        const uint32_t row_base = blockIdx.x * 8u;
        if (row_base >= N || C == 0u) return;
        constexpr uint32_t kRegIters = 2u;
        const uint32_t row_cnt       = min(8u, N - row_base);
        float db_acc[kRegIters][6]   = {0.0f};

        for (uint32_t r = 0u; r < row_cnt; ++r) {
            const uint32_t row = row_base + r;
            const uint32_t t   = row % T;
            const float c_rot  = __ldg(&cos_table[size_t(t) * 32u + lane]);
            const float s_rot  = -__ldg(&sin_table[size_t(t) * 32u + lane]);
            const size_t r_off = size_t(row) * C + lane;
            uint16_t* out_row  = dqkv_b + size_t(row) * (3u * C);

            #pragma unroll
            for (uint32_t ki = 0u; ki < kRegIters; ++ki) {
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t off = r_off + size_t(h) * 64u;
                    const float q0 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[off])) : __ldg(&dq_ptr[off]);
                    const float q1 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[off + 32u])) : __ldg(&dq_ptr[off + 32u]);
                    const float k0 = bf16_to_float(__ldg(&dk_ptr[off])), k1 = bf16_to_float(__ldg(&dk_ptr[off + 32u]));
                    const float v0 = bf16_to_float(__ldg(&dv_ptr[off])), v1 = bf16_to_float(__ldg(&dv_ptr[off + 32u]));
                    const float rq0 = fmaf(q0, c_rot, q1 * s_rot), rq1 = fmaf(-q0, s_rot, q1 * c_rot);
                    const float rk0 = fmaf(k0, c_rot, k1 * s_rot), rk1 = fmaf(-k0, s_rot, k1 * c_rot);
                    const size_t ho = size_t(h) * 64u + lane;
                    out_row[0u * C + ho] = float_to_bf16_rne(rq0); out_row[0u * C + ho + 32u] = float_to_bf16_rne(rq1);
                    out_row[1u * C + ho] = float_to_bf16_rne(rk0); out_row[1u * C + ho + 32u] = float_to_bf16_rne(rk1);
                    out_row[2u * C + ho] = float_to_bf16_rne(v0);  out_row[2u * C + ho + 32u] = float_to_bf16_rne(v1);
                    if (do_db) {
                        db_acc[ki][0] += rq0; db_acc[ki][1] += rq1;
                        db_acc[ki][2] += rk0; db_acc[ki][3] += rk1;
                        db_acc[ki][4] += v0;  db_acc[ki][5] += v1;
                    }
                }
            }
            for (uint32_t h0 = kRegIters * 8u; h0 < H; h0 += 8u) {
                const uint32_t h = h0 + warp_id;
                if (h < H) {
                    const size_t off = r_off + size_t(h) * 64u;
                    const float q0 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[off])) : __ldg(&dq_ptr[off]);
                    const float q1 = dq_bf16 ? bf16_to_float(__ldg(&dq16_ptr[off + 32u])) : __ldg(&dq_ptr[off + 32u]);
                    const float k0 = bf16_to_float(__ldg(&dk_ptr[off])), k1 = bf16_to_float(__ldg(&dk_ptr[off + 32u]));
                    const float v0 = bf16_to_float(__ldg(&dv_ptr[off])), v1 = bf16_to_float(__ldg(&dv_ptr[off + 32u]));
                    const float rq0 = fmaf(q0, c_rot, q1 * s_rot), rq1 = fmaf(-q0, s_rot, q1 * c_rot);
                    const float rk0 = fmaf(k0, c_rot, k1 * s_rot), rk1 = fmaf(-k0, s_rot, k1 * c_rot);
                    const size_t ho = size_t(h) * 64u + lane;
                    out_row[0u * C + ho] = float_to_bf16_rne(rq0); out_row[0u * C + ho + 32u] = float_to_bf16_rne(rq1);
                    out_row[1u * C + ho] = float_to_bf16_rne(rk0); out_row[1u * C + ho + 32u] = float_to_bf16_rne(rk1);
                    out_row[2u * C + ho] = float_to_bf16_rne(v0);  out_row[2u * C + ho + 32u] = float_to_bf16_rne(v1);
                    if (do_db) {
                        atomicAdd(&db_fp32[0u * C + ho], rq0); atomicAdd(&db_fp32[0u * C + ho + 32u], rq1);
                        atomicAdd(&db_fp32[1u * C + ho], rk0); atomicAdd(&db_fp32[1u * C + ho + 32u], rk1);
                        atomicAdd(&db_fp32[2u * C + ho], v0);  atomicAdd(&db_fp32[2u * C + ho + 32u], v1);
                    }
                }
            }
        }
        if (do_db) {
            #pragma unroll
            for (uint32_t ki = 0u; ki < kRegIters; ++ki) {
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t ho = size_t(h) * 64u + lane;
                    atomicAdd(&db_fp32[0u * C + ho], db_acc[ki][0]); atomicAdd(&db_fp32[0u * C + ho + 32u], db_acc[ki][1]);
                    atomicAdd(&db_fp32[1u * C + ho], db_acc[ki][2]); atomicAdd(&db_fp32[1u * C + ho + 32u], db_acc[ki][3]);
                    atomicAdd(&db_fp32[2u * C + ho], db_acc[ki][4]); atomicAdd(&db_fp32[2u * C + ho + 32u], db_acc[ki][5]);
                }
            }
        }
        return;
    }
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if ((mode & 7u) >= 3u) {
        const uint32_t N        = B * T;
        const uint32_t C        = H * 64u;
        const uint32_t row_base = blockIdx.x * 8u;
        if (row_base >= N || C == 0u) return;

        constexpr uint32_t kRegIters = 2u;
        const uint32_t warp_id       = threadIdx.x >> 5;
        const uint32_t lane          = threadIdx.x & 31u;
        const uint32_t row_cnt       = min(8u, N - row_base);
        const uint32_t h_iters       = (H + 7u) >> 3;
        const bool do_db             = (mode == 4u);

        const size_t stride_f32  = size_t(D);
        const float* dq_ptr      = q;
        const float* dk_ptr      = q + stride_f32;
        const float* dv_ptr      = q + 2u * stride_f32;
        uint8_t* out_u8          = reinterpret_cast<uint8_t*>(k);
        __half* dqkv_h           = reinterpret_cast<__half*>(out_u8);
        const size_t dqkv_bytes  = (size_t(N) * 3u * C * 2u + 15u) & ~size_t(15u);
        const size_t sd_bytes    = (size_t(N) * 4u + 15u) & ~size_t(15u);
        float* s_dqkv            = reinterpret_cast<float*>(out_u8 + dqkv_bytes);
        float* db_fp32           = reinterpret_cast<float*>(out_u8 + dqkv_bytes + sd_bytes);

        __shared__ uint32_t sm_max[2][8];
        float db_acc[kRegIters][6] = {0.0f};

        for (uint32_t r = 0u; r < row_cnt; ++r) {
            const uint32_t row = row_base + r;
            const uint32_t t   = row % T;
            const float c_rot  = __ldg(&cos_table[size_t(t) * 32u + lane]);
            const float s_rot  = -__ldg(&sin_table[size_t(t) * 32u + lane]);
            const size_t r_off = size_t(row) * C + lane;
            float rv[kRegIters][6];
            uint32_t amax = 0u;

            #pragma unroll
            for (uint32_t ki = 0u; ki < kRegIters; ++ki) {
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t off = r_off + size_t(h) * 64u;
                    const float q0   = __ldg(&dq_ptr[off]), q1 = __ldg(&dq_ptr[off + 32u]);
                    const float k0   = __ldg(&dk_ptr[off]), k1 = __ldg(&dk_ptr[off + 32u]);
                    const float v0   = __ldg(&dv_ptr[off]), v1 = __ldg(&dv_ptr[off + 32u]);
                    const float rq0  = fmaf(q0, c_rot, q1 * s_rot);
                    const float rq1  = fmaf(-q0, s_rot, q1 * c_rot);
                    const float rk0  = fmaf(k0, c_rot, k1 * s_rot);
                    const float rk1  = fmaf(-k0, s_rot, k1 * c_rot);
                    rv[ki][0] = rq0; rv[ki][1] = rq1;
                    rv[ki][2] = rk0; rv[ki][3] = rk1;
                    rv[ki][4] = v0;  rv[ki][5] = v1;
                    if (do_db) {
                        db_acc[ki][0] += rq0; db_acc[ki][1] += rq1;
                        db_acc[ki][2] += rk0; db_acc[ki][3] += rk1;
                        db_acc[ki][4] += v0;  db_acc[ki][5] += v1;
                    }
                    amax = max(amax, max(__float_as_uint(rq0) & 0x7fffffffu, __float_as_uint(rq1) & 0x7fffffffu));
                    amax = max(amax, max(__float_as_uint(rk0) & 0x7fffffffu, __float_as_uint(rk1) & 0x7fffffffu));
                    amax = max(amax, max(__float_as_uint(v0)  & 0x7fffffffu, __float_as_uint(v1)  & 0x7fffffffu));
                }
            }
            for (uint32_t h = kRegIters * 8u + warp_id; h < H; h += 8u) {
                const size_t off = r_off + size_t(h) * 64u;
                const float q0   = __ldg(&dq_ptr[off]), q1 = __ldg(&dq_ptr[off + 32u]);
                const float k0   = __ldg(&dk_ptr[off]), k1 = __ldg(&dk_ptr[off + 32u]);
                const float v0   = __ldg(&dv_ptr[off]), v1 = __ldg(&dv_ptr[off + 32u]);
                const float rq0  = fmaf(q0, c_rot, q1 * s_rot);
                const float rq1  = fmaf(-q0, s_rot, q1 * c_rot);
                const float rk0  = fmaf(k0, c_rot, k1 * s_rot);
                const float rk1  = fmaf(-k0, s_rot, k1 * c_rot);
                if (do_db) {
                    const size_t ho = size_t(h) * 64u + lane;
                    atomicAdd(&db_fp32[0u * C + ho],       rq0);
                    atomicAdd(&db_fp32[0u * C + ho + 32u], rq1);
                    atomicAdd(&db_fp32[1u * C + ho],       rk0);
                    atomicAdd(&db_fp32[1u * C + ho + 32u], rk1);
                    atomicAdd(&db_fp32[2u * C + ho],       v0);
                    atomicAdd(&db_fp32[2u * C + ho + 32u], v1);
                }
                amax = max(amax, max(__float_as_uint(rq0) & 0x7fffffffu, __float_as_uint(rq1) & 0x7fffffffu));
                amax = max(amax, max(__float_as_uint(rk0) & 0x7fffffffu, __float_as_uint(rk1) & 0x7fffffffu));
                amax = max(amax, max(__float_as_uint(v0)  & 0x7fffffffu, __float_as_uint(v1)  & 0x7fffffffu));
            }

            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            if (lane == 0u) sm_max[r & 1u][warp_id] = amax;
            __syncthreads();

            uint32_t bmax = (lane < 8u) ? sm_max[r & 1u][lane] : 0u;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) bmax = max(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
            bmax = __shfl_sync(0xffffffffu, bmax, 0);

            float q_s = 0.0f, inv_s = 0.0f;
            const uint32_t exp_u = bmax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(bmax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            if (threadIdx.x == 0u) s_dqkv[row] = inv_s;

            __half* out_row = dqkv_h + size_t(row) * (3u * C);
            for (uint32_t ki = h_iters; ki > kRegIters; ) {
                --ki;
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t off = r_off + size_t(h) * 64u;
                    const float q0   = __ldg(&dq_ptr[off]), q1 = __ldg(&dq_ptr[off + 32u]);
                    const float k0   = __ldg(&dk_ptr[off]), k1 = __ldg(&dk_ptr[off + 32u]);
                    const float v0   = __ldg(&dv_ptr[off]), v1 = __ldg(&dv_ptr[off + 32u]);
                    const size_t ho  = size_t(h) * 64u + lane;
                    out_row[0u * C + ho]       = __float2half_rn(fmaf(q0, c_rot, q1 * s_rot) * q_s);
                    out_row[0u * C + ho + 32u] = __float2half_rn(fmaf(-q0, s_rot, q1 * c_rot) * q_s);
                    out_row[1u * C + ho]       = __float2half_rn(fmaf(k0, c_rot, k1 * s_rot) * q_s);
                    out_row[1u * C + ho + 32u] = __float2half_rn(fmaf(-k0, s_rot, k1 * c_rot) * q_s);
                    out_row[2u * C + ho]       = __float2half_rn(v0 * q_s);
                    out_row[2u * C + ho + 32u] = __float2half_rn(v1 * q_s);
                }
            }
            #pragma unroll
            for (uint32_t ki = 0u; ki < kRegIters; ++ki) {
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t ho            = size_t(h) * 64u + lane;
                    out_row[0u * C + ho]       = __float2half_rn(rv[ki][0] * q_s);
                    out_row[0u * C + ho + 32u] = __float2half_rn(rv[ki][1] * q_s);
                    out_row[1u * C + ho]       = __float2half_rn(rv[ki][2] * q_s);
                    out_row[1u * C + ho + 32u] = __float2half_rn(rv[ki][3] * q_s);
                    out_row[2u * C + ho]       = __float2half_rn(rv[ki][4] * q_s);
                    out_row[2u * C + ho + 32u] = __float2half_rn(rv[ki][5] * q_s);
                }
            }
        }

        if (do_db) {
            #pragma unroll
            for (uint32_t ki = 0u; ki < kRegIters; ++ki) {
                const uint32_t h = ki * 8u + warp_id;
                if (h < H) {
                    const size_t ho = size_t(h) * 64u + lane;
                    atomicAdd(&db_fp32[0u * C + ho],       db_acc[ki][0]);
                    atomicAdd(&db_fp32[0u * C + ho + 32u], db_acc[ki][1]);
                    atomicAdd(&db_fp32[1u * C + ho],       db_acc[ki][2]);
                    atomicAdd(&db_fp32[1u * C + ho + 32u], db_acc[ki][3]);
                    atomicAdd(&db_fp32[2u * C + ho],       db_acc[ki][4]);
                    atomicAdd(&db_fp32[2u * C + ho + 32u], db_acc[ki][5]);
                }
            }
        }
        return;
    }
#endif
    uint32_t half_D = D >> 1;
    uint32_t total = B * H * T * half_D;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (half_D == 0u || idx >= total) return;

    uint32_t j = idx % half_D;
    uint32_t slice = idx / half_D;
    uint32_t b, h, t;
    const uint32_t m_lo = mode & 7u;
    if (m_lo == 1u) {
        uint32_t bt = slice / H;
        h = slice - bt * H;
        b = bt / T;
        t = bt - b * T;
    } else {
        uint32_t bh = slice / T;
        t = slice - bh * T;
        b = bh / H;
        h = bh - b * H;
    }

    size_t bhtd_base = ((size_t(b) * H + h) * T + t) * D;
    size_t bthd_base = ((size_t(b) * T + t) * H + h) * D;
    size_t q_base = (m_lo == 0u) ? bhtd_base : bthd_base;
    size_t k_base = (m_lo == 1u) ? bthd_base : bhtd_base;

    size_t rope_idx = size_t(t) * half_D + j;
    float c = __ldg(&cos_table[rope_idx]);
    float s = (m_lo == 1u) ? -__ldg(&sin_table[rope_idx]) : __ldg(&sin_table[rope_idx]);

    if (mode & 16u) {
        uint16_t* q16 = reinterpret_cast<uint16_t*>(q);
        uint16_t* k16 = reinterpret_cast<uint16_t*>(k);
        float q0 = bf16_to_float(q16[q_base + j]), q1 = bf16_to_float(q16[q_base + half_D + j]);
        float k0 = bf16_to_float(k16[k_base + j]), k1 = bf16_to_float(k16[k_base + half_D + j]);
        q16[q_base + j]          = float_to_bf16_rne(fmaf(q0, c, q1 * s));
        q16[q_base + half_D + j] = float_to_bf16_rne(fmaf(-q0, s, q1 * c));
        k16[k_base + j]          = float_to_bf16_rne(fmaf(k0, c, k1 * s));
        k16[k_base + half_D + j] = float_to_bf16_rne(fmaf(-k0, s, k1 * c));
        return;
    }
    float q0 = q[q_base + j], q1 = q[q_base + half_D + j];
    float k0 = k[k_base + j], k1 = k[k_base + half_D + j];
    q[q_base + j]          = fmaf(q0, c, q1 * s);
    q[q_base + half_D + j] = fmaf(-q0, s, q1 * c);
    k[k_base + j]          = fmaf(k0, c, k1 * s);
    k[k_base + half_D + j] = fmaf(-k0, s, k1 * c);
}

__global__ __launch_bounds__(256, 4) void qk_rmsnorm_kernel(
    void* __restrict__ q_or_dq,
    void* __restrict__ k_or_dk,
    const void* __restrict__ q_hat,
    const void* __restrict__ k_hat,
    float* __restrict__ r_buf,
    uint32_t B, uint32_t H, uint32_t T, uint32_t D, uint32_t eps_bits, uint32_t flags
) {
    const uint32_t M   = B * H * T;
    const uint32_t idx = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (D == 0u || H == 0u || T == 0u || idx >= M) return;

    const uint32_t lane = threadIdx.x & 31u;
    const bool is_k     = (blockIdx.y != 0u);
    const uint32_t dt   = flags & 3u;
    constexpr float kGain      = 1.25f;
    constexpr float kInvGainSq = 0.64f;

    if ((flags & 4u) == 0u) {
        void* base = is_k ? k_or_dk : q_or_dq;
        const size_t off = size_t(idx) * D;
        const float eps  = __uint_as_float(eps_bits);
        if (D == 64u) {
            const uint32_t d = lane << 1;
            float v0 = 0.0f, v1 = 0.0f;
            if (dt == 1u) {
                uint16_t* p = static_cast<uint16_t*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
                    v0 = bf16_to_float(uint16_t(u & 0xffffu));
                    v1 = bf16_to_float(uint16_t(u >> 16));
                } else {
                    v0 = bf16_to_float(p[0]); v1 = bf16_to_float(p[1]);
                }
            } else if (dt == 2u) {
                __half* p = static_cast<__half*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(p));
                    v0 = f2.x; v1 = f2.y;
                } else {
                    v0 = __half2float(p[0]); v1 = __half2float(p[1]);
                }
            } else {
                float* p = static_cast<float*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    const float2 f2 = *reinterpret_cast<const float2*>(p);
                    v0 = f2.x; v1 = f2.y;
                } else {
                    v0 = p[0]; v1 = p[1];
                }
            }
            float ss = fmaf(v0, v0, v1 * v1);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
            const float r  = kGain * rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
            const float o0 = v0 * r, o1 = v1 * r;
            if (dt == 1u) {
                uint16_t* p = static_cast<uint16_t*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) *reinterpret_cast<uint32_t*>(p) = pack_bf16x2(o0, o1);
                else { p[0] = float_to_bf16_rne(o0); p[1] = float_to_bf16_rne(o1); }
            } else if (dt == 2u) {
                __half* p = static_cast<__half*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) *reinterpret_cast<__half2*>(p) = __floats2half2_rn(o0, o1);
                else { p[0] = __float2half_rn(o0); p[1] = __float2half_rn(o1); }
            } else {
                float* p = static_cast<float*>(base) + off + d;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) *reinterpret_cast<float2*>(p) = make_float2(o0, o1);
                else { p[0] = o0; p[1] = o1; }
            }
            if (r_buf != nullptr && lane == 0u) r_buf[size_t(is_k ? M : 0u) + idx] = r;
            return;
        }
        float ss = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            float v = 0.0f;
            if (dt == 1u) v = bf16_to_float(static_cast<const uint16_t*>(base)[off + d]);
            else if (dt == 2u) v = __half2float(static_cast<const __half*>(base)[off + d]);
            else v = static_cast<const float*>(base)[off + d];
            ss = fmaf(v, v, ss);
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
        const float r = kGain * rsqrtf(ss / float(D) + eps);
        for (uint32_t d = lane; d < D; d += 32u) {
            if (dt == 1u) {
                uint16_t* p = static_cast<uint16_t*>(base) + off + d;
                *p = float_to_bf16_rne(bf16_to_float(*p) * r);
            } else if (dt == 2u) {
                __half* p = static_cast<__half*>(base) + off + d;
                *p = __float2half_rn(__half2float(*p) * r);
            } else {
                static_cast<float*>(base)[off + d] *= r;
            }
        }
        if (r_buf != nullptr && lane == 0u) r_buf[size_t(is_k ? M : 0u) + idx] = r;
        return;
    }

    const uint32_t h     = idx % H;
    const uint32_t bt    = idx / H;
    const uint32_t t     = bt % T;
    const uint32_t b     = bt / T;
    const size_t idx_bht = (size_t(b) * H + h) * T + t;
    void* d_base         = is_k ? k_or_dk : q_or_dq;
    const void* u_base   = is_k ? k_hat   : q_hat;
    const size_t d_off   = size_t(idx) * D;
    const size_t u_off   = idx_bht * D;
    const float r        = __ldg(&r_buf[size_t(is_k ? M : 0u) + idx_bht]);

    if (D == 64u) {
        const uint32_t d = lane << 1;
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        if (dt == 1u) {
            const uint16_t* gp = static_cast<const uint16_t*>(d_base) + d_off + d;
            const uint16_t* up = static_cast<const uint16_t*>(u_base) + u_off + d;
            if ((reinterpret_cast<uintptr_t>(gp) & 3u) == 0u) {
                const uint32_t gu = __ldg(reinterpret_cast<const uint32_t*>(gp));
                g0 = bf16_to_float(uint16_t(gu & 0xffffu)); g1 = bf16_to_float(uint16_t(gu >> 16));
            } else {
                g0 = bf16_to_float(__ldg(&gp[0])); g1 = bf16_to_float(__ldg(&gp[1]));
            }
            if ((reinterpret_cast<uintptr_t>(up) & 3u) == 0u) {
                const uint32_t uu = __ldg(reinterpret_cast<const uint32_t*>(up));
                u0 = bf16_to_float(uint16_t(uu & 0xffffu)); u1 = bf16_to_float(uint16_t(uu >> 16));
            } else {
                u0 = bf16_to_float(__ldg(&up[0])); u1 = bf16_to_float(__ldg(&up[1]));
            }
        } else {
            const float* gp = static_cast<const float*>(d_base) + d_off + d;
            const float* up = static_cast<const float*>(u_base) + u_off + d;
            if ((reinterpret_cast<uintptr_t>(gp) & 7u) == 0u) {
                const float2 gf = __ldg(reinterpret_cast<const float2*>(gp)); g0 = gf.x; g1 = gf.y;
            } else { g0 = __ldg(&gp[0]); g1 = __ldg(&gp[1]); }
            if ((reinterpret_cast<uintptr_t>(up) & 7u) == 0u) {
                const float2 uf = __ldg(reinterpret_cast<const float2*>(up)); u0 = uf.x; u1 = uf.y;
            } else { u0 = __ldg(&up[0]); u1 = __ldg(&up[1]); }
        }
        float dot = fmaf(g0, u0, g1 * u1);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        const float c  = dot * (kInvGainSq * (1.0f / 64.0f));
        const float o0 = r * fmaf(-u0, c, g0);
        const float o1 = r * fmaf(-u1, c, g1);
        if (dt == 1u) {
            uint16_t* gp = static_cast<uint16_t*>(d_base) + d_off + d;
            if ((reinterpret_cast<uintptr_t>(gp) & 3u) == 0u) *reinterpret_cast<uint32_t*>(gp) = pack_bf16x2(o0, o1);
            else { gp[0] = float_to_bf16_rne(o0); gp[1] = float_to_bf16_rne(o1); }
        } else {
            float* gp = static_cast<float*>(d_base) + d_off + d;
            if ((reinterpret_cast<uintptr_t>(gp) & 7u) == 0u) *reinterpret_cast<float2*>(gp) = make_float2(o0, o1);
            else { gp[0] = o0; gp[1] = o1; }
        }
        return;
    }

    float dot = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        const float gv = (dt == 1u) ? bf16_to_float(__ldg(&static_cast<const uint16_t*>(d_base)[d_off + d])) : __ldg(&static_cast<const float*>(d_base)[d_off + d]);
        const float uv = (dt == 1u) ? bf16_to_float(__ldg(&static_cast<const uint16_t*>(u_base)[u_off + d])) : __ldg(&static_cast<const float*>(u_base)[u_off + d]);
        dot = fmaf(gv, uv, dot);
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
    const float c = dot * (kInvGainSq / float(D));
    for (uint32_t d = lane; d < D; d += 32u) {
        if (dt == 1u) {
            uint16_t* gp = static_cast<uint16_t*>(d_base) + d_off + d;
            const float uv = bf16_to_float(__ldg(&static_cast<const uint16_t*>(u_base)[u_off + d]));
            *gp = float_to_bf16_rne(r * fmaf(-uv, c, bf16_to_float(*gp)));
        } else {
            float* gp = static_cast<float*>(d_base) + d_off + d;
            const float uv = __ldg(&static_cast<const float*>(u_base)[u_off + d]);
            *gp = r * fmaf(-uv, c, *gp);
        }
    }
}

__device__ __forceinline__ float4 fa_load_f4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void fa_store_f4(float* p, const float4& v) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
}

__device__ __forceinline__ float fa_dot4(const float4& a, const float4& b, float acc) {
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
    acc = fmaf(a.z, b.z, acc);
    acc = fmaf(a.w, b.w, acc);
    return acc;
}

__device__ __forceinline__ float4 fa_shfl_f4(const float4& v, int src_lane) {
    return make_float4(
        __shfl_sync(0xffffffffu, v.x, src_lane),
        __shfl_sync(0xffffffffu, v.y, src_lane),
        __shfl_sync(0xffffffffu, v.z, src_lane),
        __shfl_sync(0xffffffffu, v.w, src_lane));
}

__device__ __forceinline__ float fa_warp_max(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

__device__ __forceinline__ uint32_t swz_fa_d64_u4(uint32_t r, uint32_t c8) {
    return (r << 3) | (c8 ^ (r & 7u));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ uint4 fa_load_half8_u4(const __half* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return __ldg(reinterpret_cast<const uint4*>(p));
    }
    const __half2 h0 = __halves2half2(p[0], p[1]);
    const __half2 h1 = __halves2half2(p[2], p[3]);
    const __half2 h2 = __halves2half2(p[4], p[5]);
    const __half2 h3 = __halves2half2(p[6], p[7]);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

template <bool IN_FP16, bool IS_BF16 = false>
__device__ __forceinline__ void flash_attn_fwd_tc_impl(
    const float* q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* out,
    float* __restrict__ lse_out,
    uint4* smem_kv,
    uint32_t B, uint32_t H, uint32_t T,
    uint32_t is_causal, uint32_t write_lse, bool q_is_bthd, bool out_bf16 = false
) {
    const uint32_t query_base = blockIdx.x * 64u;
    const uint32_t bh         = blockIdx.y;
    if (query_base >= T || bh >= B * H) return;

    constexpr float P_SCALE     = IS_BF16 ? 1.0f : 16384.0f;
    constexpr float INV_P_SCALE = IS_BF16 ? 1.0f : (1.0f / 16384.0f);
    constexpr float LOG2E       = 1.4426950408889634f;
    constexpr float LN2         = 0.6931471805599453f;

    const uint32_t b           = bh / H;
    const uint32_t h           = bh - b * H;
    const uint32_t tid         = threadIdx.x;
    const uint32_t warp_id     = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t gid         = lane >> 2;
    const uint32_t tid_grp     = lane & 3u;
    const uint32_t warp_q_base = warp_id * 16u;
    const uint32_t gq0         = query_base + warp_q_base + gid;
    const uint32_t gq1         = gq0 + 8u;
    const float scale_log2e    = rsqrtf(64.0f) * LOG2E;

    if constexpr (IN_FP16) {
        const __half* q_h = reinterpret_cast<const __half*>(q);
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx8 = tid + step * 128u;
            const uint32_t r    = idx8 >> 3;
            const uint32_t c8   = idx8 & 7u;
            const uint32_t gq   = query_base + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (gq < T) {
                const size_t q_off = q_is_bthd
                    ? (((size_t(b) * T + gq) * H + h) * 64u + (c8 << 3))
                    : ((size_t(bh) * T + gq) * 64u + (c8 << 3));
                qv = fa_load_half8_u4(q_h + q_off);
            }
            smem_kv[swz_fa_d64_u4(r, c8)] = qv;
        }
    } else {
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            const uint32_t c16  = idx4 & 15u;
            const uint32_t gq   = query_base + r;
            float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gq < T) {
                const size_t q_off = q_is_bthd
                    ? (((size_t(b) * T + gq) * H + h) * 64u + (c16 << 2))
                    : ((size_t(bh) * T + gq) * 64u + (c16 << 2));
                q4 = fa_load_f4(q + q_off);
            }
            reinterpret_cast<uint2*>(&smem_kv[swz_fa_d64_u4(r, c16 >> 1)])[c16 & 1u] = tc_pack_half4(q4, 1.0f);
        }
    }
    __syncthreads();

    uint32_t q_frag[8][2];
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        uint32_t q_pair[4];
        tc_ldmatrix_x4(q_pair, &smem_kv[swz_fa_d64_u4(warp_q_base + (lane & 15u), s * 2u + (lane >> 4))]);
        q_frag[2u * s][0]      = q_pair[0];
        q_frag[2u * s][1]      = q_pair[1];
        q_frag[2u * s + 1u][0] = q_pair[2];
        q_frag[2u * s + 1u][1] = q_pair[3];
    }
    __syncthreads();

    float o_acc[8][4] = {0.0f};
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f,      l1 = 0.0f;
    const uint32_t key_limit = is_causal ? min(T, query_base + 64u) : T;
    const bool full_q        = (query_base + 64u <= T);
    uint4* Ks_cur            = smem_kv;
    uint4* Vs_cur            = smem_kv + 256u;

    const __half* k_h_base   = reinterpret_cast<const __half*>(k);
    const __half* v_h_base   = reinterpret_cast<const __half*>(v);
    const bool kv_align16    = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;

    auto issue_kv_bf16 = [&](uint32_t kb, uint32_t stg) {
        uint4* ks_dst = smem_kv + stg * 512u;
        uint4* vs_dst = ks_dst + 256u;
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx8 = tid + it * 128u;
            const uint32_t r    = idx8 >> 3;
            const uint32_t c8   = idx8 & 7u;
            const uint32_t swz  = swz_fa_d64_u4(r, c8);
            const uint32_t gk   = kb + r;
            const bool in_r     = (gk < T);
            const size_t kv_off = in_r ? ((size_t(bh) * T + gk) * 64u + (c8 << 3)) : 0u;
            if (kv_align16) {
                cp_async_cg_16B_pred(ks_dst + swz, k_h_base + kv_off, in_r);
                cp_async_cg_16B_pred(vs_dst + swz, v_h_base + kv_off, in_r);
            } else {
                ks_dst[swz] = in_r ? fa_load_half8_u4(k_h_base + kv_off) : make_uint4(0u, 0u, 0u, 0u);
                vs_dst[swz] = in_r ? fa_load_half8_u4(v_h_base + kv_off) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    if constexpr (IS_BF16) {
        if (key_limit > 0u) {
            issue_kv_bf16(0u, 0u);
            cp_async_commit();
        }
    }

    for (uint32_t key_base = 0u; key_base < key_limit; key_base += 32u) {
        if constexpr (IS_BF16) {
            const uint32_t stg     = (key_base >> 5) & 1u;
            const uint32_t next_kb = key_base + 32u;
            cp_async_wait<0>();
            __syncthreads();
            if (next_kb < key_limit) {
                issue_kv_bf16(next_kb, stg ^ 1u);
                cp_async_commit();
            }
            Ks_cur = smem_kv + stg * 512u;
            Vs_cur = Ks_cur + 256u;
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t idx8 = tid + it * 128u;
                const uint32_t r    = idx8 >> 3;
                const uint32_t c8   = idx8 & 7u;
                const uint32_t swz  = swz_fa_d64_u4(r, c8);
                const uint32_t gk   = key_base + r;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (gk < T) {
                    const size_t kv_off = (size_t(bh) * T + gk) * 64u + (c8 << 3);
                    if constexpr (IN_FP16) {
                        kv = fa_load_half8_u4(reinterpret_cast<const __half*>(k) + kv_off);
                        vv = fa_load_half8_u4(reinterpret_cast<const __half*>(v) + kv_off);
                    } else {
                        const uint2 klo = tc_pack_half4(fa_load_f4(k + kv_off),      1.0f);
                        const uint2 khi = tc_pack_half4(fa_load_f4(k + kv_off + 4u), 1.0f);
                        const uint2 vlo = tc_pack_half4(fa_load_f4(v + kv_off),      1.0f);
                        const uint2 vhi = tc_pack_half4(fa_load_f4(v + kv_off + 4u), 1.0f);
                        kv = make_uint4(klo.x, klo.y, khi.x, khi.y);
                        vv = make_uint4(vlo.x, vlo.y, vhi.x, vhi.y);
                    }
                }
                Ks_cur[swz] = kv;
                Vs_cur[swz] = vv;
            }
            __syncthreads();
        }

        float s_acc[4][4] = {0.0f};
        if constexpr (IS_BF16) {
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t kb0[4], kb1[4];
                tc_ldmatrix_x4(kb0, &Ks_cur[swz_fa_d64_u4(lane, s * 2u)]);
                tc_ldmatrix_x4(kb1, &Ks_cur[swz_fa_d64_u4(lane, s * 2u + 1u)]);
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    tc_mma_m16n8k16_bf16(s_acc[nj],
                        q_frag[s * 2u][0], q_frag[s * 2u][1],
                        q_frag[s * 2u + 1u][0], q_frag[s * 2u + 1u][1],
                        kb0[nj], kb1[nj]);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t kd = 0u; kd < 8u; ++kd) {
                uint32_t kb[4];
                tc_ldmatrix_x4(kb, &Ks_cur[swz_fa_d64_u4(lane, kd)]);
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    tc_mma_m16n8k8_t<false>(s_acc[nj], q_frag[kd][0], q_frag[kd][1], kb[nj]);
                }
            }
        }

        const uint32_t next_kb = key_base + 32u;
        const bool unmasked    = full_q && (next_kb <= (is_causal ? query_base : T));
        float tmax0 = -INFINITY, tmax1 = -INFINITY;
        if (unmasked) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                s_acc[nj][0] *= scale_log2e;
                s_acc[nj][1] *= scale_log2e;
                s_acc[nj][2] *= scale_log2e;
                s_acc[nj][3] *= scale_log2e;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[nj][0], s_acc[nj][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[nj][2], s_acc[nj][3]));
            }
        } else {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t gk0 = key_base + uint32_t(nj) * 8u + (tid_grp << 1);
                const uint32_t gk1 = gk0 + 1u;
                s_acc[nj][0] = (gq0 < T && gk0 < T && (!is_causal || gk0 <= gq0)) ? (s_acc[nj][0] * scale_log2e) : -INFINITY;
                s_acc[nj][1] = (gq0 < T && gk1 < T && (!is_causal || gk1 <= gq0)) ? (s_acc[nj][1] * scale_log2e) : -INFINITY;
                s_acc[nj][2] = (gq1 < T && gk0 < T && (!is_causal || gk0 <= gq1)) ? (s_acc[nj][2] * scale_log2e) : -INFINITY;
                s_acc[nj][3] = (gq1 < T && gk1 < T && (!is_causal || gk1 <= gq1)) ? (s_acc[nj][3] * scale_log2e) : -INFINITY;
                tmax0 = fmaxf(tmax0, fmaxf(s_acc[nj][0], s_acc[nj][1]));
                tmax1 = fmaxf(tmax1, fmaxf(s_acc[nj][2], s_acc[nj][3]));
            }
        }

        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));

        const float new_m0 = fmaxf(m0, tmax0);
        const float new_m1 = fmaxf(m1, tmax1);
        const float alpha0 = isfinite(m0) ? exp2f(m0 - new_m0) : 0.0f;
        const float alpha1 = isfinite(m1) ? exp2f(m1 - new_m1) : 0.0f;

        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o_acc[dn][0] *= alpha0;
            o_acc[dn][1] *= alpha0;
            o_acc[dn][2] *= alpha1;
            o_acc[dn][3] *= alpha1;
        }

        uint32_t p_frag[4][2];
        float psum0 = 0.0f, psum1 = 0.0f;
        if (unmasked) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const float p00 = exp2f(s_acc[nj][0] - new_m0);
                const float p01 = exp2f(s_acc[nj][1] - new_m0);
                const float p10 = exp2f(s_acc[nj][2] - new_m1);
                const float p11 = exp2f(s_acc[nj][3] - new_m1);
                psum0 += p00 + p01;
                psum1 += p10 + p11;
                if constexpr (IS_BF16) {
                    p_frag[nj][0] = pack_bf16x2(p00, p01);
                    p_frag[nj][1] = pack_bf16x2(p10, p11);
                } else {
                    const __half2 h0 = __floats2half2_rn(p00 * P_SCALE, p01 * P_SCALE);
                    const __half2 h1 = __floats2half2_rn(p10 * P_SCALE, p11 * P_SCALE);
                    p_frag[nj][0] = *reinterpret_cast<const uint32_t*>(&h0);
                    p_frag[nj][1] = *reinterpret_cast<const uint32_t*>(&h1);
                }
            }
        } else {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const float p00 = isfinite(s_acc[nj][0]) ? exp2f(s_acc[nj][0] - new_m0) : 0.0f;
                const float p01 = isfinite(s_acc[nj][1]) ? exp2f(s_acc[nj][1] - new_m0) : 0.0f;
                const float p10 = isfinite(s_acc[nj][2]) ? exp2f(s_acc[nj][2] - new_m1) : 0.0f;
                const float p11 = isfinite(s_acc[nj][3]) ? exp2f(s_acc[nj][3] - new_m1) : 0.0f;
                psum0 += p00 + p01;
                psum1 += p10 + p11;
                if constexpr (IS_BF16) {
                    p_frag[nj][0] = pack_bf16x2(p00, p01);
                    p_frag[nj][1] = pack_bf16x2(p10, p11);
                } else {
                    const __half2 h0 = __floats2half2_rn(p00 * P_SCALE, p01 * P_SCALE);
                    const __half2 h1 = __floats2half2_rn(p10 * P_SCALE, p11 * P_SCALE);
                    p_frag[nj][0] = *reinterpret_cast<const uint32_t*>(&h0);
                    p_frag[nj][1] = *reinterpret_cast<const uint32_t*>(&h1);
                }
            }
        }
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        l0 = l0 * alpha0 + psum0;
        l1 = l1 * alpha1 + psum1;
        m0 = new_m0;
        m1 = new_m1;

        if constexpr (IS_BF16) {
            #pragma unroll
            for (uint32_t ks2 = 0u; ks2 < 2u; ++ks2) {
                const uint32_t k0 = ks2 * 16u;
                #pragma unroll
                for (uint32_t dh = 0u; dh < 2u; ++dh) {
                    uint32_t vb0[4], vb1[4];
                    tc_ldmatrix_x4_trans(vb0, &Vs_cur[swz_fa_d64_u4(k0 + (lane & 7u), dh * 4u + (lane >> 3))]);
                    tc_ldmatrix_x4_trans(vb1, &Vs_cur[swz_fa_d64_u4(k0 + 8u + (lane & 7u), dh * 4u + (lane >> 3))]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k16_bf16(o_acc[dh * 4u + uint32_t(nj)],
                            p_frag[ks2 * 2u][0], p_frag[ks2 * 2u][1],
                            p_frag[ks2 * 2u + 1u][0], p_frag[ks2 * 2u + 1u][1],
                            vb0[nj], vb1[nj]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k_off = ks * 8u;
                #pragma unroll
                for (uint32_t dh = 0u; dh < 2u; ++dh) {
                    uint32_t vb[4];
                    tc_ldmatrix_x4_trans(vb, &Vs_cur[swz_fa_d64_u4(k_off + (lane & 7u), dh * 4u + (lane >> 3))]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k8_t<false>(o_acc[dh * 4u + uint32_t(nj)], p_frag[ks][0], p_frag[ks][1], vb[nj]);
                    }
                }
            }
            __syncthreads();
        }
    }

if (IS_BF16 && out_bf16) {
        uint16_t* out16 = reinterpret_cast<uint16_t*>(out);
        const bool out_align4 = ((reinterpret_cast<uintptr_t>(out16) & 3u) == 0u);
        if (gq0 < T) {
            const float inv0 = (l0 > 0.0f) ? (INV_P_SCALE / l0) : 0.0f;
            const size_t row_base = ((size_t(b) * T + gq0) * H + h) * 64u;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
                const float x0 = o_acc[dn][0] * inv0, x1 = o_acc[dn][1] * inv0;
                if (out_align4) *reinterpret_cast<uint32_t*>(out16 + row_base + dc) = pack_bf16x2(x0, x1);
                else { out16[row_base + dc] = float_to_bf16_rne(x0); out16[row_base + dc + 1u] = float_to_bf16_rne(x1); }
            }
        }
        if (gq1 < T) {
            const float inv1 = (l1 > 0.0f) ? (INV_P_SCALE / l1) : 0.0f;
            const size_t row_base = ((size_t(b) * T + gq1) * H + h) * 64u;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
                const float x0 = o_acc[dn][2] * inv1, x1 = o_acc[dn][3] * inv1;
                if (out_align4) *reinterpret_cast<uint32_t*>(out16 + row_base + dc) = pack_bf16x2(x0, x1);
                else { out16[row_base + dc] = float_to_bf16_rne(x0); out16[row_base + dc + 1u] = float_to_bf16_rne(x1); }
            }
        }
    } else {
        const bool out_align8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
        if (gq0 < T) {
            const float inv0 = (l0 > 0.0f) ? (INV_P_SCALE / l0) : 0.0f;
            const size_t row_base = ((size_t(b) * T + gq0) * H + h) * 64u;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
                const float2 v2   = make_float2(o_acc[dn][0] * inv0, o_acc[dn][1] * inv0);
                if (out_align8) {
                    *reinterpret_cast<float2*>(out + row_base + dc) = v2;
                } else {
                    out[row_base + dc]      = v2.x;
                    out[row_base + dc + 1u] = v2.y;
                }
            }
        }
        if (gq1 < T) {
            const float inv1 = (l1 > 0.0f) ? (INV_P_SCALE / l1) : 0.0f;
            const size_t row_base = ((size_t(b) * T + gq1) * H + h) * 64u;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
                const float2 v2   = make_float2(o_acc[dn][2] * inv1, o_acc[dn][3] * inv1);
                if (out_align8) {
                    *reinterpret_cast<float2*>(out + row_base + dc) = v2;
                } else {
                    out[row_base + dc]      = v2.x;
                    out[row_base + dc + 1u] = v2.y;
                }
            }
        }
    }
    if (write_lse && tid_grp == 0u) {
        if (gq0 < T) lse_out[size_t(bh) * T + gq0] = (l0 > 0.0f) ? fmaf(m0, LN2, logf(l0)) : 0.0f;
        if (gq1 < T) lse_out[size_t(bh) * T + gq1] = (l1 > 0.0f) ? fmaf(m1, LN2, logf(l1)) : 0.0f;
    }
}
#endif

__global__ __launch_bounds__(128, 3) void flash_attn_fwd_tc_kernel(
    const float* q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* out,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t H, uint32_t T, uint32_t C,
    uint32_t is_causal, uint32_t write_lse, uint32_t q_bthd
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (B == 0u || H == 0u || T == 0u || C == 0u || (C % H) != 0u || (C / H) != 64u) return;

#if __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint4 smem_kv[1024];
#else
    __shared__ alignas(16) uint4 smem_kv[512];
#endif
    const bool q_is_bthd = (q_bthd & 1u) != 0u;
#if __CUDA_ARCH__ >= 800
    if (q_bthd & 4u) {
        flash_attn_fwd_tc_impl<true, true>(q, k, v, out, lse_out, smem_kv, B, H, T, is_causal, write_lse, q_is_bthd, (q_bthd & 8u) != 0u);
        return;
    }
#endif
    if (q_bthd & 2u) {
        flash_attn_fwd_tc_impl<true, false>(q, k, v, out, lse_out, smem_kv, B, H, T, is_causal, write_lse, q_is_bthd);
    } else {
        flash_attn_fwd_tc_impl<false, false>(q, k, v, out, lse_out, smem_kv, B, H, T, is_causal, write_lse, q_is_bthd);
    }
#else
    (void)q; (void)k; (void)v; (void)out; (void)lse_out;
    (void)B; (void)H; (void)T; (void)C; (void)is_causal; (void)write_lse; (void)q_bthd;
#endif
}

__global__ __launch_bounds__(256, 2) void flash_attn_fwd_kernel(
    const float* q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* out,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t H, uint32_t T, uint32_t C,
    uint32_t is_causal, uint32_t write_lse, uint32_t q_bthd
) {
    if (B == 0u || H == 0u || T == 0u || C == 0u || (C % H) != 0u) return;
    const uint32_t D = C / H;
    if (D == 0u || D > 128u) return;

    const uint32_t query_base = blockIdx.x * 32u;
    const uint32_t bh = blockIdx.y;
    if (query_base >= T || bh >= B * H) return;

    const uint32_t b = bh / H;
    const uint32_t h = bh - b * H;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float scale = rsqrtf(float(D));

    if (D != 64u) {
        for (uint32_t r = warp_id; r < 32u; r += 8u) {
            const uint32_t gq = query_base + r;
            if (gq >= T) continue;
            float qv[4] = {0.0f}, o_acc[4] = {0.0f};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t d = lane + uint32_t(c) * 32u;
                if (d < D) {
                    const size_t q_off = q_bthd
                        ? (((size_t(b) * T + gq) * H + h) * D + d)
                        : ((size_t(bh) * T + gq) * D + d);
                    qv[c] = q[q_off];
                }
            }
            float m_val = -INFINITY, l_val = 0.0f;
            const uint32_t k_end = is_causal ? min(T, gq + 1u) : T;
            for (uint32_t gk = 0u; gk < k_end; ++gk) {
                const size_t kv_base = (size_t(bh) * T + gk) * D;
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) dot = fmaf(qv[c], k[kv_base + d], dot);
                }
                const float score = warp_allreduce_sum(dot) * scale;
                const float new_max = fmaxf(m_val, score);
                const float alpha = isfinite(m_val) ? expf(m_val - new_max) : 0.0f;
                const float p = isfinite(score) ? expf(score - new_max) : 0.0f;
                m_val = new_max;
                l_val = l_val * alpha + p;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) o_acc[c] = fmaf(p, v[kv_base + d], o_acc[c] * alpha);
                }
            }
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            if (write_lse && lane == 0u) {
                lse_out[size_t(bh) * T + gq] = (l_val > 0.0f) ? (m_val + logf(l_val)) : 0.0f;
            }
            const size_t out_base = ((size_t(b) * T + gq) * H + h) * D;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t d = lane + uint32_t(c) * 32u;
                if (d < D) out[out_base + d] = o_acc[c] * inv_l;
            }
        }
        return;
    }

    constexpr uint32_t kStride = 68u; // (4 * 68) % 32 == 16，float4 零 Bank 冲突
    constexpr uint32_t kPStride = 40u;
    __shared__ alignas(16) float Qs[32][kStride];
    __shared__ alignas(16) float Ks[32][kStride];
    __shared__ alignas(16) float Vs[32][kStride];
    __shared__ alignas(16) float Ps[8][4][kPStride];

    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        const uint32_t idx4 = tid + step * 256u;
        const uint32_t r = idx4 >> 4;
        const uint32_t c = (idx4 & 15u) * 4u;
        const uint32_t gq = query_base + r;
        float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gq < T) {
            const size_t q_off = q_bthd
                ? (((size_t(b) * T + gq) * H + h) * 64u + c)
                : ((size_t(bh) * T + gq) * 64u + c);
            q4 = fa_load_f4(q + q_off);
        }
        *reinterpret_cast<float4*>(&Qs[r][c]) = q4;
    }
    __syncthreads();

    const uint32_t q_base = warp_id * 4u;
    const uint32_t half_w = lane >> 4;
    const uint32_t hlane  = lane & 15u;
    const uint32_t r_off0 = half_w * 2u;
    const uint32_t r_off1 = r_off0 + 1u;
    const uint32_t q_row0 = q_base + r_off0;
    const uint32_t q_row1 = q_base + r_off1;
    const uint32_t gq0    = query_base + q_row0;
    const uint32_t gq1    = query_base + q_row1;
    const uint32_t k_idx0 = hlane;
    const uint32_t k_idx1 = hlane + 16u;
    const uint32_t d_col = hlane * 4u;

    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f,      l1 = 0.0f;
    const uint32_t key_limit = is_causal ? min(T, query_base + 32u) : T;

    for (uint32_t key_base = 0u; key_base < key_limit; key_base += 32u) {
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx4 = tid + step * 256u;
            const uint32_t r = idx4 >> 4;
            const uint32_t c = (idx4 & 15u) * 4u;
            const uint32_t gk = key_base + r;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gk < T) {
                const size_t kv_off = (size_t(bh) * T + gk) * 64u + c;
                kv = fa_load_f4(k + kv_off);
                vv = fa_load_f4(v + kv_off);
            }
            *reinterpret_cast<float4*>(&Ks[r][c]) = kv;
            *reinterpret_cast<float4*>(&Vs[r][c]) = vv;
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        {
            float4 qv0 = *reinterpret_cast<const float4*>(&Qs[q_row0][0]);
            float4 qv1 = *reinterpret_cast<const float4*>(&Qs[q_row1][0]);
            float4 kv0 = *reinterpret_cast<const float4*>(&Ks[k_idx0][0]);
            float4 kv1 = *reinterpret_cast<const float4*>(&Ks[k_idx1][0]);
            #pragma unroll
            for (uint32_t d = 0u; d < 64u; d += 4u) {
                float4 n_qv0, n_qv1, n_kv0, n_kv1;
                if (d + 4u < 64u) {
                    const uint32_t nd = d + 4u;
                    n_qv0 = *reinterpret_cast<const float4*>(&Qs[q_row0][nd]);
                    n_qv1 = *reinterpret_cast<const float4*>(&Qs[q_row1][nd]);
                    n_kv0 = *reinterpret_cast<const float4*>(&Ks[k_idx0][nd]);
                    n_kv1 = *reinterpret_cast<const float4*>(&Ks[k_idx1][nd]);
                }
                s00 = fa_dot4(qv0, kv0, s00);
                s01 = fa_dot4(qv0, kv1, s01);
                s10 = fa_dot4(qv1, kv0, s10);
                s11 = fa_dot4(qv1, kv1, s11);
                if (d + 4u < 64u) {
                    qv0 = n_qv0; qv1 = n_qv1; kv0 = n_kv0; kv1 = n_kv1;
                }
            }
        }

        const uint32_t gk0 = key_base + k_idx0;
        const uint32_t gk1 = key_base + k_idx1;
        const float sc00 = (gq0 < T && gk0 < T && (!is_causal || gk0 <= gq0)) ? (s00 * scale) : -INFINITY;
        const float sc01 = (gq0 < T && gk1 < T && (!is_causal || gk1 <= gq0)) ? (s01 * scale) : -INFINITY;
        const float sc10 = (gq1 < T && gk0 < T && (!is_causal || gk0 <= gq1)) ? (s10 * scale) : -INFINITY;
        const float sc11 = (gq1 < T && gk1 < T && (!is_causal || gk1 <= gq1)) ? (s11 * scale) : -INFINITY;

        float tmax0 = fmaxf(sc00, sc01);
        float tmax1 = fmaxf(sc10, sc11);
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, mask));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, mask));
        }
        const float new_m0 = fmaxf(m0, tmax0);
        const float new_m1 = fmaxf(m1, tmax1);
        const float alpha0 = isfinite(m0) ? expf(m0 - new_m0) : 0.0f;
        const float alpha1 = isfinite(m1) ? expf(m1 - new_m1) : 0.0f;
        const float p00 = isfinite(sc00) ? expf(sc00 - new_m0) : 0.0f;
        const float p01 = isfinite(sc01) ? expf(sc01 - new_m0) : 0.0f;
        const float p10 = isfinite(sc10) ? expf(sc10 - new_m1) : 0.0f;
        const float p11 = isfinite(sc11) ? expf(sc11 - new_m1) : 0.0f;

        float psum0 = p00 + p01;
        float psum1 = p10 + p11;
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, mask);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, mask);
        }
        l0 = l0 * alpha0 + psum0;
        l1 = l1 * alpha1 + psum1;
        m0 = new_m0;
        m1 = new_m1;

        o0 = make_float4(o0.x * alpha0, o0.y * alpha0, o0.z * alpha0, o0.w * alpha0);
        o1 = make_float4(o1.x * alpha1, o1.y * alpha1, o1.z * alpha1, o1.w * alpha1);

        Ps[warp_id][r_off0][k_idx0] = p00;
        Ps[warp_id][r_off0][k_idx1] = p01;
        Ps[warp_id][r_off1][k_idx0] = p10;
        Ps[warp_id][r_off1][k_idx1] = p11;
        __syncwarp();

        {
            float4 pa  = *reinterpret_cast<const float4*>(&Ps[warp_id][r_off0][0]);
            float4 pb  = *reinterpret_cast<const float4*>(&Ps[warp_id][r_off1][0]);
            float4 vv0 = *reinterpret_cast<const float4*>(&Vs[0][d_col]);
            float4 vv1 = *reinterpret_cast<const float4*>(&Vs[1][d_col]);
            #pragma unroll
            for (uint32_t kb = 0u; kb < 32u; kb += 4u) {
                const float4 vv2 = *reinterpret_cast<const float4*>(&Vs[kb + 2u][d_col]);
                const float4 vv3 = *reinterpret_cast<const float4*>(&Vs[kb + 3u][d_col]);

                o0.x = fmaf(pa.x, vv0.x, o0.x); o0.y = fmaf(pa.x, vv0.y, o0.y);
                o0.z = fmaf(pa.x, vv0.z, o0.z); o0.w = fmaf(pa.x, vv0.w, o0.w);
                o1.x = fmaf(pb.x, vv0.x, o1.x); o1.y = fmaf(pb.x, vv0.y, o1.y);
                o1.z = fmaf(pb.x, vv0.z, o1.z); o1.w = fmaf(pb.x, vv0.w, o1.w);

                o0.x = fmaf(pa.y, vv1.x, o0.x); o0.y = fmaf(pa.y, vv1.y, o0.y);
                o0.z = fmaf(pa.y, vv1.z, o0.z); o0.w = fmaf(pa.y, vv1.w, o0.w);
                o1.x = fmaf(pb.y, vv1.x, o1.x); o1.y = fmaf(pb.y, vv1.y, o1.y);
                o1.z = fmaf(pb.y, vv1.z, o1.z); o1.w = fmaf(pb.y, vv1.w, o1.w);

                const float paz = pa.z, paw = pa.w, pbz = pb.z, pbw = pb.w;
                if (kb + 4u < 32u) {
                    const uint32_t nkb = kb + 4u;
                    pa  = *reinterpret_cast<const float4*>(&Ps[warp_id][r_off0][nkb]);
                    pb  = *reinterpret_cast<const float4*>(&Ps[warp_id][r_off1][nkb]);
                    vv0 = *reinterpret_cast<const float4*>(&Vs[nkb + 0u][d_col]);
                    vv1 = *reinterpret_cast<const float4*>(&Vs[nkb + 1u][d_col]);
                }

                o0.x = fmaf(paz, vv2.x, o0.x); o0.y = fmaf(paz, vv2.y, o0.y);
                o0.z = fmaf(paz, vv2.z, o0.z); o0.w = fmaf(paz, vv2.w, o0.w);
                o1.x = fmaf(pbz, vv2.x, o1.x); o1.y = fmaf(pbz, vv2.y, o1.y);
                o1.z = fmaf(pbz, vv2.z, o1.z); o1.w = fmaf(pbz, vv2.w, o1.w);

                o0.x = fmaf(paw, vv3.x, o0.x); o0.y = fmaf(paw, vv3.y, o0.y);
                o0.z = fmaf(paw, vv3.z, o0.z); o0.w = fmaf(paw, vv3.w, o0.w);
                o1.x = fmaf(pbw, vv3.x, o1.x); o1.y = fmaf(pbw, vv3.y, o1.y);
                o1.z = fmaf(pbw, vv3.z, o1.z); o1.w = fmaf(pbw, vv3.w, o1.w);
            }
        }
        __syncthreads();
    }

    if (gq0 < T) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        fa_store_f4(out + ((size_t(b) * T + gq0) * H + h) * 64u + d_col,
                    make_float4(o0.x * inv0, o0.y * inv0, o0.z * inv0, o0.w * inv0));
    }
    if (gq1 < T) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        fa_store_f4(out + ((size_t(b) * T + gq1) * H + h) * 64u + d_col,
                    make_float4(o1.x * inv1, o1.y * inv1, o1.z * inv1, o1.w * inv1));
    }
    if (write_lse && hlane == 0u) {
        if (gq0 < T) lse_out[size_t(bh) * T + gq0] = (l0 > 0.0f) ? (m0 + logf(l0)) : 0.0f;
        if (gq1 < T) lse_out[size_t(bh) * T + gq1] = (l1 > 0.0f) ? (m1 + logf(l1)) : 0.0f;
    }
}

__global__ void flash_attn_bwd_prepare_kernel(
    float* __restrict__ o_btc,
    const float* __restrict__ do_btc,
    float* __restrict__ d_val,
    uint32_t B, uint32_t H, uint32_t T, uint32_t C
) {
    const bool tc_prep        = (C & 0x80000000u) != 0u;
    const bool bf16_prep      = (C & 0x40000000u) != 0u;
    const bool precomp_dval   = (C & 0x20000000u) != 0u;
    const bool fuse_dval_copy = (C & 0x10000000u) != 0u;
    (void)bf16_prep;
    (void)precomp_dval;
    C &= 0x0fffffffu;
    if (B == 0u || H == 0u || T == 0u || C == 0u || (C % H) != 0u) return;
    const uint32_t D = C / H;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (bf16_prep && D == 64u) {
        const uint32_t q_tile = blockIdx.x;
        const uint32_t bh     = blockIdx.y;
        const uint32_t q_base = q_tile * 32u;
        if (q_base >= T || bh >= B * H) return;

        const uint32_t tile_rows = min(32u, T - q_base);
        const uint32_t b         = bh / H;
        const uint32_t h         = bh - b * H;
        const uint32_t tid       = threadIdx.x;
        const uint32_t lane      = tid & 31u;
        uint16_t* o16            = reinterpret_cast<uint16_t*>(o_btc);
        const uint16_t* do16     = reinterpret_cast<const uint16_t*>(do_btc);

        if (fuse_dval_copy) {
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t idx4 = tid + step * 128u;
                const uint32_t r    = idx4 >> 4;
                const uint32_t c    = (idx4 & 15u) << 2;
                float dot = 0.0f;
                if (r < tile_rows) {
                    const size_t btc_off = ((size_t(b) * T + (q_base + r)) * H + h) * 64u + c;
                    const bool align8 = ((reinterpret_cast<uintptr_t>(o16 + btc_off) & 7u) == 0u);
                    const uint2 ou2 = align8
                        ? __ldg(reinterpret_cast<const uint2*>(o16 + btc_off))
                        : make_uint2(uint32_t(o16[btc_off]) | (uint32_t(o16[btc_off + 1u]) << 16),
                                     uint32_t(o16[btc_off + 2u]) | (uint32_t(o16[btc_off + 3u]) << 16));
                    const uint2 dou2 = ((reinterpret_cast<uintptr_t>(do16 + btc_off) & 7u) == 0u)
                        ? __ldg(reinterpret_cast<const uint2*>(do16 + btc_off))
                        : make_uint2(uint32_t(do16[btc_off]) | (uint32_t(do16[btc_off + 1u]) << 16),
                                     uint32_t(do16[btc_off + 2u]) | (uint32_t(do16[btc_off + 3u]) << 16));
                    if (align8) {
                        *reinterpret_cast<uint2*>(o16 + btc_off) = dou2;
                    } else {
                        o16[btc_off]      = uint16_t(dou2.x & 0xffffu);
                        o16[btc_off + 1u] = uint16_t(dou2.x >> 16);
                        o16[btc_off + 2u] = uint16_t(dou2.y & 0xffffu);
                        o16[btc_off + 3u] = uint16_t(dou2.y >> 16);
                    }
                    dot = fa_dot4(unpack_bf16x4(ou2), unpack_bf16x4(dou2), 0.0f);
                }
                #pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                if ((lane & 15u) == 0u && r < tile_rows) d_val[size_t(bh) * T + q_base + r] = dot;
            }
            return;
        }

        if (o16 == nullptr) return;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            const uint32_t c    = (idx4 & 15u) << 2;
            float dot = 0.0f;
            if (r < tile_rows) {
                const size_t btc_off = ((size_t(b) * T + (q_base + r)) * H + h) * 64u + c;
                const uint2 ou2 = ((reinterpret_cast<uintptr_t>(o16 + btc_off) & 7u) == 0u)
                    ? __ldg(reinterpret_cast<const uint2*>(o16 + btc_off))
                    : make_uint2(uint32_t(o16[btc_off]) | (uint32_t(o16[btc_off + 1u]) << 16),
                                 uint32_t(o16[btc_off + 2u]) | (uint32_t(o16[btc_off + 3u]) << 16));
                const uint2 dou2 = ((reinterpret_cast<uintptr_t>(do16 + btc_off) & 7u) == 0u)
                    ? __ldg(reinterpret_cast<const uint2*>(do16 + btc_off))
                    : make_uint2(uint32_t(do16[btc_off]) | (uint32_t(do16[btc_off + 1u]) << 16),
                                 uint32_t(do16[btc_off + 2u]) | (uint32_t(do16[btc_off + 3u]) << 16));
                dot = fa_dot4(unpack_bf16x4(ou2), unpack_bf16x4(dou2), 0.0f);
            }
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
            if ((lane & 15u) == 0u && r < tile_rows) d_val[size_t(bh) * T + q_base + r] = dot;
        }
        return;
    }
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (tc_prep && D == 64u) {
        const uint32_t q_tile = blockIdx.x;
        const uint32_t bh     = blockIdx.y;
        const uint32_t q_base = q_tile * 32u;
        if (q_base >= T || bh >= B * H) return;

        const uint32_t num_q_tiles = (T + 31u) >> 5;
        const uint32_t tile_rows   = min(32u, T - q_base);
        const uint32_t b           = bh / H;
        const uint32_t h           = bh - b * H;
        const uint32_t tid         = threadIdx.x;
        const uint32_t warp_id     = tid >> 5;
        const uint32_t lane        = tid & 31u;

        if (fuse_dval_copy) {
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t idx4 = tid + step * 128u;
                const uint32_t r    = idx4 >> 4;
                const uint32_t c    = (idx4 & 15u) << 2;
                float dot = 0.0f;
                if (r < tile_rows) {
                    const size_t btc_off = ((size_t(b) * T + (q_base + r)) * H + h) * 64u + c;
                    const float4 ov  = fa_load_f4(o_btc + btc_off);
                    const float4 dov = fa_load_f4(do_btc + btc_off);
                    fa_store_f4(o_btc + btc_off, dov);
                    dot = fa_dot4(ov, dov, 0.0f);
                }
                #pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                if ((lane & 15u) == 0u && r < tile_rows) d_val[size_t(bh) * T + q_base + r] = dot;
            }
            return;
        }

        const size_t dval_bytes = (size_t(B) * H * T * 4u + 63u) & ~size_t(63u);
        const size_t meta_bytes = (size_t(B) * H * num_q_tiles * 4u + 63u) & ~size_t(63u);
        uint32_t* qdo_meta      = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d_val) + dval_bytes);
        float* q_buf            = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(qdo_meta) + meta_bytes);

        float4 ldg_q[4], ldg_do[4];
        uint32_t uq = 0u, udo = 0u;

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            const uint32_t c    = (idx4 & 15u) << 2;
            float4 qv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dot  = 0.0f;
            if (r < tile_rows) {
                const uint32_t gq    = q_base + r;
                const size_t btc_off = ((size_t(b) * T + gq) * H + h) * 64u + c;
                dov                  = fa_load_f4(do_btc + btc_off);
                qv                   = fa_load_f4(q_buf + (size_t(bh) * T + gq) * 64u + c);
                if (!precomp_dval) {
                    dot = fa_dot4(fa_load_f4(o_btc + btc_off), dov, 0.0f);
                }
            }
            if (!precomp_dval) {
                #pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, mask);
                }
                if ((lane & 15u) == 0u && r < tile_rows) {
                    d_val[size_t(bh) * T + q_base + r] = dot;
                }
            } else if ((lane & 15u) == 0u && r < tile_rows) {
                d_val[size_t(bh) * T + q_base + r] = __ldg(&o_btc[size_t(bh) * T + q_base + r]);
            }
            ldg_q[step]  = qv;
            ldg_do[step] = dov;
            uq  = max(uq,  tc_f4_amax_bits(qv));
            udo = max(udo, tc_f4_amax_bits(dov));
        }

        __shared__ uint32_t s_max_u[8];
        __shared__ float s_scale[2];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            uq  = max(uq,  __shfl_xor_sync(0xffffffffu, uq,  mask));
            udo = max(udo, __shfl_xor_sync(0xffffffffu, udo, mask));
        }
        if (lane == 0u) {
            s_max_u[warp_id]      = uq;
            s_max_u[4u + warp_id] = udo;
        }
        __syncthreads();

        if (tid == 0u) {
            const uint32_t max_q  = max(max(s_max_u[0], s_max_u[1]), max(s_max_u[2], s_max_u[3]));
            const uint32_t max_do = max(max(s_max_u[4], s_max_u[5]), max(s_max_u[6], s_max_u[7]));
            const bool has_q      = ((max_q  >> 23) != 0u) && ((max_q  >> 23) != 255u);
            const bool has_do     = ((max_do >> 23) != 0u) && ((max_do >> 23) != 255u);
            int8_t sq_enc = 127, sdo_enc = 127;
            float scale_q = 0.0f, scale_do = 0.0f;
            if (has_q) {
                const int sq = tc_exp_shift(max_q);
                sq_enc       = static_cast<int8_t>(sq);
                scale_q      = __uint_as_float(static_cast<uint32_t>(127 + sq) << 23);
            }
            if (has_do) {
                const int sdo = tc_exp_shift(max_do);
                sdo_enc       = static_cast<int8_t>(sdo);
                scale_do      = __uint_as_float(static_cast<uint32_t>(127 + sdo) << 23);
            }
            s_scale[0] = scale_q;
            s_scale[1] = scale_do;
            qdo_meta[size_t(bh) * num_q_tiles + q_tile] =
                static_cast<uint32_t>(static_cast<uint8_t>(sq_enc)) |
                (static_cast<uint32_t>(static_cast<uint8_t>(sdo_enc)) << 8);
        }
        __syncthreads();

        const float scale_q  = s_scale[0];
        const float scale_do = s_scale[1];
        __half* tile_h       = reinterpret_cast<__half*>(q_buf) + (size_t(bh) * T + q_base) * 128u;
        uint2* q_u2          = reinterpret_cast<uint2*>(tile_h);
        uint2* do_u2         = reinterpret_cast<uint2*>(tile_h + tile_rows * 64u);

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            if (r < tile_rows) {
                const uint32_t c16   = idx4 & 15u;
                q_u2[r * 16u + c16]  = tc_pack_half4(ldg_q[step],  scale_q);
                do_u2[r * 16u + c16] = tc_pack_half4(ldg_do[step], scale_do);
            }
        }
        return;
    }
#endif

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t idx = blockIdx.x * 4u + warp_id;
    if (idx >= B * H * T) return;

    const uint32_t bh = idx / T;
    const uint32_t t = idx - bh * T;
    const uint32_t b = bh / H;
    const uint32_t h = bh - b * H;
    const size_t base = ((size_t(b) * T + t) * H + h) * D;

    float sum = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
        const float ov = o_btc[base + d];
        const float dov = do_btc[base + d];
        if (fuse_dval_copy) o_btc[base + d] = dov;
        sum = fmaf(ov, dov, sum);
    }
    sum = warp_allreduce_sum(sum);
    if (lane == 0u) d_val[idx] = sum;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void flash_attn_bwd_tc_bf16_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    const float* __restrict__ lse,
    const float* __restrict__ d_val,
    uint4* __restrict__ Ks_u4,
    uint4* __restrict__ Vs_u4,
    uint4* __restrict__ Qs_u4,
    uint4* __restrict__ dOs_u4,
    float* __restrict__ lse_s,
    float* __restrict__ dval_s,
    uint32_t B, uint32_t H, uint32_t T, uint32_t is_causal
) {
    const uint32_t bh = blockIdx.y;
    if (bh >= B * H) return;
    const uint32_t tile_idx  = is_causal ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
    const uint32_t block_tok = tile_idx * 64u;
    if (block_tok >= T) return;

    constexpr float LOG2E      = 1.4426950408889634f;
    const uint32_t b           = bh / H;
    const uint32_t h           = bh - b * H;
    const uint32_t tid         = threadIdx.x;
    const uint32_t warp_id     = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t gid         = lane >> 2;
    const uint32_t tid_grp     = lane & 3u;
    const uint32_t warp_base   = warp_id * 16u;
    const float scale          = rsqrtf(64.0f);
    const float scale_log2e    = scale * LOG2E;

    const __half* q_h  = reinterpret_cast<const __half*>(q);
    const __half* k_h  = reinterpret_cast<const __half*>(k);
    const __half* v_h  = reinterpret_cast<const __half*>(v);
    const __half* do_h = reinterpret_cast<const __half*>(dO);

    if (blockIdx.z == 0u) {
        const uint32_t gk0 = block_tok + warp_base + gid;
        const uint32_t gk1 = gk0 + 8u;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx8 = tid + it * 128u;
            const uint32_t r    = idx8 >> 3;
            const uint32_t c8   = idx8 & 7u;
            const uint32_t swz  = swz_fa_d64_u4(r, c8);
            const uint32_t gk   = block_tok + r;
            if (gk < T) {
                const size_t kv_off = (size_t(bh) * T + gk) * 64u + (c8 << 3);
                Ks_u4[swz] = fa_load_half8_u4(k_h + kv_off);
                Vs_u4[swz] = fa_load_half8_u4(v_h + kv_off);
            } else {
                Ks_u4[swz] = make_uint4(0u, 0u, 0u, 0u);
                Vs_u4[swz] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint32_t k_frag[4][4], v_frag[4][4];
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            tc_ldmatrix_x4(k_frag[s], &Ks_u4[swz_fa_d64_u4(warp_base + (lane & 15u), s * 2u + (lane >> 4))]);
            tc_ldmatrix_x4(v_frag[s], &Vs_u4[swz_fa_d64_u4(warp_base + (lane & 15u), s * 2u + (lane >> 4))]);
        }
        __syncthreads();

        float dk_acc[8][4]     = {0.0f};
        float dv_acc[8][4]     = {0.0f};
        const uint32_t q_start = is_causal ? block_tok : 0u;
        const bool full_k      = (block_tok + 64u <= T);
        const bool qdo_align16 = ((reinterpret_cast<uintptr_t>(q_h) | reinterpret_cast<uintptr_t>(do_h)) & 15u) == 0u;
        float* lse_s1          = reinterpret_cast<float*>(Vs_u4);
        float* dval_s1         = lse_s1 + 32u;

        auto issue_qdo = [&](uint32_t qb, uint32_t stg) {
            uint4* q_dst  = stg ? Ks_u4 : Qs_u4;
            uint4* do_dst = stg ? (Ks_u4 + 256u) : dOs_u4;
            float* ls_dst = stg ? lse_s1 : lse_s;
            float* dv_dst = stg ? dval_s1 : dval_s;
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t idx8   = tid + it * 128u;
                const uint32_t r      = idx8 >> 3;
                const uint32_t c8     = idx8 & 7u;
                const uint32_t swz    = swz_fa_d64_u4(r, c8);
                const uint32_t gq     = qb + r;
                const bool in_r       = (gq < T);
                const size_t q_off    = in_r ? ((size_t(bh) * T + gq) * 64u + (c8 << 3)) : 0u;
                const size_t do_off   = in_r ? (((size_t(b) * T + gq) * H + h) * 64u + (c8 << 3)) : 0u;
                if (qdo_align16) {
                    cp_async_cg_16B_pred(q_dst + swz,  q_h + q_off,   in_r);
                    cp_async_cg_16B_pred(do_dst + swz, do_h + do_off, in_r);
                } else {
                    q_dst[swz]  = in_r ? fa_load_half8_u4(q_h + q_off)   : make_uint4(0u, 0u, 0u, 0u);
                    do_dst[swz] = in_r ? fa_load_half8_u4(do_h + do_off) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32u) {
                const uint32_t gq = qb + tid;
                ls_dst[tid] = (gq < T) ? (__ldg(&lse[size_t(bh) * T + gq]) * LOG2E) : 0.0f;
                dv_dst[tid] = (gq < T) ? __ldg(&d_val[size_t(bh) * T + gq])         : 0.0f;
            }
        };

        if (q_start < T) {
            issue_qdo(q_start, 0u);
            cp_async_commit();
        }

        for (uint32_t q_base = q_start, stg = 0u; q_base < T; q_base += 32u, stg ^= 1u) {
            const uint32_t next_qb = q_base + 32u;
            cp_async_wait<0>();
            __syncthreads();
            if (next_qb < T) {
                issue_qdo(next_qb, stg ^ 1u);
                cp_async_commit();
            }
            const uint4* Qs_cur  = stg ? Ks_u4 : Qs_u4;
            const uint4* dOs_cur = stg ? (Ks_u4 + 256u) : dOs_u4;
            const float* ls_cur  = stg ? lse_s1 : lse_s;
            const float* dv_cur  = stg ? dval_s1 : dval_s;
            const bool unmasked  = full_k && (next_qb <= T) && (!is_causal || (block_tok + 64u <= q_base));

            float p_mat[4][4] = {0.0f};
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t qf0[4], qf1[4];
                tc_ldmatrix_x4(qf0, &Qs_cur[swz_fa_d64_u4(lane, s * 2u)]);
                tc_ldmatrix_x4(qf1, &Qs_cur[swz_fa_d64_u4(lane, s * 2u + 1u)]);
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    tc_mma_m16n8k16_bf16(p_mat[nj],
                        k_frag[s][0], k_frag[s][1], k_frag[s][2], k_frag[s][3],
                        qf0[nj], qf1[nj]);
                }
            }
            if (unmasked) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const float lse0 = ls_cur[qc0], lse1 = ls_cur[qc0 + 1u];
                    p_mat[nj][0] = exp2f(fmaf(p_mat[nj][0], scale_log2e, -lse0));
                    p_mat[nj][1] = exp2f(fmaf(p_mat[nj][1], scale_log2e, -lse1));
                    p_mat[nj][2] = exp2f(fmaf(p_mat[nj][2], scale_log2e, -lse0));
                    p_mat[nj][3] = exp2f(fmaf(p_mat[nj][3], scale_log2e, -lse1));
                }
            } else {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1), qc1 = qc0 + 1u;
                    const uint32_t gq0 = q_base + qc0, gq1 = q_base + qc1;
                    const float lse0 = ls_cur[qc0], lse1 = ls_cur[qc0 + 1u];
                    p_mat[nj][0] = ((gk0 < T) && (gq0 < T) && (!is_causal || gk0 <= gq0)) ? exp2f(fmaf(p_mat[nj][0], scale_log2e, -lse0)) : 0.0f;
                    p_mat[nj][1] = ((gk0 < T) && (gq1 < T) && (!is_causal || gk0 <= gq1)) ? exp2f(fmaf(p_mat[nj][1], scale_log2e, -lse1)) : 0.0f;
                    p_mat[nj][2] = ((gk1 < T) && (gq0 < T) && (!is_causal || gk1 <= gq0)) ? exp2f(fmaf(p_mat[nj][2], scale_log2e, -lse0)) : 0.0f;
                    p_mat[nj][3] = ((gk1 < T) && (gq1 < T) && (!is_causal || gk1 <= gq1)) ? exp2f(fmaf(p_mat[nj][3], scale_log2e, -lse1)) : 0.0f;
                }
            }

            {
                uint32_t p_frag[4][2];
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    p_frag[nj][0] = pack_bf16x2(p_mat[nj][0], p_mat[nj][1]);
                    p_frag[nj][1] = pack_bf16x2(p_mat[nj][2], p_mat[nj][3]);
                }
                #pragma unroll
                for (uint32_t qs2 = 0u; qs2 < 2u; ++qs2) {
                    const uint32_t q0 = qs2 * 16u;
                    #pragma unroll
                    for (uint32_t dh = 0u; dh < 2u; ++dh) {
                        uint32_t dob0[4], dob1[4];
                        tc_ldmatrix_x4_trans(dob0, &dOs_cur[swz_fa_d64_u4(q0 + (lane & 7u), dh * 4u + (lane >> 3))]);
                        tc_ldmatrix_x4_trans(dob1, &dOs_cur[swz_fa_d64_u4(q0 + 8u + (lane & 7u), dh * 4u + (lane >> 3))]);
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            tc_mma_m16n8k16_bf16(dv_acc[dh * 4u + uint32_t(nj)],
                                p_frag[qs2 * 2u][0], p_frag[qs2 * 2u][1],
                                p_frag[qs2 * 2u + 1u][0], p_frag[qs2 * 2u + 1u][1],
                                dob0[nj], dob1[nj]);
                        }
                    }
                }
            }

            uint32_t ds_frag[4][2];
            {
                float dp_acc[4][4] = {0.0f};
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    uint32_t dof0[4], dof1[4];
                    tc_ldmatrix_x4(dof0, &dOs_cur[swz_fa_d64_u4(lane, s * 2u)]);
                    tc_ldmatrix_x4(dof1, &dOs_cur[swz_fa_d64_u4(lane, s * 2u + 1u)]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k16_bf16(dp_acc[nj],
                            v_frag[s][0], v_frag[s][1], v_frag[s][2], v_frag[s][3],
                            dof0[nj], dof1[nj]);
                    }
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const float dv0 = dv_cur[qc0], dv1 = dv_cur[qc0 + 1u];
                    const float ds00 = (unmasked || p_mat[nj][0] > 0.0f) ? (scale * p_mat[nj][0] * (dp_acc[nj][0] - dv0)) : 0.0f;
                    const float ds01 = (unmasked || p_mat[nj][1] > 0.0f) ? (scale * p_mat[nj][1] * (dp_acc[nj][1] - dv1)) : 0.0f;
                    const float ds10 = (unmasked || p_mat[nj][2] > 0.0f) ? (scale * p_mat[nj][2] * (dp_acc[nj][2] - dv0)) : 0.0f;
                    const float ds11 = (unmasked || p_mat[nj][3] > 0.0f) ? (scale * p_mat[nj][3] * (dp_acc[nj][3] - dv1)) : 0.0f;
                    ds_frag[nj][0] = pack_bf16x2(ds00, ds01);
                    ds_frag[nj][1] = pack_bf16x2(ds10, ds11);
                }
            }

            #pragma unroll
            for (uint32_t qs2 = 0u; qs2 < 2u; ++qs2) {
                const uint32_t q0 = qs2 * 16u;
                #pragma unroll
                for (uint32_t dh = 0u; dh < 2u; ++dh) {
                    uint32_t qb0[4], qb1[4];
                    tc_ldmatrix_x4_trans(qb0, &Qs_cur[swz_fa_d64_u4(q0 + (lane & 7u), dh * 4u + (lane >> 3))]);
                    tc_ldmatrix_x4_trans(qb1, &Qs_cur[swz_fa_d64_u4(q0 + 8u + (lane & 7u), dh * 4u + (lane >> 3))]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k16_bf16(dk_acc[dh * 4u + uint32_t(nj)],
                            ds_frag[qs2 * 2u][0], ds_frag[qs2 * 2u][1],
                            ds_frag[qs2 * 2u + 1u][0], ds_frag[qs2 * 2u + 1u][1],
                            qb0[nj], qb1[nj]);
                    }
                }
            }
        }

        uint16_t* dk16 = reinterpret_cast<uint16_t*>(dK);
        uint16_t* dv16 = reinterpret_cast<uint16_t*>(dV);
        const bool dk_align4 = ((reinterpret_cast<uintptr_t>(dk16) & 3u) == 0u);
        const bool dv_align4 = ((reinterpret_cast<uintptr_t>(dv16) & 3u) == 0u);
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t gk = (rh == 0) ? gk0 : gk1;
            if (gk >= T) continue;
            const int rb          = rh * 2;
            const size_t row_base = ((size_t(b) * T + gk) * H + h) * 64u;
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
                if (dk_align4) *reinterpret_cast<uint32_t*>(dk16 + row_base + dc) = pack_bf16x2(dk_acc[dn][rb], dk_acc[dn][rb + 1]);
                else { dk16[row_base + dc] = float_to_bf16_rne(dk_acc[dn][rb]); dk16[row_base + dc + 1u] = float_to_bf16_rne(dk_acc[dn][rb + 1]); }
                if (dv_align4) *reinterpret_cast<uint32_t*>(dv16 + row_base + dc) = pack_bf16x2(dv_acc[dn][rb], dv_acc[dn][rb + 1]);
                else { dv16[row_base + dc] = float_to_bf16_rne(dv_acc[dn][rb]); dv16[row_base + dc + 1u] = float_to_bf16_rne(dv_acc[dn][rb + 1]); }
            }
        }
        return;
    }

    const uint32_t gq0 = block_tok + warp_base + gid;
    const uint32_t gq1 = gq0 + 8u;
    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx8 = tid + it * 128u;
        const uint32_t r    = idx8 >> 3;
        const uint32_t c8   = idx8 & 7u;
        const uint32_t swz  = swz_fa_d64_u4(r, c8);
        const uint32_t gq   = block_tok + r;
        if (gq < T) {
            Ks_u4[swz] = fa_load_half8_u4(q_h + (size_t(bh) * T + gq) * 64u + (c8 << 3));
            Vs_u4[swz] = fa_load_half8_u4(do_h + ((size_t(b) * T + gq) * H + h) * 64u + (c8 << 3));
        } else {
            Ks_u4[swz] = make_uint4(0u, 0u, 0u, 0u);
            Vs_u4[swz] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    uint32_t q_frag[4][4], do_frag[4][4];
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        tc_ldmatrix_x4(q_frag[s],  &Ks_u4[swz_fa_d64_u4(warp_base + (lane & 15u), s * 2u + (lane >> 4))]);
        tc_ldmatrix_x4(do_frag[s], &Vs_u4[swz_fa_d64_u4(warp_base + (lane & 15u), s * 2u + (lane >> 4))]);
    }
    const float lse0  = (gq0 < T) ? (__ldg(&lse[size_t(bh) * T + gq0]) * LOG2E) : 0.0f;
    const float lse1  = (gq1 < T) ? (__ldg(&lse[size_t(bh) * T + gq1]) * LOG2E) : 0.0f;
    const float dval0 = (gq0 < T) ? __ldg(&d_val[size_t(bh) * T + gq0])         : 0.0f;
    const float dval1 = (gq1 < T) ? __ldg(&d_val[size_t(bh) * T + gq1])         : 0.0f;
    __syncthreads();

    float dq_acc[8][4]       = {0.0f};
    const uint32_t key_limit = is_causal ? min(T, block_tok + 64u) : T;
    const bool full_q        = (block_tok + 64u <= T);
    const bool kv_align16    = ((reinterpret_cast<uintptr_t>(k_h) | reinterpret_cast<uintptr_t>(v_h)) & 15u) == 0u;

    auto issue_kv = [&](uint32_t kb, uint32_t stg) {
        uint4* ks_dst = stg ? Vs_u4 : Ks_u4;
        uint4* vs_dst = ks_dst + 256u;
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx8   = tid + it * 128u;
            const uint32_t r      = idx8 >> 3;
            const uint32_t c8     = idx8 & 7u;
            const uint32_t swz    = swz_fa_d64_u4(r, c8);
            const uint32_t gk     = kb + r;
            const bool in_r       = (gk < T);
            const size_t kv_off   = in_r ? ((size_t(bh) * T + gk) * 64u + (c8 << 3)) : 0u;
            if (kv_align16) {
                cp_async_cg_16B_pred(ks_dst + swz, k_h + kv_off, in_r);
                cp_async_cg_16B_pred(vs_dst + swz, v_h + kv_off, in_r);
            } else {
                ks_dst[swz] = in_r ? fa_load_half8_u4(k_h + kv_off) : make_uint4(0u, 0u, 0u, 0u);
                vs_dst[swz] = in_r ? fa_load_half8_u4(v_h + kv_off) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    if (key_limit > 0u) {
        issue_kv(0u, 0u);
        cp_async_commit();
    }

    for (uint32_t key_base = 0u, stg = 0u; key_base < key_limit; key_base += 32u, stg ^= 1u) {
        const uint32_t next_kb = key_base + 32u;
        cp_async_wait<0>();
        __syncthreads();
        if (next_kb < key_limit) {
            issue_kv(next_kb, stg ^ 1u);
            cp_async_commit();
        }
        const uint4* Ks_cur = stg ? Vs_u4 : Ks_u4;
        const uint4* Vs_cur = Ks_cur + 256u;
        const bool unmasked = full_q && (next_kb <= (is_causal ? block_tok : T));

        float s_acc[4][4] = {0.0f};
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t kb0[4], kb1[4];
            tc_ldmatrix_x4(kb0, &Ks_cur[swz_fa_d64_u4(lane, s * 2u)]);
            tc_ldmatrix_x4(kb1, &Ks_cur[swz_fa_d64_u4(lane, s * 2u + 1u)]);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                tc_mma_m16n8k16_bf16(s_acc[nj],
                    q_frag[s][0], q_frag[s][1], q_frag[s][2], q_frag[s][3],
                    kb0[nj], kb1[nj]);
            }
        }

        if (unmasked) {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                s_acc[nj][0] = exp2f(fmaf(s_acc[nj][0], scale_log2e, -lse0));
                s_acc[nj][1] = exp2f(fmaf(s_acc[nj][1], scale_log2e, -lse0));
                s_acc[nj][2] = exp2f(fmaf(s_acc[nj][2], scale_log2e, -lse1));
                s_acc[nj][3] = exp2f(fmaf(s_acc[nj][3], scale_log2e, -lse1));
            }
        } else {
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t gk0 = key_base + uint32_t(nj) * 8u + (tid_grp << 1), gk1 = gk0 + 1u;
                s_acc[nj][0] = ((gq0 < T) && (gk0 < T) && (!is_causal || gk0 <= gq0)) ? exp2f(fmaf(s_acc[nj][0], scale_log2e, -lse0)) : 0.0f;
                s_acc[nj][1] = ((gq0 < T) && (gk1 < T) && (!is_causal || gk1 <= gq0)) ? exp2f(fmaf(s_acc[nj][1], scale_log2e, -lse0)) : 0.0f;
                s_acc[nj][2] = ((gq1 < T) && (gk0 < T) && (!is_causal || gk0 <= gq1)) ? exp2f(fmaf(s_acc[nj][2], scale_log2e, -lse1)) : 0.0f;
                s_acc[nj][3] = ((gq1 < T) && (gk1 < T) && (!is_causal || gk1 <= gq1)) ? exp2f(fmaf(s_acc[nj][3], scale_log2e, -lse1)) : 0.0f;
            }
        }

        float dp_acc[4][4] = {0.0f};
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t vb0[4], vb1[4];
            tc_ldmatrix_x4(vb0, &Vs_cur[swz_fa_d64_u4(lane, s * 2u)]);
            tc_ldmatrix_x4(vb1, &Vs_cur[swz_fa_d64_u4(lane, s * 2u + 1u)]);
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                tc_mma_m16n8k16_bf16(dp_acc[nj],
                    do_frag[s][0], do_frag[s][1], do_frag[s][2], do_frag[s][3],
                    vb0[nj], vb1[nj]);
            }
        }

        uint32_t ds_frag[4][2];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const float ds00 = (unmasked || s_acc[nj][0] > 0.0f) ? (scale * s_acc[nj][0] * (dp_acc[nj][0] - dval0)) : 0.0f;
            const float ds01 = (unmasked || s_acc[nj][1] > 0.0f) ? (scale * s_acc[nj][1] * (dp_acc[nj][1] - dval0)) : 0.0f;
            const float ds10 = (unmasked || s_acc[nj][2] > 0.0f) ? (scale * s_acc[nj][2] * (dp_acc[nj][2] - dval1)) : 0.0f;
            const float ds11 = (unmasked || s_acc[nj][3] > 0.0f) ? (scale * s_acc[nj][3] * (dp_acc[nj][3] - dval1)) : 0.0f;
            ds_frag[nj][0] = pack_bf16x2(ds00, ds01);
            ds_frag[nj][1] = pack_bf16x2(ds10, ds11);
        }

        #pragma unroll
        for (uint32_t ks2 = 0u; ks2 < 2u; ++ks2) {
            const uint32_t k0 = ks2 * 16u;
            #pragma unroll
            for (uint32_t dh = 0u; dh < 2u; ++dh) {
                uint32_t kbt0[4], kbt1[4];
                tc_ldmatrix_x4_trans(kbt0, &Ks_cur[swz_fa_d64_u4(k0 + (lane & 7u), dh * 4u + (lane >> 3))]);
                tc_ldmatrix_x4_trans(kbt1, &Ks_cur[swz_fa_d64_u4(k0 + 8u + (lane & 7u), dh * 4u + (lane >> 3))]);
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    tc_mma_m16n8k16_bf16(dq_acc[dh * 4u + uint32_t(nj)],
                        ds_frag[ks2 * 2u][0], ds_frag[ks2 * 2u][1],
                        ds_frag[ks2 * 2u + 1u][0], ds_frag[ks2 * 2u + 1u][1],
                        kbt0[nj], kbt1[nj]);
                }
            }
        }
    }

    uint16_t* dq16 = reinterpret_cast<uint16_t*>(dQ);
    const bool dq_align4 = ((reinterpret_cast<uintptr_t>(dq16) & 3u) == 0u);
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const uint32_t gq = (rh == 0) ? gq0 : gq1;
        if (gq >= T) continue;
        const int rb          = rh * 2;
        const size_t row_base = ((size_t(b) * T + gq) * H + h) * 64u;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const uint32_t dc = uint32_t(dn) * 8u + (tid_grp << 1);
            if (dq_align4) *reinterpret_cast<uint32_t*>(dq16 + row_base + dc) = pack_bf16x2(dq_acc[dn][rb], dq_acc[dn][rb + 1]);
            else { dq16[row_base + dc] = float_to_bf16_rne(dq_acc[dn][rb]); dq16[row_base + dc + 1u] = float_to_bf16_rne(dq_acc[dn][rb + 1]); }
        }
    }
}
#endif

__global__ __launch_bounds__(128, 2) void flash_attn_bwd_tc_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    const float* __restrict__ lse,
    const float* __restrict__ d_val,
    uint32_t B, uint32_t H, uint32_t T, uint32_t C, uint32_t is_causal
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    (void)dO;
    if (B == 0u || H == 0u || T == 0u || C == 0u || (C % H) != 0u) return;
    const uint32_t D = C / H;
    if (D != 64u) return;

    constexpr uint32_t DS_STRIDE = 40u; // 80B 行距：ldmatrix_trans 8-lane 满射 32 Banks 零冲突
    constexpr float LOG2E        = 1.4426950408889634f;

    // 29,988 B 静态共享内存 (<= 32 KiB -> 2 CTAs/SM)：FP16 与 BF16 路径共享同一份静态块，避免 ptxas 累加超 48 KiB
    __shared__ alignas(16) uint4 Ks_u4[512];
    __shared__ alignas(16) uint4 Vs_u4[512];
    __shared__ alignas(16) uint4 Qs_u4[256];
    __shared__ alignas(16) uint4 dOs_u4[256];
    __shared__ alignas(16) uint16_t dSs[64][DS_STRIDE];
    __shared__ float lse_s[32];
    __shared__ float dval_s[32];

#if __CUDA_ARCH__ >= 800
    if (is_causal & 2u) {
        flash_attn_bwd_tc_bf16_impl(
            q, k, v, dO, dQ, dK, dV, lse, d_val,
            Ks_u4, Vs_u4, Qs_u4, dOs_u4, lse_s, dval_s,
            B, H, T, is_causal & 1u);
        return;
    }
#endif

    const uint32_t block_tok = blockIdx.x * 64u;
    const uint32_t bh        = blockIdx.y;
    if (block_tok >= T || bh >= B * H) return;

    const uint32_t num_q_tiles = (T + 31u) >> 5;
    const uint32_t b           = bh / H;
    const uint32_t h           = bh - b * H;
    const uint32_t tid         = threadIdx.x;
    const uint32_t warp_id     = tid >> 5;
    const uint32_t lane        = tid & 31u;
    const uint32_t gid         = lane >> 2;
    const uint32_t tid_grp     = lane & 3u;
    const uint32_t warp_k_base = warp_id * 16u;
    const uint32_t gk0         = block_tok + warp_k_base + gid;
    const uint32_t gk1         = gk0 + 8u;
    const float scale          = rsqrtf(64.0f);
    const float scale_log2e    = scale * LOG2E;

    const size_t dval_bytes  = (size_t(B) * H * T * 4u + 63u) & ~size_t(63u);
    const uint32_t* qdo_meta = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint8_t*>(d_val) + dval_bytes);

    __shared__ uint32_t s_max_u[8];
    __shared__ uint32_t meta_s[1];

    float inv_scale_k = 0.0f;
    float inv_scale_v = 0.0f;
    {
        float4 ldg_buf[8];
        uint32_t uk = 0u;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            const uint32_t c    = (idx4 & 15u) << 2;
            const uint32_t gk   = block_tok + r;
            const float4 kv = (gk < T) ? fa_load_f4(k + (size_t(bh) * T + gk) * 64u + c)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ldg_buf[step] = kv;
            uk = max(uk, tc_f4_amax_bits(kv));
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) uk = max(uk, __shfl_xor_sync(0xffffffffu, uk, mask));
        if (lane == 0u) s_max_u[warp_id] = uk;
        __syncthreads();

        float scale_k = 0.0f;
        const uint32_t max_k = max(max(s_max_u[0], s_max_u[1]), max(s_max_u[2], s_max_u[3]));
        if ((max_k >> 23) != 0u && (max_k >> 23) != 255u) {
            const int sk = tc_exp_shift(max_k);
            scale_k     = __uint_as_float(static_cast<uint32_t>(127 + sk) << 23);
            inv_scale_k = __uint_as_float(static_cast<uint32_t>(127 - sk) << 23);
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t c16  = idx4 & 15u;
            reinterpret_cast<uint2*>(&Ks_u4[swz_fa_d64_u4(idx4 >> 4, c16 >> 1)])[c16 & 1u] =
                tc_pack_half4(ldg_buf[step], scale_k);
        }

        uint32_t uv = 0u;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t r    = idx4 >> 4;
            const uint32_t c    = (idx4 & 15u) << 2;
            const uint32_t gk   = block_tok + r;
            const float4 vv = (gk < T) ? fa_load_f4(v + (size_t(bh) * T + gk) * 64u + c)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            ldg_buf[step] = vv;
            uv = max(uv, tc_f4_amax_bits(vv));
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) uv = max(uv, __shfl_xor_sync(0xffffffffu, uv, mask));
        if (lane == 0u) s_max_u[4u + warp_id] = uv;
        __syncthreads();

        float scale_v = 0.0f;
        const uint32_t max_v = max(max(s_max_u[4], s_max_u[5]), max(s_max_u[6], s_max_u[7]));
        if ((max_v >> 23) != 0u && (max_v >> 23) != 255u) {
            const int sv = tc_exp_shift(max_v);
            scale_v     = __uint_as_float(static_cast<uint32_t>(127 + sv) << 23);
            inv_scale_v = __uint_as_float(static_cast<uint32_t>(127 - sv) << 23);
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx4 = tid + step * 128u;
            const uint32_t c16  = idx4 & 15u;
            reinterpret_cast<uint2*>(&Vs_u4[swz_fa_d64_u4(idx4 >> 4, c16 >> 1)])[c16 & 1u] =
                tc_pack_half4(ldg_buf[step], scale_v);
        }
    }
    __syncthreads();

    float dk_acc[8][4]     = {0.0f};
    float dv_acc[8][4]     = {0.0f};
    int cur_shift_dk       = 0x7fffffff;
    int cur_shift_dv       = 0x7fffffff;
    const uint32_t q_start = is_causal ? block_tok : 0u;
    const bool full_k      = (block_tok + 64u <= T);

    for (uint32_t q_base = q_start; q_base < T; q_base += 32u) {
        const uint32_t next_qb = q_base + 32u;
        const bool has_next    = (next_qb < T);

        {
            const uint32_t tile_rows = min(32u, T - q_base);
            const __half* tile_h     = reinterpret_cast<const __half*>(q) + (size_t(bh) * T + q_base) * 128u;
            const uint4* q_u4        = reinterpret_cast<const uint4*>(tile_h);
            const uint4* do_u4       = reinterpret_cast<const uint4*>(tile_h + tile_rows * 64u);
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t idx8 = tid + it * 128u;
                const uint32_t r    = idx8 >> 3;
                const uint32_t c8   = idx8 & 7u;
                const uint32_t swz  = swz_fa_d64_u4(r, c8);
                if (r < tile_rows) {
                    const uint32_t off8 = r * 8u + c8;
                    Qs_u4[swz]  = __ldg(&q_u4[off8]);
                    dOs_u4[swz] = __ldg(&do_u4[off8]);
                } else {
                    Qs_u4[swz]  = make_uint4(0u, 0u, 0u, 0u);
                    dOs_u4[swz] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 32u) {
                const uint32_t gq = q_base + tid;
                lse_s[tid]  = (gq < T) ? (__ldg(&lse[size_t(bh) * T + gq]) * LOG2E) : 0.0f;
                dval_s[tid] = (gq < T) ? __ldg(&d_val[size_t(bh) * T + gq])         : 0.0f;
            }
            if (tid == 0u) {
                meta_s[0] = __ldg(&qdo_meta[size_t(bh) * num_q_tiles + (q_base >> 5)]);
            }
        }
        __syncthreads(); // Barrier #1

        const uint32_t meta = meta_s[0];
        const int sdo_raw   = static_cast<int>(static_cast<int8_t>((meta >> 8) & 0xffu));
        if (sdo_raw == 127) {
            if (has_next) __syncthreads();
            continue;
        }

        const int sq_raw         = static_cast<int>(static_cast<int8_t>(meta & 0xffu));
        const bool has_q         = (sq_raw != 127);
        const int sq             = has_q ? sq_raw : 0;
        const float inv_scale_q  = has_q ? __uint_as_float(static_cast<uint32_t>(127 - sq) << 23) : 0.0f;
        const float inv_scale_do = __uint_as_float(static_cast<uint32_t>(127 - sdo_raw) << 23);
        const bool unmasked      = full_k && (next_qb <= T) && (!is_causal || (block_tok + 64u <= q_base));

        // 1. 计算 S = K @ Q^T 并原地转为 P
        float p_mat[4][4] = {0.0f};
        if (has_q) {
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t kf[4];
                tc_ldmatrix_x4(kf, &Ks_u4[swz_fa_d64_u4(warp_k_base + (lane & 15u), s * 2u + (lane >> 4))]);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    uint32_t qf[4];
                    tc_ldmatrix_x4(qf, &Qs_u4[swz_fa_d64_u4(lane, s * 2u + sub)]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k8(p_mat[nj], kf[sub * 2u], kf[sub * 2u + 1u], qf[nj]);
                    }
                }
            }
        }
        {
            const float s_scale_log2e = scale_log2e * inv_scale_k * inv_scale_q;
            if (unmasked) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const float lse0   = lse_s[qc0];
                    const float lse1   = lse_s[qc0 + 1u];
                    p_mat[nj][0] = exp2f(fmaf(p_mat[nj][0], s_scale_log2e, -lse0));
                    p_mat[nj][1] = exp2f(fmaf(p_mat[nj][1], s_scale_log2e, -lse1));
                    p_mat[nj][2] = exp2f(fmaf(p_mat[nj][2], s_scale_log2e, -lse0));
                    p_mat[nj][3] = exp2f(fmaf(p_mat[nj][3], s_scale_log2e, -lse1));
                }
            } else {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const uint32_t qc1 = qc0 + 1u;
                    const uint32_t gq0 = q_base + qc0;
                    const uint32_t gq1 = q_base + qc1;
                    const float lse0   = lse_s[qc0];
                    const float lse1   = lse_s[qc1];
                    p_mat[nj][0] = ((gk0 < T) && (gq0 < T) && (!is_causal || gk0 <= gq0)) ? exp2f(fmaf(p_mat[nj][0], s_scale_log2e, -lse0)) : 0.0f;
                    p_mat[nj][1] = ((gk0 < T) && (gq1 < T) && (!is_causal || gk0 <= gq1)) ? exp2f(fmaf(p_mat[nj][1], s_scale_log2e, -lse1)) : 0.0f;
                    p_mat[nj][2] = ((gk1 < T) && (gq0 < T) && (!is_causal || gk1 <= gq0)) ? exp2f(fmaf(p_mat[nj][2], s_scale_log2e, -lse0)) : 0.0f;
                    p_mat[nj][3] = ((gk1 < T) && (gq1 < T) && (!is_causal || gk1 <= gq1)) ? exp2f(fmaf(p_mat[nj][3], s_scale_log2e, -lse1)) : 0.0f;
                }
            }
        }

        // 2. 累加 dV += P @ dO（局部释放 p_frag 与 dob，避免与 dp_acc 生命周期重叠）
        {
            int sp = 14;
            const int raw_dv = sp + sdo_raw;
            if (cur_shift_dv == 0x7fffffff) {
                cur_shift_dv = raw_dv;
            } else if (raw_dv < cur_shift_dv) {
                const int diff = raw_dv - cur_shift_dv;
                const float resc = (diff <= -126) ? 0.0f : __uint_as_float(static_cast<uint32_t>(127 + diff) << 23);
                #pragma unroll
                for (int dn = 0; dn < 8; ++dn)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        dv_acc[dn][r] *= resc;
                cur_shift_dv = raw_dv;
            } else if (raw_dv > cur_shift_dv) {
                const int delta = raw_dv - cur_shift_dv;
                sp = (delta <= 48) ? (sp - delta) : -127;
            }
            if (sp > -126) {
                const float scale_p = __uint_as_float(static_cast<uint32_t>(127 + sp) << 23);
                uint32_t p_frag[4][2];
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const __half2 hp0 = __floats2half2_rn(p_mat[nj][0] * scale_p, p_mat[nj][1] * scale_p);
                    const __half2 hp1 = __floats2half2_rn(p_mat[nj][2] * scale_p, p_mat[nj][3] * scale_p);
                    p_frag[nj][0] = *reinterpret_cast<const uint32_t*>(&hp0);
                    p_frag[nj][1] = *reinterpret_cast<const uint32_t*>(&hp1);
                }
                #pragma unroll
                for (uint32_t qs = 0u; qs < 4u; ++qs) {
                    const uint32_t q_off = qs * 8u;
                    #pragma unroll
                    for (uint32_t dh = 0u; dh < 2u; ++dh) {
                        uint32_t dob[4];
                        tc_ldmatrix_x4_trans(dob, &dOs_u4[swz_fa_d64_u4(q_off + (lane & 7u), dh * 4u + (lane >> 3))]);
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            tc_mma_m16n8k8(dv_acc[dh * 4u + uint32_t(nj)], p_frag[qs][0], p_frag[qs][1], dob[nj]);
                        }
                    }
                }
            }
        }

        // 3. 计算 dP = V @ dO^T，并将 p_mat 原地转换为 dS
        {
            float dp_acc[4][4] = {0.0f};
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                uint32_t vf[4];
                tc_ldmatrix_x4(vf, &Vs_u4[swz_fa_d64_u4(warp_k_base + (lane & 15u), s * 2u + (lane >> 4))]);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    uint32_t dof[4];
                    tc_ldmatrix_x4(dof, &dOs_u4[swz_fa_d64_u4(lane, s * 2u + sub)]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k8(dp_acc[nj], vf[sub * 2u], vf[sub * 2u + 1u], dof[nj]);
                    }
                }
            }

            const float dp_unscale = inv_scale_v * inv_scale_do;
            uint32_t uds           = 0u;
            if (unmasked) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const float dval0  = dval_s[qc0];
                    const float dval1  = dval_s[qc0 + 1u];
                    p_mat[nj][0] = scale * p_mat[nj][0] * fmaf(dp_acc[nj][0], dp_unscale, -dval0);
                    p_mat[nj][1] = scale * p_mat[nj][1] * fmaf(dp_acc[nj][1], dp_unscale, -dval1);
                    p_mat[nj][2] = scale * p_mat[nj][2] * fmaf(dp_acc[nj][2], dp_unscale, -dval0);
                    p_mat[nj][3] = scale * p_mat[nj][3] * fmaf(dp_acc[nj][3], dp_unscale, -dval1);
                    uds = max(uds, tc_f4_amax_bits(make_float4(p_mat[nj][0], p_mat[nj][1], p_mat[nj][2], p_mat[nj][3])));
                }
            } else {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t qc0 = uint32_t(nj) * 8u + (tid_grp << 1);
                    const float dval0  = dval_s[qc0];
                    const float dval1  = dval_s[qc0 + 1u];
                    p_mat[nj][0] = (p_mat[nj][0] > 0.0f) ? (scale * p_mat[nj][0] * fmaf(dp_acc[nj][0], dp_unscale, -dval0)) : 0.0f;
                    p_mat[nj][1] = (p_mat[nj][1] > 0.0f) ? (scale * p_mat[nj][1] * fmaf(dp_acc[nj][1], dp_unscale, -dval1)) : 0.0f;
                    p_mat[nj][2] = (p_mat[nj][2] > 0.0f) ? (scale * p_mat[nj][2] * fmaf(dp_acc[nj][2], dp_unscale, -dval0)) : 0.0f;
                    p_mat[nj][3] = (p_mat[nj][3] > 0.0f) ? (scale * p_mat[nj][3] * fmaf(dp_acc[nj][3], dp_unscale, -dval1)) : 0.0f;
                    uds = max(uds, tc_f4_amax_bits(make_float4(p_mat[nj][0], p_mat[nj][1], p_mat[nj][2], p_mat[nj][3])));
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) uds = max(uds, __shfl_xor_sync(0xffffffffu, uds, mask));
            if (lane == 0u) s_max_u[warp_id] = uds;
        }
        __syncthreads(); // Barrier #2

        const uint32_t max_ds = max(max(s_max_u[0], s_max_u[1]), max(s_max_u[2], s_max_u[3]));
        if (((max_ds >> 23) == 0u) || ((max_ds >> 23) == 255u)) {
            if (has_next) __syncthreads();
            continue;
        }

        const int sds_q          = tc_exp_shift(max_ds);
        const float scale_ds_q   = __uint_as_float(static_cast<uint32_t>(127 + sds_q) << 23);
        const float inv_scale_ds = __uint_as_float(static_cast<uint32_t>(127 - sds_q) << 23);

        // 4. 写出片上 dSs 并累加 dK += dS @ Q
        {
            const uint32_t r0 = warp_k_base + gid;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const uint32_t qc = uint32_t(nj) * 8u + (tid_grp << 1);
                const __half2 h0  = __floats2half2_rn(p_mat[nj][0] * scale_ds_q, p_mat[nj][1] * scale_ds_q);
                const __half2 h1  = __floats2half2_rn(p_mat[nj][2] * scale_ds_q, p_mat[nj][3] * scale_ds_q);
                *reinterpret_cast<uint32_t*>(&dSs[r0][qc]) = *reinterpret_cast<const uint32_t*>(&h0);
                *reinterpret_cast<uint32_t*>(&dSs[r1][qc]) = *reinterpret_cast<const uint32_t*>(&h1);
            }

            if (has_q) {
                int sds_k = sds_q;
                const int raw_dk = sds_k + sq;
                if (cur_shift_dk == 0x7fffffff) {
                    cur_shift_dk = raw_dk;
                } else if (raw_dk < cur_shift_dk) {
                    const int diff = raw_dk - cur_shift_dk;
                    const float resc = (diff <= -126) ? 0.0f : __uint_as_float(static_cast<uint32_t>(127 + diff) << 23);
                    #pragma unroll
                    for (int dn = 0; dn < 8; ++dn)
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            dk_acc[dn][r] *= resc;
                    cur_shift_dk = raw_dk;
                } else if (raw_dk > cur_shift_dk) {
                    const int delta = raw_dk - cur_shift_dk;
                    sds_k = (delta <= 48) ? (sds_k - delta) : -127;
                }
                if (sds_k > -126) {
                    const float scale_ds_k = __uint_as_float(static_cast<uint32_t>(127 + sds_k) << 23);
                    uint32_t ds_frag[4][2];
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const __half2 h0 = __floats2half2_rn(p_mat[nj][0] * scale_ds_k, p_mat[nj][1] * scale_ds_k);
                        const __half2 h1 = __floats2half2_rn(p_mat[nj][2] * scale_ds_k, p_mat[nj][3] * scale_ds_k);
                        ds_frag[nj][0] = *reinterpret_cast<const uint32_t*>(&h0);
                        ds_frag[nj][1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    #pragma unroll
                    for (uint32_t qs = 0u; qs < 4u; ++qs) {
                        const uint32_t q_off = qs * 8u;
                        #pragma unroll
                        for (uint32_t dh = 0u; dh < 2u; ++dh) {
                            uint32_t qb[4];
                            tc_ldmatrix_x4_trans(qb, &Qs_u4[swz_fa_d64_u4(q_off + (lane & 7u), dh * 4u + (lane >> 3))]);
                            #pragma unroll
                            for (int nj = 0; nj < 4; ++nj) {
                                tc_mma_m16n8k8(dk_acc[dh * 4u + uint32_t(nj)], ds_frag[qs][0], ds_frag[qs][1], qb[nj]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads(); // Barrier #3：dSs 就绪且 Qs_u4/dOs_u4 已完全空闲

        // 5. 计算 dQ_tile = dS^T @ K，并复用 Qs_u4/dOs_u4 重排为 32-lane 连续 128B 合并 atomicAdd
        {
            const uint32_t q_half  = (warp_id >> 1) * 16u;
            const uint32_t d_half  = (warp_id & 1u) * 32u;
            const float dq_unscale = inv_scale_ds * inv_scale_k;
            float dq_tile[4][4]    = {0.0f};

            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t k16 = s * 16u;
                uint32_t dsa[4];
                tc_ldmatrix_x4_trans(dsa, &dSs[k16 + ((lane >> 4) << 3) + (lane & 7u)][q_half + (lane & 8u)]);
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    uint32_t kb_t[4];
                    tc_ldmatrix_x4_trans(kb_t, &Ks_u4[swz_fa_d64_u4(k16 + sub * 8u + (lane & 7u), (d_half >> 3) + (lane >> 3))]);
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        tc_mma_m16n8k8(dq_tile[nj], dsa[sub * 2u], dsa[sub * 2u + 1u], kb_t[nj]);
                    }
                }
            }

            float* w_dq_f = reinterpret_cast<float*>((warp_id < 2u) ? Qs_u4 : dOs_u4) + (warp_id & 1u) * 512u;
            #pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const uint32_t lr  = gid + uint32_t(rh) * 8u;
                const uint32_t swz = (lr & 3u) << 2;
                const int rb       = rh * 2;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t c2 = (uint32_t(nj) * 4u + tid_grp) ^ swz;
                    *reinterpret_cast<float2*>(&w_dq_f[(lr << 5) | (c2 << 1)]) =
                        make_float2(dq_tile[nj][rb] * dq_unscale, dq_tile[nj][rb + 1] * dq_unscale);
                }
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t lr = 0u; lr < 16u; ++lr) {
                const uint32_t gq_out = q_base + q_half + lr;
                if (gq_out < T) {
                    const float val = w_dq_f[(lr << 5) | (lane ^ ((lr & 3u) << 3))];
                    atomicAdd(dQ + ((size_t(b) * T + gq_out) * H + h) * 64u + d_half + lane, val);
                }
            }
        }

        if (has_next) __syncthreads(); // Barrier #4
    }

    const float final_inv_dk = (cur_shift_dk != 0x7fffffff)
        ? __uint_as_float(static_cast<uint32_t>(127 - cur_shift_dk) << 23)
        : 0.0f;
    const float final_inv_dv = (cur_shift_dv != 0x7fffffff)
        ? __uint_as_float(static_cast<uint32_t>(127 - cur_shift_dv) << 23)
        : 0.0f;
    const bool dk_align8 = ((reinterpret_cast<uintptr_t>(dK) & 7u) == 0u);
    const bool dv_align8 = ((reinterpret_cast<uintptr_t>(dV) & 7u) == 0u);

    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const uint32_t gk = (rh == 0) ? gk0 : gk1;
        if (gk >= T) continue;
        const int rb          = rh * 2;
        const size_t row_base = ((size_t(b) * T + gk) * H + h) * 64u;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const uint32_t dc  = uint32_t(dn) * 8u + (tid_grp << 1);
            const float2 dk_v2 = make_float2(dk_acc[dn][rb] * final_inv_dk, dk_acc[dn][rb + 1] * final_inv_dk);
            const float2 dv_v2 = make_float2(dv_acc[dn][rb] * final_inv_dv, dv_acc[dn][rb + 1] * final_inv_dv);
            if (dk_align8) {
                *reinterpret_cast<float2*>(dK + row_base + dc) = dk_v2;
            } else {
                dK[row_base + dc]      = dk_v2.x;
                dK[row_base + dc + 1u] = dk_v2.y;
            }
            if (dv_align8) {
                *reinterpret_cast<float2*>(dV + row_base + dc) = dv_v2;
            } else {
                dV[row_base + dc]      = dv_v2.x;
                dV[row_base + dc + 1u] = dv_v2.y;
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)dO; (void)dQ; (void)dK; (void)dV; (void)lse; (void)d_val;
    (void)B; (void)H; (void)T; (void)C; (void)is_causal;
#endif
}

__global__ __launch_bounds__(256, 2) void flash_attn_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    const float* __restrict__ lse,
    const float* __restrict__ d_val,
    uint32_t B, uint32_t H, uint32_t T, uint32_t C, uint32_t is_causal
) {
    if (B == 0u || H == 0u || T == 0u || C == 0u || (C % H) != 0u) return;
    const uint32_t D = C / H;
    if (D == 0u || D > 128u) return;

    const uint32_t block_tok = blockIdx.x * 32u;
    const uint32_t bh = blockIdx.y;
    const bool mode_dkv = (blockIdx.z != 0u);
    if (block_tok >= T || bh >= B * H) return;

    const uint32_t b = bh / H;
    const uint32_t h = bh - b * H;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float scale = rsqrtf(float(D));

    if (D != 64u || (gridDim.z > 1u && !mode_dkv)) {
        if (!mode_dkv) {
            for (uint32_t r = warp_id; r < 32u; r += 8u) {
                const uint32_t gq = block_tok + r;
                if (gq >= T) continue;
                float qv[4] = {0.0f}, dov[4] = {0.0f}, dq_acc[4] = {0.0f};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) {
                        qv[c]  = q[(size_t(bh) * T + gq) * D + d];
                        dov[c] = dO[((size_t(b) * T + gq) * H + h) * D + d];
                    }
                }
                const float lse_q  = __ldg(&lse[size_t(bh) * T + gq]);
                const float dval_q = __ldg(&d_val[size_t(bh) * T + gq]);
                const uint32_t k_end = is_causal ? min(T, gq + 1u) : T;
                for (uint32_t gk = 0u; gk < k_end; ++gk) {
                    const size_t kv_base = (size_t(bh) * T + gk) * D;
                    float sc = 0.0f, dp = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t d = lane + uint32_t(c) * 32u;
                        if (d < D) {
                            sc = fmaf(qv[c],  k[kv_base + d], sc);
                            dp = fmaf(dov[c], v[kv_base + d], dp);
                        }
                    }
                    sc = warp_allreduce_sum(sc);
                    dp = warp_allreduce_sum(dp);
                    const float p = expf(sc * scale - lse_q);
                    const float ds = scale * p * (dp - dval_q);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t d = lane + uint32_t(c) * 32u;
                        if (d < D) dq_acc[c] = fmaf(ds, k[kv_base + d], dq_acc[c]);
                    }
                }
                const size_t out_base = ((size_t(b) * T + gq) * H + h) * D;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) dQ[out_base + d] = dq_acc[c];
                }
            }
        } else {
            for (uint32_t r = warp_id; r < 32u; r += 8u) {
                const uint32_t gk = block_tok + r;
                if (gk >= T) continue;
                float kv[4] = {0.0f}, vv[4] = {0.0f}, dk_acc[4] = {0.0f}, dv_acc[4] = {0.0f};
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) {
                        kv[c] = k[(size_t(bh) * T + gk) * D + d];
                        vv[c] = v[(size_t(bh) * T + gk) * D + d];
                    }
                }
                const uint32_t q_start = is_causal ? gk : 0u;
                for (uint32_t gq = q_start; gq < T; ++gq) {
                    const size_t q_base_off  = (size_t(bh) * T + gq) * D;
                    const size_t do_base_off = ((size_t(b) * T + gq) * H + h) * D;
                    float sc = 0.0f, dp = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t d = lane + uint32_t(c) * 32u;
                        if (d < D) {
                            sc = fmaf(kv[c], q[q_base_off + d], sc);
                            dp = fmaf(vv[c], dO[do_base_off + d], dp);
                        }
                    }
                    sc = warp_allreduce_sum(sc);
                    dp = warp_allreduce_sum(dp);
                    const float p = expf(sc * scale - __ldg(&lse[size_t(bh) * T + gq]));
                    const float ds = scale * p * (dp - __ldg(&d_val[size_t(bh) * T + gq]));
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t d = lane + uint32_t(c) * 32u;
                        if (d < D) {
                            dk_acc[c] = fmaf(ds, q[q_base_off + d], dk_acc[c]);
                            dv_acc[c] = fmaf(p, dO[do_base_off + d], dv_acc[c]);
                        }
                    }
                }
                const size_t out_base = ((size_t(b) * T + gk) * H + h) * D;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t d = lane + uint32_t(c) * 32u;
                    if (d < D) {
                        dK[out_base + d] = dk_acc[c];
                        dV[out_base + d] = dv_acc[c];
                    }
                }
            }
        }
        return;
    }

    const bool fuse_dq          = (gridDim.z == 1u);
    constexpr uint32_t kStride  = 68u;
    constexpr uint32_t kPStride = 40u;
    __shared__ alignas(16) float S0[32][kStride];  // 常驻 K[32][64]
    __shared__ alignas(16) float S1[32][kStride];  // 复用：先暂存 V，再加载 Q
    __shared__ alignas(16) float S2[32][kStride];  // 流式加载 dO[32][64]
    __shared__ alignas(16) float Ps[32][kPStride]; // 复用：先存 P[32_k][32_q]，再存 dS[32_k][32_q]
    __shared__ float lse_s[32];
    __shared__ float dval_s[32];

    const uint32_t row_base_w = warp_id * 4u;
    const uint32_t half_w     = lane >> 4;
    const uint32_t hlane      = lane & 15u;
    const uint32_t k_row0     = row_base_w + half_w * 2u;
    const uint32_t k_row1     = k_row0 + 1u;
    const uint32_t gk0        = block_tok + k_row0;
    const uint32_t gk1        = block_tok + k_row1;
    const uint32_t q_idx0     = hlane;
    const uint32_t q_idx1     = hlane + 16u;
    const uint32_t d_col      = hlane * 4u;

    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
        const uint32_t idx4 = tid + step * 256u;
        const uint32_t r = idx4 >> 4;
        const uint32_t c = (idx4 & 15u) * 4u;
        const uint32_t gk = block_tok + r;
        *reinterpret_cast<float4*>(&S0[r][c]) = (gk < T)
            ? fa_load_f4(k + (size_t(bh) * T + gk) * 64u + c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float4 v_reg0 = (gk0 < T) ? fa_load_f4(v + (size_t(bh) * T + gk0) * 64u + d_col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 v_reg1 = (gk1 < T) ? fa_load_f4(v + (size_t(bh) * T + gk1) * 64u + d_col) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    float4 dk0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dk1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t q_start = is_causal ? block_tok : 0u;

    for (uint32_t q_base = q_start; q_base < T; q_base += 32u) {
        // 1. 将常驻寄存器的 V 落入 S1，同时并发加载 dO -> S2 与 lse/d_val
        *reinterpret_cast<float4*>(&S1[k_row0][d_col]) = v_reg0;
        *reinterpret_cast<float4*>(&S1[k_row1][d_col]) = v_reg1;
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx4 = tid + step * 256u;
            const uint32_t r = idx4 >> 4;
            const uint32_t c = (idx4 & 15u) * 4u;
            const uint32_t gq = q_base + r;
            *reinterpret_cast<float4*>(&S2[r][c]) = (gq < T)
                ? fa_load_f4(dO + ((size_t(b) * T + gq) * H + h) * 64u + c)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (tid < 32u) {
            const uint32_t gq = q_base + tid;
            lse_s[tid]  = (gq < T) ? __ldg(&lse[size_t(bh) * T + gq]) : 0.0f;
            dval_s[tid] = (gq < T) ? __ldg(&d_val[size_t(bh) * T + gq]) : 0.0f;
        }
        __syncthreads();

        // 2. 零 Shuffle 计算 dP = V(S1) @ dO(S2)^T
        float dp00 = 0.0f, dp01 = 0.0f, dp10 = 0.0f, dp11 = 0.0f;
        {
            float4 vv0  = *reinterpret_cast<const float4*>(&S1[k_row0][0]);
            float4 vv1  = *reinterpret_cast<const float4*>(&S1[k_row1][0]);
            float4 dov0 = *reinterpret_cast<const float4*>(&S2[q_idx0][0]);
            float4 dov1 = *reinterpret_cast<const float4*>(&S2[q_idx1][0]);
            #pragma unroll
            for (uint32_t d = 0u; d < 64u; d += 4u) {
                float4 n_vv0, n_vv1, n_dov0, n_dov1;
                if (d + 4u < 64u) {
                    const uint32_t nd = d + 4u;
                    n_vv0  = *reinterpret_cast<const float4*>(&S1[k_row0][nd]);
                    n_vv1  = *reinterpret_cast<const float4*>(&S1[k_row1][nd]);
                    n_dov0 = *reinterpret_cast<const float4*>(&S2[q_idx0][nd]);
                    n_dov1 = *reinterpret_cast<const float4*>(&S2[q_idx1][nd]);
                }
                dp00 = fa_dot4(vv0, dov0, dp00);
                dp01 = fa_dot4(vv0, dov1, dp01);
                dp10 = fa_dot4(vv1, dov0, dp10);
                dp11 = fa_dot4(vv1, dov1, dp11);
                if (d + 4u < 64u) {
                    vv0 = n_vv0; vv1 = n_vv1; dov0 = n_dov0; dov1 = n_dov1;
                }
            }
        }
        __syncthreads();

        // 3. 复用 S1 加载 Q[32][64]
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx4 = tid + step * 256u;
            const uint32_t r = idx4 >> 4;
            const uint32_t c = (idx4 & 15u) * 4u;
            const uint32_t gq = q_base + r;
            *reinterpret_cast<float4*>(&S1[r][c]) = (gq < T)
                ? fa_load_f4(q + (size_t(bh) * T + gq) * 64u + c)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        // 4. 零 Shuffle 计算 S = K(S0) @ Q(S1)^T，单次生成 P 与 dS
        float sc00 = 0.0f, sc01 = 0.0f, sc10 = 0.0f, sc11 = 0.0f;
        {
            float4 kv0 = *reinterpret_cast<const float4*>(&S0[k_row0][0]);
            float4 kv1 = *reinterpret_cast<const float4*>(&S0[k_row1][0]);
            float4 qv0 = *reinterpret_cast<const float4*>(&S1[q_idx0][0]);
            float4 qv1 = *reinterpret_cast<const float4*>(&S1[q_idx1][0]);
            #pragma unroll
            for (uint32_t d = 0u; d < 64u; d += 4u) {
                float4 n_kv0, n_kv1, n_qv0, n_qv1;
                if (d + 4u < 64u) {
                    const uint32_t nd = d + 4u;
                    n_kv0 = *reinterpret_cast<const float4*>(&S0[k_row0][nd]);
                    n_kv1 = *reinterpret_cast<const float4*>(&S0[k_row1][nd]);
                    n_qv0 = *reinterpret_cast<const float4*>(&S1[q_idx0][nd]);
                    n_qv1 = *reinterpret_cast<const float4*>(&S1[q_idx1][nd]);
                }
                sc00 = fa_dot4(kv0, qv0, sc00);
                sc01 = fa_dot4(kv0, qv1, sc01);
                sc10 = fa_dot4(kv1, qv0, sc10);
                sc11 = fa_dot4(kv1, qv1, sc11);
                if (d + 4u < 64u) {
                    kv0 = n_kv0; kv1 = n_kv1; qv0 = n_qv0; qv1 = n_qv1;
                }
            }
        }

        const uint32_t gq_c0 = q_base + q_idx0;
        const uint32_t gq_c1 = q_base + q_idx1;
        const float lse0 = lse_s[q_idx0], dval0 = dval_s[q_idx0];
        const float lse1 = lse_s[q_idx1], dval1 = dval_s[q_idx1];

        const bool v00 = (gk0 < T) && (gq_c0 < T) && (!is_causal || gk0 <= gq_c0);
        const bool v01 = (gk0 < T) && (gq_c1 < T) && (!is_causal || gk0 <= gq_c1);
        const bool v10 = (gk1 < T) && (gq_c0 < T) && (!is_causal || gk1 <= gq_c0);
        const bool v11 = (gk1 < T) && (gq_c1 < T) && (!is_causal || gk1 <= gq_c1);

        const float p00 = v00 ? expf(sc00 * scale - lse0) : 0.0f;
        const float p01 = v01 ? expf(sc01 * scale - lse1) : 0.0f;
        const float p10 = v10 ? expf(sc10 * scale - lse0) : 0.0f;
        const float p11 = v11 ? expf(sc11 * scale - lse1) : 0.0f;

        const float ds00 = v00 ? (scale * p00 * (dp00 - dval0)) : 0.0f;
        const float ds01 = v01 ? (scale * p01 * (dp01 - dval1)) : 0.0f;
        const float ds10 = v10 ? (scale * p10 * (dp10 - dval0)) : 0.0f;
        const float ds11 = v11 ? (scale * p11 * (dp11 - dval1)) : 0.0f;

        // 5. 累加 dV += P @ dO(S2)
        Ps[k_row0][q_idx0] = p00;
        Ps[k_row0][q_idx1] = p01;
        Ps[k_row1][q_idx0] = p10;
        Ps[k_row1][q_idx1] = p11;
        __syncwarp();
        {
            float4 pa = *reinterpret_cast<const float4*>(&Ps[k_row0][0]);
            float4 pb = *reinterpret_cast<const float4*>(&Ps[k_row1][0]);
            float4 d0 = *reinterpret_cast<const float4*>(&S2[0][d_col]);
            float4 d1 = *reinterpret_cast<const float4*>(&S2[1][d_col]);
            #pragma unroll
            for (uint32_t qb = 0u; qb < 32u; qb += 4u) {
                const float4 d2 = *reinterpret_cast<const float4*>(&S2[qb + 2u][d_col]);
                const float4 d3 = *reinterpret_cast<const float4*>(&S2[qb + 3u][d_col]);

                dv0.x = fmaf(pa.x, d0.x, dv0.x); dv0.y = fmaf(pa.x, d0.y, dv0.y);
                dv0.z = fmaf(pa.x, d0.z, dv0.z); dv0.w = fmaf(pa.x, d0.w, dv0.w);
                dv1.x = fmaf(pb.x, d0.x, dv1.x); dv1.y = fmaf(pb.x, d0.y, dv1.y);
                dv1.z = fmaf(pb.x, d0.z, dv1.z); dv1.w = fmaf(pb.x, d0.w, dv1.w);

                dv0.x = fmaf(pa.y, d1.x, dv0.x); dv0.y = fmaf(pa.y, d1.y, dv0.y);
                dv0.z = fmaf(pa.y, d1.z, dv0.z); dv0.w = fmaf(pa.y, d1.w, dv0.w);
                dv1.x = fmaf(pb.y, d1.x, dv1.x); dv1.y = fmaf(pb.y, d1.y, dv1.y);
                dv1.z = fmaf(pb.y, d1.z, dv1.z); dv1.w = fmaf(pb.y, d1.w, dv1.w);

                const float paz = pa.z, paw = pa.w, pbz = pb.z, pbw = pb.w;
                if (qb + 4u < 32u) {
                    const uint32_t nqb = qb + 4u;
                    pa = *reinterpret_cast<const float4*>(&Ps[k_row0][nqb]);
                    pb = *reinterpret_cast<const float4*>(&Ps[k_row1][nqb]);
                    d0 = *reinterpret_cast<const float4*>(&S2[nqb + 0u][d_col]);
                    d1 = *reinterpret_cast<const float4*>(&S2[nqb + 1u][d_col]);
                }

                dv0.x = fmaf(paz, d2.x, dv0.x); dv0.y = fmaf(paz, d2.y, dv0.y);
                dv0.z = fmaf(paz, d2.z, dv0.z); dv0.w = fmaf(paz, d2.w, dv0.w);
                dv1.x = fmaf(pbz, d2.x, dv1.x); dv1.y = fmaf(pbz, d2.y, dv1.y);
                dv1.z = fmaf(pbz, d2.z, dv1.z); dv1.w = fmaf(pbz, d2.w, dv1.w);

                dv0.x = fmaf(paw, d3.x, dv0.x); dv0.y = fmaf(paw, d3.y, dv0.y);
                dv0.z = fmaf(paw, d3.z, dv0.z); dv0.w = fmaf(paw, d3.w, dv0.w);
                dv1.x = fmaf(pbw, d3.x, dv1.x); dv1.y = fmaf(pbw, d3.y, dv1.y);
                dv1.z = fmaf(pbw, d3.z, dv1.z); dv1.w = fmaf(pbw, d3.w, dv1.w);
            }
        }
        __syncwarp();

        // 6. 累加 dK += dS @ Q(S1)
        Ps[k_row0][q_idx0] = ds00;
        Ps[k_row0][q_idx1] = ds01;
        Ps[k_row1][q_idx0] = ds10;
        Ps[k_row1][q_idx1] = ds11;
        __syncwarp();
        {
            float4 dsa = *reinterpret_cast<const float4*>(&Ps[k_row0][0]);
            float4 dsb = *reinterpret_cast<const float4*>(&Ps[k_row1][0]);
            float4 q0  = *reinterpret_cast<const float4*>(&S1[0][d_col]);
            float4 q1  = *reinterpret_cast<const float4*>(&S1[1][d_col]);
            #pragma unroll
            for (uint32_t qb = 0u; qb < 32u; qb += 4u) {
                const float4 q2 = *reinterpret_cast<const float4*>(&S1[qb + 2u][d_col]);
                const float4 q3 = *reinterpret_cast<const float4*>(&S1[qb + 3u][d_col]);

                dk0.x = fmaf(dsa.x, q0.x, dk0.x); dk0.y = fmaf(dsa.x, q0.y, dk0.y);
                dk0.z = fmaf(dsa.x, q0.z, dk0.z); dk0.w = fmaf(dsa.x, q0.w, dk0.w);
                dk1.x = fmaf(dsb.x, q0.x, dk1.x); dk1.y = fmaf(dsb.x, q0.y, dk1.y);
                dk1.z = fmaf(dsb.x, q0.z, dk1.z); dk1.w = fmaf(dsb.x, q0.w, dk1.w);

                dk0.x = fmaf(dsa.y, q1.x, dk0.x); dk0.y = fmaf(dsa.y, q1.y, dk0.y);
                dk0.z = fmaf(dsa.y, q1.z, dk0.z); dk0.w = fmaf(dsa.y, q1.w, dk0.w);
                dk1.x = fmaf(dsb.y, q1.x, dk1.x); dk1.y = fmaf(dsb.y, q1.y, dk1.y);
                dk1.z = fmaf(dsb.y, q1.z, dk1.z); dk1.w = fmaf(dsb.y, q1.w, dk1.w);

                const float dsaz = dsa.z, dsaw = dsa.w, dsbz = dsb.z, dsbw = dsb.w;
                if (qb + 4u < 32u) {
                    const uint32_t nqb = qb + 4u;
                    dsa = *reinterpret_cast<const float4*>(&Ps[k_row0][nqb]);
                    dsb = *reinterpret_cast<const float4*>(&Ps[k_row1][nqb]);
                    q0  = *reinterpret_cast<const float4*>(&S1[nqb + 0u][d_col]);
                    q1  = *reinterpret_cast<const float4*>(&S1[nqb + 1u][d_col]);
                }

                dk0.x = fmaf(dsaz, q2.x, dk0.x); dk0.y = fmaf(dsaz, q2.y, dk0.y);
                dk0.z = fmaf(dsaz, q2.z, dk0.z); dk0.w = fmaf(dsaz, q2.w, dk0.w);
                dk1.x = fmaf(dsbz, q2.x, dk1.x); dk1.y = fmaf(dsbz, q2.y, dk1.y);
                dk1.z = fmaf(dsbz, q2.z, dk1.z); dk1.w = fmaf(dsbz, q2.w, dk1.w);

                dk0.x = fmaf(dsaw, q3.x, dk0.x); dk0.y = fmaf(dsaw, q3.y, dk0.y);
                dk0.z = fmaf(dsaw, q3.z, dk0.z); dk0.w = fmaf(dsaw, q3.w, dk0.w);
                dk1.x = fmaf(dsbw, q3.x, dk1.x); dk1.y = fmaf(dsbw, q3.y, dk1.y);
                dk1.z = fmaf(dsbw, q3.z, dk1.z); dk1.w = fmaf(dsbw, q3.w, dk1.w);
            }
        }

        // 7. 单趟融合：直接用片上 Ps 中的 dS 计算 dQ_tile = dS^T @ K(S0) 并合并原子累加
        if (fuse_dq) {
            __syncthreads();
            float4 dq0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dq1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dsa0 = Ps[0][k_row0], dsb0 = Ps[0][k_row1];
            float4 kv0 = *reinterpret_cast<const float4*>(&S0[0][d_col]);

            #pragma unroll
            for (uint32_t kk = 0u; kk < 32u; ++kk) {
                float n_dsa = 0.0f, n_dsb = 0.0f;
                float4 n_kv;
                if (kk + 1u < 32u) {
                    n_dsa = Ps[kk + 1u][k_row0];
                    n_dsb = Ps[kk + 1u][k_row1];
                    n_kv  = *reinterpret_cast<const float4*>(&S0[kk + 1u][d_col]);
                }
                dq0.x = fmaf(dsa0, kv0.x, dq0.x); dq0.y = fmaf(dsa0, kv0.y, dq0.y);
                dq0.z = fmaf(dsa0, kv0.z, dq0.z); dq0.w = fmaf(dsa0, kv0.w, dq0.w);
                dq1.x = fmaf(dsb0, kv0.x, dq1.x); dq1.y = fmaf(dsb0, kv0.y, dq1.y);
                dq1.z = fmaf(dsb0, kv0.z, dq1.z); dq1.w = fmaf(dsb0, kv0.w, dq1.w);
                if (kk + 1u < 32u) {
                    dsa0 = n_dsa; dsb0 = n_dsb; kv0 = n_kv;
                }
            }

            const uint32_t gq_out0 = q_base + k_row0;
            const uint32_t gq_out1 = q_base + k_row1;
            if (gq_out0 < T) {
                float* dst0 = dQ + ((size_t(b) * T + gq_out0) * H + h) * 64u + d_col;
                atomicAdd(dst0 + 0u, dq0.x); atomicAdd(dst0 + 1u, dq0.y);
                atomicAdd(dst0 + 2u, dq0.z); atomicAdd(dst0 + 3u, dq0.w);
            }
            if (gq_out1 < T) {
                float* dst1 = dQ + ((size_t(b) * T + gq_out1) * H + h) * 64u + d_col;
                atomicAdd(dst1 + 0u, dq1.x); atomicAdd(dst1 + 1u, dq1.y);
                atomicAdd(dst1 + 2u, dq1.z); atomicAdd(dst1 + 3u, dq1.w);
            }
        }
        __syncthreads();
    }

    if (gk0 < T) {
        const size_t off0 = ((size_t(b) * T + gk0) * H + h) * 64u + d_col;
        fa_store_f4(dK + off0, dk0);
        fa_store_f4(dV + off0, dv0);
    }
    if (gk1 < T) {
        const size_t off1 = ((size_t(b) * T + gk1) * H + h) * 64u + d_col;
        fa_store_f4(dK + off1, dk1);
        fa_store_f4(dV + off1, dv1);
    }
}

__device__ __forceinline__ float warp_allreduce_max(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

__global__ __launch_bounds__(1024, 1) void fused_linear_ce_logits_to_dlogits_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ row_loss,
    float* __restrict__ lse,
    const float* __restrict__ row_scale,
    uint32_t rows, uint32_t V, uint32_t row_base,
    uint32_t total_rows, uint32_t scale_bits,
    uint32_t need_grad, uint32_t ignore_index_bits,
    uint32_t z_loss_bits
) {
    const uint32_t r = blockIdx.x;
    if (r >= rows || V == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t bdim       = blockDim.x;
    const uint32_t num_warps  = bdim >> 5;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t global_row = row_base + r;
    float* row_ptr = logits + size_t(r) * V;

    const int32_t target = __ldg(&targets[global_row]);
    const int32_t ignore_idx = static_cast<int32_t>(ignore_index_bits);
    const bool valid = (target != ignore_idx) && (target >= 0) && (static_cast<uint32_t>(target) < V);
    const bool vec4 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    const bool do_grad = (need_grad & 1u) != 0u;
    const bool out_fp16 = (need_grad & 2u) != 0u;
    const bool out_bf16 = (need_grad & 4u) != 0u;

    const bool compact_u16 = (need_grad & 8u) != 0u;
    const float z_loss = __uint_as_float(z_loss_bits);
    const uint32_t dl_ld = (V + 7u) & ~7u;
    uint16_t* const out_u16_row = compact_u16
        ? (reinterpret_cast<uint16_t*>(logits) - size_t(rows) * dl_ld + size_t(r) * dl_ld)
        : reinterpret_cast<uint16_t*>(row_ptr);

    if (!valid) {
        if (tid == 0u) {
            row_loss[global_row] = 0.0f;
            if (lse) lse[global_row] = 0.0f;
        }
        if (do_grad) {
            if (out_fp16 || out_bf16) {
                for (uint32_t c = tid; c < V; c += bdim) out_u16_row[c] = 0u;
            } else if (vec4) {
                uint32_t v4 = V >> 2;
                float4* row4 = reinterpret_cast<float4*>(row_ptr);
                const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t i = tid; i < v4; i += bdim) row4[i] = zero4;
                for (uint32_t c = (v4 << 2) + tid; c < V; c += bdim) row_ptr[c] = 0.0f;
            } else {
                for (uint32_t c = tid; c < V; c += bdim) row_ptr[c] = 0.0f;
            }
        }
        return;
    }

    constexpr uint32_t kRegChunks = 8u;
    const uint32_t v4             = V >> 2;
    const uint32_t total_chunks   = (v4 + bdim - 1u) / bdim;
    const uint32_t c_rem          = (v4 << 2) + tid;
    const bool single_pass        = vec4 && (total_chunks <= kRegChunks);
    float4 rv[kRegChunks];
    float vc_rem = 0.0f;

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    if (single_pass) {
        const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t i = k * bdim + tid;
            if (i < v4) {
                const float4 v = __ldg(&row4[i]);
                rv[k] = v;
                local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
        }
        if (c_rem < V) {
            vc_rem = __ldg(&row_ptr[c_rem]);
            local_max = fmaxf(local_max, vc_rem);
        }
    } else {
        auto update_online = [&](float x) {
            if (x > local_max) {
                local_sum = local_sum * expf(local_max - x) + 1.0f;
                local_max = x;
            } else if (isfinite(x)) {
                local_sum += expf(x - local_max);
            }
        };
        if (vec4) {
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            #pragma unroll
            for (uint32_t k = 0u; k < kRegChunks; ++k) {
                const uint32_t i = k * bdim + tid;
                if (i < v4) {
                    const float4 v = __ldg(&row4[i]);
                    rv[k] = v;
                    update_online(v.x); update_online(v.y);
                    update_online(v.z); update_online(v.w);
                }
            }
            for (uint32_t i = kRegChunks * bdim + tid; i < v4; i += bdim) {
                const float4 v = __ldg(&row4[i]);
                update_online(v.x); update_online(v.y);
                update_online(v.z); update_online(v.w);
            }
            if (c_rem < V) {
                vc_rem = __ldg(&row_ptr[c_rem]);
                update_online(vc_rem);
            }
        } else {
            for (uint32_t c = tid; c < V; c += bdim) update_online(row_ptr[c]);
        }
    }

    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    __shared__ float smem_stats[4];

    float warp_max = warp_allreduce_max(local_max);
    if (lane == 0u) smem_max[warp_id] = warp_max;
    __syncthreads();

    if (warp_id == 0u) {
        float bmax = (lane < num_warps) ? smem_max[lane] : -INFINITY;
        bmax = warp_allreduce_max(bmax);
        if (lane == 0u) smem_stats[0] = bmax;
    }
    __syncthreads();

    const float row_max = smem_stats[0];
    float adj_sum;
    if (single_pass) {
        const bool row_fin = isfinite(row_max);
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t i = k * bdim + tid;
            if (i < v4) {
                if (row_fin) {
                    rv[k].x = expf(rv[k].x - row_max);
                    rv[k].y = expf(rv[k].y - row_max);
                    rv[k].z = expf(rv[k].z - row_max);
                    rv[k].w = expf(rv[k].w - row_max);
                    local_sum += (rv[k].x + rv[k].y) + (rv[k].z + rv[k].w);
                } else {
                    rv[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        if (c_rem < V) {
            vc_rem = row_fin ? expf(vc_rem - row_max) : 0.0f;
            local_sum += vc_rem;
        }
        adj_sum = local_sum;
    } else {
        adj_sum = (local_sum > 0.0f) ? (local_sum * expf(local_max - row_max)) : 0.0f;
    }
    float warp_sum = warp_allreduce_sum(adj_sum);
    if (lane == 0u) smem_sum[warp_id] = warp_sum;
    __syncthreads();

    if (warp_id == 0u) {
        float bsum = (lane < num_warps) ? smem_sum[lane] : 0.0f;
        bsum = warp_allreduce_sum(bsum);
        if (lane == 0u) {
            float lse_val = row_max + logf(bsum);
            float ce = (lse_val - row_ptr[target]) + z_loss * lse_val * lse_val;
            float host_scale = __uint_as_float(scale_bits);
            if (row_scale) {
                float rs = __ldg(&row_scale[global_row]);
                row_loss[global_row] = ce * rs * float(total_rows);
                smem_stats[2] = host_scale * rs;
                smem_stats[3] = rs * float(total_rows) * 16384.0f;
            } else {
                row_loss[global_row] = ce;
                smem_stats[2] = host_scale;
                smem_stats[3] = 16384.0f;
            }
            if (lse) lse[global_row] = lse_val;
            smem_stats[1] = (1.0f + 2.0f * z_loss * lse_val) / bsum;
        }
    }
    if (!do_grad) return;
    __syncthreads();

    const float inv_sum     = smem_stats[1];
    const float d_scale     = smem_stats[2];
    const uint32_t u_target = static_cast<uint32_t>(target);
    const uint32_t tgt_i4   = u_target >> 2;
    const uint32_t tgt_ln4  = u_target & 3u;

    auto sub_target4 = [&](uint32_t i, float4& p) {
        if (i == tgt_i4) {
            if (tgt_ln4 == 0u) p.x -= 1.0f;
            else if (tgt_ln4 == 1u) p.y -= 1.0f;
            else if (tgt_ln4 == 2u) p.z -= 1.0f;
            else p.w -= 1.0f;
        }
    };
    auto grad4_from_reg = [&](uint32_t i, const float4& v) -> float4 {
        float4 p = single_pass
            ? make_float4(v.x * inv_sum, v.y * inv_sum, v.z * inv_sum, v.w * inv_sum)
            : make_float4(expf(v.x - row_max) * inv_sum, expf(v.y - row_max) * inv_sum,
                          expf(v.z - row_max) * inv_sum, expf(v.w - row_max) * inv_sum);
        sub_target4(i, p);
        return p;
    };
    auto grad4_from_mem = [&](uint32_t i, const float4& v) -> float4 {
        float4 p = make_float4(expf(v.x - row_max) * inv_sum, expf(v.y - row_max) * inv_sum,
                               expf(v.z - row_max) * inv_sum, expf(v.w - row_max) * inv_sum);
        sub_target4(i, p);
        return p;
    };

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (out_fp16) {
        __half* out_h     = reinterpret_cast<__half*>(out_u16_row);
        const float q_mul = smem_stats[3];
        auto pack_h4_sat = [&](const float4& p) -> uint2 {
            const float4 c = make_float4(
                fminf(fmaxf(p.x * q_mul, -65504.0f), 65504.0f),
                fminf(fmaxf(p.y * q_mul, -65504.0f), 65504.0f),
                fminf(fmaxf(p.z * q_mul, -65504.0f), 65504.0f),
                fminf(fmaxf(p.w * q_mul, -65504.0f), 65504.0f));
            return tc_pack_half4(c, 1.0f);
        };
        if (vec4 && ((reinterpret_cast<uintptr_t>(out_h) & 7u) == 0u)) {
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            uint2* out_u2      = reinterpret_cast<uint2*>(out_h);
            #pragma unroll
            for (uint32_t k = 0u; k < kRegChunks; ++k) {
                const uint32_t i = k * bdim + tid;
                if (i < v4) out_u2[i] = pack_h4_sat(grad4_from_reg(i, rv[k]));
            }
            if (!single_pass) {
                if (compact_u16) {
                    for (uint32_t k = kRegChunks; k < total_chunks; ++k) {
                        const uint32_t i = k * bdim + tid;
                        if (i < v4) out_u2[i] = pack_h4_sat(grad4_from_mem(i, row4[i]));
                    }
                } else {
                    for (uint32_t ep = kRegChunks; ep < total_chunks; ep <<= 1) {
                        const uint32_t ep_end = min(total_chunks, ep << 1);
                        for (uint32_t k = ep; k < ep_end; ++k) {
                            const uint32_t i = k * bdim + tid;
                            if (i < v4) out_u2[i] = pack_h4_sat(grad4_from_mem(i, row4[i]));
                        }
                        if (ep_end < total_chunks) __syncthreads();
                    }
                    if ((V & 3u) != 0u) __syncthreads();
                }
            }
            if (c_rem < V) {
                float p = (single_pass ? vc_rem : expf(vc_rem - row_max)) * inv_sum;
                if (c_rem == u_target) p -= 1.0f;
                out_h[c_rem] = __float2half_rn(fminf(fmaxf(p * q_mul, -65504.0f), 65504.0f));
            }
        } else {
            for (uint32_t base_c = 0u; base_c < V; base_c += bdim) {
                const uint32_t c = base_c + tid;
                const float vc = (c < V) ? row_ptr[c] : 0.0f;
                if (!compact_u16) __syncthreads();
                if (c < V) {
                    float p = expf(vc - row_max) * inv_sum;
                    if (c == u_target) p -= 1.0f;
                    out_h[c] = __float2half_rn(fminf(fmaxf(p * q_mul, -65504.0f), 65504.0f));
                }
            }
        }
        return;
    }
#endif

    if (out_bf16) {
        uint16_t* out_b = out_u16_row;
        if (vec4 && ((reinterpret_cast<uintptr_t>(out_b) & 7u) == 0u)) {
            const float4* row4 = reinterpret_cast<const float4*>(row_ptr);
            uint2* out_u2      = reinterpret_cast<uint2*>(out_b);
            #pragma unroll
            for (uint32_t k = 0u; k < kRegChunks; ++k) {
                const uint32_t i = k * bdim + tid;
                if (i < v4) out_u2[i] = pack_bf16x4(grad4_from_reg(i, rv[k]), d_scale);
            }
            if (!single_pass) {
                if (compact_u16) {
                    for (uint32_t k = kRegChunks; k < total_chunks; ++k) {
                        const uint32_t i = k * bdim + tid;
                        if (i < v4) out_u2[i] = pack_bf16x4(grad4_from_mem(i, row4[i]), d_scale);
                    }
                } else {
                    for (uint32_t ep = kRegChunks; ep < total_chunks; ep <<= 1) {
                        const uint32_t ep_end = min(total_chunks, ep << 1);
                        for (uint32_t k = ep; k < ep_end; ++k) {
                            const uint32_t i = k * bdim + tid;
                            if (i < v4) out_u2[i] = pack_bf16x4(grad4_from_mem(i, row4[i]), d_scale);
                        }
                        if (ep_end < total_chunks) __syncthreads();
                    }
                    if ((V & 3u) != 0u) __syncthreads();
                }
            }
            if (c_rem < V) {
                float p = (single_pass ? vc_rem : expf(vc_rem - row_max)) * inv_sum;
                if (c_rem == u_target) p -= 1.0f;
                out_b[c_rem] = float_to_bf16_rne(p * d_scale);
            }
        } else {
            for (uint32_t base_c = 0u; base_c < V; base_c += bdim) {
                const uint32_t c = base_c + tid;
                const float vc = (c < V) ? row_ptr[c] : 0.0f;
                if (!compact_u16) __syncthreads();
                if (c < V) {
                    float p = expf(vc - row_max) * inv_sum;
                    if (c == u_target) p -= 1.0f;
                    out_b[c] = float_to_bf16_rne(p * d_scale);
                }
            }
        }
        return;
    }

    if (vec4) {
        float4* row4 = reinterpret_cast<float4*>(row_ptr);
        if (!single_pass) {
            for (uint32_t k = total_chunks; k > kRegChunks; ) {
                --k;
                const uint32_t i = k * bdim + tid;
                if (i < v4) {
                    const float4 p = grad4_from_mem(i, row4[i]);
                    row4[i] = make_float4(p.x * d_scale, p.y * d_scale, p.z * d_scale, p.w * d_scale);
                }
            }
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t i = k * bdim + tid;
            if (i < v4) {
                const float4 p = grad4_from_reg(i, rv[k]);
                row4[i] = make_float4(p.x * d_scale, p.y * d_scale, p.z * d_scale, p.w * d_scale);
            }
        }
        if (c_rem < V) {
            float p = (single_pass ? vc_rem : expf(vc_rem - row_max)) * inv_sum;
            if (c_rem == u_target) p -= 1.0f;
            row_ptr[c_rem] = p * d_scale;
        }
    } else {
        for (uint32_t c = tid; c < V; c += bdim) {
            float p = expf(row_ptr[c] - row_max) * inv_sum;
            if (c == u_target) p -= 1.0f;
            row_ptr[c] = p * d_scale;
        }
    }
}

__global__ void fused_linear_ce_reduce_kernel(
    const float* __restrict__ row_loss,
    float* __restrict__ out_loss,
    uint32_t N
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    float sum = 0.0f;
    for (uint32_t i = tid; i < N; i += 256u) {
        sum += row_loss[i];
    }

    __shared__ float smem[8];
    sum = warp_allreduce_sum(sum);
    if (lane == 0u) smem[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0u) {
        float total = (lane < 8u) ? smem[lane] : 0.0f;
        total = warp_allreduce_sum(total);
        if (lane == 0u) {
            out_loss[0] = (N > 0u) ? (total / float(N)) : 0.0f;
        }
    }
}

__global__ void ce_tile_logits_to_dlogits_kernel(
    float* __restrict__ logits_tile,
    const float* __restrict__ lse,
    const int32_t* __restrict__ targets,
    const float* __restrict__ row_scale,
    uint32_t rows, uint32_t cols, uint32_t vocab_base,
    uint32_t V, uint32_t row_base, uint32_t scale_bits, uint32_t ignore_index_bits,
    uint32_t z_loss_bits
) {
    const bool out_bf16 = (rows >> 31) != 0u;
    const float z_loss = __uint_as_float(z_loss_bits);
    rows &= 0x7fffffffu;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols;
    if (idx >= total) return;

    uint16_t* out_b = out_bf16 ? reinterpret_cast<uint16_t*>(logits_tile + total) : nullptr;
    uint32_t r = idx / cols;
    uint32_t c = idx - r * cols;
    uint32_t global_row = row_base + r;
    int32_t target = __ldg(&targets[global_row]);
    int32_t ignore_idx = static_cast<int32_t>(ignore_index_bits);
    if (target == ignore_idx || target < 0 || static_cast<uint32_t>(target) >= V) {
        if (out_bf16) out_b[idx] = 0u;
        else logits_tile[idx] = 0.0f;
        return;
    }

    float d_scale = __uint_as_float(scale_bits);
    if (row_scale) d_scale *= __ldg(&row_scale[global_row]);
    float lse_val = __ldg(&lse[global_row]);
    float p = (1.0f + 2.0f * z_loss * lse_val) * expf(logits_tile[idx] - lse_val);
    if (vocab_base + c == static_cast<uint32_t>(target)) p -= 1.0f;
    if (out_bf16) out_b[idx] = float_to_bf16_rne(p * d_scale);
    else logits_tile[idx] = p * d_scale;
}

__global__ void fp32_to_bf16_accum_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t count, uint32_t accumulate
) {
    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        const uint32_t n4  = count >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint2* dst2        = reinterpret_cast<uint2*>(dst);
        for (uint32_t i = gid; i < n4; i += stride) {
            float4 v = __ldg(&src4[i]);
            if (accumulate) {
                const uint2 p = dst2[i];
                v.x += bf16_to_float(uint16_t(p.x & 0xffffu));
                v.y += bf16_to_float(uint16_t(p.x >> 16));
                v.z += bf16_to_float(uint16_t(p.y & 0xffffu));
                v.w += bf16_to_float(uint16_t(p.y >> 16));
            }
            dst2[i] = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
        }
        for (uint32_t id = (n4 << 2) + gid; id < count; id += stride) {
            float val = __ldg(&src[id]);
            if (accumulate) val += bf16_to_float(dst[id]);
            dst[id] = float_to_bf16_rne(val);
        }
        return;
    }
    for (uint32_t id = gid; id < count; id += stride) {
        float val = __ldg(&src[id]);
        if (accumulate) val += bf16_to_float(dst[id]);
        dst[id] = float_to_bf16_rne(val);
    }
}

__global__ void splitk_reduce_accum_kernel(
    const float* __restrict__ partials,
    void* __restrict__ dst,
    uint32_t count, uint32_t splits, uint32_t accumulate, uint32_t out_bf16,
    uint32_t row_cols, uint32_t row_stride
) {
    const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uintptr_t d_ptr = reinterpret_cast<uintptr_t>(dst);
    const bool vec4_ok    = ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) && ((count & 3u) == 0u)
                            && (out_bf16 ? ((d_ptr & 7u) == 0u) : ((d_ptr & 15u) == 0u))
                            && (row_stride == 0u || (((row_cols & 3u) == 0u) && ((row_stride & 3u) == 0u)));
    if (vec4_ok) {
        const uint32_t n4       = count >> 2;
        const float4* part4     = reinterpret_cast<const float4*>(partials);
        const uint32_t cols4    = row_cols >> 2;
        const uint32_t rstride4 = row_stride >> 2;
        for (uint32_t i = gid; i < n4; i += stride) {
            size_t base4, step4;
            if (rstride4 == 0u) {
                base4 = size_t(i);
                step4 = size_t(n4);
            } else {
                const uint32_t r  = i / cols4;
                const uint32_t c4 = i - r * cols4;
                base4 = size_t(r) * size_t(rstride4) + size_t(c4);
                step4 = size_t(cols4);
            }
            float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0u; s < splits; ++s) {
                const float4 p = __ldg(&part4[base4 + size_t(s) * step4]);
                sum4.x += p.x; sum4.y += p.y; sum4.z += p.z; sum4.w += p.w;
            }
            if (out_bf16) {
                uint2* out2 = static_cast<uint2*>(dst);
                if (accumulate) {
                    const uint2 p = out2[i];
                    sum4.x += bf16_to_float(uint16_t(p.x & 0xffffu));
                    sum4.y += bf16_to_float(uint16_t(p.x >> 16));
                    sum4.z += bf16_to_float(uint16_t(p.y & 0xffffu));
                    sum4.w += bf16_to_float(uint16_t(p.y >> 16));
                }
                out2[i] = make_uint2(pack_bf16x2(sum4.x, sum4.y), pack_bf16x2(sum4.z, sum4.w));
            } else {
                float4* out4 = static_cast<float4*>(dst);
                if (accumulate) {
                    const float4 p = out4[i];
                    sum4.x += p.x; sum4.y += p.y; sum4.z += p.z; sum4.w += p.w;
                }
                out4[i] = sum4;
            }
        }
        return;
    }

    for (uint32_t id = gid; id < count; id += stride) {
        size_t base, step;
        if (row_stride == 0u) {
            base = size_t(id);
            step = size_t(count);
        } else {
            const uint32_t r = id / row_cols;
            const uint32_t c = id - r * row_cols;
            base = size_t(r) * size_t(row_stride) + size_t(c);
            step = size_t(row_cols);
        }
        float sum = 0.0f;
        for (uint32_t s = 0u; s < splits; ++s) {
            sum += __ldg(&partials[base + size_t(s) * step]);
        }
        if (out_bf16) {
            uint16_t* out = static_cast<uint16_t*>(dst);
            if (accumulate) sum += bf16_to_float(out[id]);
            out[id] = float_to_bf16_rne(sum);
        } else {
            float* out = static_cast<float*>(dst);
            out[id] = accumulate ? (out[id] + sum) : sum;
        }
    }
}

__global__ void grad_norm_sq_kernel(
    const void* g,
    float* __restrict__ partial,
    uint32_t numel, uint32_t grad_bf16
) {
    if (grad_bf16 == 2u) {
        const float* gf = static_cast<const float*>(g);
        double dval = 0.0;
        for (size_t c = threadIdx.x; c < numel; c += 256u) dval += static_cast<double>(gf[c]);
        __shared__ double dsmem[256];
        dsmem[threadIdx.x] = dval;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (threadIdx.x < s) dsmem[threadIdx.x] += dsmem[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0u) partial[0] = static_cast<float>(dsmem[0]);
        return;
    }
    const size_t gid      = size_t(blockIdx.x) * 256u + threadIdx.x;
    const size_t stride   = size_t(gridDim.x) * 256u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;

    float val = 0.0f;
    if (grad_bf16) {
        const uint16_t* gb = static_cast<const uint16_t*>(g);
        if ((reinterpret_cast<uintptr_t>(gb) & 7u) == 0u) {
            const size_t n4  = numel >> 2;
            const uint2* gb2 = reinterpret_cast<const uint2*>(gb);
            for (size_t i = gid; i < n4; i += stride) {
                const uint2 u = __ldg(&gb2[i]);
                const float x0 = bf16_to_float(uint16_t(u.x & 0xffffu));
                const float x1 = bf16_to_float(uint16_t(u.x >> 16));
                const float x2 = bf16_to_float(uint16_t(u.y & 0xffffu));
                const float x3 = bf16_to_float(uint16_t(u.y >> 16));
                val = fmaf(x0, x0, val); val = fmaf(x1, x1, val);
                val = fmaf(x2, x2, val); val = fmaf(x3, x3, val);
            }
            for (size_t c = (n4 << 2) + gid; c < numel; c += stride) {
                const float x = bf16_to_float(__ldg(&gb[c]));
                val = fmaf(x, x, val);
            }
        } else {
            for (size_t c = gid; c < numel; c += stride) {
                const float x = bf16_to_float(__ldg(&gb[c]));
                val = fmaf(x, x, val);
            }
        }
    } else {
        const float* gf = static_cast<const float*>(g);
        if ((reinterpret_cast<uintptr_t>(gf) & 15u) == 0u) {
            const size_t n4   = numel >> 2;
            const float4* gf4 = reinterpret_cast<const float4*>(gf);
            for (size_t i = gid; i < n4; i += stride) {
                const float4 v = __ldg(&gf4[i]);
                val = fmaf(v.x, v.x, val); val = fmaf(v.y, v.y, val);
                val = fmaf(v.z, v.z, val); val = fmaf(v.w, v.w, val);
            }
            for (size_t c = (n4 << 2) + gid; c < numel; c += stride) {
                const float x = __ldg(&gf[c]);
                val = fmaf(x, x, val);
            }
        } else {
            for (size_t c = gid; c < numel; c += stride) {
                const float x = __ldg(&gf[c]);
                val = fmaf(x, x, val);
            }
        }
    }

    __shared__ float smem[8];
    val = warp_allreduce_sum(val);
    if (lane == 0u) smem[warp_id] = val;
    __syncthreads();

    if (warp_id == 0u) {
        float total = (lane < 8u) ? smem[lane] : 0.0f;
        total = warp_allreduce_sum(total);
        if (lane == 0u) partial[blockIdx.x] = total;
    }
}

__global__ void adamw_step_kernel(
    float* __restrict__ p,
    const void* g,
    float* __restrict__ m,
    float* __restrict__ v,
    uint32_t decay_bits, uint32_t update_lr_bits,
    uint32_t b1_bits, uint32_t b2_bits, uint32_t eps_bits,
    uint32_t numel, uint32_t decay_numel,
    uint32_t grad_scale_bits, uint32_t inv_sqrt_bc2_bits,
    uint32_t grad_bf16, uint32_t vec4
) {
    const size_t base = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4u;
    if (base >= numel) return;

    const bool p_bf16 = (grad_bf16 & 2u) != 0u;
    grad_bf16 &= 1u;
    const uint32_t sr_seed = vec4 >> 1;
    vec4 &= 1u;

    const float decay = __uint_as_float(decay_bits);
    const float update_lr = __uint_as_float(update_lr_bits);
    const float one_minus_b1 = 1.0f - __uint_as_float(b1_bits);
    const float one_minus_b2 = 1.0f - __uint_as_float(b2_bits);
    const float eps = __uint_as_float(eps_bits);
    const float grad_scale = __uint_as_float(grad_scale_bits);
    const float inv_sqrt_bc2 = __uint_as_float(inv_sqrt_bc2_bits);

    if (vec4 && base + 4u <= numel) {
        const size_t idx4 = base >> 2;
        float4 pv = p_bf16
            ? unpack_bf16x4(reinterpret_cast<const uint2*>(p)[idx4])
            : reinterpret_cast<const float4*>(p)[idx4];
        float4 mv = reinterpret_cast<const float4*>(m)[idx4];
        float4 vv = reinterpret_cast<const float4*>(v)[idx4];
        float gv[4];
        if (grad_bf16) {
            uint2 gb = reinterpret_cast<const uint2*>(g)[idx4];
            gv[0] = bf16_to_float(uint16_t(gb.x & 0xffffu)) * grad_scale;
            gv[1] = bf16_to_float(uint16_t(gb.x >> 16)) * grad_scale;
            gv[2] = bf16_to_float(uint16_t(gb.y & 0xffffu)) * grad_scale;
            gv[3] = bf16_to_float(uint16_t(gb.y >> 16)) * grad_scale;
        } else {
            float4 gf = reinterpret_cast<const float4*>(g)[idx4];
            gv[0] = gf.x * grad_scale;
            gv[1] = gf.y * grad_scale;
            gv[2] = gf.z * grad_scale;
            gv[3] = gf.w * grad_scale;
        }

        float pa[4] = {pv.x, pv.y, pv.z, pv.w};
        float ma[4] = {mv.x, mv.y, mv.z, mv.w};
        float va[4] = {vv.x, vv.y, vv.z, vv.w};
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (base + k < decay_numel) pa[k] *= decay;
            ma[k] = fmaf(gv[k] - ma[k], one_minus_b1, ma[k]);
            va[k] = fmaf(gv[k] * gv[k] - va[k], one_minus_b2, va[k]);
            float denom = sqrtf(fmaxf(va[k], 0.0f)) * inv_sqrt_bc2 + eps;
            pa[k] -= update_lr * (ma[k] / denom);
        }
        if (p_bf16) {
            reinterpret_cast<uint2*>(p)[idx4] = make_uint2(
                uint32_t(float_to_bf16_sr(pa[0], sr_seed, base + 0u)) | (uint32_t(float_to_bf16_sr(pa[1], sr_seed, base + 1u)) << 16),
                uint32_t(float_to_bf16_sr(pa[2], sr_seed, base + 2u)) | (uint32_t(float_to_bf16_sr(pa[3], sr_seed, base + 3u)) << 16));
        } else {
            reinterpret_cast<float4*>(p)[idx4] = make_float4(pa[0], pa[1], pa[2], pa[3]);
        }
        reinterpret_cast<float4*>(m)[idx4] = make_float4(ma[0], ma[1], ma[2], ma[3]);
        reinterpret_cast<float4*>(v)[idx4] = make_float4(va[0], va[1], va[2], va[3]);
        return;
    }

    const size_t limit = (base + 4u < numel) ? (base + 4u) : size_t(numel);
    for (size_t i = base; i < limit; ++i) {
        float p_val = p_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(p)[i]) : p[i];
        float m_val = m[i];
        float v_val = v[i];
        float g_val = (grad_bf16
            ? bf16_to_float(static_cast<const uint16_t*>(g)[i])
            : static_cast<const float*>(g)[i]) * grad_scale;

        if (i < decay_numel) p_val *= decay;
        m_val = fmaf(g_val - m_val, one_minus_b1, m_val);
        v_val = fmaf(g_val * g_val - v_val, one_minus_b2, v_val);
        float denom = sqrtf(fmaxf(v_val, 0.0f)) * inv_sqrt_bc2 + eps;
        float p_new = p_val - update_lr * (m_val / denom);
        if (p_bf16) reinterpret_cast<uint16_t*>(p)[i] = float_to_bf16_sr(p_new, sr_seed, i);
        else p[i] = p_new;
        m[i] = m_val;
        v[i] = v_val;
    }
}

__global__ void adamw8bit_step_kernel(
    float* __restrict__ p,
    const void* g,
    uint8_t* __restrict__ qm,
    uint8_t* __restrict__ qv,
    float* __restrict__ absmax_m,
    float* __restrict__ absmax_v,
    const float* __restrict__ qmap_m,
    const float* __restrict__ qmap_v,
    uint32_t decay_bits, uint32_t lr_bc1_bits,
    uint32_t b1_bits, uint32_t b2_bits, uint32_t eps_bits,
    uint32_t numel, uint32_t decay_numel, uint32_t first_step,
    uint32_t inv_sqrt_bc2_bits, uint32_t grad_bf16, uint32_t grad_scale_bits
) {
    const uint32_t block = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t i = size_t(block) * 256u + tid;
    const bool valid = i < numel;

    __shared__ float s_qmap_m[256];
    __shared__ float s_qmap_v[256];
    __shared__ float smem_m[8];
    __shared__ float smem_v[8];
    __shared__ float s_scales[2];

    s_qmap_m[tid] = __ldg(&qmap_m[tid]);
    s_qmap_v[tid] = __ldg(&qmap_v[tid]);
    __syncthreads();

    float m = 0.0f;
    float v = 0.0f;
    if (valid && !first_step) {
        m = absmax_m[block] * s_qmap_m[qm[i]];
        v = absmax_v[block] * s_qmap_v[qv[i]];
    }

    if (valid) {
        const float decay = __uint_as_float(decay_bits);
        const float lr_bc1 = __uint_as_float(lr_bc1_bits);
        const float one_minus_b1 = 1.0f - __uint_as_float(b1_bits);
        const float one_minus_b2 = 1.0f - __uint_as_float(b2_bits);
        const float eps = __uint_as_float(eps_bits);
        const float inv_sqrt_bc2 = __uint_as_float(inv_sqrt_bc2_bits);
        const float grad_scale = __uint_as_float(grad_scale_bits);

        const bool p_bf16 = (grad_bf16 & 2u) != 0u;
        const uint32_t sr_seed = grad_bf16 >> 2;
        float p_val = p_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(p)[i]) : p[i];
        float g_val = ((grad_bf16 & 1u)
            ? bf16_to_float(static_cast<const uint16_t*>(g)[i])
            : static_cast<const float*>(g)[i]) * grad_scale;

        if (i < decay_numel) p_val *= decay;
        m = fmaf(g_val - m, one_minus_b1, m);
        v = fmaf(g_val * g_val - v, one_minus_b2, v);
        float denom = sqrtf(fmaxf(v, 0.0f)) * inv_sqrt_bc2 + eps;
        float p_new = p_val - lr_bc1 * (m / denom);
        if (p_bf16) reinterpret_cast<uint16_t*>(p)[i] = float_to_bf16_sr(p_new, sr_seed, i);
        else p[i] = p_new;
    }

    float wmax_m = warp_allreduce_max(valid ? fabsf(m) : 0.0f);
    float wmax_v = warp_allreduce_max(valid ? fmaxf(v, 0.0f) : 0.0f);
    if (lane == 0u) {
        smem_m[warp_id] = wmax_m;
        smem_v[warp_id] = wmax_v;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float bmax_m = warp_allreduce_max((lane < 8u) ? smem_m[lane] : 0.0f);
        float bmax_v = warp_allreduce_max((lane < 8u) ? smem_v[lane] : 0.0f);
        if (lane == 0u) {
            float scale_m = fmaxf(bmax_m, 1.0e-30f);
            float scale_v = fmaxf(bmax_v, 1.0e-30f);
            absmax_m[block] = scale_m;
            absmax_v[block] = scale_v;
            s_scales[0] = scale_m;
            s_scales[1] = scale_v;
        }
    }
    __syncthreads();

    if (!valid) return;

    const float m_norm = fminf(fmaxf(m / s_scales[0], -1.0f), 1.0f);
    const float v_norm = fminf(fmaxf(fmaxf(v, 0.0f) / s_scales[1], 0.0f), 1.0f);

    uint32_t lo_m = 0u, hi_m = 255u;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        uint32_t mid = (lo_m + hi_m) >> 1;
        if (s_qmap_m[mid] < m_norm) lo_m = mid + 1u;
        else hi_m = mid;
    }
    uint32_t up_m = lo_m < 255u ? lo_m : 255u;
    uint32_t dn_m = up_m > 0u ? (up_m - 1u) : 0u;
    qm[i] = static_cast<uint8_t>(
        fabsf(s_qmap_m[up_m] - m_norm) < fabsf(s_qmap_m[dn_m] - m_norm) ? up_m : dn_m
    );

    uint32_t lo_v = 0u, hi_v = 255u;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        uint32_t mid = (lo_v + hi_v) >> 1;
        if (s_qmap_v[mid] < v_norm) lo_v = mid + 1u;
        else hi_v = mid;
    }
    uint32_t up_v = lo_v < 255u ? lo_v : 255u;
    uint32_t dn_v = up_v > 0u ? (up_v - 1u) : 0u;
    qv[i] = static_cast<uint8_t>(
        fabsf(s_qmap_v[up_v] - v_norm) < fabsf(s_qmap_v[dn_v] - v_norm) ? up_v : dn_v
    );
}

__global__ void mini_update_v_kernel(
    const void* g,
    float* __restrict__ v,
    uint32_t b2_bits, uint32_t grad_scale_bits,
    uint32_t numel, uint32_t block_elems,
    uint32_t cols, uint32_t head_cols,
    uint32_t first_step, uint32_t grad_bf16
) {
    const float one_minus_b2 = 1.0f - __uint_as_float(b2_bits);
    const float grad_scale = __uint_as_float(grad_scale_bits);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    // 1. 1D 向量快速路径 (block_elems == 1, head_cols == 0)：单线程单元素合并读写
    if (head_cols == 0u && block_elems == 1u) {
        size_t idx = size_t(blockIdx.x) * 256u + tid;
        if (idx >= numel) return;
        float g_val = (grad_bf16
            ? bf16_to_float(static_cast<const uint16_t*>(g)[idx])
            : static_cast<const float*>(g)[idx]) * grad_scale;
        float old_v = first_step ? 0.0f : v[idx];
        v[idx] = fmaf(g_val * g_val - old_v, one_minus_b2, old_v);
        return;
    }

    __shared__ float smem[8][8];

    // 2. MLP/Proj 列分组矩阵快速路径 (head_cols == 1)：8列 x 32行二维合并访存归约
    if (head_cols == 1u) {
        const uint32_t rows = block_elems;
        const uint32_t tx = tid & 7u;
        const uint32_t ty = tid >> 3;
        const uint32_t col = blockIdx.x * 8u + tx;
        float sum_sq = 0.0f;
        if (col < cols) {
            if (grad_bf16) {
                const uint16_t* gb = static_cast<const uint16_t*>(g);
                for (uint32_t row = ty; row < rows; row += 32u) {
                    float val = bf16_to_float(gb[size_t(row) * cols + col]) * grad_scale;
                    sum_sq = fmaf(val, val, sum_sq);
                }
            } else {
                const float* gf = static_cast<const float*>(g);
                for (uint32_t row = ty; row < rows; row += 32u) {
                    float val = gf[size_t(row) * cols + col] * grad_scale;
                    sum_sq = fmaf(val, val, sum_sq);
                }
            }
        }
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 16);
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 8);
        if (lane < 8u) smem[warp_id][lane] = sum_sq;
        __syncthreads();

        uint32_t out_col = blockIdx.x * 8u + tid;
        if (tid < 8u && out_col < cols) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) total += smem[w][tid];
            float mean_sq = total / float(rows);
            float old_v = first_step ? 0.0f : v[out_col];
            v[out_col] = fmaf(mean_sq - old_v, one_minus_b2, old_v);
        }
        return;
    }

    // 3. Attention Q/K/V 按头分组 (head_cols > 1) 与 Embedding/LM Head 按行分组 (head_cols == 0)
    const uint32_t block = blockIdx.x;
    const bool by_head = (head_cols != 0u);
    const uint32_t group_count = by_head ? (cols / head_cols) : ((numel + block_elems - 1u) / block_elems);
    if (block >= group_count) return;

    float sum_sq = 0.0f;
    uint32_t count = block_elems;
    if (by_head) {
        const uint32_t col_begin = block * head_cols;
        if (grad_bf16) {
            const uint16_t* gb = static_cast<const uint16_t*>(g);
            for (uint32_t j = tid; j < count; j += 256u) {
                uint32_t row = j / head_cols;
                uint32_t col_in_head = j - row * head_cols;
                float val = bf16_to_float(gb[size_t(row) * cols + col_begin + col_in_head]) * grad_scale;
                sum_sq = fmaf(val, val, sum_sq);
            }
        } else {
            const float* gf = static_cast<const float*>(g);
            for (uint32_t j = tid; j < count; j += 256u) {
                uint32_t row = j / head_cols;
                uint32_t col_in_head = j - row * head_cols;
                float val = gf[size_t(row) * cols + col_begin + col_in_head] * grad_scale;
                sum_sq = fmaf(val, val, sum_sq);
            }
        }
    } else {
        const size_t start = size_t(block) * block_elems;
        count = (numel - start < size_t(block_elems)) ? uint32_t(numel - start) : block_elems;
        if (grad_bf16) {
            const uint16_t* gb = static_cast<const uint16_t*>(g);
            for (uint32_t j = tid; j < count; j += 256u) {
                float val = bf16_to_float(gb[start + j]) * grad_scale;
                sum_sq = fmaf(val, val, sum_sq);
            }
        } else {
            const float* gf = static_cast<const float*>(g);
            for (uint32_t j = tid; j < count; j += 256u) {
                float val = gf[start + j] * grad_scale;
                sum_sq = fmaf(val, val, sum_sq);
            }
        }
    }

    sum_sq = warp_allreduce_sum(sum_sq);
    if (lane == 0u) smem[0][warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float total = warp_allreduce_sum((lane < 8u) ? smem[0][lane] : 0.0f);
        if (lane == 0u) {
            float mean_sq = total / float(count);
            float old_v = first_step ? 0.0f : v[block];
            v[block] = fmaf(mean_sq - old_v, one_minus_b2, old_v);
        }
    }
}

__device__ __forceinline__ float warp_allreduce_min(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

__device__ __forceinline__ float pcg_hash_unit_float(uint32_t value) {
    const uint32_t state = value * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    const uint32_t result = (word >> 22u) ^ word;
    return float(result >> 8u) * (1.0f / 16777216.0f);
}

__global__ void adamw_mini8bit_step_kernel(
    float* __restrict__ p,
    const void* g,
    uint8_t* __restrict__ m_state,
    float* __restrict__ meta,
    const float* __restrict__ v,
    uint32_t decay_bits, uint32_t lr_bc1_bits, uint32_t inv_sqrt_bc2_bits,
    uint32_t b1_bits, uint32_t eps_bits, uint32_t grad_scale_bits,
    uint32_t n, uint32_t decay_n, uint32_t block_elems,
    uint32_t cols, uint32_t head_cols,
    uint32_t first, uint32_t seed, uint32_t stochastic,
    uint32_t transposed, uint32_t quantized, uint32_t grad_bf16
) {
    const uint32_t block = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t j = size_t(block) * 256u + tid;
    const bool valid = j < n;
    const uint32_t rows = n / cols;
    const size_t i = transposed ? ((j % rows) * size_t(cols) + (j / rows)) : j;

    float old_scale = 0.0f;
    float old_zero = 0.0f;
    if (!first && quantized) {
        old_scale = meta[size_t(block) * 2u];
        old_zero = meta[size_t(block) * 2u + 1u];
    }

    float m = 0.0f;
    if (valid) {
        if (!first) {
            m = quantized
                ? ((float(m_state[j]) - old_zero) * old_scale)
                : reinterpret_cast<const float*>(m_state)[j];
        }
        const float decay = __uint_as_float(decay_bits);
        const float lr_bc1 = __uint_as_float(lr_bc1_bits);
        const float inv_sqrt_bc2 = __uint_as_float(inv_sqrt_bc2_bits);
        const float one_minus_b1 = 1.0f - __uint_as_float(b1_bits);
        const float eps = __uint_as_float(eps_bits);
        const float grad_scale = __uint_as_float(grad_scale_bits);

        const bool p_bf16 = (grad_bf16 & 2u) != 0u;
        float grad = ((grad_bf16 & 1u)
            ? bf16_to_float(__ldg(&static_cast<const uint16_t*>(g)[i]))
            : __ldg(&static_cast<const float*>(g)[i])) * grad_scale;
        m = fmaf(grad - m, one_minus_b1, m);

        uint32_t vg = head_cols ? (uint32_t(i % cols) / head_cols) : uint32_t(i / block_elems);
        float denom = sqrtf(fmaxf(__ldg(&v[vg]), 0.0f)) * inv_sqrt_bc2 + eps;
        float p_cur = p_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(p)[i]) : p[i];
        float decayed = (i < decay_n) ? (p_cur * decay) : p_cur;
        float p_new = decayed - lr_bc1 * (m / denom);
        if (p_bf16) reinterpret_cast<uint16_t*>(p)[i] = float_to_bf16_sr(p_new, seed ^ 0xA5A55A5Au, i);
        else p[i] = p_new;
    }

    if (!quantized) {
        if (valid) {
            reinterpret_cast<float*>(m_state)[j] = m;
        }
        return;
    }

    __shared__ float smem_low[8];
    __shared__ float smem_high[8];
    __shared__ float smem_meta[2];

    float w_low = warp_allreduce_min(valid ? m : INFINITY);
    float w_high = warp_allreduce_max(valid ? m : -INFINITY);
    if (lane == 0u) {
        smem_low[warp_id] = w_low;
        smem_high[warp_id] = w_high;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float b_low = warp_allreduce_min((lane < 8u) ? smem_low[lane] : INFINITY);
        float b_high = warp_allreduce_max((lane < 8u) ? smem_high[lane] : -INFINITY);
        if (lane == 0u) {
            float scale = fmaxf(b_high - b_low, 1.0e-5f) / 255.0f;
            float zero = fminf(fmaxf(-rintf(b_low / scale), 0.0f), 255.0f);
            meta[size_t(block) * 2u] = scale;
            meta[size_t(block) * 2u + 1u] = zero;
            smem_meta[0] = scale;
            smem_meta[1] = zero;
        }
    }
    __syncthreads();

    if (valid) {
        float scale = smem_meta[0];
        float zero = smem_meta[1];
        float x = m / scale;
        float rounded = rintf(x);
        if (stochastic) {
            float down = floorf(x);
            float u = pcg_hash_unit_float(seed ^ (uint32_t(j) * 0x9E3779B9u) ^ (uint32_t(j) >> 15u));
            rounded = down + float(u < (x - down));
        }
        m_state[j] = static_cast<uint8_t>(fminf(fmaxf(rounded + zero, 0.0f), 255.0f));
    }
}

__global__ SGEMM_128_BOUNDS void fused_linear_add_128_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 128u, 16u, false, false, true>(act, w, x, b, out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(256, 2) void fused_linear_add_fp8_128_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (M > 0u && N > 0u && K > 0u) {
        const float* sa = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(act) + ((size_t(M) * K + 15u) & ~size_t(15u)));
        const float* sb = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(w) + ((size_t(N) * K + 15u) & ~size_t(15u)));
        cuda_hgemm_tc_sm75_impl<128u, 128u, false, false, false, true>(
            reinterpret_cast<const __half*>(act), reinterpret_cast<const __half*>(w),
            sa, sb, out, M, N, K, flags & ~0x40000000u, (flags >> 30) & 1u,
            0u, 0u, 0u, nullptr, ~0u, ~0u, reinterpret_cast<const uint16_t*>(x), b);
    }
#else
    (void)x; (void)act; (void)w; (void)b; (void)out; (void)M; (void)N; (void)K; (void)flags;
#endif
}

__global__ __launch_bounds__(256, 2) void fused_linear_add_tc_128_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (M > 0u && N > 0u && K > 0u) {
#if __CUDA_ARCH__ >= 800
        if (flags & 0x80000000u) {
            cuda_hgemm_tc_sm75_impl<128u, 128u, false, false, true>(
                reinterpret_cast<const __half*>(act), reinterpret_cast<const __half*>(w),
                nullptr, nullptr, out, M, N, K, flags & ~0x40000000u, (flags >> 30) & 1u,
                0u, 0u, 0u, nullptr, ~0u, ~0u, reinterpret_cast<const uint16_t*>(x), b);
            return;
        }
#endif
        cuda_tc_fp16_sm75_impl<128u, 128u, false, false, true>(act, w, x, b, out, M, N, K, flags, 0u);
    }
#else
    (void)x; (void)act; (void)w; (void)b; (void)out; (void)M; (void)N; (void)K; (void)flags;
#endif
}

__global__ SGEMM_64_BOUNDS void fused_linear_add_128x64_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<128u, 64u, 16u, false, false, true>(act, w, x, b, out, M, N, K, flags, 0u);
}

__global__ SGEMM_64_BOUNDS void fused_linear_add_64x128_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K, uint32_t flags
) {
    cuda_sgemm_pipe_impl<64u, 128u, 16u, false, false, true>(act, w, x, b, out, M, N, K, flags, 0u);
}

__global__ __launch_bounds__(256, 3) void fused_linear_add_forward_kernel(
    const float* x, const float* __restrict__ act, const float* __restrict__ w,
    const float* __restrict__ b, float* out, uint32_t M, uint32_t N, uint32_t K
) {
    cuda_sgemm_64x64x8_impl<false, false, true>(act, w, x, b, out, M, N, K, 0u, 0u);
}

template <bool OUT_FP16, bool IS_BF16 = false, bool IS_FP8=false>
__device__ __forceinline__ void fused_wgu_swiglu_tc_128_impl(
    const __half* __restrict__ x_norm,
    const __half* __restrict__ wgu,
    void* __restrict__ hidden,
    uint4* __restrict__ smem_ab,
    uint32_t M, uint32_t H, uint32_t K,
    void* __restrict__ gu_out = nullptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BH         = 64u;
    constexpr uint32_t BK_H       = 32u;
    constexpr uint32_t STAGE_A_U4 = (BM * BK_H) / 8u;
    constexpr uint32_t STAGE_B_U4 = (128u * BK_H) / 8u;

    if (M == 0u || K == 0u || H == 0u) return;

    float acc[4][4][4] = {0.0f};

    {
        uint32_t pid_m, pid_h;
        gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 40u, pid_m, pid_h);
        const uint32_t block_m = pid_m * BM;
        const uint32_t block_h = pid_h * BH;
        if (block_m >= M || block_h >= H) return;

        const size_t H2            = size_t(H) * 2u;
        const uint32_t tid         = threadIdx.x;
        const uint32_t warp_id     = tid >> 5;
        const uint32_t lane        = tid & 31u;
        const uint32_t warp_m_base = (warp_id >> 2) * 64u;
        const uint32_t b_k0        = tid >> 4;
        const uint32_t b_c16       = tid & 15u;
        const uint32_t b_c16_lds   = ((lane & 16u) >> 1) | ((warp_id & 3u) << 1) | ((lane >> 3) & 1u);
        constexpr uint32_t NUM_STAGES = (IS_BF16 || IS_FP8) ? 3u : 2u;
        const uint32_t smem_u32    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ab));
        const uint32_t swz_k_u4    = swz_h_kmajor_u4(tid >> 2, tid & 3u);
        const uint32_t a_sts_base  = smem_u32 + (swz_k_u4 << 4);
        const uint32_t b_sts_base  = smem_u32 + (NUM_STAGES * STAGE_A_U4 * 16u) + ((IS_FP8
            ? swz_k_u4
            : swz_h_mnmajor_u4(b_k0, b_c16)) << 4);
        const uint32_t a_lds_off   = ((IS_BF16 || IS_FP8)
            ? swz_h_kmajor_u4(warp_m_base + (lane & 15u), lane >> 4)
            : swz_h_kmajor_u4(warp_m_base + lane, 0u)) << 4;
        const uint32_t b_lds_off   = (IS_FP8
            ? swz_h_kmajor_u4(((lane & 16u) << 2) | ((warp_id & 3u) << 4) | (lane & 15u), 0u)
            : swz_h_mnmajor_u4(lane & 7u, b_c16_lds)) << 4;

        const bool vec_x     = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u);
        const bool vec_w     = ((H & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(wgu) & 15u) == 0u);
        const bool full_tile = vec_x && vec_w && (block_m + BM <= M) && (block_h + BH <= H) && ((K & 31u) == 0u);

        auto compute_stage = [&](uint32_t rs) {
            const uint32_t as_r = smem_u32 + rs * (STAGE_A_U4 * 16u);
            const uint32_t bs_r = smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs * STAGE_B_U4) * 16u;
            if constexpr (IS_BF16) {
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    uint32_t fb0[4], fb1[4], fa[2][4];
                    tc_ldmatrix_x4_trans_addr(fb0, bs_r + b_lds_off + (ki * 2u) * 2048u);
                    tc_ldmatrix_x4_trans_addr(fb1, bs_r + b_lds_off + (ki * 2u + 1u) * 2048u);
                    tc_ldmatrix_x4_addr(fa[0], as_r + (a_lds_off ^ (ki * 32u)));
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < 3u)
                            tc_ldmatrix_x4_addr(fa[(mi + 1u) & 1u], as_r + (a_lds_off ^ (ki * 32u)) + (mi + 1u) * 1024u);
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
                    tc_ldmatrix_x4_trans_addr(fb, bs_r + b_lds_off + ks * 2048u);
                    tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)));
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                    tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)) + 2048u);
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[2 + ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                }
            }
        };

        if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const uint8_t* a_u8   = reinterpret_cast<const uint8_t*>(x_norm);
            const uint8_t* b_u8   = reinterpret_cast<const uint8_t*>(wgu);
            const float* sfa      = reinterpret_cast<const float*>(a_u8 + ((size_t(M) * K + 15u) & ~size_t(15u)));
            const float* sfb      = reinterpret_cast<const float*>(b_u8 + ((size_t(K) * H2 + 15u) & ~size_t(15u)));
            const uint32_t num_kb = K >> 7, m_str = (M + 3u) & ~3u;
            const uint32_t r_ld   = tid >> 2, c_b = (tid & 3u) << 4;
            const uint32_t gm_ld0 = block_m + r_ld, gm_ld1 = gm_ld0 + 64u;
            const bool pa0 = (gm_ld0 < M), pa1 = (gm_ld1 < M);
            const uint8_t* a_r0 = a_u8 + (pa0 ? size_t(gm_ld0) * K : 0u) + c_b;
            const uint8_t* a_r1 = a_u8 + (pa1 ? size_t(gm_ld1) * K : 0u) + c_b;
            const uint8_t* b_g  = b_u8 + size_t(block_h + r_ld) * K + c_b;
            const uint8_t* b_u  = b_g + size_t(H) * K;
            const float* sfb_g  = sfb + size_t(block_h >> 7) * num_kb;
            const float* sfb_u  = sfb + size_t((H + block_h) >> 7) * num_kb;
            auto issue_half = [&](uint32_t ws, uint32_t hi) {
                const size_t ko = size_t(hi) << 6;
                uint4* as_p = smem_ab + ws * STAGE_A_U4 + swz_k_u4;
                const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                cp_async_cg_16B_pred(as_p,        a_r0 + ko, pa0);
                cp_async_cg_16B_pred(as_p + 256u, a_r1 + ko, pa1);
                cp_async_cg_16B(bs_w,         b_g + ko);
                cp_async_cg_16B(bs_w + 4096u, b_u + ko);
            };
            issue_half(0u, 0u); cp_async_commit();
            issue_half(1u, 1u); cp_async_commit();
            if (num_kb > 1u) { issue_half(2u, 2u); cp_async_commit(); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }
            __syncthreads();
            uint32_t rs0 = 0u, rs1 = 1u;
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const float sb_g = __ldg(&sfb_g[kb]), sb_u = __ldg(&sfb_u[kb]);
                const float* sfa_k = sfa + size_t(kb) * m_str;
                const uint32_t as_rs[2] = {smem_u32 + rs0 * (STAGE_A_U4 * 16u), smem_u32 + rs1 * (STAGE_A_U4 * 16u)};
                const uint32_t bs_rs[2] = {
                    smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs0 * STAGE_B_U4) * 16u,
                    smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs1 * STAGE_B_U4) * 16u
                };
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    float t_acc[4][4] = {0.f};
                    #pragma unroll
                    for (uint32_t hs = 0u; hs < 2u; ++hs) {
                        #pragma unroll
                        for (uint32_t ki = 0u; ki < 2u; ++ki) {
                            uint32_t fa[4], fb0[4], fb1[4];
                            tc_ldmatrix_x4_addr(fb0, bs_rs[hs] + (b_lds_off ^ ((ki * 2u) * 16u)));
                            tc_ldmatrix_x4_addr(fb1, bs_rs[hs] + (b_lds_off ^ ((ki * 2u + 1u) * 16u)));
                            tc_ldmatrix_x4_addr(fa,  as_rs[hs] + (a_lds_off ^ (ki * 32u)) + mi * 1024u);
                            #pragma unroll
                            for (int nj = 0; nj < 4; ++nj)
                                tc_mma_m16n8k32_e4m3(t_acc[nj], fa[0], fa[1], fa[2], fa[3], fb0[nj], fb1[nj]);
                        }
                    }
                    const uint32_t gm0 = block_m + warp_m_base + mi * 16u + (lane >> 2);
                    const float sa0 = (gm0 < M) ? __ldg(&sfa_k[gm0]) : 0.0f;
                    const float sa1 = (gm0 + 8u < M) ? __ldg(&sfa_k[gm0 + 8u]) : 0.0f;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const float sb_nj = (nj < 2) ? sb_g : sb_u;
                        const float sc0 = sa0 * sb_nj, sc1 = sa1 * sb_nj;
                        acc[mi][nj][0] = __fmaf_rn(t_acc[nj][0], sc0, acc[mi][nj][0]);
                        acc[mi][nj][1] = __fmaf_rn(t_acc[nj][1], sc0, acc[mi][nj][1]);
                        acc[mi][nj][2] = __fmaf_rn(t_acc[nj][2], sc1, acc[mi][nj][2]);
                        acc[mi][nj][3] = __fmaf_rn(t_acc[nj][3], sc1, acc[mi][nj][3]);
                    }
                }
                if (kb + 1u < num_kb) {
                    __syncthreads();
                    issue_half(rs0, kb * 2u + 3u); cp_async_commit();
                    if (kb + 2u < num_kb) { issue_half(rs1, kb * 2u + 4u); cp_async_commit(); cp_async_wait<1>(); }
                    else { cp_async_wait<0>(); }
                    __syncthreads();
                    const uint32_t wp = 3u - rs0 - rs1;
                    rs1 = rs0; rs0 = wp;
                }
            }
#endif
        } else if (full_tile) {
            const __half* a_ptr = x_norm + size_t(block_m + (tid >> 2)) * K + ((tid & 3u) << 3);
            const __half* b_ptr = wgu + size_t(b_k0) * H2 + ((b_c16 & 8u) ? size_t(H) : 0u)
                                + block_h + ((b_c16 & 7u) << 3);
            if constexpr (IS_BF16) {
                auto issue_stage = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it)
                        cp_async_cg_16B(as_w + it * 4096u, a_ptr + size_t(it * 64u) * K);
                    a_ptr += BK_H;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        cp_async_cg_16B(bs_w + it * 4096u, b_ptr);
                        b_ptr += size_t(16u) * H2;
                    }
                };
                const uint32_t num_kt = K >> 5;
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
                uint4 ldg_a[2], ldg_b[2];
                auto fetch_next_ab = [&]() {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it)
                        ldg_a[it] = __ldg(reinterpret_cast<const uint4*>(a_ptr + size_t(it * 64u) * K));
                    a_ptr += BK_H;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        ldg_b[it] = __ldg(reinterpret_cast<const uint4*>(b_ptr));
                        b_ptr += size_t(16u) * H2;
                    }
                };
                auto store_ab_smem = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) tc_sts_v4(as_w + it * 4096u, ldg_a[it]);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) tc_sts_v4(bs_w + it * 4096u, ldg_b[it]);
                };

                fetch_next_ab();
                store_ab_smem(0u);
                __syncthreads();

                uint32_t stg = 0u;
                for (uint32_t rem = K >> 5; rem > 0u; --rem) {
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
            const bool is_up     = (b_c16 & 8u) != 0u;
            const uint32_t col_h = block_h + ((b_c16 & 7u) << 3);
            for (uint32_t kt = 0u; kt < K; kt += BK_H) {
                {
                    const uint32_t gk_a = kt + ((tid & 3u) << 3);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        const uint32_t gm = block_m + (tid >> 2) + it * 64u;
                        const size_t base = size_t(gm) * K + gk_a;
                        uint4 va;
                        if (vec_x && gm < M && gk_a + 8u <= K) {
                            va = __ldg(reinterpret_cast<const uint4*>(x_norm + base));
                        } else {
                            Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (gm < M) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) if (gk_a + j < K) tmp.h[j] = x_norm[base + j];
                            }
                            va = tmp.u4;
                        }
                        tc_sts_v4(a_sts_base + it * 4096u, va);
                    }
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        const uint32_t gk_b = kt + b_k0 + it * 16u;
                        const size_t base   = size_t(gk_b) * H2 + (is_up ? size_t(H) : 0u) + col_h;
                        uint4 vb;
                        if (vec_w && gk_b < K && col_h + 8u <= H) {
                            vb = __ldg(reinterpret_cast<const uint4*>(wgu + base));
                        } else {
                            Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (gk_b < K) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) if (col_h + j < H) tmp.h[j] = wgu[base + j];
                            }
                            vb = tmp.u4;
                        }
                        tc_sts_v4(b_sts_base + it * 4096u, vb);
                    }
                }
                __syncthreads();
                compute_stage(0u);
                __syncthreads();
            }
        }
    }

    uint32_t pid_m, pid_h;
    gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 40u, pid_m, pid_h);
    const uint32_t block_m     = pid_m * BM;
    const uint32_t block_h     = pid_h * BH;
    if (block_m >= M || block_h >= H) return;
    const size_t H2            = size_t(H) * 2u;
    const uint32_t warp_id     = threadIdx.x >> 5;
    const uint32_t lane        = threadIdx.x & 31u;
    const uint32_t warp_m_base = (warp_id >> 2) * 64u;
    const uint32_t warp_h_base = (warp_id & 3u) * 16u;
    const float* sx            = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(x_norm) + ((size_t(M) * K * 2u + 15u) & ~size_t(15u)));
    const float* sw            = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(wgu) + ((size_t(K) * H2 * 2u + 15u) & ~size_t(15u)));
    const uint32_t gid         = lane >> 2;
    const uint32_t tid_grp     = lane & 3u;
    const bool vec_h2          = ((H & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(hidden) & (OUT_FP16 ? 3u : 7u)) == 0u);
    const bool vec_gu2         = ((H & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(gu_out) & 3u) == 0u);

    float2 sw_g[2] = {make_float2(1.0f, 1.0f), make_float2(1.0f, 1.0f)};
    float2 sw_u[2] = {make_float2(1.0f, 1.0f), make_float2(1.0f, 1.0f)};
    if constexpr (!IS_BF16 && !IS_FP8) {
        const bool sw_align8 = ((reinterpret_cast<uintptr_t>(sw) & 7u) == 0u) && ((H & 1u) == 0u);
        #pragma unroll
        for (int nj_h = 0; nj_h < 2; ++nj_h) {
            const uint32_t col_base = block_h + warp_h_base + uint32_t(nj_h) * 8u + (tid_grp << 1);
            if (col_base < H) {
                sw_g[nj_h] = (sw_align8 && col_base + 2u <= H)
                    ? __ldg(reinterpret_cast<const float2*>(sw + col_base))
                    : make_float2(__ldg(&sw[col_base]), (col_base + 1u < H) ? __ldg(&sw[col_base + 1u]) : 0.0f);
                sw_u[nj_h] = (sw_align8 && col_base + 2u <= H)
                    ? __ldg(reinterpret_cast<const float2*>(sw + H + col_base))
                    : make_float2(__ldg(&sw[H + col_base]), (col_base + 1u < H) ? __ldg(&sw[H + col_base + 1u]) : 0.0f);
            }
        }
    } else {
        (void)sx; (void)sw;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t row = block_m + warp_m_base + uint32_t(mi) * 16u + gid + uint32_t(rh) * 8u;
            if (row < M) {
                const float row_s = (IS_BF16 || IS_FP8) ? 1.0f : __ldg(&sx[row]);
                const int rb      = rh * 2;
                #pragma unroll
                for (int nj_h = 0; nj_h < 2; ++nj_h) {
                    const uint32_t col_base = block_h + warp_h_base + uint32_t(nj_h) * 8u + (tid_grp << 1);
                    if (col_base < H) {
                        const float g0 = acc[mi][nj_h][rb]         * (row_s * sw_g[nj_h].x);
                        const float g1 = acc[mi][nj_h][rb + 1]     * (row_s * sw_g[nj_h].y);
                        const float u0 = acc[mi][nj_h + 2][rb]     * (row_s * sw_u[nj_h].x);
                        const float u1 = acc[mi][nj_h + 2][rb + 1] * (row_s * sw_u[nj_h].y);
                        const float2 out2 = make_float2(
                            (g0 / (1.0f + expf(-g0))) * u0,
                            (g1 / (1.0f + expf(-g1))) * u1);
                        const size_t row_off = size_t(row) * H + col_base;
                        if constexpr (OUT_FP16 && IS_BF16) {
                            if (gu_out) {
                                uint16_t* gu_g = static_cast<uint16_t*>(gu_out) + size_t(row) * H2 + col_base;
                                uint16_t* gu_u = gu_g + H;
                                if (vec_gu2 && col_base + 2u <= H) {
                                    const uint32_t pg = pack_bf16x2(g0, g1), pu = pack_bf16x2(u0, u1);
                                    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(gu_g), "r"(pg) : "memory");
                                    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(gu_u), "r"(pu) : "memory");
                                } else {
                                    gu_g[0] = float_to_bf16_rne(g0);
                                    gu_u[0] = float_to_bf16_rne(u0);
                                    if (col_base + 1u < H) {
                                        gu_g[1] = float_to_bf16_rne(g1);
                                        gu_u[1] = float_to_bf16_rne(u1);
                                    }
                                }
                            }
                            uint16_t* hid_b = static_cast<uint16_t*>(hidden);
                            if (vec_h2 && col_base + 2u <= H) {
                                *reinterpret_cast<uint32_t*>(hid_b + row_off) = pack_bf16x2(out2.x, out2.y);
                            } else {
                                hid_b[row_off] = float_to_bf16_rne(out2.x);
                                if (col_base + 1u < H) hid_b[row_off + 1u] = float_to_bf16_rne(out2.y);
                            }
                        } else if constexpr (OUT_FP16) {
                            __half* hid_h = static_cast<__half*>(hidden);
                            if (vec_h2 && col_base + 2u <= H) {
                                *reinterpret_cast<__half2*>(hid_h + row_off) = __floats2half2_rn(out2.x, out2.y);
                            } else {
                                hid_h[row_off] = __float2half_rn(out2.x);
                                if (col_base + 1u < H) hid_h[row_off + 1u] = __float2half_rn(out2.y);
                            }
                        } else {
                            float* hid_f = static_cast<float*>(hidden);
                            if (vec_h2 && col_base + 2u <= H) {
                                *reinterpret_cast<float2*>(hid_f + row_off) = out2;
                            } else {
                                hid_f[row_off] = out2.x;
                                if (col_base + 1u < H) hid_f[row_off + 1u] = out2.y;
                            }
                        }
                    }
                }
            }
        }
        if (mi < 3) asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
    }
#else
    (void)x_norm; (void)wgu; (void)hidden; (void)smem_ab; (void)M; (void)H; (void)K; (void)gu_out;
#endif
}

__global__ __launch_bounds__(256, 2) void fused_wgu_swiglu_tc_128_kernel(
    const half* __restrict__ x_norm,                     
    const half* __restrict__ wgu,                 
    float* __restrict__ hidden,                  
    uint32_t M, uint32_t H, uint32_t K                     
) {                                                                
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    __shared__ alignas(16) uint4 smem_ab[2048];
    fused_wgu_swiglu_tc_128_impl<false>(x_norm, wgu, hidden, smem_ab, M, H, K);
#else
    (void)x_norm; (void)wgu; (void)hidden; (void)M; (void)H; (void)K;
#endif 
}

__global__ __launch_bounds__(256, 2) void fused_wgu_swiglu_tc_h16_kernel(
    const half* __restrict__ x_norm,
    const half* __restrict__ wgu,
    __half* __restrict__ hidden,
    void* __restrict__ gu_out,
    uint32_t M, uint32_t H, uint32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];
    uint4* smem_ab = reinterpret_cast<uint4*>(smem_bytes_raw);
#if __CUDA_ARCH__ >= 890
    if (H & 0x40000000u) {
        const uint32_t h_val = H & 0x1fffffffu;
        if (H & 0x80000000u)
            fused_wgu_swiglu_tc_128_impl<true, true, true>(x_norm, wgu, hidden, smem_ab, M, h_val, K, gu_out);
        else if (H & 0x20000000u)
            fused_wgu_swiglu_tc_128_impl<false, false, true>(x_norm, wgu, hidden, smem_ab, M, h_val, K);
        else
            fused_wgu_swiglu_tc_128_impl<true, false, true>(x_norm, wgu, hidden, smem_ab, M, h_val, K);
        return;
    }
#endif
#if __CUDA_ARCH__ >= 800
    if (H & 0x80000000u) {
        fused_wgu_swiglu_tc_128_impl<true, true>(x_norm, wgu, hidden, smem_ab, M, H & 0x7fffffffu, K, gu_out);
        return;
    }
#endif
    (void)gu_out;
    fused_wgu_swiglu_tc_128_impl<true>(x_norm, wgu, hidden, smem_ab, M, H, K);
#else
    (void)x_norm; (void)wgu; (void)hidden; (void)gu_out; (void)M; (void)H; (void)K;
#endif
} 

__global__ __launch_bounds__(256, 2) void fused_wgu_swiglu_128_kernel(
    const float* __restrict__ x_norm,
    const float* __restrict__ wgu,
    float* __restrict__ hidden,
    uint32_t M, uint32_t H, uint32_t K
) {
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BH = 64u;
    constexpr uint32_t BK = 8u;
    constexpr uint32_t PAD = 4u;

    uint32_t pid_m, pid_h;
    gemm_swizzle_cta<8u>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, pid_m, pid_h);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_h = pid_h * BH;
    if (block_m >= M || block_h >= H || K == 0u) return;

    const size_t H2 = size_t(H) * 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp_id >> 2) * 64u + (lane >> 2) * 4u;
    const uint32_t m1 = m0 + 32u;
    const uint32_t n0 = (warp_id & 3u) * 16u + (lane & 3u) * 4u; // Gate [0..63]
    const uint32_t n1 = n0 + 64u;                                // Up   [64..127]

    __shared__ alignas(16) float As[2][BK][BM + PAD];
    __shared__ alignas(16) float Bs[2][BK][128u + PAD];

    const bool vec_a = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u);
    const bool vec_b = ((H & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(wgu) & 15u) == 0u);
    const bool vec_h = ((H & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(hidden) & 15u) == 0u);

    auto load_a = [&](uint32_t k0) -> float4 {
        const uint32_t r = tid >> 1;
        const uint32_t c = (tid & 1u) * 4u;
        const uint32_t gm = block_m + r;
        const uint32_t gk = k0 + c;
        if (gm >= M) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const size_t base = size_t(gm) * K;
        if (vec_a && gk + 4u <= K) return __ldg(reinterpret_cast<const float4*>(x_norm + base + gk));

        return make_float4(
            (gk + 0u < K) ? x_norm[base + gk + 0u] : 0.0f,
            (gk + 1u < K) ? x_norm[base + gk + 1u] : 0.0f,
            (gk + 2u < K) ? x_norm[base + gk + 2u] : 0.0f,
            (gk + 3u < K) ? x_norm[base + gk + 3u] : 0.0f);
    };

    auto store_a = [&](uint32_t stage, const float4& v) {
        const uint32_t r = tid >> 1;
        const uint32_t c = (tid & 1u) * 4u;
        As[stage][c + 0u][r] = v.x;
        As[stage][c + 1u][r] = v.y;
        As[stage][c + 2u][r] = v.z;
        As[stage][c + 3u][r] = v.w;
    };

    auto load_b = [&](uint32_t k0) -> float4 {
        const uint32_t b_k = tid >> 5;
        const uint32_t b_slot = (tid & 31u) * 4u;
        const uint32_t gk = k0 + b_k;
        if (gk >= K) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const bool is_up = (b_slot >= 64u);
        const uint32_t col_h = block_h + (is_up ? (b_slot - 64u) : b_slot);
        const size_t base = size_t(gk) * H2 + (is_up ? size_t(H) : 0u);
        if (vec_b && col_h + 4u <= H) return __ldg(reinterpret_cast<const float4*>(wgu + base + col_h));

        return make_float4(
            (col_h + 0u < H) ? wgu[base + col_h + 0u] : 0.0f,
            (col_h + 1u < H) ? wgu[base + col_h + 1u] : 0.0f,
            (col_h + 2u < H) ? wgu[base + col_h + 2u] : 0.0f,
            (col_h + 3u < H) ? wgu[base + col_h + 3u] : 0.0f);
    };

    float acc[8][8] = {0.0f};
    const uint32_t total_kt = (K + BK - 1u) / BK;

    float4 ldg_a = load_a(0u);
    float4 ldg_b = load_b(0u);
    store_a(0u, ldg_a);
    *reinterpret_cast<float4*>(&Bs[0][tid >> 5][(tid & 31u) * 4u]) = ldg_b;
    __syncthreads();

    uint32_t read_stage = 0u;
    for (uint32_t kt = 0u; kt < total_kt; ++kt) {
        const uint32_t next_kt = kt + 1u;
        if (next_kt < total_kt) {
            ldg_a = load_a(next_kt * BK);
            ldg_b = load_b(next_kt * BK);
        }

        #pragma unroll
        for (int kk = 0; kk < int(BK); ++kk) {
            const float4 fa0 = *reinterpret_cast<const float4*>(&As[read_stage][kk][m0]);
            const float4 fa1 = *reinterpret_cast<const float4*>(&As[read_stage][kk][m1]);
            const float4 fb0 = *reinterpret_cast<const float4*>(&Bs[read_stage][kk][n0]);
            const float4 fb1 = *reinterpret_cast<const float4*>(&Bs[read_stage][kk][n1]);
            gemm_fma_8x8(acc, fa0, fa1, fb0, fb1);
        }

        if (next_kt < total_kt) {
            const uint32_t write_stage = read_stage ^ 1u;
            store_a(write_stage, ldg_a);
            *reinterpret_cast<float4*>(&Bs[write_stage][tid >> 5][(tid & 31u) * 4u]) = ldg_b;
            __syncthreads();
            read_stage = write_stage;
        }
    }

    const uint32_t col_base = block_h + n0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = block_m + ((i < 4) ? (m0 + uint32_t(i)) : (m1 + uint32_t(i - 4)));
        if (row >= M) continue;
        float out_v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = acc[i][j];
            float u = acc[i][j + 4];
            out_v[j] = (g / (1.0f + expf(-g))) * u;
        }
        const size_t row_off = size_t(row) * H + col_base;
        if (vec_h && col_base + 4u <= H) {
            *reinterpret_cast<float4*>(hidden + row_off) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col_base + j < H) hidden[row_off + j] = out_v[j];
            }
        }
    }
}

__global__ __launch_bounds__(256, 3) void fused_wgu_swiglu_forward_kernel(
    const float* __restrict__ x_norm,
    const float* __restrict__ wgu,
    float* __restrict__ hidden,
    uint32_t M, uint32_t H, uint32_t K
) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BH = 32u;
    constexpr uint32_t BK = 8u;
    constexpr uint32_t PAD = 4u;

    uint32_t pid_m, pid_h;
    gemm_swizzle_cta<8u>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, pid_m, pid_h);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_h = pid_h * BH;
    if (block_m >= M || block_h >= H || K == 0u) return;

    const size_t H2 = size_t(H) * 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp_id >> 2) * 32u + (lane >> 2) * 4u;
    const uint32_t h0 = (warp_id & 3u) * 8u + (lane & 3u) * 2u;

    __shared__ alignas(16) float As[2][BK][BM + PAD];
    __shared__ alignas(16) float Bs[2][BK][64u + PAD];

    const bool vec_a = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u);
    const bool vec_b = ((H & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(wgu) & 15u) == 0u);

    auto load_ab = [&](uint32_t k0) -> float4 {
        if (tid < 128u) {
            const uint32_t r = tid >> 1;
            const uint32_t c = (tid & 1u) * 4u;
            const uint32_t gm = block_m + r;
            const uint32_t gk = k0 + c;
            if (gm >= M) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t base = size_t(gm) * K;
            if (vec_a && gk + 4u <= K) return *reinterpret_cast<const float4*>(x_norm + base + gk);
            return make_float4(
                (gk + 0u < K) ? x_norm[base + gk + 0u] : 0.0f,
                (gk + 1u < K) ? x_norm[base + gk + 1u] : 0.0f,
                (gk + 2u < K) ? x_norm[base + gk + 2u] : 0.0f,
                (gk + 3u < K) ? x_norm[base + gk + 3u] : 0.0f);
        } else {
            const uint32_t ltid = tid - 128u;
            const uint32_t b_k = ltid >> 4;
            const uint32_t b_slot = (ltid & 15u) * 4u;
            const uint32_t gk = k0 + b_k;
            if (gk >= K) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const bool is_up = (b_slot >= 32u);
            const uint32_t col_h = block_h + (is_up ? (b_slot - 32u) : b_slot);
            const size_t base = size_t(gk) * H2 + (is_up ? size_t(H) : 0u);
            if (vec_b && col_h + 4u <= H) return *reinterpret_cast<const float4*>(wgu + base + col_h);
            return make_float4(
                (col_h + 0u < H) ? wgu[base + col_h + 0u] : 0.0f,
                (col_h + 1u < H) ? wgu[base + col_h + 1u] : 0.0f,
                (col_h + 2u < H) ? wgu[base + col_h + 2u] : 0.0f,
                (col_h + 3u < H) ? wgu[base + col_h + 3u] : 0.0f);
        }
    };

    auto store_ab = [&](uint32_t stage, const float4& v) {
        if (tid < 128u) {
            const uint32_t r = tid >> 1;
            const uint32_t c = (tid & 1u) * 4u;
            As[stage][c + 0u][r] = v.x;
            As[stage][c + 1u][r] = v.y;
            As[stage][c + 2u][r] = v.z;
            As[stage][c + 3u][r] = v.w;
        } else {
            const uint32_t ltid = tid - 128u;
            *reinterpret_cast<float4*>(&Bs[stage][ltid >> 4][(ltid & 15u) * 4u]) = v;
        }
    };

    float acc_g[4][2] = {0.0f};
    float acc_u[4][2] = {0.0f};
    const uint32_t total_kt = (K + BK - 1u) / BK;

    float4 ldg_v = load_ab(0u);
    store_ab(0u, ldg_v);
    __syncthreads();

    uint32_t read_stage = 0u;
    for (uint32_t kt = 0u; kt < total_kt; ++kt) {
        const uint32_t next_kt = kt + 1u;
        if (next_kt < total_kt) ldg_v = load_ab(next_kt * BK);

        #pragma unroll
        for (int kk = 0; kk < int(BK); ++kk) {
            const float4 fa = *reinterpret_cast<const float4*>(&As[read_stage][kk][m0]);
            const float2 fg = *reinterpret_cast<const float2*>(&Bs[read_stage][kk][h0]);
            const float2 fu = *reinterpret_cast<const float2*>(&Bs[read_stage][kk][32u + h0]);
            const float av[4] = {fa.x, fa.y, fa.z, fa.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_g[i][0] = fmaf(av[i], fg.x, acc_g[i][0]);
                acc_g[i][1] = fmaf(av[i], fg.y, acc_g[i][1]);
                acc_u[i][0] = fmaf(av[i], fu.x, acc_u[i][0]);
                acc_u[i][1] = fmaf(av[i], fu.y, acc_u[i][1]);
            }
        }

        if (next_kt < total_kt) {
            const uint32_t write_stage = read_stage ^ 1u;
            store_ab(write_stage, ldg_v);
            __syncthreads();
            read_stage = write_stage;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t row = block_m + m0 + uint32_t(i);
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t col = block_h + h0 + uint32_t(j);
            if (col >= H) continue;
            float g = acc_g[i][j];
            float u = acc_u[i][j];
            hidden[size_t(row) * H + col] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

__global__ __launch_bounds__(256, 2) void qkv_rmsnorm_quant_kernel(
    const float* __restrict__ x,
    const float* __restrict__ wq,
    const float* __restrict__ wk,
    const float* __restrict__ wv,
    uint8_t* __restrict__ q_buf,
    uint32_t N, uint32_t C, uint32_t eps_bits
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (C & 0x80000000u) {
        C &= 0x7fffffffu;
        if (C == 0u) return;
        const uint32_t warp_id = threadIdx.x >> 5;
        const uint32_t lane    = threadIdx.x & 31u;
        const uint32_t ci      = blockIdx.x * 8u + warp_id;
        if (ci >= C) return;

        const float* wq_r      = wq + size_t(ci) * C;
        const float* wk_r      = wk + size_t(ci) * C;
        const float* wv_r      = wv + size_t(ci) * C;
        __half* out_row        = reinterpret_cast<__half*>(q_buf) + size_t(ci) * (3u * C);
        float* sw_out          = reinterpret_cast<float*>(q_buf + ((size_t(C) * 3u * C * 2u + 15u) & ~size_t(15u)));
        const bool vec4_r      = ((C & 3u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(wq_r) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(wk_r) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(wv_r) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u);
        uint32_t amax = 0u;
        if (vec4_r) {
            constexpr uint32_t kRegW4 = 4u;
            const uint32_t c4         = C >> 2;
            const uint32_t tot_chunks = (c4 + 31u) >> 5;
            const float4* q4          = reinterpret_cast<const float4*>(wq_r);
            const float4* k4          = reinterpret_cast<const float4*>(wk_r);
            const float4* v4p         = reinterpret_cast<const float4*>(wv_r);
            float4 rv_q[kRegW4], rv_k[kRegW4], rv_v[kRegW4];

            #pragma unroll
            for (uint32_t k = 0u; k < kRegW4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    rv_q[k] = __ldg(&q4[i]);
                    rv_k[k] = __ldg(&k4[i]);
                    rv_v[k] = __ldg(&v4p[i]);
                    amax = max(amax, max(tc_f4_amax_bits(rv_q[k]),
                                         max(tc_f4_amax_bits(rv_k[k]), tc_f4_amax_bits(rv_v[k]))));
                }
            }
            for (uint32_t i = lane + kRegW4 * 32u; i < c4; i += 32u) {
                amax = max(amax, max(tc_f4_amax_bits(__ldg(&q4[i])),
                                     max(tc_f4_amax_bits(__ldg(&k4[i])), tc_f4_amax_bits(__ldg(&v4p[i])))));
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            float q_s = 0.0f, inv_s = 0.0f;
            const uint32_t exp_u = amax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(amax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            if (lane == 0u) sw_out[ci] = inv_s;

            uint2* oq2 = reinterpret_cast<uint2*>(out_row);
            uint2* ok2 = reinterpret_cast<uint2*>(out_row + C);
            uint2* ov2 = reinterpret_cast<uint2*>(out_row + 2u * C);
            for (uint32_t k = tot_chunks; k > kRegW4; ) {
                --k;
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    oq2[i] = tc_pack_half4(__ldg(&q4[i]),  q_s);
                    ok2[i] = tc_pack_half4(__ldg(&k4[i]),  q_s);
                    ov2[i] = tc_pack_half4(__ldg(&v4p[i]), q_s);
                }
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kRegW4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    oq2[i] = tc_pack_half4(rv_q[k], q_s);
                    ok2[i] = tc_pack_half4(rv_k[k], q_s);
                    ov2[i] = tc_pack_half4(rv_v[k], q_s);
                }
            }
            return;
        }

        for (uint32_t c = lane; c < C; c += 32u) {
            amax = max(amax, __float_as_uint(__ldg(&wq_r[c])) & 0x7fffffffu);
            amax = max(amax, __float_as_uint(__ldg(&wk_r[c])) & 0x7fffffffu);
            amax = max(amax, __float_as_uint(__ldg(&wv_r[c])) & 0x7fffffffu);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        float q_s = 0.0f, inv_s = 0.0f;
        const uint32_t exp_u = amax >> 23;
        if (exp_u != 0u && exp_u != 255u) {
            const int s = tc_exp_shift(amax);
            q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
            inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
        }
        if (lane == 0u) sw_out[ci] = inv_s;
        for (uint32_t c = lane; c < C; c += 32u) {
            out_row[c]          = __float2half_rn(__ldg(&wq_r[c]) * q_s);
            out_row[C + c]      = __float2half_rn(__ldg(&wk_r[c]) * q_s);
            out_row[2u * C + c] = __float2half_rn(__ldg(&wv_r[c]) * q_s);
        }
        return;
    }
    if (N == 0u || C == 0u) return;
    const uint32_t x_blocks = (N + 7u) >> 3;
    const size_t xq_bytes   = (size_t(N) * C * 2u + 15u) & ~size_t(15u);

    if (blockIdx.x < x_blocks) {
        const uint32_t warp_id = threadIdx.x >> 5;
        const uint32_t lane    = threadIdx.x & 31u;
        const uint32_t row     = blockIdx.x * 8u + warp_id;
        if (row >= N) return;

        const float* x_row = x + size_t(row) * C;
        __half* xq_row     = reinterpret_cast<__half*>(q_buf) + size_t(row) * C;
        float* sx_out      = reinterpret_cast<float*>(q_buf + xq_bytes);
        const float eps    = __uint_as_float(eps_bits);
        const bool vec4    = ((C & 3u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(xq_row) & 7u) == 0u);

        if (vec4) {
            constexpr uint32_t kRegX4 = 6u;
            const uint32_t c4         = C >> 2;
            const uint32_t tot_c4     = (c4 + 31u) >> 5;
            const float4* x4          = reinterpret_cast<const float4*>(x_row);
            float4 xv[kRegX4];
            float sum_sq  = 0.0f;
            uint32_t amax = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < kRegX4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) {
                    const float4 v = __ldg(&x4[i]);
                    xv[k] = v;
                    sum_sq = fmaf(v.x, v.x, sum_sq);
                    sum_sq = fmaf(v.y, v.y, sum_sq);
                    sum_sq = fmaf(v.z, v.z, sum_sq);
                    sum_sq = fmaf(v.w, v.w, sum_sq);
                    amax = max(amax, tc_f4_amax_bits(v));
                }
            }
            for (uint32_t i = lane + kRegX4 * 32u; i < c4; i += 32u) {
                const float4 v = __ldg(&x4[i]);
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
                amax = max(amax, tc_f4_amax_bits(v));
            }
            const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
            amax = __float_as_uint(__uint_as_float(amax) * inv_rms) & 0x7fffffffu;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            float q_s = 0.0f, inv_s = 0.0f;
            const uint32_t exp_u = amax >> 23;
            if (exp_u != 0u && exp_u != 255u) {
                const int s = tc_exp_shift(amax);
                q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
                inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
            }
            if (lane == 0u) sx_out[row] = inv_s;
            uint2* out_u2      = reinterpret_cast<uint2*>(xq_row);
            const float s_comb = inv_rms * q_s;
            for (uint32_t k = tot_c4; k > kRegX4; ) {
                --k;
                const uint32_t i = lane + k * 32u;
                if (i < c4) out_u2[i] = tc_pack_half4(__ldg(&x4[i]), s_comb);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < kRegX4; ++k) {
                const uint32_t i = lane + k * 32u;
                if (i < c4) out_u2[i] = tc_pack_half4(xv[k], s_comb);
            }
            return;
        }

        float sum_sq  = 0.0f;
        uint32_t amax = 0u;
        if (vec4) {
            const uint32_t c4 = C >> 2;
            const float4* x4  = reinterpret_cast<const float4*>(x_row);
            for (uint32_t i = lane; i < c4; i += 32u) {
                const float4 v = __ldg(&x4[i]);
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
                amax = max(amax, tc_f4_amax_bits(v));
            }
        } else {
            for (uint32_t c = lane; c < C; c += 32u) {
                const float v = x_row[c];
                sum_sq = fmaf(v, v, sum_sq);
                amax = max(amax, __float_as_uint(v) & 0x7fffffffu);
            }
        }
        const float inv_rms = rsqrtf(warp_allreduce_sum(sum_sq) / float(C) + eps);
        amax = __float_as_uint(__uint_as_float(amax) * inv_rms) & 0x7fffffffu;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        float q_s = 0.0f, inv_s = 0.0f;
        const uint32_t exp_u = amax >> 23;
        if (exp_u != 0u && exp_u != 255u) {
            const int s = tc_exp_shift(amax);
            q_s   = __uint_as_float(static_cast<uint32_t>(127 + s) << 23);
            inv_s = __uint_as_float(static_cast<uint32_t>(127 - s) << 23);
        }
        if (lane == 0u) sx_out[row] = inv_s;
        const float s_comb = inv_rms * q_s;
        if (vec4) {
            const uint32_t c4 = C >> 2;
            const float4* x4  = reinterpret_cast<const float4*>(x_row);
            uint2* out_u2     = reinterpret_cast<uint2*>(xq_row);
            for (uint32_t i = lane; i < c4; i += 32u) out_u2[i] = tc_pack_half4(__ldg(&x4[i]), s_comb);
        } else {
            for (uint32_t c = lane; c < C; c += 32u) xq_row[c] = __float2half_rn(x_row[c] * s_comb);
        }
        return;
    }

    const uint32_t w_bid    = blockIdx.x - x_blocks;
    const uint32_t c_blocks = (C + 15u) >> 4;
    const uint32_t p_ord    = w_bid / c_blocks;
    if (p_ord >= 3u) return;
    const uint32_t proj     = 2u - p_ord;

    const uint32_t col_base = (w_bid - p_ord * c_blocks) * 16u;
    const float* src        = (proj == 0u) ? wq : ((proj == 1u) ? wk : wv);
    const size_t sx_bytes   = (size_t(N) * 4u + 15u) & ~size_t(15u);
    const size_t wq_bytes   = (size_t(C) * C * 2u + 15u) & ~size_t(15u);
    const size_t w_slot     = wq_bytes + ((size_t(C) * 4u + 15u) & ~size_t(15u));
    uint8_t* slot_ptr       = q_buf + xq_bytes + sx_bytes + size_t(proj) * w_slot;
    const uint32_t tid      = threadIdx.x;

    __shared__ uint32_t sm_max[8][16];
    __shared__ alignas(16) float sm_qs[16];

    const bool vec4_w = ((C & 3u) == 0u) && (col_base + 16u <= C) &&
                        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(slot_ptr) & 7u) == 0u);

    if (vec4_w) {
        constexpr uint32_t kRegChunks = 12u;
        const uint32_t tx             = tid & 3u;
        const uint32_t ty             = tid >> 2;
        const uint32_t col4           = (col_base >> 2) + tx;
        const uint32_t c4_stride      = C >> 2;
        const uint32_t total_chunks   = (C + 63u) >> 6;
        const size_t step4            = size_t(64u) * c4_stride;
        const float4* src4            = reinterpret_cast<const float4*>(src) + col4;
        const float4* p4              = src4 + size_t(ty) * c4_stride;
        float4 rv[kRegChunks];
        uint32_t am0 = 0u, am1 = 0u, am2 = 0u, am3 = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k, p4 += step4) {
            if (ty + k * 64u < C) {
                const float4 v = __ldg(p4);
                rv[k] = v;
                am0 = max(am0, __float_as_uint(v.x) & 0x7fffffffu);
                am1 = max(am1, __float_as_uint(v.y) & 0x7fffffffu);
                am2 = max(am2, __float_as_uint(v.z) & 0x7fffffffu);
                am3 = max(am3, __float_as_uint(v.w) & 0x7fffffffu);
            }
        }
        for (uint32_t r = ty + kRegChunks * 64u; r < C; r += 64u, p4 += step4) {
            const float4 v = __ldg(p4);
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
            reinterpret_cast<float*>(slot_ptr + wq_bytes)[col_base + tid] = inv_s;
        }
        __syncthreads();
        const float4 qs4 = *reinterpret_cast<const float4*>(&sm_qs[tx * 4u]);
        uint2* dst2      = reinterpret_cast<uint2*>(slot_ptr) + col4;
        for (uint32_t k = total_chunks; k > kRegChunks; ) {
            --k;
            const uint32_t r = ty + k * 64u;
            if (r < C) {
                const float4 v   = __ldg(src4 + size_t(r) * c4_stride);
                const __half2 h0 = __floats2half2_rn(v.x * qs4.x, v.y * qs4.y);
                const __half2 h1 = __floats2half2_rn(v.z * qs4.z, v.w * qs4.w);
                dst2[size_t(r) * c4_stride] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
        #pragma unroll
        for (uint32_t k = 0u; k < kRegChunks; ++k) {
            const uint32_t r = ty + k * 64u;
            if (r < C) {
                const __half2 h0 = __floats2half2_rn(rv[k].x * qs4.x, rv[k].y * qs4.y);
                const __half2 h1 = __floats2half2_rn(rv[k].z * qs4.z, rv[k].w * qs4.w);
                dst2[size_t(r) * c4_stride] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            }
        }
        return;
    }

    const uint32_t tx_s = tid & 15u;
    const uint32_t ty_s = tid >> 4;
    const uint32_t col  = col_base + tx_s;
    uint32_t am = 0u;
    if (col < C) {
        for (uint32_t r = ty_s; r < C; r += 16u) {
            am = max(am, __float_as_uint(__ldg(&src[size_t(r) * C + col])) & 0x7fffffffu);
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
        if (col_base + tid < C) reinterpret_cast<float*>(slot_ptr + wq_bytes)[col_base + tid] = inv_s;
    }
    __syncthreads();
    if (col < C) {
        __half* q_out = reinterpret_cast<__half*>(slot_ptr);
        const float s = sm_qs[tx_s];
        for (uint32_t r = ty_s; r < C; r += 16u) {
            q_out[size_t(r) * C + col] = __float2half_rn(__ldg(&src[size_t(r) * C + col]) * s);
        }
    }
#else
    (void)x; (void)wq; (void)wk; (void)wv; (void)q_buf; (void)N; (void)C; (void)eps_bits;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
template <bool OUT_FP16, bool IS_BF16 = false, bool IS_FP8=false>
__device__ __forceinline__ void fused_rms_fa_qkv_tc_epi(
    const float (&acc)[4][4][4],
    const __half* __restrict__ x_norm,
    const __half* __restrict__ wq, const float* __restrict__ bq,
    const __half* __restrict__ wk, const float* __restrict__ bk,
    const __half* __restrict__ wv, const float* __restrict__ bv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint32_t B, uint32_t T, uint32_t C, uint32_t H, uint32_t q_bthd
) {
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;

    const uint32_t N       = B * T;
    const uint32_t proj_id = blockIdx.z;
    uint32_t pid_m, pid_n;
    gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 40u, pid_m, pid_n);
    const uint32_t block_m     = pid_m * BM;
    const uint32_t block_n     = pid_n * BN;
    const uint32_t warp_id     = threadIdx.x >> 5;
    const uint32_t lane        = threadIdx.x & 31u;
    const uint32_t warp_m_base = (warp_id >> 2) * 64u;
    const uint32_t warp_n_base = (warp_id & 3u) * 32u;
    const __half* W_epi        = (proj_id == 0u) ? wq : ((proj_id == 1u) ? wk : wv);
    const float* sx            = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(x_norm) + ((size_t(N) * C * 2u + 15u) & ~size_t(15u)));
    const float* sw            = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(W_epi) + ((size_t(C) * C * 2u + 15u) & ~size_t(15u)));
    const uint32_t D           = C / H;
    const bool do_rope         = (D == 64u) && (proj_id < 2u) && (rope_cos != nullptr) && (rope_sin != nullptr);
    const float* bias          = (proj_id == 0u) ? bq : ((proj_id == 1u) ? bk : bv);
    float* dst                 = (proj_id == 0u) ? q_out : ((proj_id == 1u) ? k_out : v_out);
    const bool write_bhtd      = (proj_id != 0u) || ((q_bthd & 1u) == 0u);
    const bool dst_align       = ((reinterpret_cast<uintptr_t>(dst) & (OUT_FP16 ? 3u : 7u)) == 0u);
    const uint32_t gid         = lane >> 2;
    const uint32_t tid_grp     = lane & 3u;

    float2 bias_reg[4] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f),
                          make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
    float2 sw_reg[4]   = {make_float2(1.0f, 1.0f), make_float2(1.0f, 1.0f),
                          make_float2(1.0f, 1.0f), make_float2(1.0f, 1.0f)};
    {
        const bool sw_align8       = !(IS_BF16 || IS_FP8) && ((reinterpret_cast<uintptr_t>(sw) & 7u) == 0u) && ((C & 1u) == 0u);
        const bool bias_align8     = bias && ((reinterpret_cast<uintptr_t>(bias) & 7u) == 0u) && ((C & 1u) == 0u);
        const uint32_t rope_n_base = ((warp_id & 2u) << 5) + ((warp_id & 1u) << 4);
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const uint32_t col_off = do_rope
                ? (rope_n_base + ((uint32_t(nj) & 2u) << 4) + ((uint32_t(nj) & 1u) << 3))
                : (warp_n_base + uint32_t(nj) * 8u);
            const uint32_t gn = block_n + col_off + (tid_grp << 1);
            if (gn < C) {
                if constexpr (!(IS_BF16 || IS_FP8)) {
                    sw_reg[nj] = (sw_align8 && gn + 2u <= C)
                        ? __ldg(reinterpret_cast<const float2*>(sw + gn))
                        : make_float2(__ldg(&sw[gn]), (gn + 1u < C) ? __ldg(&sw[gn + 1u]) : 0.0f);
                } else {
                    (void)sw_align8; (void)sw; (void)sx;
                }
                if (bias) {
                    bias_reg[nj] = (bias_align8 && gn + 2u <= C)
                        ? *reinterpret_cast<const float2*>(bias + gn)
                        : make_float2(__ldg(&bias[gn]), (gn + 1u < C) ? __ldg(&bias[gn + 1u]) : 0.0f);
                }
            }
        }
    }

    if (do_rope) {
        const uint32_t h_idx  = (block_n >> 6) + ((warp_id >> 1) & 1u);
        const uint32_t j_base = ((warp_id & 1u) << 4) + (tid_grp << 1);
        if (h_idx < H) {
            const bool cs_align8 = ((reinterpret_cast<uintptr_t>(rope_cos) & 7u) == 0u) &&
                                   ((reinterpret_cast<uintptr_t>(rope_sin) & 7u) == 0u);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const uint32_t row = block_m + warp_m_base + uint32_t(mi) * 16u + gid + uint32_t(rh) * 8u;
                    if (row < N) {
                        const uint32_t b_idx  = row / T;
                        const uint32_t t_idx  = row - b_idx * T;
                        const size_t dst_head = write_bhtd
                            ? (((size_t(b_idx) * H + h_idx) * T + t_idx) * 64u)
                            : (size_t(row) * C + h_idx * 64u);
                        const float row_s = (IS_BF16 || IS_FP8) ? 1.0f : __ldg(&sx[row]);
                        const int rb = rh * 2;
                        #pragma unroll
                        for (int nj_lo = 0; nj_lo < 2; ++nj_lo) {
                            const uint32_t j   = j_base + uint32_t(nj_lo) * 8u;
                            const size_t r_off = size_t(t_idx) * 32u + j;
                            const float2 cs_c  = cs_align8
                                ? __ldg(reinterpret_cast<const float2*>(rope_cos + r_off))
                                : make_float2(__ldg(&rope_cos[r_off]), __ldg(&rope_cos[r_off + 1u]));
                            const float2 cs_s  = cs_align8
                                ? __ldg(reinterpret_cast<const float2*>(rope_sin + r_off))
                                : make_float2(__ldg(&rope_sin[r_off]), __ldg(&rope_sin[r_off + 1u]));
                            const float lo0 = fmaf(acc[mi][nj_lo][rb],         row_s * sw_reg[nj_lo].x,     bias_reg[nj_lo].x);
                            const float lo1 = fmaf(acc[mi][nj_lo][rb + 1],     row_s * sw_reg[nj_lo].y,     bias_reg[nj_lo].y);
                            const float hi0 = fmaf(acc[mi][nj_lo + 2][rb],     row_s * sw_reg[nj_lo + 2].x, bias_reg[nj_lo + 2].x);
                            const float hi1 = fmaf(acc[mi][nj_lo + 2][rb + 1], row_s * sw_reg[nj_lo + 2].y, bias_reg[nj_lo + 2].y);
                            const float2 out_lo = make_float2(fmaf(lo0, cs_c.x, hi0 * cs_s.x),  fmaf(lo1, cs_c.y, hi1 * cs_s.y));
                            const float2 out_hi = make_float2(fmaf(-lo0, cs_s.x, hi0 * cs_c.x), fmaf(-lo1, cs_s.y, hi1 * cs_c.y));
                            if constexpr (OUT_FP16 && IS_BF16) {
                                uint16_t* dst_b = reinterpret_cast<uint16_t*>(dst) + dst_head;
                                if (dst_align) {
                                    *reinterpret_cast<uint32_t*>(dst_b + j)       = pack_bf16x2(out_lo.x, out_lo.y);
                                    *reinterpret_cast<uint32_t*>(dst_b + 32u + j) = pack_bf16x2(out_hi.x, out_hi.y);
                                } else {
                                    dst_b[j]       = float_to_bf16_rne(out_lo.x);
                                    dst_b[j + 1u]  = float_to_bf16_rne(out_lo.y);
                                    dst_b[32u + j] = float_to_bf16_rne(out_hi.x);
                                    dst_b[33u + j] = float_to_bf16_rne(out_hi.y);
                                }
                            } else if constexpr (OUT_FP16) {
                                __half* dst_h = reinterpret_cast<__half*>(dst) + dst_head;
                                if (dst_align) {
                                    *reinterpret_cast<__half2*>(dst_h + j)       = __floats2half2_rn(out_lo.x, out_lo.y);
                                    *reinterpret_cast<__half2*>(dst_h + 32u + j) = __floats2half2_rn(out_hi.x, out_hi.y);
                                } else {
                                    dst_h[j]       = __float2half_rn(out_lo.x);
                                    dst_h[j + 1u]  = __float2half_rn(out_lo.y);
                                    dst_h[32u + j] = __float2half_rn(out_hi.x);
                                    dst_h[33u + j] = __float2half_rn(out_hi.y);
                                }
                            } else {
                                if (dst_align) {
                                    *reinterpret_cast<float2*>(dst + dst_head + j)       = out_lo;
                                    *reinterpret_cast<float2*>(dst + dst_head + 32u + j) = out_hi;
                                } else {
                                    dst[dst_head + j]       = out_lo.x;
                                    dst[dst_head + j + 1u]  = out_lo.y;
                                    dst[dst_head + 32u + j] = out_hi.x;
                                    dst[dst_head + 33u + j] = out_hi.y;
                                }
                            }
                        }
                    }
                }
                if (mi < 3) asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
            }
        }
        return;
    }

    const bool vec_bhtd = dst_align && ((D & 1u) == 0u);
    const bool vec_btc  = dst_align && ((C & 1u) == 0u);

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint32_t row = block_m + warp_m_base + uint32_t(mi) * 16u + gid + uint32_t(rh) * 8u;
            if (row < N) {
                const uint32_t b_idx = row / T;
                const uint32_t t_idx = row - b_idx * T;
                const float row_s = (IS_BF16 || IS_FP8) ? 1.0f : __ldg(&sx[row]);
                const int rb = rh * 2;
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t col_base = block_n + warp_n_base + uint32_t(nj) * 8u + (tid_grp << 1);
                    if (col_base < C) {
                        const float2 v2 = make_float2(
                            fmaf(acc[mi][nj][rb],     row_s * sw_reg[nj].x, bias_reg[nj].x),
                            fmaf(acc[mi][nj][rb + 1], row_s * sw_reg[nj].y, bias_reg[nj].y));
                        if constexpr (OUT_FP16 && IS_BF16) {
                            uint16_t* dst_b = reinterpret_cast<uint16_t*>(dst);
                            if (write_bhtd) {
                                if (vec_bhtd && col_base + 2u <= C) {
                                    const uint32_t h_idx = (D == 64u) ? (col_base >> 6) : (col_base / D);
                                    const uint32_t d_idx = (D == 64u) ? (col_base & 63u) : (col_base - h_idx * D);
                                    *reinterpret_cast<uint32_t*>(dst_b + ((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx) =
                                        pack_bf16x2(v2.x, v2.y);
                                } else {
                                    const float vs[2] = {v2.x, v2.y};
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 2u; ++j) {
                                        const uint32_t col = col_base + j;
                                        if (col < C) {
                                            const uint32_t h_idx = col / D;
                                            const uint32_t d_idx = col - h_idx * D;
                                            dst_b[((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx] = float_to_bf16_rne(vs[j]);
                                        }
                                    }
                                }
                            } else if (vec_btc && col_base + 2u <= C) {
                                *reinterpret_cast<uint32_t*>(dst_b + size_t(row) * C + col_base) = pack_bf16x2(v2.x, v2.y);
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j) {
                                    if (col_base + j < C) dst_b[size_t(row) * C + col_base + j] = float_to_bf16_rne(vs[j]);
                                }
                            }
                        } else if constexpr (OUT_FP16) {
                            __half* dst_h = reinterpret_cast<__half*>(dst);
                            if (write_bhtd) {
                                if (vec_bhtd && col_base + 2u <= C) {
                                    const uint32_t h_idx = (D == 64u) ? (col_base >> 6) : (col_base / D);
                                    const uint32_t d_idx = (D == 64u) ? (col_base & 63u) : (col_base - h_idx * D);
                                    *reinterpret_cast<__half2*>(dst_h + ((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx) =
                                        __floats2half2_rn(v2.x, v2.y);
                                } else {
                                    const float vs[2] = {v2.x, v2.y};
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 2u; ++j) {
                                        const uint32_t col = col_base + j;
                                        if (col < C) {
                                            const uint32_t h_idx = col / D;
                                            const uint32_t d_idx = col - h_idx * D;
                                            dst_h[((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx] = __float2half_rn(vs[j]);
                                        }
                                    }
                                }
                            } else if (vec_btc && col_base + 2u <= C) {
                                *reinterpret_cast<__half2*>(dst_h + size_t(row) * C + col_base) = __floats2half2_rn(v2.x, v2.y);
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j) {
                                    if (col_base + j < C) dst_h[size_t(row) * C + col_base + j] = __float2half_rn(vs[j]);
                                }
                            }
                        } else {
                            if (write_bhtd) {
                                if (vec_bhtd && col_base + 2u <= C) {
                                    const uint32_t h_idx = (D == 64u) ? (col_base >> 6) : (col_base / D);
                                    const uint32_t d_idx = (D == 64u) ? (col_base & 63u) : (col_base - h_idx * D);
                                    *reinterpret_cast<float2*>(dst + ((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx) = v2;
                                } else {
                                    const float vs[2] = {v2.x, v2.y};
                                    #pragma unroll
                                    for (uint32_t j = 0u; j < 2u; ++j) {
                                        const uint32_t col = col_base + j;
                                        if (col < C) {
                                            const uint32_t h_idx = col / D;
                                            const uint32_t d_idx = col - h_idx * D;
                                            dst[((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx] = vs[j];
                                        }
                                    }
                                }
                            } else if (vec_btc && col_base + 2u <= C) {
                                *reinterpret_cast<float2*>(dst + size_t(row) * C + col_base) = v2;
                            } else {
                                const float vs[2] = {v2.x, v2.y};
                                #pragma unroll
                                for (uint32_t j = 0u; j < 2u; ++j) {
                                    if (col_base + j < C) dst[size_t(row) * C + col_base + j] = vs[j];
                                }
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
template <bool IS_BF16 = false, bool IS_FP8=false>
__device__ __forceinline__ void fused_rms_fa_qkv_tc_128_impl(
    const __half* __restrict__ x_norm,
    const __half* __restrict__ wq, const float* __restrict__ bq,
    const __half* __restrict__ wk, const float* __restrict__ bk,
    const __half* __restrict__ wv, const float* __restrict__ bv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint4* __restrict__ smem_ab,
    uint32_t B, uint32_t T, uint32_t C, uint32_t H, uint32_t q_bthd
) {
    constexpr uint32_t BM         = 128u;
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t BK_H       = 32u;
    constexpr uint32_t BN_U4      = BN / 8u;
    constexpr uint32_t STAGE_A_U4 = (BM * BK_H) / 8u;
    constexpr uint32_t STAGE_B_U4 = (BN * BK_H) / 8u;

    if (blockIdx.z >= 3u || H == 0u || C == 0u || (C % H) != 0u) return;

    float acc[4][4][4] = {0.0f};
    {
        const uint32_t N   = B * T;
        const uint32_t proj_id = blockIdx.z;
        uint32_t pid_m, pid_n;
        gemm_swizzle_cta_cfg(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, 40u, pid_m, pid_n);
        const uint32_t block_m = pid_m * BM;
        const uint32_t block_n = pid_n * BN;
        if (block_m >= N || block_n >= C) return;

        const __half* W            = (proj_id == 0u) ? wq : ((proj_id == 1u) ? wk : wv);
        const uint32_t tid         = threadIdx.x;
        const uint32_t warp_id     = tid >> 5;
        const uint32_t lane        = tid & 31u;
        const uint32_t D           = C / H;
        const bool do_rope         = (D == 64u) && (proj_id < 2u) && (rope_cos != nullptr) && (rope_sin != nullptr);
        const uint32_t warp_m_base = (warp_id >> 2) * 64u;
        const uint32_t warp_n_base = (warp_id & 3u) * 32u;
        const uint32_t b_col_lds   = do_rope
            ? (((warp_id & 2u) << 5) + ((warp_id & 1u) << 4) + ((lane & 16u) << 1) + (lane & 8u))
            : (warp_n_base + (lane & 24u));
        constexpr uint32_t NUM_STAGES = (IS_BF16 || IS_FP8) ? 3u : 2u;
        const uint32_t smem_u32    = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ab));
        const uint32_t swz_k_u4    = swz_h_kmajor_u4(tid >> 2, tid & 3u);
        const uint32_t a_sts_base  = smem_u32 + (swz_k_u4 << 4);
        const uint32_t b_sts_base  = smem_u32 + (NUM_STAGES * STAGE_A_U4 * 16u) + ((IS_FP8
            ? swz_k_u4
            : swz_h_mnmajor_u4(tid / BN_U4, tid % BN_U4)) << 4);
        const uint32_t a_lds_off   = ((IS_BF16 || IS_FP8)
            ? swz_h_kmajor_u4(warp_m_base + (lane & 15u), lane >> 4)
            : swz_h_kmajor_u4(warp_m_base + lane, 0u)) << 4;
        const uint32_t b_lds_off   = (IS_FP8
            ? swz_h_kmajor_u4(b_col_lds | (lane & 7u), 0u)
            : swz_h_mnmajor_u4(lane & 7u, b_col_lds >> 3)) << 4;
        const bool vec_x           = ((C & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u);
        const bool vec_w           = ((C & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
        const bool full_tile       = vec_x && vec_w && (block_m + BM <= N) && (block_n + BN <= C) && ((C & 31u) == 0u);

        auto compute_stage = [&](uint32_t rs) {
            const uint32_t as_r = smem_u32 + rs * (STAGE_A_U4 * 16u);
            const uint32_t bs_r = smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs * STAGE_B_U4) * 16u;
            if constexpr (IS_BF16) {
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    uint32_t fb0[4], fb1[4], fa[2][4];
                    tc_ldmatrix_x4_trans_addr(fb0, bs_r + b_lds_off + (ki * 2u) * 2048u);
                    tc_ldmatrix_x4_trans_addr(fb1, bs_r + b_lds_off + (ki * 2u + 1u) * 2048u);
                    tc_ldmatrix_x4_addr(fa[0], as_r + (a_lds_off ^ (ki * 32u)));
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < 3u)
                            tc_ldmatrix_x4_addr(fa[(mi + 1u) & 1u], as_r + (a_lds_off ^ (ki * 32u)) + (mi + 1u) * 1024u);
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
                    tc_ldmatrix_x4_trans_addr(fb, bs_r + b_lds_off + ks * 2048u);
                    tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)));
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                    tc_ldmatrix_x4_addr(fa, as_r + (a_lds_off ^ (ks * 16u)) + 2048u);
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms)
                        #pragma unroll
                        for (int nj = 0; nj < 4; ++nj)
                            tc_mma_m16n8k8_t<false>(acc[2 + ms][nj], fa[ms * 2], fa[ms * 2 + 1], fb[nj]);
                }
            }
        };

        if constexpr (IS_FP8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
            const uint8_t* a_u8   = reinterpret_cast<const uint8_t*>(x_norm);
            const uint8_t* b_u8   = reinterpret_cast<const uint8_t*>(W);
            const float* sfa      = reinterpret_cast<const float*>(a_u8 + ((size_t(N) * C + 15u) & ~size_t(15u)));
            const float* sfb      = reinterpret_cast<const float*>(b_u8 + ((size_t(C) * C + 15u) & ~size_t(15u)));
            const uint32_t num_kb = C >> 7, m_str = (N + 3u) & ~3u;
            const uint32_t r_ld   = tid >> 2, c_b = (tid & 3u) << 4;
            const uint32_t gm_ld0 = block_m + r_ld, gm_ld1 = gm_ld0 + 64u;
            const bool pa0 = (gm_ld0 < N), pa1 = (gm_ld1 < N);
            const uint8_t* a_r0 = a_u8 + (pa0 ? size_t(gm_ld0) * C : 0u) + c_b;
            const uint8_t* a_r1 = a_u8 + (pa1 ? size_t(gm_ld1) * C : 0u) + c_b;
            const uint8_t* b_r0 = b_u8 + size_t(block_n + r_ld) * C + c_b;
            const uint8_t* b_r1 = b_r0 + size_t(64u) * C;
            const float* sfb_n  = sfb + size_t(block_n >> 7) * num_kb;
            auto issue_half = [&](uint32_t ws, uint32_t hi) {
                const size_t ko = size_t(hi) << 6;
                uint4* as_p = smem_ab + ws * STAGE_A_U4 + swz_k_u4;
                const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                cp_async_cg_16B_pred(as_p,        a_r0 + ko, pa0);
                cp_async_cg_16B_pred(as_p + 256u, a_r1 + ko, pa1);
                cp_async_cg_16B(bs_w,         b_r0 + ko);
                cp_async_cg_16B(bs_w + 4096u, b_r1 + ko);
            };
            issue_half(0u, 0u); cp_async_commit();
            issue_half(1u, 1u); cp_async_commit();
            if (num_kb > 1u) { issue_half(2u, 2u); cp_async_commit(); cp_async_wait<1>(); }
            else { cp_async_wait<0>(); }
            __syncthreads();
            uint32_t rs0 = 0u, rs1 = 1u;
            for (uint32_t kb = 0u; kb < num_kb; ++kb) {
                const float sb_k = __ldg(&sfb_n[kb]);
                const float* sfa_k = sfa + size_t(kb) * m_str;
                const uint32_t as_rs[2] = {smem_u32 + rs0 * (STAGE_A_U4 * 16u), smem_u32 + rs1 * (STAGE_A_U4 * 16u)};
                const uint32_t bs_rs[2] = {
                    smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs0 * STAGE_B_U4) * 16u,
                    smem_u32 + (NUM_STAGES * STAGE_A_U4 + rs1 * STAGE_B_U4) * 16u
                };
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    float t_acc[4][4] = {0.f};
                    #pragma unroll
                    for (uint32_t hs = 0u; hs < 2u; ++hs) {
                        #pragma unroll
                        for (uint32_t ki = 0u; ki < 2u; ++ki) {
                            uint32_t fa[4], fb0[4], fb1[4];
                            tc_ldmatrix_x4_addr(fb0, bs_rs[hs] + (b_lds_off ^ ((ki * 2u) * 16u)));
                            tc_ldmatrix_x4_addr(fb1, bs_rs[hs] + (b_lds_off ^ ((ki * 2u + 1u) * 16u)));
                            tc_ldmatrix_x4_addr(fa,  as_rs[hs] + (a_lds_off ^ (ki * 32u)) + mi * 1024u);
                            #pragma unroll
                            for (int nj = 0; nj < 4; ++nj)
                                tc_mma_m16n8k32_e4m3(t_acc[nj], fa[0], fa[1], fa[2], fa[3], fb0[nj], fb1[nj]);
                        }
                    }
                    const uint32_t gm0 = block_m + warp_m_base + mi * 16u + (lane >> 2);
                    const float sc0 = ((gm0 < N) ? __ldg(&sfa_k[gm0]) : 0.0f) * sb_k;
                    const float sc1 = ((gm0 + 8u < N) ? __ldg(&sfa_k[gm0 + 8u]) : 0.0f) * sb_k;
                    #pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        acc[mi][nj][0] = __fmaf_rn(t_acc[nj][0], sc0, acc[mi][nj][0]);
                        acc[mi][nj][1] = __fmaf_rn(t_acc[nj][1], sc0, acc[mi][nj][1]);
                        acc[mi][nj][2] = __fmaf_rn(t_acc[nj][2], sc1, acc[mi][nj][2]);
                        acc[mi][nj][3] = __fmaf_rn(t_acc[nj][3], sc1, acc[mi][nj][3]);
                    }
                }
                if (kb + 1u < num_kb) {
                    __syncthreads();
                    issue_half(rs0, kb * 2u + 3u); cp_async_commit();
                    if (kb + 2u < num_kb) { issue_half(rs1, kb * 2u + 4u); cp_async_commit(); cp_async_wait<1>(); }
                    else { cp_async_wait<0>(); }
                    __syncthreads();
                    const uint32_t wp = 3u - rs0 - rs1;
                    rs1 = rs0; rs0 = wp;
                }
            }
#endif
        } else if (full_tile) {
            const __half* a_ptr = x_norm + size_t(block_m + (tid >> 2)) * C + ((tid & 3u) << 3);
            const __half* b_ptr = W + size_t(tid / BN_U4) * C + block_n + (tid % BN_U4) * 8u;
            if constexpr (IS_BF16) {
                auto issue_stage = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it)
                        cp_async_cg_16B(as_w + it * 4096u, a_ptr + size_t(it * 64u) * C);
                    a_ptr += BK_H;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        cp_async_cg_16B(bs_w + it * 4096u, b_ptr);
                        b_ptr += size_t(16u) * C;
                    }
                };
                const uint32_t num_kt = C >> 5;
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
                uint4 ldg_a[2], ldg_b[2];
                auto fetch_next_ab = [&]() {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it)
                        ldg_a[it] = __ldg(reinterpret_cast<const uint4*>(a_ptr + size_t(it * 64u) * C));
                    a_ptr += BK_H;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        ldg_b[it] = __ldg(reinterpret_cast<const uint4*>(b_ptr));
                        b_ptr += size_t(16u) * C;
                    }
                };
                auto store_ab_smem = [&](uint32_t ws) {
                    const uint32_t as_w = a_sts_base + ws * (STAGE_A_U4 * 16u);
                    const uint32_t bs_w = b_sts_base + ws * (STAGE_B_U4 * 16u);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) tc_sts_v4(as_w + it * 4096u, ldg_a[it]);
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) tc_sts_v4(bs_w + it * 4096u, ldg_b[it]);
                };

                fetch_next_ab();
                store_ab_smem(0u);
                __syncthreads();

                uint32_t stg = 0u;
                for (uint32_t rem = C >> 5; rem > 0u; --rem) {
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
            for (uint32_t kt = 0u; kt < C; kt += BK_H) {
                {
                    const uint32_t t = threadIdx.x;
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        const uint32_t lin = t + it * 256u;
                        const uint32_t gm = block_m + (lin >> 2), gk = kt + ((lin & 3u) << 3);
                        const size_t base = size_t(gm) * C + gk;
                        uint4 va;
                        if (vec_x && gm < N && gk + 8u <= C) {
                            va = __ldg(reinterpret_cast<const uint4*>(x_norm + base));
                        } else {
                            Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (gm < N) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) if (gk + j < C) tmp.h[j] = x_norm[base + j];
                            }
                            va = tmp.u4;
                        }
                        tc_sts_v4(a_sts_base + it * 4096u, va);
                    }
                    #pragma unroll
                    for (uint32_t it = 0u; it < 2u; ++it) {
                        const uint32_t lin = t + it * 256u;
                        const uint32_t gk = kt + lin / BN_U4, gn = block_n + (lin % BN_U4) * 8u;
                        const size_t base = size_t(gk) * C + gn;
                        uint4 vb;
                        if (vec_w && gk < C && gn + 8u <= C) {
                            vb = __ldg(reinterpret_cast<const uint4*>(W + base));
                        } else {
                            Half8U4 tmp; tmp.u4 = make_uint4(0u, 0u, 0u, 0u);
                            if (gk < C) {
                                #pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) if (gn + j < C) tmp.h[j] = W[base + j];
                            }
                            vb = tmp.u4;
                        }
                        tc_sts_v4(b_sts_base + it * 4096u, vb);
                    }
                }
                __syncthreads();
                compute_stage(0u);
                __syncthreads();
            }
        }
    }

    if (q_bthd & 2u) {
        fused_rms_fa_qkv_tc_epi<true, IS_BF16, IS_FP8>(
            acc, x_norm, wq, bq, wk, bk, wv, bv,
            q_out, k_out, v_out, rope_cos, rope_sin, B, T, C, H, q_bthd);
    } else {
        fused_rms_fa_qkv_tc_epi<false, IS_BF16, IS_FP8>(
            acc, x_norm, wq, bq, wk, bk, wv, bv,
            q_out, k_out, v_out, rope_cos, rope_sin, B, T, C, H, q_bthd);
    }
}
#endif

__global__ __launch_bounds__(256, 2) void fused_rms_fa_qkv_tc_128_kernel(
    const __half* __restrict__ x_norm,
    const __half* __restrict__ wq, const float* __restrict__ bq,
    const __half* __restrict__ wk, const float* __restrict__ bk,
    const __half* __restrict__ wv, const float* __restrict__ bv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint32_t B, uint32_t T, uint32_t C, uint32_t H, uint32_t q_bthd
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    extern __shared__ __align__(16) uint8_t smem_bytes_raw[];
    uint4* smem_ab = reinterpret_cast<uint4*>(smem_bytes_raw);
#if __CUDA_ARCH__ >= 890
    if (q_bthd & 8u) {
        if (q_bthd & 4u)
            fused_rms_fa_qkv_tc_128_impl<true, true>(
                x_norm, wq, bq, wk, bk, wv, bv,
                q_out, k_out, v_out, rope_cos, rope_sin, smem_ab, B, T, C, H, q_bthd);
        else
            fused_rms_fa_qkv_tc_128_impl<false, true>(
                x_norm, wq, bq, wk, bk, wv, bv,
                q_out, k_out, v_out, rope_cos, rope_sin, smem_ab, B, T, C, H, q_bthd);
        return;
    }
#endif
#if __CUDA_ARCH__ >= 800
    if (q_bthd & 4u) {
        fused_rms_fa_qkv_tc_128_impl<true>(
            x_norm, wq, bq, wk, bk, wv, bv,
            q_out, k_out, v_out, rope_cos, rope_sin, smem_ab, B, T, C, H, q_bthd);
        return;
    }
#endif
    fused_rms_fa_qkv_tc_128_impl<false>(
        x_norm, wq, bq, wk, bk, wv, bv,
        q_out, k_out, v_out, rope_cos, rope_sin, smem_ab, B, T, C, H, q_bthd);
#else
    (void)x_norm; (void)wq; (void)bq; (void)wk; (void)bk; (void)wv; (void)bv;
    (void)q_out; (void)k_out; (void)v_out; (void)rope_cos; (void)rope_sin;
    (void)B; (void)T; (void)C; (void)H; (void)q_bthd;
#endif
}

__global__ __launch_bounds__(256, 2) void fused_rms_fa_qkv_128_kernel(
    const float* __restrict__ x,
    const float* __restrict__ wq, const float* __restrict__ bq,
    const float* __restrict__ wk, const float* __restrict__ bk,
    const float* __restrict__ wv, const float* __restrict__ bv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    uint32_t B, uint32_t T, uint32_t C, uint32_t H,
    uint32_t eps_bits, uint32_t q_bthd
) {
    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK = 8u;
    constexpr uint32_t PAD = 4u;

    const uint32_t proj_id = blockIdx.z;
    const uint32_t N = B * T;
    if (proj_id >= 3u || H == 0u || C == 0u || (C % H) != 0u) return;

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta<8u>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, pid_m, pid_n);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_n = pid_n * BN;
    if (block_m >= N || block_n >= C) return;

    const uint32_t D = C / H;
    const float eps = __uint_as_float(eps_bits);
    const float* W = (proj_id == 0u) ? wq : ((proj_id == 1u) ? wk : wv);
    const float* bias = (proj_id == 0u) ? bq : ((proj_id == 1u) ? bk : bv);
    float* dst = (proj_id == 0u) ? q_out : ((proj_id == 1u) ? k_out : v_out);
    const bool write_bhtd = (proj_id != 0u) || (q_bthd == 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp_id >> 2) * 64u + (lane >> 2) * 4u;
    const uint32_t m1 = m0 + 32u;
    const uint32_t n0 = (warp_id & 3u) * 32u + (lane & 3u) * 4u;
    const uint32_t n1 = n0 + 16u;

    __shared__ alignas(16) float As[2][BK][BM + PAD];
    __shared__ alignas(16) float Bs[2][BK][BN + PAD];
    __shared__ float inv_rms_s[BM];

    const bool vec_x = ((C & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool vec_w = ((C & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);

    for (uint32_t r = warp_id; r < BM; r += 8u) {
        const uint32_t gm = block_m + r;
        float sum_sq = 0.0f;
        if (gm < N) {
            const float* x_row = x + size_t(gm) * C;
            if (vec_x) {
                const float4* x4 = reinterpret_cast<const float4*>(x_row);
                const uint32_t c4 = C >> 2;
                for (uint32_t i = lane; i < c4; i += 32u) {
                    float4 v = __ldg(&x4[i]);
                    sum_sq = fmaf(v.x, v.x, sum_sq);
                    sum_sq = fmaf(v.y, v.y, sum_sq);
                    sum_sq = fmaf(v.z, v.z, sum_sq);
                    sum_sq = fmaf(v.w, v.w, sum_sq);
                }
            } else {
                for (uint32_t c = lane; c < C; c += 32u) {
                    float v = x_row[c];
                    sum_sq = fmaf(v, v, sum_sq);
                }
            }
            sum_sq = warp_allreduce_sum(sum_sq);
        }
        if (lane == 0u) inv_rms_s[r] = (gm < N) ? rsqrtf(sum_sq / float(C) + eps) : 0.0f;
    }
    __syncthreads();

    auto load_a = [&](uint32_t k0) -> float4 {
        const uint32_t r = tid >> 1;
        const uint32_t c = (tid & 1u) * 4u;
        const uint32_t gm = block_m + r;
        const uint32_t gk = k0 + c;
        if (gm >= N) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float s = inv_rms_s[r];
        const size_t base = size_t(gm) * C;
        if (vec_x && gk + 4u <= C) {
            float4 v = __ldg(reinterpret_cast<const float4*>(x + base + gk));
            return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
        }
        return make_float4(
            (gk + 0u < C) ? (x[base + gk + 0u] * s) : 0.0f,
            (gk + 1u < C) ? (x[base + gk + 1u] * s) : 0.0f,
            (gk + 2u < C) ? (x[base + gk + 2u] * s) : 0.0f,
            (gk + 3u < C) ? (x[base + gk + 3u] * s) : 0.0f);
    };

    auto store_a = [&](uint32_t stage, const float4& v) {
        const uint32_t r = tid >> 1;
        const uint32_t c = (tid & 1u) * 4u;
        As[stage][c + 0u][r] = v.x;
        As[stage][c + 1u][r] = v.y;
        As[stage][c + 2u][r] = v.z;
        As[stage][c + 3u][r] = v.w;
    };

    auto load_b = [&](uint32_t k0) -> float4 {
        const uint32_t r = tid >> 5;
        const uint32_t c = (tid & 31u) * 4u;
        const uint32_t gk = k0 + r;
        const uint32_t gn = block_n + c;
        if (gk >= C) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const size_t base = size_t(gk) * C;
        if (vec_w && gn + 4u <= C) return __ldg(reinterpret_cast<const float4*>(W + base + gn));
        return make_float4(
            (gn + 0u < C) ? W[base + gn + 0u] : 0.0f,
            (gn + 1u < C) ? W[base + gn + 1u] : 0.0f,
            (gn + 2u < C) ? W[base + gn + 2u] : 0.0f,
            (gn + 3u < C) ? W[base + gn + 3u] : 0.0f);
    };

    float acc[8][8] = {0.0f};
    const uint32_t total_kt = (C + BK - 1u) / BK;

    float4 ldg_a = load_a(0u);
    float4 ldg_b = load_b(0u);
    store_a(0u, ldg_a);
    *reinterpret_cast<float4*>(&Bs[0][tid >> 5][(tid & 31u) * 4u]) = ldg_b;
    __syncthreads();

    uint32_t read_stage = 0u;
    for (uint32_t kt = 0u; kt < total_kt; ++kt) {
        const uint32_t next_kt = kt + 1u;
        if (next_kt < total_kt) {
            ldg_a = load_a(next_kt * BK);
            ldg_b = load_b(next_kt * BK);
        }

        #pragma unroll
        for (int kk = 0; kk < int(BK); ++kk) {
            const float4 fa0 = *reinterpret_cast<const float4*>(&As[read_stage][kk][m0]);
            const float4 fa1 = *reinterpret_cast<const float4*>(&As[read_stage][kk][m1]);
            const float4 fb0 = *reinterpret_cast<const float4*>(&Bs[read_stage][kk][n0]);
            const float4 fb1 = *reinterpret_cast<const float4*>(&Bs[read_stage][kk][n1]);
            gemm_fma_8x8(acc, fa0, fa1, fb0, fb1);
        }

        if (next_kt < total_kt) {
            const uint32_t write_stage = read_stage ^ 1u;
            store_a(write_stage, ldg_a);
            *reinterpret_cast<float4*>(&Bs[write_stage][tid >> 5][(tid & 31u) * 4u]) = ldg_b;
            __syncthreads();
            read_stage = write_stage;
        }
    }

    float bias_reg[8] = {0.0f};
    if (bias) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t c0 = block_n + n0 + uint32_t(j);
            uint32_t c1 = block_n + n1 + uint32_t(j);
            bias_reg[j]     = (c0 < C) ? __ldg(&bias[c0]) : 0.0f;
            bias_reg[j + 4] = (c1 < C) ? __ldg(&bias[c1]) : 0.0f;
        }
    }

    const bool dst_aligned = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    const bool vec_bhtd = dst_aligned && ((D & 3u) == 0u);
    const bool vec_btc = dst_aligned && ((C & 3u) == 0u);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row = block_m + ((i < 4) ? (m0 + uint32_t(i)) : (m1 + uint32_t(i - 4)));
        if (row >= N) continue;
        const uint32_t b_idx = row / T;
        const uint32_t t_idx = row - b_idx * T;

        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t col_base = block_n + ((q == 0) ? n0 : n1);
            const int jb = q * 4;
            float4 v4 = make_float4(
                acc[i][jb]     + bias_reg[jb],
                acc[i][jb + 1] + bias_reg[jb + 1],
                acc[i][jb + 2] + bias_reg[jb + 2],
                acc[i][jb + 3] + bias_reg[jb + 3]);

            if (write_bhtd) {
                if (vec_bhtd && col_base + 4u <= C) {
                    const uint32_t h_idx = col_base / D;
                    const uint32_t d_idx = col_base - h_idx * D;
                    *reinterpret_cast<float4*>(dst + ((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx) = v4;
                } else {
                    const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t col = col_base + uint32_t(j);
                        if (col < C) {
                            const uint32_t h_idx = col / D;
                            const uint32_t d_idx = col - h_idx * D;
                            dst[((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx] = vals[j];
                        }
                    }
                }
            } else if (vec_btc && col_base + 4u <= C) {
                *reinterpret_cast<float4*>(dst + size_t(row) * C + col_base) = v4;
            } else {
                const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (col_base + uint32_t(j) < C) dst[size_t(row) * C + col_base + uint32_t(j)] = vals[j];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 3) void fused_rms_fa_qkv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ wq, const float* __restrict__ bq,
    const float* __restrict__ wk, const float* __restrict__ bk,
    const float* __restrict__ wv, const float* __restrict__ bv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    uint32_t B, uint32_t T, uint32_t C, uint32_t H,
    uint32_t eps_bits, uint32_t q_bthd
) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BK = 8u;
    constexpr uint32_t PAD = 4u;

    const uint32_t proj_id = blockIdx.z;
    const uint32_t N = B * T;
    if (proj_id >= 3u || H == 0u || C == 0u || (C % H) != 0u) return;

    uint32_t pid_m, pid_n;
    gemm_swizzle_cta<8u>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, pid_m, pid_n);
    const uint32_t block_m = pid_m * BM;
    const uint32_t block_n = pid_n * BN;
    if (block_m >= N || block_n >= C) return;

    const uint32_t D = C / H;
    const float eps = __uint_as_float(eps_bits);
    const float* W = (proj_id == 0u) ? wq : ((proj_id == 1u) ? wk : wv);
    const float* bias = (proj_id == 0u) ? bq : ((proj_id == 1u) ? bk : bv);
    float* dst = (proj_id == 0u) ? q_out : ((proj_id == 1u) ? k_out : v_out);
    const bool write_bhtd = (proj_id != 0u) || (q_bthd == 0u);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m0 = (warp_id >> 2) * 32u + (lane >> 2) * 4u;
    const uint32_t n0 = (warp_id & 3u) * 16u + (lane & 3u) * 4u;

    __shared__ alignas(16) float As[2][BK][BM + PAD];
    __shared__ alignas(16) float Bs[2][BK][BN + PAD];
    __shared__ float inv_rms_s[BM];

    const bool vec_x = ((C & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool vec_w = ((C & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);

    for (uint32_t r = warp_id; r < BM; r += 8u) {
        const uint32_t gm = block_m + r;
        float sum_sq = 0.0f;
        if (gm < N) {
            const float* x_row = x + size_t(gm) * C;
            for (uint32_t c = lane; c < C; c += 32u) {
                float v = x_row[c];
                sum_sq = fmaf(v, v, sum_sq);
            }
            sum_sq = warp_allreduce_sum(sum_sq);
        }
        if (lane == 0u) inv_rms_s[r] = (gm < N) ? rsqrtf(sum_sq / float(C) + eps) : 0.0f;
    }
    __syncthreads();

    auto load_ab = [&](uint32_t k0) -> float4 {
        if (tid < 128u) {
            const uint32_t r = tid >> 1;
            const uint32_t c = (tid & 1u) * 4u;
            const uint32_t gm = block_m + r;
            const uint32_t gk = k0 + c;
            if (gm >= N) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float s = inv_rms_s[r];
            const size_t base = size_t(gm) * C;
            if (vec_x && gk + 4u <= C) {
                float4 v = *reinterpret_cast<const float4*>(x + base + gk);
                return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
            }
            return make_float4(
                (gk + 0u < C) ? (x[base + gk + 0u] * s) : 0.0f,
                (gk + 1u < C) ? (x[base + gk + 1u] * s) : 0.0f,
                (gk + 2u < C) ? (x[base + gk + 2u] * s) : 0.0f,
                (gk + 3u < C) ? (x[base + gk + 3u] * s) : 0.0f);
        } else {
            const uint32_t ltid = tid - 128u;
            const uint32_t r = ltid >> 4;
            const uint32_t c = (ltid & 15u) * 4u;
            const uint32_t gk = k0 + r;
            const uint32_t gn = block_n + c;
            if (gk >= C) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t base = size_t(gk) * C;
            if (vec_w && gn + 4u <= C) return *reinterpret_cast<const float4*>(W + base + gn);
            return make_float4(
                (gn + 0u < C) ? W[base + gn + 0u] : 0.0f,
                (gn + 1u < C) ? W[base + gn + 1u] : 0.0f,
                (gn + 2u < C) ? W[base + gn + 2u] : 0.0f,
                (gn + 3u < C) ? W[base + gn + 3u] : 0.0f);
        }
    };

    auto store_ab = [&](uint32_t stage, const float4& v) {
        if (tid < 128u) {
            const uint32_t r = tid >> 1;
            const uint32_t c = (tid & 1u) * 4u;
            As[stage][c + 0u][r] = v.x;
            As[stage][c + 1u][r] = v.y;
            As[stage][c + 2u][r] = v.z;
            As[stage][c + 3u][r] = v.w;
        } else {
            const uint32_t ltid = tid - 128u;
            *reinterpret_cast<float4*>(&Bs[stage][ltid >> 4][(ltid & 15u) * 4u]) = v;
        }
    };

    float acc[4][4] = {0.0f};
    const uint32_t total_kt = (C + BK - 1u) / BK;

    float4 ldg_v = load_ab(0u);
    store_ab(0u, ldg_v);
    __syncthreads();

    uint32_t read_stage = 0u;
    for (uint32_t kt = 0u; kt < total_kt; ++kt) {
        const uint32_t next_kt = kt + 1u;
        if (next_kt < total_kt) ldg_v = load_ab(next_kt * BK);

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

        if (next_kt < total_kt) {
            const uint32_t write_stage = read_stage ^ 1u;
            store_ab(write_stage, ldg_v);
            __syncthreads();
            read_stage = write_stage;
        }
    }

    float bias_reg[4] = {0.0f};
    if (bias) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t col = block_n + n0 + uint32_t(j);
            bias_reg[j] = (col < C) ? __ldg(&bias[col]) : 0.0f;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t row = block_m + m0 + uint32_t(i);
        if (row >= N) continue;
        const uint32_t b_idx = row / T;
        const uint32_t t_idx = row - b_idx * T;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t col = block_n + n0 + uint32_t(j);
            if (col >= C) continue;
            float val = acc[i][j] + bias_reg[j];
            if (write_bhtd) {
                const uint32_t h_idx = col / D;
                const uint32_t d_idx = col - h_idx * D;
                dst[((size_t(b_idx) * H + h_idx) * T + t_idx) * D + d_idx] = val;
            } else {
                dst[size_t(row) * C + col] = val;
            }
        }
    }
}
