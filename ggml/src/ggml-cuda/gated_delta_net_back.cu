#include "gated_delta_net_back.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/convert.cuh"

// The backward of the gated delta rule, one CUDA block per (sequence, head), in the math of
// the CPU reference (ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net_back_f32), with
// the state kept transposed as M[j][i] = S[i][j]:
//
//   S'  = a (.) S_prev          a = exp(g), a scalar or, for KDA, per row i
//   u   = S'^T k,  delta = beta (v - u),  S = S' + k delta^T,  o = scale S^T q
//
// run in reverse carrying dS. Thread j owns row j of M / M' / dM, so every row-local sum
// (u_j, dd_j, the M update) is a plain loop over i in that thread; the column sums the
// backward needs (dq_i, dk_i, the KDA dg_i) go through shared accumulators with each thread
// adding at a diagonal offset (i = j + s mod S_v at step s), so no two threads touch one
// address in the same step. The forward states are recomputed from CHECKPOINTS (see below)
// ((T + 1) x S_v^2 per block): the backward needs every S and S', and inverting the decay
// would divide by exp(g). dq and dk are accumulated with atomics because q and k are shared
// across the heads that broadcast over them.
//
// S_v <= 128. M' and dM are row-private, so they live in the block's global scratch.
//
// CHECKPOINTED RECOMPUTE (Continuum card f4fc77c2, Cormac on llama.cpp#10): storing every
// state cost (T + 1) x S_v^2 floats per (sequence, head) — 67 MB at T = 1024, S_v = 128,
// GBs per call on a 27B's delta-net layer. The forward now keeps a two-slot working state
// and saves a checkpoint every C tokens (C ~ sqrt(T), chosen by the host); the backward
// walks the segments last to first, re-running each segment forward from its checkpoint
// into a (C + 1)-state scratch before walking it back. ceil(T / C) + C + 1 states per
// block instead of T + 1 (65 vs 1025 at T = 1024), for one extra forward of compute.
// A row of the state depends only on the same row of the previous state, so thread j
// recomputes its own row with no cross-thread dependency beyond the shared a, k, v loads.

template <typename T_in, int S_v>
__global__ void __launch_bounds__(S_v)
gated_delta_net_back_cuda(
        const T_in * __restrict__ q,     const T_in * __restrict__ k,     const T_in * __restrict__ v,
        const float * __restrict__ g,     const float * __restrict__ beta,  const float * __restrict__ s0,
        const float * __restrict__ grad,  float * ckpt,  float * seg,  // written and re-read in this kernel: no __restrict__ (the read-only cache could serve a stale row)
        float * __restrict__ dq,  float * __restrict__ dk,  float * __restrict__ dv,
        float * __restrict__ dg,  float * __restrict__ db,  float * __restrict__ ds,
        const int64_t H, const int64_t T, const int64_t n_seqs,
        const int64_t neq1, const int64_t neq3, const int64_t nek1, const int64_t nek3,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int      kda, const int K, const float scale, const int64_t C, const int zero_snapshot) {
    constexpr int SS = S_v * S_v;


    __shared__ float a_s[S_v], q_s[S_v], k_s[S_v], v_s[S_v], gy_s[S_v];
    __shared__ float delta_s[S_v], u_s[S_v], dd_s[S_v], du_s[S_v];
    __shared__ float acc_dq[S_v], acc_dk[S_v], acc_dg[S_v];
    __shared__ float red[S_v];

    const int     j    = threadIdx.x;
    const int64_t iv1  = blockIdx.x;  // head
    const int64_t iv3  = blockIdx.y;  // sequence
    const int64_t rq3  = n_seqs / neq3;
    const int64_t rk3  = n_seqs / nek3;
    const int64_t neg0 = kda ? S_v : 1;

    // this block's checkpoints (one per segment of C tokens: the state before its first
    // token) and its segment scratch (C + 1 states)
    const int64_t n_ck = (T + C - 1) / C;
    ckpt += (iv3 * H + iv1) * n_ck * SS;
    seg  += (iv3 * H + iv1) * (C + 3) * SS;
    // S' for the current step and the dS carried backward, row j at X + j*S_v, in the
    // block's global scratch (after the C + 1 segment states): each row is touched only
    // by its own thread, and 2 x S_v^2 floats (128 KB at S_v = 128) exceeds the static
    // shared-memory cap.
    float * Mp = seg + (C + 1) * SS;
    float * dM = Mp + SS;


    const float * s0_blk = s0 + iv3 * H * SS + iv1 * SS;
    const int64_t snap   = (int64_t) SS * H * n_seqs;
    const float * gy_all = grad;
    const float * gs_all = grad + (int64_t) S_v * H * T * n_seqs;

    auto q_at = [&](int64_t t) { return q + (iv3 / rq3) * sq3 + t * sq2 + (iv1 % neq1) * sq1; };
    auto k_at = [&](int64_t t) { return k + (iv3 / rk3) * sk3 + t * sk2 + (iv1 % nek1) * sk1; };
    auto v_at = [&](int64_t t) { return v + iv3 * sv3 + t * sv2 + iv1 * sv1; };
    auto g_at = [&](int64_t t) { return g + (iv3 * T + t) * H * neg0 + iv1 * neg0; };
    auto b_at = [&](int64_t t) { return beta[(iv3 * T + t) * H + iv1]; };


    // convert one input element to float (F32 pass-through, BF16 widen)
    auto to_f32 = [](auto v) {
        if constexpr (std::is_same_v<std::decay_t<decltype(v)>, ggml_bf16_t>) {
            // BF16 -> F32 is a bit shift of the exponent/mantissa
            const uint32_t bits = ((uint32_t) v.bits) << 16;
            float f;
            memcpy(&f, &bits, sizeof(f));
            return f;
        } else {
            return (float) v;
        }
    };

    // one forward step of row j: Mnext_j = a (.) Mprev_j + k delta_j, with a, k, v for token t
    // loaded into shared by every thread first
    auto fwd_step = [&](const float * Mprev, float * Mnext, int64_t t) {
        const float * g_t = g_at(t);
        a_s[j] = expf(kda ? g_t[j] : g_t[0]);
        k_s[j] = to_f32(k_at(t)[j]);
        v_s[j] = to_f32(v_at(t)[j]);
        __syncthreads();
        const float b = b_at(t);
        float u = 0.0f;
        // rows are 16-byte aligned (base alloc + multiples of S_v floats, S_v >= 16)
        #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
            const float4 mp = *reinterpret_cast<const float4 *>(Mprev + ii);
            const float4 a4 = *reinterpret_cast<const float4 *>(&a_s[ii]);
            const float4 k4 = *reinterpret_cast<const float4 *>(&k_s[ii]);
            u += mp.x * a4.x * k4.x + mp.y * a4.y * k4.y + mp.z * a4.z * k4.z + mp.w * a4.w * k4.w;
        }
        const float delta = (v_s[j] - u) * b;
        #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
            const float4 mp = *reinterpret_cast<const float4 *>(Mprev + ii);
            const float4 a4 = *reinterpret_cast<const float4 *>(&a_s[ii]);
            const float4 k4 = *reinterpret_cast<const float4 *>(&k_s[ii]);
            float4 nxt;
            nxt.x = mp.x * a4.x + k4.x * delta;
            nxt.y = mp.y * a4.y + k4.y * delta;
            nxt.z = mp.z * a4.z + k4.z * delta;
            nxt.w = mp.w * a4.w + k4.w * delta;
            *reinterpret_cast<float4 *>(Mnext + ii) = nxt;
        }
        __syncthreads();
    };

    // block-wide sum of one float per thread, result valid in every thread
    auto block_sum = [&](float x) {
        red[j] = x;
        __syncthreads();
        for (int stride = S_v / 2; stride > 0; stride >>= 1) {
            if (j < stride) {
                red[j] += red[j + stride];
            }
            __syncthreads();
        }
        const float r = red[0];
        __syncthreads();
        return r;
    };

    // ---- forward, checkpointing every C tokens -----------------------------------------
    #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
        *reinterpret_cast<float4 *>(seg + j * S_v + ii) = *reinterpret_cast<const float4 *>(s0_blk + j * S_v + ii);
    }
    for (int64_t t = 0; t < T; ++t) {
        float * cur = seg + (t & 1) * SS + j * S_v;
        float * nxt = seg + ((t + 1) & 1) * SS + j * S_v;
        if (t % C == 0) {
            float * ck = ckpt + (t / C) * SS + j * S_v;
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                *reinterpret_cast<float4 *>(ck + ii) = *reinterpret_cast<const float4 *>(cur + ii);
            }
        }
        fwd_step(cur, nxt, t);
    }

    // ---- backward, carrying dM ---------------------------------------------------------
    #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
        *reinterpret_cast<float4 *>(dM + j * S_v + ii) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    for (int64_t s = n_ck - 1; s >= 0; --s) {
    const int64_t t0 = s * C;
    const int64_t t1 = t0 + C < T ? t0 + C : T;
    // re-run this segment forward from its checkpoint: seg[x] = the state before token t0 + x
    {
        const float * ck = ckpt + s * SS + j * S_v;
        #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
            *reinterpret_cast<float4 *>(seg + j * S_v + ii) = *reinterpret_cast<const float4 *>(ck + ii);
        }
        for (int64_t tt = t0; tt < t1; ++tt) {
            fwd_step(seg + (tt - t0) * SS + j * S_v, seg + (tt - t0 + 1) * SS + j * S_v, tt);
        }
    }
    for (int64_t t = t1 - 1; t >= t0; --t) {
        const float * g_t = g_at(t);
        a_s[j]  = expf(kda ? g_t[j] : g_t[0]);
        q_s[j]  = to_f32(q_at(t)[j]);
        k_s[j]  = to_f32(k_at(t)[j]);
        v_s[j]  = to_f32(v_at(t)[j]);
        gy_s[j] = gy_all[((iv3 * T + t) * H + iv1) * S_v + j];
        acc_dq[j] = 0.0f;
        acc_dk[j] = 0.0f;
        acc_dg[j] = 0.0f;
        __syncthreads();

        const float   b     = b_at(t);
        float       * dMj   = dM + j * S_v;
        float       * Mpj   = Mp + j * S_v;
        const float * M1j   = seg + (t - t0 + 1) * SS + j * S_v;  // S after token t
        const float * M0j   = seg + (t - t0) * SS + j * S_v;      // S before token t

        // a snapshot slot that captured the state after token t
        const int64_t slot = T - 1 - t;
        if (!zero_snapshot && slot < K) {
            const float * gs = gs_all + slot * snap + (iv3 * H + iv1) * SS + j * S_v;
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                float4 d4 = *reinterpret_cast<float4 *>(dMj + ii);
                const float4 g4 = *reinterpret_cast<const float4 *>(gs + ii);
                d4.x += g4.x; d4.y += g4.y; d4.z += g4.z; d4.w += g4.w;
                *reinterpret_cast<float4 *>(dMj + ii) = d4;
            }
        }

        // o = scale S^T q:  dq_i += scale sum_j M[j][i] gy_j ;  dM[j][i] += scale gy_j q_i
        {
            const float gyj = gy_s[j];
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                float4 d4 = *reinterpret_cast<float4 *>(dMj + ii);
                const float4 q4 = *reinterpret_cast<const float4 *>(&q_s[ii]);
                const float c = scale * gyj;
                d4.x += c * q4.x; d4.y += c * q4.y; d4.z += c * q4.z; d4.w += c * q4.w;
                *reinterpret_cast<float4 *>(dMj + ii) = d4;
            }
            for (int s = 0; s < S_v; ++s) {
                const int i = (j + s) & (S_v - 1);
                atomicAdd(&acc_dq[i], M1j[i] * gyj);
            }
        }

        // recompute S', u, delta for this step
        float u = 0.0f;
        #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
            const float4 m4 = *reinterpret_cast<const float4 *>(M0j + ii);
            const float4 a4 = *reinterpret_cast<const float4 *>(&a_s[ii]);
            const float4 k4 = *reinterpret_cast<const float4 *>(&k_s[ii]);
            float4 mp;
            mp.x = m4.x * a4.x; mp.y = m4.y * a4.y; mp.z = m4.z * a4.z; mp.w = m4.w * a4.w;
            *reinterpret_cast<float4 *>(Mpj + ii) = mp;
            u += mp.x * k4.x + mp.y * k4.y + mp.z * k4.z + mp.w * k4.w;
        }
        u_s[j]     = u;
        delta_s[j] = (v_s[j] - u) * b;
        __syncthreads();

        // S = S' + k delta^T:  dd_j = sum_i dM[j][i] k_i ;  dk_i += sum_j dM[j][i] delta_j
        {
            float dd = 0.0f;
            const float dlj = delta_s[j];
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                const float4 d4 = *reinterpret_cast<const float4 *>(dMj + ii);
                const float4 k4 = *reinterpret_cast<const float4 *>(&k_s[ii]);
                dd += d4.x * k4.x + d4.y * k4.y + d4.z * k4.z + d4.w * k4.w;
            }
            for (int s = 0; s < S_v; ++s) {
                const int i = (j + s) & (S_v - 1);
                atomicAdd(&acc_dk[i], dMj[i] * dlj);
            }
            dd_s[j] = dd;
            // delta = beta (v - u):  dv_j = beta dd_j ;  du_j = -beta dd_j
            dv[((iv3 * T + t) * H + iv1) * S_v + j] = b * dd;
            du_s[j] = -b * dd;
        }
        __syncthreads();

        // dbeta = sum_j dd_j (v_j - u_j)
        {
            const float dbeta = block_sum(dd_s[j] * (v_s[j] - u_s[j]));
            if (j == 0) {
                db[(iv3 * T + t) * H + iv1] = dbeta;
            }
        }

        // u = S'^T k:  dM[j][i] += k_i du_j ;  dk_i += sum_j S'[j][i] du_j
        {
            const float duj = du_s[j];
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                float4 d4 = *reinterpret_cast<float4 *>(dMj + ii);
                const float4 k4 = *reinterpret_cast<const float4 *>(&k_s[ii]);
                d4.x += k4.x * duj; d4.y += k4.y * duj; d4.z += k4.z * duj; d4.w += k4.w * duj;
                *reinterpret_cast<float4 *>(dMj + ii) = d4;
            }
            for (int s = 0; s < S_v; ++s) {
                const int i = (j + s) & (S_v - 1);
                atomicAdd(&acc_dk[i], Mpj[i] * duj);
            }
        }

        // S' = a (.) S_prev:  dg = sum dS' (.) S' (per row i for KDA, one scalar otherwise),
        // then dS_prev = a (.) dS'
        {
            float dg_local = 0.0f;
            if (kda) {
                // dg_i uses dM before the a_s scaling below
                for (int s = 0; s < S_v; ++s) {
                    const int i = (j + s) & (S_v - 1);
                    atomicAdd(&acc_dg[i], dMj[i] * Mpj[i]);
                }
            }
            #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
                float4 d4 = *reinterpret_cast<float4 *>(dMj + ii);
                const float4 m4 = *reinterpret_cast<const float4 *>(Mpj + ii);
                const float4 a4 = *reinterpret_cast<const float4 *>(&a_s[ii]);
                if (!kda) {
                    dg_local += d4.x * m4.x + d4.y * m4.y + d4.z * m4.z + d4.w * m4.w;
                }
                d4.x *= a4.x; d4.y *= a4.y; d4.z *= a4.z; d4.w *= a4.w;
                *reinterpret_cast<float4 *>(dMj + ii) = d4;
            }
            if (!kda) {
                const float dg0 = block_sum(dg_local);
                if (j == 0) {
                    dg[(iv3 * T + t) * H + iv1] = dg0;
                }
            }
        }
        __syncthreads();

        // the column sums of this step: dq/dk are shared across broadcast heads, dg is ours
        atomicAdd(&dq[(((iv3 / rq3) * T + t) * neq1 + iv1 % neq1) * S_v + j], scale * acc_dq[j]);
        atomicAdd(&dk[(((iv3 / rk3) * T + t) * nek1 + iv1 % nek1) * S_v + j], acc_dk[j]);
        if (kda) {
            dg[((iv3 * T + t) * H + iv1) * S_v + j] = acc_dg[j];
        }
        __syncthreads();
    }
    }

    // the initial state's gradient
    #pragma unroll
    for (int ii = 0; ii < S_v; ii += 4) {
        *reinterpret_cast<float4 *>(ds + (iv3 * H + iv1) * SS + j * S_v + ii) =
            *reinterpret_cast<const float4 *>(dM + j * S_v + ii);
    }
}

bool ggml_cuda_gated_delta_net_back_supported(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2],
                      * g = dst->src[3], * b = dst->src[4], * s = dst->src[5], * gr = dst->src[6];
    for (const ggml_tensor * t : { g, b, s, gr }) {
        if (t == nullptr || t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    // q, k and v may be F32 or BF16 (the forward kernel accepts both); all three must agree
    if (q == nullptr || k == nullptr || v == nullptr ||
        q->type != k->type || k->type != v->type ||
        (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_BF16)) {
        return false;
    }
    const int64_t S_v = v->ne[0];
    if (S_v != 16 && S_v != 32 && S_v != 64 && S_v != 128) {
        return false;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v) {
        return false;
    }
    if (!(g->ne[0] == 1 || g->ne[0] == S_v)) {
        return false;
    }
    const bool ok = dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
           ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k) && ggml_is_contiguous_rows(v) &&
           ggml_is_contiguous(g) && ggml_is_contiguous(b) && ggml_is_contiguous(s) && ggml_is_contiguous(gr);
    return ok;
}

template <typename T_in, int S_v>
static void launch_gated_delta_net_back(
        const T_in * q, const T_in * k, const T_in * v, const float * g, const float * beta,
        const float * s0, const float * grad, float * ckpt, float * seg, int64_t C,
        float * dq, float * dk, float * dv, float * dg, float * db, float * ds,
        int64_t H, int64_t T, int64_t n_seqs,
        int64_t neq1, int64_t neq3, int64_t nek1, int64_t nek3,
        int64_t sq1, int64_t sq2, int64_t sq3, int64_t sk1, int64_t sk2, int64_t sk3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int kda, int K, float scale, cudaStream_t stream, int zero_snapshot) {
    const dim3 grid((unsigned) H, (unsigned) n_seqs, 1);
    const dim3 block(S_v, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid, block, (size_t) 0, stream);
    ggml_cuda_kernel_launch(gated_delta_net_back_cuda<T_in, S_v>, lp,
        q, k, v, g, beta, s0, grad, ckpt, seg, dq, dk, dv, dg, db, ds,
        H, T, n_seqs, neq1, neq3, nek1, nek3, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3,
        kda, K, scale, C, zero_snapshot);
}

void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src_q = dst->src[0], * src_k = dst->src[1], * src_v = dst->src[2],
                      * src_g = dst->src[3], * src_b = dst->src[4], * src_s = dst->src[5], * src_gr = dst->src[6];
    GGML_ASSERT(ggml_cuda_gated_delta_net_back_supported(dst));

    const int64_t S_v    = src_v->ne[0];
    const int64_t H      = src_v->ne[1];
    const int64_t T      = src_v->ne[2];
    const int64_t n_seqs = src_v->ne[3];
    const int64_t neq1 = src_q->ne[1], neq3 = src_q->ne[3];
    const int64_t nek1 = src_k->ne[1], nek3 = src_k->ne[3];
    const int     kda  = src_g->ne[0] == S_v;
    const int     K    = ggml_get_op_params_i32(dst, 0);
    const int     zero_snapshot = ggml_get_op_params_i32(dst, 1);
    const float   scale = 1.0f / sqrtf((float) S_v);
    GGML_ASSERT(n_seqs % neq3 == 0 && n_seqs % nek3 == 0);
    GGML_ASSERT(H % neq1 == 0 && H % nek1 == 0);

    cudaStream_t stream = ctx.stream();

    // the packed output: [dq | dk | dv | dg | dbeta | dstate]; dq and dk accumulate
    float * dq = (float *) dst->data;
    float * dk = dq + ggml_nelements(src_q);
    float * dv = dk + ggml_nelements(src_k);
    float * dg = dv + ggml_nelements(src_v);
    float * db = dg + ggml_nelements(src_g);
    float * ds = db + ggml_nelements(src_b);
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));

    // checkpoints every C ~ sqrt(T) tokens and one segment of C + 1 states, per (sequence, head)
    int64_t C = 1;
    while (C * C < T) {
        ++C;
    }
    const int64_t n_ck = (T + C - 1) / C;
    ggml_cuda_pool_alloc<float> ckpt(ctx.pool(), (size_t) n_seqs * H * n_ck    * S_v * S_v);
    // per block: the C + 1 segment states, then S' and dS (2 more)
    ggml_cuda_pool_alloc<float> seg (ctx.pool(), (size_t) n_seqs * H * (C + 3) * S_v * S_v);

    // strides are in elements of the q/k/v type (F32 or BF16)
    const size_t esz = ggml_type_size(src_q->type);
    const int64_t sq1 = src_q->nb[1] / esz, sq2 = src_q->nb[2] / esz, sq3 = src_q->nb[3] / esz;
    const int64_t sk1 = src_k->nb[1] / esz, sk2 = src_k->nb[2] / esz, sk3 = src_k->nb[3] / esz;
    const int64_t sv1 = src_v->nb[1] / esz, sv2 = src_v->nb[2] / esz, sv3 = src_v->nb[3] / esz;

    auto launch_typed = [&](auto * q_ptr, auto * k_ptr, auto * v_ptr) {
        using T_in = std::remove_pointer_t<decltype(q_ptr)>;
        switch (S_v) {
            case 16:  launch_gated_delta_net_back<T_in, 16>(q_ptr, k_ptr, v_ptr,
                (const float *) src_g->data, (const float *) src_b->data, (const float *) src_s->data, (const float *) src_gr->data,
                ckpt.get(), seg.get(), C, dq, dk, dv, dg, db, ds, H, T, n_seqs, neq1, neq3, nek1, nek3,
                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, kda, K, scale, stream, zero_snapshot); break;
            case 32:  launch_gated_delta_net_back<T_in, 32>(q_ptr, k_ptr, v_ptr,
                (const float *) src_g->data, (const float *) src_b->data, (const float *) src_s->data, (const float *) src_gr->data,
                ckpt.get(), seg.get(), C, dq, dk, dv, dg, db, ds, H, T, n_seqs, neq1, neq3, nek1, nek3,
                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, kda, K, scale, stream, zero_snapshot); break;
            case 64:  launch_gated_delta_net_back<T_in, 64>(q_ptr, k_ptr, v_ptr,
                (const float *) src_g->data, (const float *) src_b->data, (const float *) src_s->data, (const float *) src_gr->data,
                ckpt.get(), seg.get(), C, dq, dk, dv, dg, db, ds, H, T, n_seqs, neq1, neq3, nek1, nek3,
                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, kda, K, scale, stream, zero_snapshot); break;
            case 128: launch_gated_delta_net_back<T_in, 128>(q_ptr, k_ptr, v_ptr,
                (const float *) src_g->data, (const float *) src_b->data, (const float *) src_s->data, (const float *) src_gr->data,
                ckpt.get(), seg.get(), C, dq, dk, dv, dg, db, ds, H, T, n_seqs, neq1, neq3, nek1, nek3,
                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, kda, K, scale, stream, zero_snapshot); break;
            default:  GGML_ABORT("gated_delta_net_back: unsupported S_v");
        }
    };
    switch (src_q->type) {
        case GGML_TYPE_F32:  launch_typed((const float *) src_q->data, (const float *) src_k->data, (const float *) src_v->data); break;
        case GGML_TYPE_BF16: launch_typed((const ggml_bf16_t *) src_q->data, (const ggml_bf16_t *) src_k->data, (const ggml_bf16_t *) src_v->data); break;
        default: GGML_ABORT("gated_delta_net_back: unsupported q/k/v type");
    }
    CUDA_CHECK(cudaGetLastError());
}
