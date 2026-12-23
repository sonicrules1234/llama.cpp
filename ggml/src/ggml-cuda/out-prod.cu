#include "common-context.cuh"
#include "common-float.cuh"
#include "out-prod.cuh"

#include <cstdint>

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2,  const size_t s3) {
    const int64_t i2 = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y*blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3*ne2 + i2;

    ptrs_a[idx] = src0_d + (i3/dps3)*s03 + (i2/dps2)*s02;
    ptrs_b[idx] = src1_d +  i3      *s13 +  i2      *s12;
    ptrs_c[idx] = dst_d  +  i3      *s3  +  i2      *s2;
}

// dequantize a contiguous NVFP4 matrix (rows of ne0 elements, src0->nb[0] == type_size)
// into a dense F32 buffer laid out [ne0, ne01, ne02, ne03]
static __global__ void k_dequantize_nvfp4_rows(
        const block_nvfp4 * __restrict__ x, float * __restrict__ y,
        const int64_t ne0, const int64_t n_rows, const size_t nb01, const int64_t row0) {
    const int64_t row = row0 + blockIdx.y;
    if (row >= row0 + n_rows) {
        return;
    }
    const int64_t blk = blockIdx.x;
    if (blk*QK_NVFP4 >= ne0) {
        return;
    }
    const block_nvfp4 * b = (const block_nvfp4 *) ((const char *) x + row*nb01) + blk;
    float * yy = y + (row - row0)*ne0 + blk*QK_NVFP4;
    #pragma unroll
    for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; ++s) {
        const float d = ggml_cuda_ue4m3_to_fp32(b->d[s]);
        float * ysub = yy + s*QK_NVFP4_SUB;
        #pragma unroll
        for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
            const uint8_t q = b->qs[s*(QK_NVFP4_SUB/2) + j];
            ysub[j + 0]           = d * kvalues_mxfp4[q & 0x0F];
            ysub[j + QK_NVFP4_SUB/2] = d * kvalues_mxfp4[q >> 4];
        }
    }
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    const float alpha = 1.0f;
    const float beta = 0.0f;

    int64_t lda = nb01 / sizeof(float);
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t           ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));

    // data strides in dimensions 2/3
    size_t s02 = nb02 / sizeof(float);
    size_t s03 = nb03 / sizeof(float);

    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    auto run_gemm = [&](const float * a_d, const float * b_d, const int64_t k, const float beta_) {
        if (dps2 == 1 && ne2 > 1) {
            GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
            const int batch_count = (int) ne2;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                CUBLAS_CHECK(
                    cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                            ne0, ne1, k,
                            &alpha, a_d + (i3/dps3)*s03, lda, s02,
                                    b_d +  i3     *s13, ldb, s12,
                            &beta_,  dst_d  +  i3     *s3,  ldc, s2,
                            batch_count));
            }
        } else if (ne2 > 1 || ne3 > 1) {
            GGML_ASSERT(ne3 > 0);
            GGML_ASSERT(ne2 <= (int64_t) std::numeric_limits<int>::max() / ne3);
            const int batch_count = (int) (ne2 * ne3);

            ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
            ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
            ggml_cuda_pool_alloc<      float *> ptrs_c(ctx.pool(), batch_count);

            const dim3 block_dims(16, 16);
            const dim3 grid_dims((ne2 + block_dims.x - 1)/block_dims.x, (ne3 + block_dims.y - 1)/block_dims.y);
            k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
                a_d, b_d, dst_d,
                ptrs_a.get(), ptrs_b.get(), ptrs_c.get(),
                ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
                cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, k,
                        &alpha, ptrs_a.get(), lda,
                                ptrs_b.get(), ldb,
                        &beta_,  ptrs_c.get(), ldc,
                        batch_count));
        } else {
            CUBLAS_CHECK(
                cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, k,
                        &alpha, a_d, lda,
                                b_d, ldb,
                        &beta_,  dst_d,  ldc));
        }
    };

    if (src0->type == GGML_TYPE_NVFP4) {
        GGML_ASSERT(nb00 == ggml_type_size(GGML_TYPE_NVFP4));
        GGML_ASSERT(ne02 == 1 && ne03 == 1);
        // dequantize in row chunks (bounded pool use) and accumulate the GEMMs
        const int64_t n_rows = ne01;
        const int64_t chunk_rows = MAX(int64_t(1), (int64_t(256) << 20) / (int64_t(4) * ne0));
        const int64_t k_stride = (src1_T ? nb11 : nb10) / sizeof(float);
        lda = ne0;
        s02 = ne0*ne01;
        s03 = ne0*ne01*ne02;
        ggml_cuda_pool_alloc<float> deq(ctx.pool(), ne0*chunk_rows);
        for (int64_t row0 = 0; row0 < n_rows; row0 += chunk_rows) {
            const int64_t rows = MIN(chunk_rows, n_rows - row0);
            const dim3 block_dims(QK_NVFP4/64, 1, 1);
            const dim3 grid_dims((unsigned) MIN((int64_t) 1024, (ne0 + QK_NVFP4 - 1)/QK_NVFP4), (unsigned) rows);
            k_dequantize_nvfp4_rows<<<grid_dims, block_dims, 0, stream>>>(
                (const block_nvfp4 *) src0->data, deq.get(), ne0, rows, nb01, row0);
            CUDA_CHECK(cudaGetLastError());
            run_gemm(deq.get(), src1_d + row0*k_stride, rows, row0 == 0 ? beta : 1.0f);
        }
    } else {
        GGML_ASSERT(src0->type == GGML_TYPE_F32);
        run_gemm((const float *) src0->data, src1_d, ne01, beta);
    }
}
