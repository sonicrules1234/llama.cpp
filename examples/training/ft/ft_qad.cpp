#include "ft_qad.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "log.h"
#include <cstring>
#include <vector>

namespace ft {

int qad_project_nvfp4(llama_model * model, int64_t & n_elements_projected) {
    n_elements_projected = 0;
    const auto * traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    if (!traits || !traits->from_float_ref || !traits->to_float) {
        LOG_ERR("ft_qad: NVFP4 type traits unavailable\n");
        return -1;
    }
    int projected = 0;
    std::vector<uint8_t> src, dst, qbuf;
    std::vector<float>   host, deq;
    for (size_t i = 0; i < llama_model_tensor_count(model); ++i) {
        ggml_tensor * t = llama_model_get_tensor(model, i);
        if (!t || t->ne[2] != 1 || t->ne[3] != 1) continue; // 2D weights only (ne[1] = rows)
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) continue;
        const auto * st = ggml_get_type_traits(t->type);
        if (!st) continue;
        const int64_t rows = t->ne[1], cols = t->ne[0];
        if (cols % traits->blck_size != 0) continue;
        src.resize((size_t)ggml_nbytes(t));
        dst.resize((size_t)(rows * ggml_row_size(t->type, cols)));
        qbuf.resize((size_t)(rows * ggml_row_size(GGML_TYPE_NVFP4, cols)));
        host.resize((size_t)cols);
        deq.resize((size_t)cols);
        ggml_backend_tensor_get(t, src.data(), 0, ggml_nbytes(t));
        for (int64_t r = 0; r < rows; ++r) {
            // F32 traits are identity (null converters)
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(host.data(), src.data() + (size_t)(r * cols * sizeof(float)), (size_t)(cols * sizeof(float)));
            } else if (st->to_float) {
                st->to_float(src.data() + (size_t)(r * ggml_row_size(t->type, cols)), host.data(), cols);
            } else continue;
            traits->from_float_ref(host.data(), qbuf.data() + (size_t)(r * ggml_row_size(GGML_TYPE_NVFP4, cols)), cols);
            traits->to_float(qbuf.data() + (size_t)(r * ggml_row_size(GGML_TYPE_NVFP4, cols)), deq.data(), cols);
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(dst.data() + (size_t)(r * cols * sizeof(float)), deq.data(), (size_t)(cols * sizeof(float)));
            } else if (st->from_float_ref) {
                st->from_float_ref(deq.data(), dst.data() + (size_t)(r * ggml_row_size(t->type, cols)), cols);
            } else continue;
        }
        ggml_backend_tensor_set(t, dst.data(), 0, (int64_t)dst.size());
        projected++;
        n_elements_projected += rows * cols;
    }
    LOG_INF("ft_qad: projected %d tensors, %lld elements onto NVFP4 grid\n", projected, (long long)n_elements_projected);
    return projected;
}

} // namespace ft
