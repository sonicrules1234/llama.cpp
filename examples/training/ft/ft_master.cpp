#include "ft_master.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "log.h"
#include <cstring>
#include <vector>

namespace ft {

int convert_master_dtype(llama_model * model, enum ggml_type target) {
    const auto * tt = ggml_get_type_traits(target);
    if (!tt) {
        LOG_ERR("ft_master: no traits for target dtype %s\n", ggml_type_name(target));
        return -1;
    }
    // F32 traits have null converters (identity); handle it inline below.
    int converted = 0;
    std::vector<uint8_t> src, dst;
    std::vector<float>   host;
    for (size_t i = 0; i < llama_model_tensor_count(model); ++i) {
        ggml_tensor * t = llama_model_get_tensor(model, i);
        if (!t || t->type == target) continue;
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) continue;
        const auto * st = ggml_get_type_traits(t->type);
        if (!st) continue;
        const int64_t rows = ggml_nelements(t) / t->ne[0];
        const int64_t cols = t->ne[0];
        src.resize((size_t)ggml_nbytes(t));
        dst.resize((size_t)(rows * ggml_row_size(target, cols)));
        host.resize((size_t)cols);
        ggml_backend_tensor_get(t, src.data(), 0, ggml_nbytes(t));
        for (int64_t r = 0; r < rows; ++r) {
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(host.data(), src.data() + (size_t)(r * cols * sizeof(float)), (size_t)(cols * sizeof(float)));
            } else if (st->to_float) {
                st->to_float(src.data() + (size_t)(r * ggml_row_size(t->type, cols)), host.data(), cols);
            } else continue;
            if (target == GGML_TYPE_F32) {
                std::memcpy(dst.data() + (size_t)(r * cols * sizeof(float)), host.data(), (size_t)(cols * sizeof(float)));
            } else if (tt->from_float_ref) {
                tt->from_float_ref(host.data(), dst.data() + (size_t)(r * ggml_row_size(target, cols)), cols);
            } else continue;
        }
        ggml_backend_tensor_set(t, dst.data(), 0, (int64_t)dst.size());
        converted++;
    }
    LOG_INF("ft_master: converted %d tensors to %s\n", converted, ggml_type_name(target));
    return converted;
}

} // namespace ft
