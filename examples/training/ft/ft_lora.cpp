#include "ft_lora.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "log.h"
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace ft {
namespace {

bool is_lora_target(const char * name, const std::string & targets) {
    struct { const char * suffix; const char * group; } const table[] = {
        {".attn_q.weight", "attn"}, {".attn_k.weight", "attn"}, {".attn_v.weight", "attn"}, {".attn_output.weight", "attn"},
        {".ffn_gate.weight", "ffn"}, {".ffn_up.weight", "ffn"}, {".ffn_down.weight", "ffn"},
    };
    for (auto & e : table) {
        const size_t n = std::strlen(name), m = std::strlen(e.suffix);
        if (n > m && std::strcmp(name + n - m, e.suffix) == 0) {
            return targets == "all" || targets.find(e.group) != std::string::npos;
        }
    }
    return false;
}

} // namespace

bool generate_lora_adapter_from_gguf(const std::string & base_path, const std::string & out_path,
                                     int rank, float alpha, const std::string & targets) {
    if (rank < 1) { LOG_ERR("ft_lora: rank must be >= 1\n"); return false; }
    struct ggml_context * ctx_init = nullptr;
    struct gguf_init_params params = {false, &ctx_init};
    struct gguf_context * base = gguf_init_from_file(base_path.c_str(), params);
    if (!base) { LOG_ERR("ft_lora: cannot read %s\n", base_path.c_str()); return false; }
    char arch[64] = {};
    const int kid = gguf_find_key(base, "general.architecture");
    if (kid < 0 || !gguf_get_val_str(base, kid)) {
        LOG_ERR("ft_lora: no general.architecture in %s\n", base_path.c_str());
        gguf_free(base); ggml_free(ctx_init);
        return false;
    }
    std::strncpy(arch, gguf_get_val_str(base, kid), sizeof(arch) - 1);

    struct gguf_context * gguf_ctx = gguf_init_empty();
    gguf_set_val_str(gguf_ctx, "general.type", "adapter");
    gguf_set_val_str(gguf_ctx, "general.architecture", arch);
    gguf_set_val_str(gguf_ctx, "adapter.type", "lora");
    gguf_set_val_f32(gguf_ctx, "adapter.lora.alpha", alpha);

    struct ggml_context * ctx = ggml_init({(size_t) gguf_get_n_tensors(base) * 2 * ggml_tensor_overhead() * 4 + 65536, nullptr, true});
    ggml_backend_t backend = ggml_backend_cpu_init();
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    struct pending { ggml_tensor * t; std::vector<float> data; };
    std::vector<pending> pendings;
    std::vector<ggml_tensor *> tensors;
    int n_targets = 0;
    for (int i = 0; i < gguf_get_n_tensors(base); ++i) {
        const char * name = gguf_get_tensor_name(base, i);
        if (!is_lora_target(name, targets)) continue;
        const int64_t * ne = gguf_get_tensor_ne(base, i);
        const int64_t in_dim = ne[0];
        const int64_t out_dim = ne[1];
        if (ne[2] != 1 || ne[3] != 1) continue;
        char tname[256];
        std::snprintf(tname, sizeof(tname), "%s.lora_a", name);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_dim, rank);
        ggml_set_name(a, tname);
        std::vector<float> data((size_t)(in_dim * rank));
        const float scale = 1.0f / std::sqrt((float) in_dim);
        for (auto & v : data) v = dist(rng) * scale;
        tensors.push_back(a);
        pendings.push_back({a, std::move(data)});
        std::snprintf(tname, sizeof(tname), "%s.lora_b", name);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, out_dim);
        ggml_set_name(b, tname);
        tensors.push_back(b);
        pendings.push_back({b, std::vector<float>((size_t)(rank * out_dim), 0.0f)});
        n_targets++;
    }
    if (n_targets == 0) {
        LOG_ERR("ft_lora: no LoRA targets found in %s\n", base_path.c_str());
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { LOG_ERR("ft_lora: failed to allocate adapter tensors\n"); return false; }
    for (auto & p : pendings) {
        ggml_backend_tensor_set(p.t, p.data.data(), 0, (int64_t)(p.data.size() * sizeof(float)));
    }
    for (auto * t : tensors) gguf_add_tensor(gguf_ctx, t);
    const bool ok = gguf_write_to_file(gguf_ctx, out_path.c_str(), false);
    LOG_INF("ft_lora: generated %s (rank=%d alpha=%.3g, %d targets, %zu tensors)\n",
            out_path.c_str(), rank, (double) alpha, n_targets, tensors.size());
    gguf_free(gguf_ctx);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    gguf_free(base);
    ggml_free(ctx_init);
    return ok;
}

bool save_lora_adapter(::llama_adapter_lora * adapter, const std::string & path) {
    if (!adapter) return false;
    char arch[64] = {};
    if (llama_adapter_meta_val_str(adapter, "general.architecture", arch, sizeof(arch)) <= 0) {
        LOG_ERR("ft_lora: cannot read adapter architecture\n");
        return false;
    }
    char alpha_buf[32] = {};
    float alpha = 0.0f;
    if (llama_adapter_meta_val_str(adapter, "adapter.lora.alpha", alpha_buf, sizeof(alpha_buf)) > 0) {
        alpha = std::stof(alpha_buf);
    }
    struct gguf_context * gguf_ctx = gguf_init_empty();
    gguf_set_val_str(gguf_ctx, "general.type", "adapter");
    gguf_set_val_str(gguf_ctx, "general.architecture", arch);
    gguf_set_val_str(gguf_ctx, "adapter.type", "lora");
    gguf_set_val_f32(gguf_ctx, "adapter.lora.alpha", alpha);

    const size_t n = llama_adapter_lora_tensor_count(adapter);
    struct ggml_context * ctx = ggml_init({n * ggml_tensor_overhead() * 4 + 65536, nullptr, true});
    ggml_backend_t backend = ggml_backend_cpu_init();
    std::vector<ggml_tensor *> tensors;
    std::vector<std::vector<uint8_t>> host_data;
    for (size_t i = 0; i < n; ++i) {
        ggml_tensor * src = llama_adapter_lora_get_tensor(adapter, i);
        if (!src) continue;
        ggml_tensor * dst = ggml_dup_tensor(ctx, src);
        ggml_set_name(dst, src->name);
        tensors.push_back(dst);
        host_data.emplace_back((size_t) ggml_nbytes(src));
        ggml_backend_tensor_get(src, host_data.back().data(), 0, ggml_nbytes(src));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { LOG_ERR("ft_lora: failed to allocate output tensors\n"); return false; }
    for (size_t i = 0; i < tensors.size(); ++i) {
        ggml_backend_tensor_set(tensors[i], host_data[i].data(), 0, (int64_t) host_data[i].size());
        gguf_add_tensor(gguf_ctx, tensors[i]);
    }
    const bool ok = gguf_write_to_file(gguf_ctx, path.c_str(), false);
    LOG_INF("ft_lora: saved trained adapter to %s (%zu tensors)\n", path.c_str(), tensors.size());
    gguf_free(gguf_ctx);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

} // namespace ft
