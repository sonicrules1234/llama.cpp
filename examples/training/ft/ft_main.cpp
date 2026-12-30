// llama-ft: finetuning framework for llama.cpp.
//
// Modes:
//   sft        full-parameter training on a BF16 master (default) via llama_opt
//   qad-nvfp4  sft + periodic NVFP4 quantize-dequantize projection of the master
//   dflash2    train a dflash/dflash2 draft model (CE on the same corpus;
//              teacher-feature distillation needs target KV injection, see README)
//   qlora      planned; currently refused with an explanation (see ft_config.cpp)
//
// Placement: use the standard llama.cpp placement flags, which are the
// mechanism that actually shards work/memory:
//   --dev CUDA0,CUDA1 --split-mode layer|row|tensor --ngl 999   (multi-GPU)
//   --rpc host:50052 --ngl 999 --dev CPU                        (RPC/CPU offload)
//   --ft-device-plan CUDA0:8GiB,CUDA1:8GiB,CPU:16GiB,RPC:host:50052:8GiB
//     is parsed and reported, and validated against the loaded backends;
//     it does not override --dev/--rpc (ggml sched owns placement).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ft_checkpoint.h"
#include "ft_config.h"
#include "ft_jsonl.h"
#include "ft_lora.h"
#include "ft_master.h"

#include <clocale>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static bool arch_is_dflash(llama_model * model) {
    char buf[64] = {};
    return llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0 &&
           std::strcmp(buf, "dflash") == 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    // --ft-resume on a full-FT checkpoint replaces the model, so --model is
    // optional there: inject the checkpoint model if the user omitted it
    std::string resume_dir;
    bool have_model = false, is_qlora = false;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--ft-resume") == 0) resume_dir = argv[++i];
        if (std::strcmp(argv[i], "--ft-mode") == 0 && std::strcmp(argv[++i], "qlora") == 0) is_qlora = true;
        if (std::strcmp(argv[i], "--model") == 0) have_model = true;
    }
    std::vector<char *> argv2;
    if (!resume_dir.empty() && !is_qlora && !have_model) {
        argv2.assign(argv, argv + argc);
        static std::string model_flag = "--model";
        static std::string model_val = resume_dir + "/model.gguf";
        argv2.push_back((char *) model_flag.c_str());
        argv2.push_back((char *) model_val.c_str());
        argv = argv2.data();
        argc = (int) argv2.size();
    }
    common_params params;
    params.escape = false;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FINETUNE)) return 1;

    ft::Config cfg;
    if (!ft::parse_mode(params.ft_mode, cfg.mode)) {
        LOG_ERR("ft: unknown --ft-mode %s\n", params.ft_mode.c_str());
        return 1;
    }
    if (params.ft_master == "bf16") cfg.master = GGML_TYPE_BF16;
    else if (params.ft_master == "f32") cfg.master = GGML_TYPE_F32;
    else { LOG_ERR("ft: unknown --ft-master %s (bf16|f32)\n", params.ft_master.c_str()); return 1; }
    cfg.target = params.ft_target;
    cfg.export_quant = params.ft_export_quant;
    cfg.qad_every = params.ft_qad_every;
    cfg.lora_rank = params.ft_lora_rank;
    cfg.lora_alpha = params.ft_lora_alpha;
    cfg.allow_draft_only = params.ft_allow_draft_only;
    cfg.dry_run = params.ft_dry_run;
    std::string err;
    if (!ft::parse_device_plan(params.ft_device_plan, cfg.devices, err)) {
        LOG_ERR("ft: %s\n", err.c_str());
        return 1;
    }
    if (!ft::validate_config(cfg, err)) {
        LOG_ERR("ft: %s\n", err.c_str());
        return 1;
    }
    LOG_INF("%s\n", ft::describe_plan(cfg).c_str());
    if (cfg.mode == ft::Mode::QAD_NVFP4) {
        LOG_INF("ft: NVFP4 QAD with straight-through estimator: forward uses dequant(quant(w)), gradients flow to the master weights\n");
    }
    if (cfg.mode == ft::Mode::DFLASH2) {
        LOG_INF("ft: dflash2 draft training (draft-only CE unless --ft-target is used for validation; see README)\n");
    }

    if (params.load_mode != LLAMA_LOAD_MODE_NONE) {
        LOG_INF("ft: forcing load_mode = none for writable weights\n");
        params.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    if (params.cache_type_k != GGML_TYPE_F32) params.cache_type_k = GGML_TYPE_F32;
    if (params.cache_type_v != GGML_TYPE_F32) params.cache_type_v = GGML_TYPE_F32;

    ft::CheckpointInfo resume_info;
    std::string checkpoint_dir = params.ft_checkpoint.empty() ? params.ft_resume : params.ft_checkpoint;
    if (!params.ft_resume.empty()) {
        if (!ft::read_checkpoint_meta(params.ft_resume, resume_info)) {
            LOG_ERR("ft: no complete checkpoint in %s (missing or corrupt meta)\n", params.ft_resume.c_str());
            return 1;
        }
        if (resume_info.mode != ft::mode_name(cfg.mode)) {
            LOG_ERR("ft: checkpoint mode %s does not match --ft-mode %s\n", resume_info.mode.c_str(), params.ft_mode.c_str());
            return 1;
        }
        if ((unsigned) resume_info.epoch_done >= params.lr.epochs) {
            LOG_ERR("ft: checkpoint already finished all %u epochs\n", params.lr.epochs);
            return 1;
        }
        LOG_INF("ft: resuming from %s at epoch %d (optimizer state restored)\n", params.ft_resume.c_str(), resume_info.epoch_done);
        if (cfg.mode == ft::Mode::QLORA) {
            if (params.lora_adapters.empty()) {
                params.lora_adapters.push_back({ft::checkpoint_weights_path(params.ft_resume, cfg.mode), 1.0f, "", ""});
            }
        } else {
            params.model.path = ft::checkpoint_weights_path(params.ft_resume, cfg.mode);
        }
    }

    if (cfg.mode == ft::Mode::QLORA && params.lora_adapters.empty()) {
        if (params.model.path.empty() || params.out_file.empty()) {
            LOG_ERR("ft: qlora needs --model and --output (adapter is generated from the base model)\n");
            return 1;
        }
        std::string adapter_path = params.out_file + ".lora.gguf";
        if (!ft::generate_lora_adapter_from_gguf(params.model.path, adapter_path, cfg.lora_rank, cfg.lora_alpha, params.ft_lora_targets.empty() ? "all" : params.ft_lora_targets)) {
            return 1;
        }
        params.lora_adapters.push_back({adapter_path, 1.0f, "", ""});
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();
    if (!model || !ctx) { LOG_ERR("ft: unable to load model\n"); return 1; }

    // report what placement actually resolved to
    {
        std::vector<ggml_backend_dev_t> devs;
        size_t n = ggml_backend_dev_count();
        devs.resize(n);
        for (size_t i = 0; i < n; ++i) devs[i] = ggml_backend_dev_get(i);
        LOG_INF("ft: backends:");
        for (auto d : devs) LOG_INF("  %s (%s)", ggml_backend_dev_name(d), ggml_backend_dev_description(d));
    }

    if (cfg.mode == ft::Mode::DFLASH2 && !arch_is_dflash(model)) {
        char arch[64] = "?";
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        LOG_ERR("ft: dflash2 mode requires a dflash/dflash2 draft model, got arch=%s\n", arch);
        return 1;
    }
    // BF16 master by default: halves weight memory vs F32; AdamW grads/m/v stay F32.
    // QLoRA keeps the base exactly as loaded (frozen, usually quantized).
    if (cfg.mode != ft::Mode::QLORA && ft::convert_master_dtype(model, cfg.master) < 0) { LOG_ERR("ft: master dtype conversion failed\n"); return 1; }

    if (cfg.dry_run) {
        LOG_INF("ft: dry run OK: %zu tensors, n_layer=%d n_embd=%d\n",
                llama_model_tensor_count(model), llama_model_n_layer(model), llama_model_n_embd(model));
        return 0;
    }

    std::vector<ggml_opt_dataset_t> datasets;
    if (!params.ft_jsonl.empty()) {
        std::string err;
        datasets = ft::build_jsonl_datasets(ctx, params, params.ft_jsonl, err);
        if (datasets.empty()) { LOG_ERR("ft: %s\n", err.c_str()); return 1; }
    } else {
        std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
        if (tokens.empty()) { LOG_ERR("ft: no training tokens (use --file or --ft-jsonl)\n"); return 1; }
        datasets.push_back(common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2));
    }
    // opt_init needs one n_ctx_train; the largest datapoint works, each
    // bucket trains at its own dataset size in opt_epoch_iter
    int64_t n_ctx_train = 0;
    for (auto d : datasets) n_ctx_train = std::max<int64_t>(n_ctx_train, ggml_opt_dataset_data(d)->ne[0]);

    struct llama_opt_params lopt_params {
        /*n_ctx_train =*/ (uint32_t) n_ctx_train,
        /*param_filter =*/ llama_opt_param_filter_all,
        /*param_filter_ud =*/ nullptr,
        /*get_opt_pars =*/ common_opt_lr_pars,
        /*get_opt_pars_ud =*/ &params.lr,
        /*optimizer_type =*/ params.optimizer,
        /*train_lora =*/ cfg.mode == ft::Mode::QLORA,
        /*fake_quant_type =*/ cfg.mode == ft::Mode::QAD_NVFP4 ? GGML_TYPE_NVFP4 : GGML_TYPE_COUNT,
        /*loss_scale =*/ params.ft_loss_scale,
    };
    llama_opt_init(ctx, model, lopt_params);
    if (!params.ft_resume.empty()) {
        if (!llama_opt_load_state(ctx, ft::checkpoint_opt_path(params.ft_resume).c_str())) {
            LOG_ERR("ft: failed to load optimizer state from %s\n", params.ft_resume.c_str());
            return 1;
        }
    }
    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    if (!checkpoint_dir.empty() && !ft::make_dir(checkpoint_dir)) {
        LOG_ERR("ft: cannot create checkpoint dir %s\n", checkpoint_dir.c_str());
        return 1;
    }
    const int start_epoch = params.ft_resume.empty() ? 0 : resume_info.epoch_done;
    for (int epoch = start_epoch; epoch < params.lr.epochs; ++epoch) {
        params.lr.epoch = epoch;
        // visit length buckets in a per-epoch shuffled order (dataset order
        // within a bucket is fixed), so training is not short-then-long
        std::vector<size_t> order(datasets.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), std::mt19937(0x9e3779b9u + (unsigned) epoch));
        for (size_t oi : order) {
            ggml_opt_dataset_t dataset = datasets[oi];
            const int64_t idata_split = ggml_opt_dataset_ndata(dataset) * (1.0f - params.val_split);
            llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                            ggml_opt_epoch_callback_progress_bar, ggml_opt_epoch_callback_progress_bar);
            fprintf(stderr, "\n");
        }
        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
        if (!checkpoint_dir.empty()) {
            // weights first, optimizer state second, meta last (meta marks completeness)
            bool ok = false;
            if (cfg.mode == ft::Mode::QLORA) {
                ok = !llama_init->lora().empty() &&
                     ft::save_lora_adapter(llama_init->lora().front().get(),
                                           ft::checkpoint_weights_path(checkpoint_dir, cfg.mode));
            } else {
                llama_model_save_to_file(model, ft::checkpoint_weights_path(checkpoint_dir, cfg.mode).c_str());
                ok = true;
            }
            ok = ok && llama_opt_save_state(ctx, ft::checkpoint_opt_path(checkpoint_dir).c_str());
            ok = ok && ft::write_checkpoint_meta(checkpoint_dir, epoch + 1, ft::mode_name(cfg.mode));
            if (!ok) {
                LOG_ERR("ft: checkpoint after epoch %d failed\n", epoch + 1);
                return 1;
            }
            LOG_INF("ft: checkpointed epoch %d/%u to %s\n", epoch + 1, params.lr.epochs, checkpoint_dir.c_str());
        }
    }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);
    for (auto d : datasets) ggml_opt_dataset_free(d);

    if (params.out_file.empty()) { LOG_ERR("ft: --output required\n"); return 1; }
    if (cfg.mode == ft::Mode::QLORA) {
        if (llama_init->lora().empty()) { LOG_ERR("ft: no adapter loaded for qlora save\n"); return 1; }
        if (!ft::save_lora_adapter(llama_init->lora().front().get(), params.out_file.c_str())) return 1;
        std::remove((params.out_file + ".lora.gguf").c_str()); // generated init adapter; trained one is in params.out_file
        llama_backend_free();
        return 0;
    }
    llama_model_save_to_file(model, params.out_file.c_str());
    LOG_INF("ft: saved %s master to %s\n", ggml_type_name(cfg.master), params.out_file.c_str());
    if (!cfg.export_quant.empty()) {
        LOG_INF("ft: export-quant %s: convert with llama-quantize (e.g. llama-quantize %s %s.%s %s) - "
                "llama_model_save_to_file does not quantize\n",
                cfg.export_quant.c_str(), params.out_file.c_str(), params.out_file.c_str(), cfg.export_quant.c_str(), cfg.export_quant.c_str());
    }
    llama_backend_free();
    return 0;
}
