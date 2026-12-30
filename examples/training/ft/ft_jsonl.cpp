#include "ft_jsonl.h"
#include "chat.h"
#include "json.h"
#include "log.h"
#include <algorithm>
#include <fstream>
#include <sstream>

namespace ft {
namespace {

struct Example {
    std::string prompt;
    std::string completion;
    bool        mask_prompt = true;
};

std::string get_str(const common_json & j, std::initializer_list<const char *> keys) {
    for (const char * k : keys) {
        if (j.contains(k) && j[k].is_string()) return j[k].get<std::string>();
    }
    return "";
}

bool parse_record(const std::string & line, Example & ex) {
    try {
        common_json j = common_json::parse(line);
        if (!j.is_object()) return false;
        if (j.contains("messages") && j["messages"].is_array() && !j["messages"].empty()) {
            std::vector<common_chat_msg> msgs;
            for (auto & m : j["messages"]) {
                if (!m.is_object() || !m.contains("role") || !m.contains("content") ||
                    !m["role"].is_string() || !m["content"].is_string()) return false;
                msgs.push_back({m["role"].get<std::string>(), m["content"].get<std::string>(), {}, {}, "", "", "", ""});
            }
            if (msgs.back().role != "assistant") return false;
            // prompt = all but last turn, completion = last turn (rendered by caller)
            ex.prompt = "";
            ex.completion = msgs.back().content;
            // stash full message list in prompt via a sentinel-free encoding:
            // caller renders from a parallel vector, so store JSON here instead
            ex.prompt = j["messages"].dump();
            return true;
        }
        ex.prompt = get_str(j, {"prompt", "question", "instruction", "input", "user"});
        ex.completion = get_str(j, {"completion", "answer", "output", "assistant"});
        if (!ex.prompt.empty() && !ex.completion.empty()) return true;
        ex.prompt = "";
        ex.completion = get_str(j, {"text"});
        if (!ex.completion.empty()) { ex.mask_prompt = false; return true; }
        return false;
    } catch (const std::exception &) {
        return false;
    }
}

} // namespace

std::vector<ggml_opt_dataset_t> build_jsonl_datasets(struct llama_context * ctx, const common_params & params,
                                                     const std::string & path, std::string & err) {
    std::ifstream in(path);
    if (!in) { err = "cannot open JSONL file: " + path; return {}; }
    std::vector<Example> examples;
    std::string line;
    size_t n_bad = 0;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        Example ex;
        if (!parse_record(line, ex)) { n_bad++; continue; }
        examples.push_back(std::move(ex));
    }
    if (examples.empty()) { err = "no valid records in " + path; return {}; }
    LOG_INF("ft_jsonl: loaded %zu examples from %s (%zu skipped)\n", examples.size(), path.c_str(), n_bad);

    const int64_t n_ctx = llama_n_ctx(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const llama_token pad = llama_vocab_pad(vocab) != LLAMA_TOKEN_NULL ? llama_vocab_pad(vocab) : llama_vocab_eos(vocab);

    // chat template (optional)
    common_chat_templates_ptr tmpls;
    try {
        tmpls = common_chat_templates_init(llama_get_model(ctx), params.chat_template);
    } catch (const std::exception & e) {
        LOG_WRN("ft_jsonl: chat template unavailable (%s), using plain Q/A format\n", e.what());
    }

    struct Item { std::vector<llama_token> prompt_toks, completion_toks; };
    std::vector<Item> items;
    size_t n_skipped_long = 0;
    // datapoint size: the longest usable record, not the full context, so
    // short records are not padded (and processed) out to n_ctx
    const int64_t max_len = params.ft_max_len > 0 ? std::min<int64_t>(params.ft_max_len, n_ctx) : n_ctx;
    for (auto & ex : examples) {
        Item item;
        if (tmpls && !ex.prompt.empty() && ex.prompt.front() == '[') {
            // messages record: prompt field holds the dumped messages array
            common_json arr = common_json::parse(ex.prompt);
            std::vector<common_chat_msg> all;
            for (auto & m : arr) all.push_back({m["role"].get<std::string>(), m["content"].get<std::string>(), {}, {}, "", "", "", ""});
            std::vector<common_chat_msg> prefix(all.begin(), all.end() - 1);
            common_chat_templates_inputs in_full; in_full.messages = all; in_full.add_generation_prompt = false;
            common_chat_templates_inputs in_pre;  in_pre.messages = prefix; in_pre.add_generation_prompt = true;
            const std::string full = common_chat_templates_apply(tmpls.get(), in_full).prompt.str();
            const std::string pre  = common_chat_templates_apply(tmpls.get(), in_pre).prompt.str();
            if (full.rfind(pre, 0) == 0) {
                item.prompt_toks = common_tokenize(ctx, pre, true);
                item.completion_toks = common_tokenize(ctx, full.substr(pre.size()), false);
            } else {
                // template quirk: tokenize full, mask the prompt token count
                auto all_toks = common_tokenize(ctx, full, true);
                item.prompt_toks.assign(all_toks.begin(), all_toks.begin() + std::min<size_t>(common_tokenize(ctx, pre, true).size(), all_toks.size()));
                item.completion_toks.assign(all_toks.begin() + item.prompt_toks.size(), all_toks.end());
            }
        } else {
            item.prompt_toks = common_tokenize(ctx, ex.prompt.empty() ? "" : ex.prompt + "\n", true);
            item.completion_toks = common_tokenize(ctx, ex.completion, false);
            if (!ex.mask_prompt) { item.prompt_toks.clear(); }
        }
        if ((int64_t)(item.prompt_toks.size() + item.completion_toks.size()) > max_len) { n_skipped_long++; continue; }
        if (item.completion_toks.empty()) continue;
        items.push_back(std::move(item));
    }
    if (items.empty()) { err = "no usable examples (all empty or longer than max_len)"; return {}; }

    // length buckets: geometric boundaries (rounded up to n_batch multiples)
    // so a record is padded only to the next boundary, not the longest record
    const int64_t nb = std::max<int64_t>(params.n_batch, 1);
    std::vector<int64_t> bounds;
    for (int64_t b = 128; b < max_len; b = std::max<int64_t>(b + 1, (b * 3) / 2)) {
        bounds.push_back(((b + nb - 1) / nb) * nb);
    }
    bounds.push_back(((max_len + nb - 1) / nb) * nb);
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

    std::vector<std::vector<size_t>> buckets(bounds.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const int64_t len = (int64_t)(items[i].prompt_toks.size() + items[i].completion_toks.size());
        for (size_t b = 0; b < bounds.size(); ++b) {
            if (len <= bounds[b]) { buckets[b].push_back(i); break; }
        }
    }

    std::vector<ggml_opt_dataset_t> datasets;
    for (size_t b = 0; b < bounds.size(); ++b) {
        if (buckets[b].empty()) continue;
        const int64_t datapoint = bounds[b];
        ggml_opt_dataset_t dataset = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, datapoint, datapoint,
                                                           (int64_t) buckets[b].size(), 1);
        llama_token * data   = (llama_token *) ggml_opt_dataset_data(dataset)->data;
        llama_token * labels = (llama_token *) ggml_opt_dataset_labels(dataset)->data;
        for (size_t ri = 0; ri < buckets[b].size(); ++ri) {
            const Item & item = items[buckets[b][ri]];
            llama_token * d = data + ri * datapoint;
            llama_token * l = labels + ri * datapoint;
            for (int64_t k = 0; k < datapoint; ++k) { d[k] = pad; l[k] = -1; }
            size_t pos = 0;
            for (auto t : item.prompt_toks) d[pos++] = t;
            const size_t answer_start = pos;
            for (auto t : item.completion_toks) d[pos++] = t;
            // labels[j] predicts token j+1; only answer tokens are supervised
            for (size_t j = answer_start - 1; j + 1 < pos; ++j) l[j] = d[j + 1];
        }
        LOG_INF("ft_jsonl: bucket datapoint=%lld tokens, %zu examples\n",
                (long long) datapoint, buckets[b].size());
        datasets.push_back(dataset);
    }
    LOG_INF("ft_jsonl: %zu usable examples (%zu skipped: longer than max_len=%lld) in %zu length buckets\n",
            items.size(), n_skipped_long, (long long) max_len, datasets.size());
    return datasets;
}

} // namespace ft
