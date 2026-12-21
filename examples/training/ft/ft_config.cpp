#include "ft_config.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdio>

namespace ft {

bool parse_mode(const std::string & s, Mode & out) {
    if (s == "sft")        { out = Mode::SFT; return true; }
    if (s == "qad-nvfp4")  { out = Mode::QAD_NVFP4; return true; }
    if (s == "dflash2")    { out = Mode::DFLASH2; return true; }
    if (s == "qlora")      { out = Mode::QLORA; return true; }
    return false;
}

std::string mode_name(Mode m) {
    switch (m) {
        case Mode::SFT:        return "sft";
        case Mode::QAD_NVFP4:  return "qad-nvfp4";
        case Mode::DFLASH2:    return "dflash2";
        case Mode::QLORA:      return "qlora";
    }
    return "?";
}

bool parse_size(const std::string & s, int64_t & out) {
    char * end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || v <= 0) return false;
    std::string suffix(end);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) { return std::tolower(c); });
    int64_t mult = 1;
    if (suffix == "" || suffix == "b") mult = 1;
    else if (suffix == "kib" || suffix == "k") mult = 1LL << 10;
    else if (suffix == "mib" || suffix == "m") mult = 1LL << 20;
    else if (suffix == "gib" || suffix == "g") mult = 1LL << 30;
    else if (suffix == "tib" || suffix == "t") mult = 1LL << 40;
    else return false;
    out = (int64_t)(v * (double)mult);
    return out > 0;
}

bool parse_device_plan(const std::string & s, std::vector<DeviceEntry> & out, std::string & err) {
    out.clear();
    if (s.empty()) return true;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? s.size() + 1 : comma + 1;
        if (tok.empty()) continue;
        // forms: CPU[:budget], CUDA<n>[:budget], RPC:host:port[:budget]
        DeviceEntry e;
        size_t colon = tok.find(':');
        std::string head = colon == std::string::npos ? tok : tok.substr(0, colon);
        std::string rest = colon == std::string::npos ? "" : tok.substr(colon + 1);
        if (head == "CPU") {
            e.kind = "CPU";
            if (!rest.empty() && !parse_size(rest, e.budget_bytes)) { err = "bad CPU budget in: " + tok; return false; }
        } else if (head.rfind("CUDA", 0) == 0 && head.size() > 4) {
            e.kind = "CUDA"; e.id = head.substr(4);
            for (char c : e.id) if (!std::isdigit((unsigned char)c)) { err = "bad CUDA id in: " + tok; return false; }
            if (!rest.empty() && !parse_size(rest, e.budget_bytes)) { err = "bad CUDA budget in: " + tok; return false; }
        } else if (head == "RPC") {
            // rest = host:port[:budget]
            size_t c2 = rest.find(':');
            if (c2 == std::string::npos) { err = "RPC entry needs host:port: " + tok; return false; }
            e.kind = "RPC"; e.id = rest.substr(0, c2);
            std::string tail = rest.substr(c2 + 1);
            size_t c3 = tail.find(':');
            if (c3 == std::string::npos) {
                e.id += ":" + tail; // port only
            } else {
                e.id += ":" + tail.substr(0, c3);
                if (!parse_size(tail.substr(c3 + 1), e.budget_bytes)) { err = "bad RPC budget in: " + tok; return false; }
            }
            if (e.id.find(':') == std::string::npos) { err = "RPC entry needs host:port: " + tok; return false; }
        } else {
            err = "unknown device entry: " + tok;
            return false;
        }
        out.push_back(e);
    }
    if (out.empty()) { err = "empty device plan"; return false; }
    return true;
}

bool validate_config(const Config & cfg, std::string & err) {
    if (cfg.export_quant != "" && cfg.export_quant != "nvfp4" && cfg.export_quant != "f16" && cfg.export_quant != "bf16") {
        err = "unsupported --ft-export-quant: " + cfg.export_quant; return false;
    }
    if (cfg.mode == Mode::QAD_NVFP4 && cfg.qad_every < 1) { err = "--ft-qad-every must be >= 1"; return false; }
    if (cfg.mode == Mode::DFLASH2 && cfg.target.empty() && !cfg.allow_draft_only) {
        err = "dflash2 needs --ft-target <teacher.gguf> (or --ft-allow-draft-only)"; return false;
    }
    if (cfg.mode == Mode::QLORA && cfg.lora_rank < 1) { err = "--ft-lora-rank must be >= 1"; return false; }
    // QLoRA: base must be quantized; adapter tensors are not in llama_model's tensor list,
    // so llama_opt cannot train them yet. Refuse early rather than silently training full weights.
    if (cfg.mode == Mode::QLORA) {
        err = "qlora is not wired yet: LoRA adapter tensors live outside llama_model and llama_opt "
              "cannot update them; use --ft-mode sft (full FT) or qad-nvfp4 for now";
        return false;
    }
    for (const auto & d : cfg.devices) {
        if (d.budget_bytes < 0) { err = "negative budget for device " + d.kind + d.id; return false; }
    }
    return true;
}

std::string describe_plan(const Config & cfg) {
    char buf[64];
    std::string out = "ft mode=" + mode_name(cfg.mode);
    if (cfg.devices.empty()) {
        out += " devices=auto (--dev/--rpc/--ngl/--split-mode)";
    } else {
        out += " devices=";
        for (size_t i = 0; i < cfg.devices.size(); ++i) {
            const auto & d = cfg.devices[i];
            if (i) out += ",";
            out += d.kind + d.id + ":";
            if (d.budget_bytes) { std::snprintf(buf, sizeof(buf), "%lld", (long long)d.budget_bytes); out += buf; }
            else out += "unlimited";
        }
    }
    if (!cfg.target.empty()) out += " target=" + cfg.target;
    if (!cfg.export_quant.empty()) out += " export-quant=" + cfg.export_quant;
    return out;
}

} // namespace ft
