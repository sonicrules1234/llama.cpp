#pragma once
#include "ggml.h"
#include <string>
#include <vector>

namespace ft {

enum class Mode { SFT, QAD_NVFP4, DFLASH2, QLORA };

struct DeviceEntry {
    std::string kind;    // CPU, CUDA, RPC
    std::string id;      // e.g. "0", "host:50052", "" for CPU
    int64_t     budget_bytes = 0; // 0 = unlimited
};

struct Config {
    Mode        mode = Mode::SFT;
    enum ggml_type master = GGML_TYPE_BF16; // master weight dtype (bf16 by default)
    std::vector<DeviceEntry> devices; // explicit plan; empty = auto from common_params
    std::string target;               // teacher model for DFLASH2
    std::string export_quant;         // "", nvfp4, f16, bf16
    int         qad_every = 1;
    int         lora_rank = 16;
    float       lora_alpha = 32.0f;
    bool        allow_draft_only = false;
    bool        dry_run = false;
};

bool parse_mode(const std::string & s, Mode & out);
std::string mode_name(Mode m);
bool parse_device_plan(const std::string & s, std::vector<DeviceEntry> & out, std::string & err);
bool parse_size(const std::string & s, int64_t & out); // 512, 16MiB, 8GiB, 1.5GiB
// Validate a Config against loaded backend devices. Returns false + err on hard error.
bool validate_config(const Config & cfg, std::string & err);
std::string describe_plan(const Config & cfg);

} // namespace ft
