#pragma once
#include <string>

namespace ft {

// Generate a fresh LoRA adapter GGUF for a base model GGUF: F32 a tensors
// (random normal, scaled 1/sqrt(in)) and zero b tensors for the standard
// matmul targets (attn q/k/v/output, ffn gate/up/down). The base model
// itself is never modified. Returns true on success.
bool generate_lora_adapter_from_gguf(const std::string & base_path, const std::string & out_path,
                                     int rank, float alpha, const std::string & targets = "all");

// Write a loaded (possibly trained) adapter back to a GGUF file, preserving
// the base architecture and alpha from the adapter's metadata.
bool save_lora_adapter(struct llama_adapter_lora * adapter, const std::string & path);

} // namespace ft
