#pragma once
#include "llama.h"
#include <cstdint>

namespace ft {

// Convert all float weights (F32/F16/BF16) to the target dtype in place via
// the backend, using ggml type traits. Quantized tensors are left alone.
// Returns number of tensors converted, -1 on error.
int convert_master_dtype(llama_model * model, enum ggml_type target);

} // namespace ft
