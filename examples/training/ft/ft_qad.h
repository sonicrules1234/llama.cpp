#pragma once
#include "llama.h"
#include <cstdint>

namespace ft {

// Proximal NVFP4 QAD: round-trip every 2D float weight through NVFP4
// (quantize_row_nvfp4_ref -> dequantize_row_nvfp4) via the backend, so the
// master weights stay in the quantization grid after each application.
// Forward/backward still run on the master (no STE fake-quant in the
// graph yet); gradients are not propagated through the quantizer.
// Returns number of tensors projected, -1 on error.
int qad_project_nvfp4(llama_model * model, int64_t & n_elements_projected);

} // namespace ft
