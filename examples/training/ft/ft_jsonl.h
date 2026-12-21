#pragma once
#include "llama.h"
#include "common.h"
#include <string>

namespace ft {

// Build an ggml_opt_dataset from a JSONL file of question/answer records.
// Supported record shapes (first match wins):
//   {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]}
//   {"prompt": ..., "completion": ...}
//   {"question": ..., "answer": ...}
//   {"instruction": ..., "output": ...}
//   {"input": ..., "output": ...}
//   {"text": ...}                       (whole text, unmasked)
// Messages are rendered with the model's chat template when available.
// Only the completion/answer tokens carry labels (prompt tokens are
// masked with label -1); the base text input via --file is unchanged.
// Returns nullptr on error.
ggml_opt_dataset_t build_jsonl_dataset(struct llama_context * ctx, const common_params & params,
                                       const std::string & path, std::string & err);

} // namespace ft
