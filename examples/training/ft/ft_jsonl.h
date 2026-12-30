#pragma once
#include "llama.h"
#include "common.h"
#include <string>

namespace ft {

// Build length-bucketed ggml_opt_datasets from a JSONL file of
// question/answer records: records are grouped by length so short records
// are padded only to their bucket size, not to the longest record.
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
std::vector<ggml_opt_dataset_t> build_jsonl_datasets(struct llama_context * ctx, const common_params & params,
                                                     const std::string & path, std::string & err);

} // namespace ft
