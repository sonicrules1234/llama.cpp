#pragma once
#include "ft_config.h"
#include <string>

namespace ft {

struct CheckpointInfo {
    int         epoch_done = -1; // number of fully completed epochs
    std::string mode;            // ft mode name the checkpoint was written with
};

// Checkpoint layout in dir:
//   weights: adapter.gguf (qlora) or model.gguf (other modes)
//   opt.bin:  optimizer state (AdamW momenta, step counter)
//   meta:     plain text, written last; its presence marks a complete checkpoint
bool write_checkpoint_meta(const std::string & dir, int epoch_done, const std::string & mode);
bool read_checkpoint_meta(const std::string & dir, CheckpointInfo & info);

std::string checkpoint_weights_path(const std::string & dir, Mode mode);
std::string checkpoint_opt_path(const std::string & dir);
std::string checkpoint_meta_path(const std::string & dir);

// mkdir -p equivalent for dir (single level is enough for our use)
bool make_dir(const std::string & dir);

} // namespace ft
