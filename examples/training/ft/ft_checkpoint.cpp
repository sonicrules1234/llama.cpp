#include "ft_checkpoint.h"
#include "log.h"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>

namespace ft {

std::string checkpoint_weights_path(const std::string & dir, Mode mode) {
    return dir + (mode == Mode::QLORA ? "/adapter.gguf" : "/model.gguf");
}

std::string checkpoint_opt_path(const std::string & dir) {
    return dir + "/opt.bin";
}

std::string checkpoint_meta_path(const std::string & dir) {
    return dir + "/meta";
}

bool make_dir(const std::string & dir) {
    if (dir.empty()) {
        return false;
    }
    if (mkdir(dir.c_str(), 0777) == 0) {
        return true;
    }
    return errno == EEXIST;
}

bool write_checkpoint_meta(const std::string & dir, int epoch_done, const std::string & mode) {
    const std::string tmp = checkpoint_meta_path(dir) + ".tmp";
    FILE * f = std::fopen(tmp.c_str(), "w");
    if (!f) {
        LOG_ERR("ft_checkpoint: cannot write %s\n", tmp.c_str());
        return false;
    }
    std::fprintf(f, "epoch_done=%d\nmode=%s\n", epoch_done, mode.c_str());
    if (std::fclose(f) != 0) {
        return false;
    }
    return std::rename(tmp.c_str(), checkpoint_meta_path(dir).c_str()) == 0;
}

bool read_checkpoint_meta(const std::string & dir, CheckpointInfo & info) {
    FILE * f = std::fopen(checkpoint_meta_path(dir).c_str(), "r");
    if (!f) {
        return false;
    }
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "epoch_done=", 11) == 0) {
            info.epoch_done = std::atoi(line + 11);
        } else if (std::strncmp(line, "mode=", 5) == 0) {
            info.mode = line + 5;
            info.mode.erase(info.mode.find_last_not_of(" \t\r\n") + 1);
        }
    }
    std::fclose(f);
    return info.epoch_done >= 0 && !info.mode.empty();
}

} // namespace ft
