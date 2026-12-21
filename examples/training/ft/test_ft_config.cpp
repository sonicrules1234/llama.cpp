#include "ft_config.h"
#include <cassert>
#include <cstdio>

int main() {
    ft::Mode m;
    assert(ft::parse_mode("qad-nvfp4", m) && m == ft::Mode::QAD_NVFP4);
    assert(!ft::parse_mode("nope", m));

    int64_t v;
    assert(ft::parse_size("8GiB", v) && v == (8LL << 30));
    assert(ft::parse_size("512", v) && v == 512);
    assert(!ft::parse_size("8XB", v));

    std::vector<ft::DeviceEntry> devs; std::string err;
    assert(ft::parse_device_plan("CUDA0:8GiB,CUDA1,CPU:16GiB,RPC:127.0.0.1:50052:4GiB", devs, err));
    assert(devs.size() == 4 && devs[0].kind == "CUDA" && devs[0].id == "0" && devs[0].budget_bytes == (8LL << 30));
    assert(devs[3].kind == "RPC" && devs[3].id == "127.0.0.1:50052");
    assert(!ft::parse_device_plan("TPU:1GiB", devs, err));
    assert(!ft::parse_device_plan("RPC:50052", devs, err));

    ft::Config cfg; cfg.mode = ft::Mode::DFLASH2;
    assert(!ft::validate_config(cfg, err)); // needs target
    cfg.target = "teacher.gguf";
    assert(ft::validate_config(cfg, err));
    cfg.mode = ft::Mode::QLORA;
    assert(!ft::validate_config(cfg, err)); // explicitly not wired yet
    puts("ft_config tests passed");
    return 0;
}
