// Thin boundary between the torch side and the device side (standard types only). Each name registers one configuration that never changes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace p150a {
    // Kernel folder. The torch side sets it from the location of the library.
    void set_kernel_dir(const std::string& dir);
    // Bytes per core that the circular buffers of one program may take. Set once when the library is loaded, from BUDGET in config.py.
    void set_budget(uint32_t bytes);
    // Registers a program for op ("gemm", "lokr_fwd", ...) and configuration and returns its name. The same configuration is registered once.
    std::string define(const std::string& op, const std::vector<int64_t>& spec);
    // Plan only, without a device: builds the plan text from configuration, grid and budget. Throws when impossible.
    std::string explain(const std::string& op, const std::vector<int64_t>& spec, uint32_t gx, uint32_t gy, uint32_t budget);
    // Number of programs actually built in the queue (per name) and the last plan. JSON.
    std::string stats();
    void reset_stats();
}  // namespace p150a
