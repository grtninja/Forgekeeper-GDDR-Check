#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gddrbench {

inline constexpr std::uint64_t kHardMaxAllocationMiB = 8192;

struct ControlCorrelation {
    std::filesystem::path snapshot_path;
    std::string snapshot_id;
    std::optional<double> requested_memory_offset_khz;
    std::optional<double> readback_memory_offset_khz;
    std::optional<double> physical_mclk_mhz;
    std::optional<double> effective_gddr_gbps;
    std::optional<double> requested_xbar_offset_khz;
    std::optional<double> readback_xbar_offset_khz;
    std::optional<double> requested_sys_offset_khz;
    std::optional<double> readback_sys_offset_khz;
    std::optional<double> requested_video_offset_khz;
    std::optional<double> readback_video_offset_khz;
    std::optional<double> requested_nvvdd_uv;
    std::optional<double> readback_nvvdd_uv;
    std::optional<double> requested_msvdd_uv;
    std::optional<double> readback_msvdd_uv;
};

struct Options {
    std::string device_uuid;
    std::string pci_bus_id;
    std::filesystem::path output_path;
    std::filesystem::path barrier_directory;
    std::string barrier_id;
    std::uint64_t barrier_timeout_ms = 120'000;
    std::uint64_t allocation_mib = 512;
    std::uint64_t max_allocation_mib = 2048;
    double vram_fraction_limit = 0.70;
    int warmups = 3;
    int repetitions = 7;
    std::uint64_t latency_accesses = 16'777'216;
    std::uint64_t seed = 20'260'822;
    int correctness_epochs = 2;
    std::uint64_t retention_ms = 0;
    bool full_bit_sweep = true;
    bool skip_pcie = false;
    bool skip_latency = false;
    bool telemetry = true;
    bool dry_run = false;
    bool help = false;
    ControlCorrelation control;
};

Options parse_options(int argc, char** argv, bool plan_executable);
void validate_options(const Options& options, bool plan_executable);
std::string usage(bool plan_executable);
std::string build_plan_json(const Options& options, std::string_view executable_role);
void emit_text(const std::string& text, const std::filesystem::path& output_path);

std::string json_escape(std::string_view text);
std::string json_string(std::string_view text);
std::string json_number(double value);
std::string json_optional(const std::optional<double>& value);
std::string sha256_file(const std::filesystem::path& path);

}  // namespace gddrbench
