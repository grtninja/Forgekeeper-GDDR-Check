#include "gddrbench/common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace gddrbench {
namespace {

std::string require_value(int argc, char** argv, int& index, std::string_view option) {
    if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option) + " requires a value");
    }
    return argv[++index];
}

std::uint64_t parse_u64(const std::string& text, std::string_view option) {
    std::size_t used = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &used, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(option) + " requires an unsigned integer");
    }
    if (used != text.size()) {
        throw std::invalid_argument(std::string(option) + " requires an unsigned integer");
    }
    return static_cast<std::uint64_t>(value);
}

int parse_int(const std::string& text, std::string_view option) {
    const auto raw = parse_u64(text, option);
    if (raw > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string(option) + " is too large");
    }
    return static_cast<int>(raw);
}

double parse_double(const std::string& text, std::string_view option) {
    std::size_t used = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(option) + " requires a number");
    }
    if (used != text.size() || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(option) + " requires a finite number");
    }
    return value;
}

void append_optional(std::ostringstream& out, std::string_view name,
                     const std::optional<double>& value, bool comma = true) {
    out << "\"" << name << "\":" << json_optional(value);
    if (comma) {
        out << ',';
    }
}

constexpr std::array<std::uint32_t, 64> kShaK = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

class Sha256 {
public:
    Sha256() : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                     0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

    void update(const std::uint8_t* data, std::size_t size) {
        total_bytes_ += size;
        while (size > 0) {
            const auto take = std::min(size, block_.size() - buffered_);
            std::memcpy(block_.data() + buffered_, data, take);
            buffered_ += take;
            data += take;
            size -= take;
            if (buffered_ == block_.size()) {
                transform(block_.data());
                buffered_ = 0;
            }
        }
    }

    std::array<std::uint8_t, 32> finish() {
        const std::uint64_t bit_count = total_bytes_ * 8U;
        block_[buffered_++] = 0x80U;
        if (buffered_ > 56) {
            std::fill(block_.begin() + static_cast<std::ptrdiff_t>(buffered_), block_.end(), std::uint8_t{0});
            transform(block_.data());
            buffered_ = 0;
        }
        std::fill(block_.begin() + static_cast<std::ptrdiff_t>(buffered_), block_.begin() + 56, std::uint8_t{0});
        for (int i = 0; i < 8; ++i) {
            block_[63 - i] = static_cast<std::uint8_t>(bit_count >> (i * 8));
        }
        transform(block_.data());

        std::array<std::uint8_t, 32> digest{};
        for (std::size_t i = 0; i < state_.size(); ++i) {
            digest[i * 4] = static_cast<std::uint8_t>(state_[i] >> 24);
            digest[i * 4 + 1] = static_cast<std::uint8_t>(state_[i] >> 16);
            digest[i * 4 + 2] = static_cast<std::uint8_t>(state_[i] >> 8);
            digest[i * 4 + 3] = static_cast<std::uint8_t>(state_[i]);
        }
        return digest;
    }

private:
    static std::uint32_t choose(std::uint32_t e, std::uint32_t f, std::uint32_t g) {
        return (e & f) ^ (~e & g);
    }
    static std::uint32_t majority(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        return (a & b) ^ (a & c) ^ (b & c);
    }
    static std::uint32_t big0(std::uint32_t x) {
        return std::rotr(x, 2) ^ std::rotr(x, 13) ^ std::rotr(x, 22);
    }
    static std::uint32_t big1(std::uint32_t x) {
        return std::rotr(x, 6) ^ std::rotr(x, 11) ^ std::rotr(x, 25);
    }
    static std::uint32_t small0(std::uint32_t x) {
        return std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
    }
    static std::uint32_t small1(std::uint32_t x) {
        return std::rotr(x, 17) ^ std::rotr(x, 19) ^ (x >> 10);
    }

    void transform(const std::uint8_t* data) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t i = 0; i < 16; ++i) {
            words[i] = (static_cast<std::uint32_t>(data[i * 4]) << 24) |
                       (static_cast<std::uint32_t>(data[i * 4 + 1]) << 16) |
                       (static_cast<std::uint32_t>(data[i * 4 + 2]) << 8) |
                       static_cast<std::uint32_t>(data[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < words.size(); ++i) {
            words[i] = small1(words[i - 2]) + words[i - 7] + small0(words[i - 15]) + words[i - 16];
        }

        auto a = state_[0]; auto b = state_[1]; auto c = state_[2]; auto d = state_[3];
        auto e = state_[4]; auto f = state_[5]; auto g = state_[6]; auto h = state_[7];
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto t1 = h + big1(e) + choose(e, f, g) + kShaK[i] + words[i];
            const auto t2 = big0(a) + majority(a, b, c);
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_;
    std::array<std::uint8_t, 64> block_{};
    std::size_t buffered_ = 0;
    std::uint64_t total_bytes_ = 0;
};

}  // namespace

Options parse_options(int argc, char** argv, bool plan_executable) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") options.help = true;
        else if (arg == "--device-uuid") options.device_uuid = require_value(argc, argv, i, arg);
        else if (arg == "--pci-bus-id") options.pci_bus_id = require_value(argc, argv, i, arg);
        else if (arg == "--output") options.output_path = require_value(argc, argv, i, arg);
        else if (arg == "--barrier-directory") options.barrier_directory = require_value(argc, argv, i, arg);
        else if (arg == "--barrier-id") options.barrier_id = require_value(argc, argv, i, arg);
        else if (arg == "--barrier-timeout-ms") options.barrier_timeout_ms = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--allocation-mib") options.allocation_mib = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--max-allocation-mib") options.max_allocation_mib = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--vram-fraction-limit") options.vram_fraction_limit = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--warmups") options.warmups = parse_int(require_value(argc, argv, i, arg), arg);
        else if (arg == "--repetitions") options.repetitions = parse_int(require_value(argc, argv, i, arg), arg);
        else if (arg == "--latency-accesses") options.latency_accesses = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--seed") options.seed = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--correctness-epochs") options.correctness_epochs = parse_int(require_value(argc, argv, i, arg), arg);
        else if (arg == "--retention-ms") options.retention_ms = parse_u64(require_value(argc, argv, i, arg), arg);
        else if (arg == "--quick-correctness") options.full_bit_sweep = false;
        else if (arg == "--skip-pcie") options.skip_pcie = true;
        else if (arg == "--skip-latency") options.skip_latency = true;
        else if (arg == "--no-telemetry") options.telemetry = false;
        else if (arg == "--dry-run") options.dry_run = true;
        else if (arg == "--control-snapshot") options.control.snapshot_path = require_value(argc, argv, i, arg);
        else if (arg == "--control-snapshot-id") options.control.snapshot_id = require_value(argc, argv, i, arg);
        else if (arg == "--requested-memory-offset-khz") options.control.requested_memory_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-memory-offset-khz") options.control.readback_memory_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--physical-mclk-mhz") options.control.physical_mclk_mhz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--effective-gddr-gbps") options.control.effective_gddr_gbps = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--requested-xbar-offset-khz") options.control.requested_xbar_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-xbar-offset-khz") options.control.readback_xbar_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--requested-sys-offset-khz") options.control.requested_sys_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-sys-offset-khz") options.control.readback_sys_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--requested-video-offset-khz") options.control.requested_video_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-video-offset-khz") options.control.readback_video_offset_khz = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--requested-nvvdd-uv") options.control.requested_nvvdd_uv = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-nvvdd-uv") options.control.readback_nvvdd_uv = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--requested-msvdd-uv") options.control.requested_msvdd_uv = parse_double(require_value(argc, argv, i, arg), arg);
        else if (arg == "--readback-msvdd-uv") options.control.readback_msvdd_uv = parse_double(require_value(argc, argv, i, arg), arg);
        else throw std::invalid_argument("unknown option: " + arg);
    }
    if (!options.help) validate_options(options, plan_executable);
    return options;
}

void validate_options(const Options& options, bool plan_executable) {
    if (options.allocation_mib == 0 || options.allocation_mib > options.max_allocation_mib) {
        throw std::invalid_argument("allocation-mib must be nonzero and no larger than max-allocation-mib");
    }
    if (options.max_allocation_mib == 0 || options.max_allocation_mib > kHardMaxAllocationMiB) {
        throw std::invalid_argument("max-allocation-mib must be in [1, 8192]");
    }
    if (!(options.vram_fraction_limit > 0.0 && options.vram_fraction_limit <= 0.90)) {
        throw std::invalid_argument("vram-fraction-limit must be in (0, 0.90]");
    }
    if (options.warmups < 0 || options.warmups > 20) {
        throw std::invalid_argument("warmups must be in [0, 20]");
    }
    if (options.repetitions < 3 || options.repetitions > 100) {
        throw std::invalid_argument("repetitions must be in [3, 100]");
    }
    if (options.latency_accesses == 0) {
        throw std::invalid_argument("latency-accesses must be nonzero");
    }
    if (options.correctness_epochs < 1 || options.correctness_epochs > 20) {
        throw std::invalid_argument("correctness-epochs must be in [1, 20]");
    }
    if (options.retention_ms > 3'600'000) {
        throw std::invalid_argument("retention-ms must be no larger than 3600000");
    }
    if (!options.control.snapshot_path.empty() && !std::filesystem::is_regular_file(options.control.snapshot_path)) {
        throw std::invalid_argument("control-snapshot must name an existing regular file");
    }
    if (options.barrier_directory.empty() != options.barrier_id.empty()) {
        throw std::invalid_argument("barrier-directory and barrier-id must be supplied together");
    }
    if (options.barrier_timeout_ms == 0 || options.barrier_timeout_ms > 600'000) {
        throw std::invalid_argument("barrier-timeout-ms must be in [1, 600000]");
    }
    if (!plan_executable && !options.dry_run && options.device_uuid.empty() && options.pci_bus_id.empty()) {
        throw std::invalid_argument("a live benchmark requires --device-uuid and/or --pci-bus-id");
    }
}

std::string usage(bool plan_executable) {
    std::ostringstream out;
    out << (plan_executable ? "forgegpu_gddr_plan" : "forgegpu_gddr_bench")
        << " [options]\n\n"
        << "Stable identity: --device-uuid GPU-... and/or --pci-bus-id 0000:01:00.0\n"
        << "Bounds: --allocation-mib N --max-allocation-mib N --vram-fraction-limit F\n"
        << "Sampling: --warmups N --repetitions N --latency-accesses N --seed N\n"
        << "Correctness: --correctness-epochs N --retention-ms N --quick-correctness\n"
        << "Selection: --skip-pcie --skip-latency --no-telemetry\n"
        << "Evidence: --control-snapshot PATH --control-snapshot-id ID --output PATH\n"
        << "Concurrent calibration: --barrier-directory PATH --barrier-id ID --barrier-timeout-ms N\n"
        << "Correlation: --requested-memory-offset-khz N --readback-memory-offset-khz N\n"
        << "             --physical-mclk-mhz N --effective-gddr-gbps N\n"
        << "             --requested/readback-{xbar,sys,video}-offset-khz N\n"
        << "             --requested/readback-{nvvdd,msvdd}-uv N\n";
    if (!plan_executable) out << "No-execution parse: --dry-run (the separate plan executable is the hard no-CUDA route)\n";
    return out.str();
}

std::string json_escape(std::string_view text) {
    std::ostringstream out;
    for (const unsigned char c : text) {
        switch (c) {
            case '\"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20U) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                else out << static_cast<char>(c);
        }
    }
    return out.str();
}

std::string json_string(std::string_view text) { return "\"" + json_escape(text) + "\""; }

std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out << std::setprecision(12) << value;
    return out.str();
}

std::string json_optional(const std::optional<double>& value) {
    return value ? json_number(*value) : "null";
}

std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("could not open control snapshot for hashing");
    Sha256 sha;
    std::array<std::uint8_t, 1U << 16> buffer{};
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) sha.update(buffer.data(), static_cast<std::size_t>(count));
    }
    const auto digest = sha.finish();
    std::ostringstream out;
    for (const auto byte : digest) out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
    return out.str();
}

std::string build_plan_json(const Options& options, std::string_view executable_role) {
    std::ostringstream out;
    out << '{'
        << "\"schema_version\":\"forgekeeper.gddr-benchmark.v1\","
        << "\"status\":\"planned\","
        << "\"run_state\":\"DRY_RUN\","
        << "\"executable_role\":" << json_string(executable_role) << ','
        << "\"cuda_runtime_initialized\":false,"
        << "\"gpu_execution\":false,"
        << "\"mutation_performed\":false,"
        << "\"restore_required\":false,"
        << "\"restore_proof\":\"not_applicable_read_only_harness\","
        << "\"target\":{\"gpu_uuid\":" << (options.device_uuid.empty() ? "null" : json_string(options.device_uuid))
        << ",\"pci_bus_id\":" << (options.pci_bus_id.empty() ? "null" : json_string(options.pci_bus_id)) << "},"
        << "\"bounds\":{\"allocation_mib\":" << options.allocation_mib
        << ",\"max_allocation_mib\":" << options.max_allocation_mib
        << ",\"compiled_hard_max_allocation_mib\":" << kHardMaxAllocationMiB
        << ",\"vram_fraction_limit\":" << json_number(options.vram_fraction_limit) << "},"
        << "\"sampling\":{\"warmups\":" << options.warmups
        << ",\"repetitions\":" << options.repetitions
        << ",\"latency_accesses\":" << options.latency_accesses
        << ",\"seed\":" << options.seed
        << ",\"correctness_epochs\":" << options.correctness_epochs
        << ",\"retention_ms\":" << options.retention_ms
        << ",\"full_64_bit_sweep\":" << (options.full_bit_sweep ? "true" : "false") << "},"
        << "\"patterns\":{\"device_gddr\":[\"read\",\"write\",\"copy\",\"triad\"],"
        << "\"latency_sensitive\":" << (options.skip_latency ? "false" : "true") << ','
        << "\"host_pcie_separate_namespace\":" << (options.skip_pcie ? "false" : "true") << "},"
        << "\"correctness\":{\"randomized_fill_copy_verify\":true,\"clean_room_standard_patterns\":["
        << "\"address_as_data\",\"walking_ones_and_zeros\",\"moving_inversions\","
        << "\"parallel_partitioned_march_c_minus\",\"checkerboard_npsf\",\"optional_retention\"],"
        << "\"fail_on_any_mismatch\":true,"
        << "\"mismatch_count\":null,\"first_mismatch\":null,\"deterministic_output_hash\":null},"
        << "\"control_correlation\":{"
        << "\"control_snapshot_id\":" << (options.control.snapshot_id.empty() ? "null" : json_string(options.control.snapshot_id)) << ','
        << "\"control_snapshot_sha256\":" << (options.control.snapshot_path.empty() ? "null" : json_string(sha256_file(options.control.snapshot_path))) << ',';
    append_optional(out, "requested_memory_offset_khz", options.control.requested_memory_offset_khz);
    append_optional(out, "readback_memory_offset_khz", options.control.readback_memory_offset_khz);
    append_optional(out, "physical_mclk_mhz", options.control.physical_mclk_mhz);
    append_optional(out, "effective_gddr_gbps", options.control.effective_gddr_gbps);
    append_optional(out, "requested_xbar_offset_khz", options.control.requested_xbar_offset_khz);
    append_optional(out, "readback_xbar_offset_khz", options.control.readback_xbar_offset_khz);
    append_optional(out, "requested_sys_offset_khz", options.control.requested_sys_offset_khz);
    append_optional(out, "readback_sys_offset_khz", options.control.readback_sys_offset_khz);
    append_optional(out, "requested_video_offset_khz", options.control.requested_video_offset_khz);
    append_optional(out, "readback_video_offset_khz", options.control.readback_video_offset_khz);
    append_optional(out, "requested_nvvdd_uv", options.control.requested_nvvdd_uv);
    append_optional(out, "readback_nvvdd_uv", options.control.readback_nvvdd_uv);
    append_optional(out, "requested_msvdd_uv", options.control.requested_msvdd_uv);
    append_optional(out, "readback_msvdd_uv", options.control.readback_msvdd_uv, false);
    out << "},"
        << "\"metric_namespaces\":{\"device_gddr\":\"on-device traffic only\","
        << "\"host_pcie\":\"host-device transfer only; never reported as GDDR bandwidth\"},"
        << "\"concurrency_barrier\":{\"enabled\":" << (!options.barrier_id.empty() ? "true" : "false")
        << ",\"barrier_id\":" << (options.barrier_id.empty() ? "null" : json_string(options.barrier_id))
        << ",\"timeout_ms\":" << options.barrier_timeout_ms << "},"
        << "\"telemetry\":{\"enabled\":" << (options.telemetry ? "true" : "false")
        << ",\"phases\":[\"before\",\"during\",\"after\"],\"ecc_when_available\":true}"
        << '}';
    return out.str();
}

void emit_text(const std::string& text, const std::filesystem::path& output_path) {
    if (output_path.empty()) {
        std::cout << text << '\n';
        return;
    }
    std::filesystem::create_directories(output_path.parent_path());
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("could not open output path");
    output << text << '\n';
}

}  // namespace gddrbench
