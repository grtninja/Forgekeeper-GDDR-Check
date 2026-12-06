#include "gddrbench/common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using gddrbench::Options;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::string utc_now() {
    const auto now = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return out.str();
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

std::string trim(std::string value) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}

bool safe_device_selector(const std::string& value) {
    return !value.empty() && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == ':' || c == '.';
    });
}

std::optional<std::string> normalize_pci_bus_id(const std::string& value) {
    unsigned int domain = 0, bus = 0, device = 0, function = 0;
    char trailing = '\0';
    if (std::sscanf(value.c_str(), "%x:%x:%x.%x%c", &domain, &bus, &device, &function, &trailing) != 4 ||
        bus > 0xffU || device > 0x1fU || function > 7U) {
        return std::nullopt;
    }
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(8) << domain << ':'
        << std::setw(2) << bus << ':' << std::setw(2) << device << '.' << function;
    return lower(out.str());
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() { return data_; }
    const T* get() const { return data_; }
    std::size_t count() const { return count_; }
private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

template <typename T>
class PinnedBuffer {
public:
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        cuda_check(cudaMallocHost(reinterpret_cast<void**>(&data_), count * sizeof(T)), "cudaMallocHost");
    }
    ~PinnedBuffer() { if (data_) cudaFreeHost(data_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    T* get() { return data_; }
    std::size_t count() const { return count_; }
private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
};

class EventPair {
public:
    EventPair() {
        cuda_check(cudaEventCreate(&start_), "cudaEventCreate(start)");
        cuda_check(cudaEventCreate(&stop_), "cudaEventCreate(stop)");
    }
    ~EventPair() {
        if (start_) cudaEventDestroy(start_);
        if (stop_) cudaEventDestroy(stop_);
    }
    float time_ms(const std::function<void()>& launch) {
        cuda_check(cudaEventRecord(start_), "cudaEventRecord(start)");
        launch();
        cuda_check(cudaGetLastError(), "kernel or copy launch");
        cuda_check(cudaEventRecord(stop_), "cudaEventRecord(stop)");
        cuda_check(cudaEventSynchronize(stop_), "cudaEventSynchronize(stop)");
        float milliseconds = 0.0F;
        cuda_check(cudaEventElapsedTime(&milliseconds, start_, stop_), "cudaEventElapsedTime");
        return milliseconds;
    }
private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

__host__ __device__ std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

enum class PatternMode : int {
    splitmix = 0,
    address_as_data = 1,
    constant = 2,
    checkerboard = 3,
};

__host__ __device__ std::uint64_t expected_value(PatternMode mode, std::uint64_t index,
                                                  std::uint64_t seed, std::uint64_t parameter) {
    switch (mode) {
        case PatternMode::splitmix: return mix64(seed ^ index);
        case PatternMode::address_as_data: return mix64(seed ^ (index * 0xd6e8feb86659fd93ULL));
        case PatternMode::constant: return parameter;
        case PatternMode::checkerboard:
            return ((index ^ seed) & 1ULL) ? 0xaaaaaaaaaaaaaaaaULL : 0x5555555555555555ULL;
    }
    return 0;
}

__global__ void fill_pattern_kernel(std::uint64_t* output, std::uint64_t count,
                                    PatternMode mode, std::uint64_t seed, std::uint64_t parameter) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        output[index] = expected_value(mode, index, seed, parameter);
    }
}

__global__ void invert_kernel(std::uint64_t* data, std::uint64_t count) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        data[index] = ~data[index];
    }
}

__global__ void copy_kernel(const std::uint64_t* input, std::uint64_t* output, std::uint64_t count) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        output[index] = input[index];
    }
}

__global__ void triad_kernel(const std::uint64_t* first, const std::uint64_t* second,
                             std::uint64_t* output, std::uint64_t count, std::uint64_t scalar) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        output[index] = first[index] + scalar * second[index];
    }
}

__global__ void read_kernel(const std::uint64_t* input, std::uint64_t count,
                            std::uint64_t* block_sinks) {
    extern __shared__ std::uint64_t scratch[];
    std::uint64_t value = 0;
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        value ^= mix64(input[index] ^ index);
    }
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2U; offset > 0; offset >>= 1U) {
        if (threadIdx.x < offset) scratch[threadIdx.x] ^= scratch[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) block_sinks[blockIdx.x] = scratch[0];
}

struct VerifyBlock {
    std::uint64_t actual_xor;
    std::uint64_t expected_xor;
    std::uint64_t actual_sum;
    std::uint64_t expected_sum;
    std::uint64_t mismatches;
    std::uint64_t first_mismatch;
};

__global__ void verify_pattern_kernel(const std::uint64_t* data, std::uint64_t count,
                                      PatternMode mode, std::uint64_t seed, std::uint64_t parameter,
                                      bool invert_expected, VerifyBlock* results,
                                      unsigned long long* bit_errors) {
    __shared__ std::uint64_t actual_xor[256];
    __shared__ std::uint64_t expected_xor[256];
    __shared__ std::uint64_t actual_sum[256];
    __shared__ std::uint64_t expected_sum[256];
    __shared__ std::uint64_t mismatches[256];
    __shared__ std::uint64_t first[256];
    std::uint64_t ax = 0, ex = 0, as = 0, es = 0, errors = 0;
    std::uint64_t first_error = ~0ULL;
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const std::uint64_t actual = data[index];
        std::uint64_t expected = expected_value(mode, index, seed, parameter);
        if (invert_expected) expected = ~expected;
        const auto ah = mix64(actual ^ index);
        const auto eh = mix64(expected ^ index);
        ax ^= ah; ex ^= eh; as += ah; es += eh;
        if (actual != expected) {
            ++errors; first_error = min(first_error, index);
            std::uint64_t difference = actual ^ expected;
            while (difference) {
                const int bit = __ffsll(static_cast<long long>(difference)) - 1;
                atomicAdd(&bit_errors[bit], 1ULL);
                difference &= difference - 1ULL;
            }
        }
    }
    const unsigned int lane = threadIdx.x;
    actual_xor[lane] = ax; expected_xor[lane] = ex;
    actual_sum[lane] = as; expected_sum[lane] = es;
    mismatches[lane] = errors; first[lane] = first_error;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2U; offset > 0; offset >>= 1U) {
        if (lane < offset) {
            actual_xor[lane] ^= actual_xor[lane + offset];
            expected_xor[lane] ^= expected_xor[lane + offset];
            actual_sum[lane] += actual_sum[lane + offset];
            expected_sum[lane] += expected_sum[lane + offset];
            mismatches[lane] += mismatches[lane + offset];
            first[lane] = min(first[lane], first[lane + offset]);
        }
        __syncthreads();
    }
    if (lane == 0) results[blockIdx.x] = {
        actual_xor[0], expected_xor[0], actual_sum[0], expected_sum[0], mismatches[0], first[0]
    };
}

__global__ void verify_triad_kernel(const std::uint64_t* data, std::uint64_t count,
                                    std::uint64_t seed_first, std::uint64_t seed_second,
                                    std::uint64_t scalar, VerifyBlock* results,
                                    unsigned long long* bit_errors) {
    __shared__ std::uint64_t actual_xor[256], expected_xor[256], actual_sum[256], expected_sum[256];
    __shared__ std::uint64_t mismatches[256], first[256];
    std::uint64_t ax = 0, ex = 0, as = 0, es = 0, errors = 0, first_error = ~0ULL;
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const auto actual = data[index];
        const auto expected = expected_value(PatternMode::splitmix, index, seed_first, 0) +
                              scalar * expected_value(PatternMode::splitmix, index, seed_second, 0);
        const auto ah = mix64(actual ^ index), eh = mix64(expected ^ index);
        ax ^= ah; ex ^= eh; as += ah; es += eh;
        if (actual != expected) {
            ++errors; first_error = min(first_error, index);
            std::uint64_t difference = actual ^ expected;
            while (difference) {
                const int bit = __ffsll(static_cast<long long>(difference)) - 1;
                atomicAdd(&bit_errors[bit], 1ULL);
                difference &= difference - 1ULL;
            }
        }
    }
    const unsigned int lane = threadIdx.x;
    actual_xor[lane] = ax; expected_xor[lane] = ex; actual_sum[lane] = as; expected_sum[lane] = es;
    mismatches[lane] = errors; first[lane] = first_error; __syncthreads();
    for (unsigned int offset = blockDim.x / 2U; offset > 0; offset >>= 1U) {
        if (lane < offset) {
            actual_xor[lane] ^= actual_xor[lane + offset]; expected_xor[lane] ^= expected_xor[lane + offset];
            actual_sum[lane] += actual_sum[lane + offset]; expected_sum[lane] += expected_sum[lane + offset];
            mismatches[lane] += mismatches[lane + offset]; first[lane] = min(first[lane], first[lane + offset]);
        }
        __syncthreads();
    }
    if (lane == 0) results[blockIdx.x] = {
        actual_xor[0], expected_xor[0], actual_sum[0], expected_sum[0], mismatches[0], first[0]
    };
}

__global__ void march_read_write_kernel(std::uint64_t* data, std::uint64_t count,
                                        std::uint64_t expected, std::uint64_t replacement,
                                        bool descending, unsigned long long* errors,
                                        unsigned long long* first_mismatch,
                                        unsigned long long* bit_errors) {
    const std::uint64_t workers = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t worker = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t chunk = (count + workers - 1U) / workers;
    const std::uint64_t begin = min(worker * chunk, count);
    const std::uint64_t end = min(begin + chunk, count);
    std::uint64_t local_errors = 0, local_first = ~0ULL;
    if (!descending) {
        for (std::uint64_t index = begin; index < end; ++index) {
            if (data[index] != expected) {
                ++local_errors; local_first = min(local_first, index);
                std::uint64_t difference = data[index] ^ expected;
                while (difference) {
                    const int bit = __ffsll(static_cast<long long>(difference)) - 1;
                    atomicAdd(&bit_errors[bit], 1ULL);
                    difference &= difference - 1ULL;
                }
            }
            data[index] = replacement;
        }
    } else {
        for (std::uint64_t cursor = end; cursor > begin; --cursor) {
            const auto index = cursor - 1U;
            if (data[index] != expected) {
                ++local_errors; local_first = min(local_first, index);
                std::uint64_t difference = data[index] ^ expected;
                while (difference) {
                    const int bit = __ffsll(static_cast<long long>(difference)) - 1;
                    atomicAdd(&bit_errors[bit], 1ULL);
                    difference &= difference - 1ULL;
                }
            }
            data[index] = replacement;
        }
    }
    if (local_errors) {
        atomicAdd(errors, static_cast<unsigned long long>(local_errors));
        atomicMin(first_mismatch, static_cast<unsigned long long>(local_first));
    }
}

__global__ void latency_chain_kernel(const std::uint32_t* next, std::uint64_t accesses,
                                     std::uint32_t* sink) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        std::uint32_t position = 0;
        for (std::uint64_t i = 0; i < accesses; ++i) position = next[position];
        *sink = position;
    }
}

struct TelemetrySample {
    bool available = false;
    std::string error;
    std::map<std::string, std::string> fields;
};

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> values;
    std::string current;
    for (const char c : line) {
        if (c == ',') { values.push_back(trim(current)); current.clear(); }
        else if (c != '\r' && c != '\n') current.push_back(c);
    }
    values.push_back(trim(current));
    return values;
}

TelemetrySample query_telemetry(const std::string& uuid) {
    TelemetrySample sample;
    if (!safe_device_selector(uuid)) { sample.error = "unsafe device selector"; return sample; }
    static const std::array<const char*, 17> fields = {
        "timestamp", "name", "uuid", "pci.bus_id", "pci.sub_device_id", "driver_version", "vbios_version",
        "temperature.gpu", "temperature.memory", "power.draw", "power.limit", "clocks.current.graphics",
        "clocks.current.sm", "clocks.current.memory", "clocks.current.video",
        "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total"
    };
    std::ostringstream query;
    for (std::size_t i = 0; i < fields.size(); ++i) { if (i) query << ','; query << fields[i]; }
    const std::string command = "nvidia-smi.exe --query-gpu=" + query.str() +
                                " --format=csv,noheader,nounits -i " + uuid + " 2>NUL";
#ifdef _WIN32
    FILE* pipe = _popen(command.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (!pipe) { sample.error = "could not start nvidia-smi"; return sample; }
    std::array<char, 8192> buffer{};
    std::string output;
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) output += buffer.data();
#ifdef _WIN32
    const int exit_code = _pclose(pipe);
#else
    const int exit_code = pclose(pipe);
#endif
    if (exit_code != 0 || trim(output).empty()) {
        sample.error = "nvidia-smi telemetry query failed";
        return sample;
    }
    const auto values = split_csv(output.substr(0, output.find('\n')));
    if (values.size() != fields.size()) {
        sample.error = "nvidia-smi telemetry field count mismatch";
        return sample;
    }
    sample.available = true;
    for (std::size_t i = 0; i < fields.size(); ++i) sample.fields.emplace(fields[i], values[i]);
    return sample;
}

std::string telemetry_json(const TelemetrySample& sample) {
    std::ostringstream out;
    out << "{\"available\":" << (sample.available ? "true" : "false")
        << ",\"error\":" << (sample.error.empty() ? "null" : gddrbench::json_string(sample.error))
        << ",\"fields\":{";
    bool first = true;
    for (const auto& [key, value] : sample.fields) {
        if (!first) out << ',';
        first = false;
        out << gddrbench::json_string(key) << ':' << gddrbench::json_string(value);
    }
    out << "}}";
    return out.str();
}

std::string cuda_uuid(const cudaUUID_t& uuid) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(uuid.bytes);
    std::ostringstream out;
    out << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        out << std::setw(2) << static_cast<unsigned int>(bytes[i]);
        if (i == 3 || i == 5 || i == 7 || i == 9) out << '-';
    }
    return out.str();
}

struct DeviceIdentity {
    int ordinal = -1;
    cudaDeviceProp properties{};
    int memory_clock_khz = 0;
    std::string uuid;
    std::string pci_bus_id;
};

DeviceIdentity resolve_device(const Options& options) {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    std::vector<DeviceIdentity> matches;
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        DeviceIdentity candidate;
        candidate.ordinal = ordinal;
        cuda_check(cudaGetDeviceProperties(&candidate.properties, ordinal), "cudaGetDeviceProperties");
        cuda_check(cudaDeviceGetAttribute(&candidate.memory_clock_khz, cudaDevAttrMemoryClockRate, ordinal),
                   "cudaDeviceGetAttribute(memory clock)");
        candidate.uuid = cuda_uuid(candidate.properties.uuid);
        std::array<char, 64> bdf{};
        cuda_check(cudaDeviceGetPCIBusId(bdf.data(), static_cast<int>(bdf.size()), ordinal), "cudaDeviceGetPCIBusId");
        const auto normalized_candidate_bdf = normalize_pci_bus_id(bdf.data());
        if (!normalized_candidate_bdf) throw std::runtime_error("CUDA returned an invalid PCI bus ID");
        candidate.pci_bus_id = *normalized_candidate_bdf;
        const bool uuid_matches = options.device_uuid.empty() || lower(options.device_uuid) == lower(candidate.uuid);
        const auto requested_bdf = options.pci_bus_id.empty() ? std::optional<std::string>{} : normalize_pci_bus_id(options.pci_bus_id);
        if (!options.pci_bus_id.empty() && !requested_bdf) throw std::runtime_error("requested PCI bus ID is invalid");
        const bool bdf_matches = options.pci_bus_id.empty() || *requested_bdf == candidate.pci_bus_id;
        if (uuid_matches && bdf_matches) matches.push_back(candidate);
    }
    if (matches.size() != 1) {
        throw std::runtime_error("stable device selector resolved to " + std::to_string(matches.size()) + " devices; expected exactly one");
    }
    return matches.front();
}

std::string filesystem_token(std::string value) {
    for (char& c : value) {
        const auto u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) || c == '-' || c == '_')) c = '_';
    }
    return value;
}

void await_concurrency_barrier(const Options& options, const DeviceIdentity& identity) {
    if (options.barrier_id.empty()) return;
    std::filesystem::create_directories(options.barrier_directory);
    const auto id = filesystem_token(options.barrier_id);
    const auto gpu = filesystem_token(identity.uuid);
    const auto ready = options.barrier_directory / (id + "." + gpu + ".ready.json");
    const auto temporary = ready.string() + ".tmp";
    const auto release = options.barrier_directory / (id + ".release");
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("could not write concurrency ready marker");
        out << "{\"barrier_id\":" << gddrbench::json_string(options.barrier_id)
            << ",\"gpu_uuid\":" << gddrbench::json_string(identity.uuid)
            << ",\"pci_bus_id\":" << gddrbench::json_string(identity.pci_bus_id)
            << ",\"ready_utc\":" << gddrbench::json_string(utc_now()) << "}\n";
    }
    std::filesystem::rename(temporary, ready);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(options.barrier_timeout_ms);
    while (!std::filesystem::is_regular_file(release)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("concurrency barrier timed out before release");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
}

struct TimedMetric {
    std::string name;
    std::uint64_t kernel_bytes_read = 0;
    std::uint64_t kernel_bytes_written = 0;
    std::uint64_t logical_payload_bytes = 0;
    std::uint64_t device_traffic_bytes = 0;
    std::vector<double> elapsed_ns;
    std::vector<double> bandwidth_gbytes_per_s;
    double minimum = 0;
    double median = 0;
    double maximum = 0;
    double mean = 0;
    double efficiency_pct = 0;
};

double median(std::vector<double> values) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

TimedMetric measure_kernel(const std::string& name, std::uint64_t bytes_read,
                           std::uint64_t bytes_written, std::uint64_t logical_payload,
                           int warmups, int repetitions, double theoretical_gbytes_per_s,
                           const std::function<void()>& launch) {
    for (int i = 0; i < warmups; ++i) {
        launch();
        cuda_check(cudaGetLastError(), "warmup launch");
        cuda_check(cudaDeviceSynchronize(), "warmup synchronize");
    }
    EventPair events;
    TimedMetric metric;
    metric.name = name;
    metric.kernel_bytes_read = bytes_read;
    metric.kernel_bytes_written = bytes_written;
    metric.logical_payload_bytes = logical_payload;
    metric.device_traffic_bytes = bytes_read + bytes_written;
    for (int i = 0; i < repetitions; ++i) {
        const double ns = static_cast<double>(events.time_ms(launch)) * 1.0e6;
        metric.elapsed_ns.push_back(ns);
        metric.bandwidth_gbytes_per_s.push_back(
            static_cast<double>(metric.device_traffic_bytes) / (ns * 1.0e-9) / 1.0e9);
    }
    metric.minimum = *std::min_element(metric.bandwidth_gbytes_per_s.begin(), metric.bandwidth_gbytes_per_s.end());
    metric.maximum = *std::max_element(metric.bandwidth_gbytes_per_s.begin(), metric.bandwidth_gbytes_per_s.end());
    metric.median = median(metric.bandwidth_gbytes_per_s);
    metric.mean = std::accumulate(metric.bandwidth_gbytes_per_s.begin(), metric.bandwidth_gbytes_per_s.end(), 0.0) /
                  static_cast<double>(metric.bandwidth_gbytes_per_s.size());
    metric.efficiency_pct = theoretical_gbytes_per_s > 0 ? metric.median / theoretical_gbytes_per_s * 100.0 : 0.0;
    return metric;
}

std::string metric_json(const TimedMetric& metric) {
    std::ostringstream out;
    out << "{\"name\":" << gddrbench::json_string(metric.name)
        << ",\"kernel_bytes_read\":" << metric.kernel_bytes_read
        << ",\"kernel_bytes_written\":" << metric.kernel_bytes_written
        << ",\"logical_payload_bytes\":" << metric.logical_payload_bytes
        << ",\"device_traffic_bytes\":" << metric.device_traffic_bytes
        << ",\"elapsed_ns\":[";
    for (std::size_t i = 0; i < metric.elapsed_ns.size(); ++i) {
        if (i) out << ','; out << gddrbench::json_number(metric.elapsed_ns[i]);
    }
    out << "],\"device_bandwidth_gbytes_per_s\":[";
    for (std::size_t i = 0; i < metric.bandwidth_gbytes_per_s.size(); ++i) {
        if (i) out << ','; out << gddrbench::json_number(metric.bandwidth_gbytes_per_s[i]);
    }
    out << "],\"minimum_gbytes_per_s\":" << gddrbench::json_number(metric.minimum)
        << ",\"median_gbytes_per_s\":" << gddrbench::json_number(metric.median)
        << ",\"maximum_gbytes_per_s\":" << gddrbench::json_number(metric.maximum)
        << ",\"mean_gbytes_per_s\":" << gddrbench::json_number(metric.mean)
        << ",\"efficiency_pct_of_theoretical\":" << gddrbench::json_number(metric.efficiency_pct) << '}';
    return out.str();
}

struct CorrectnessCase {
    std::string name;
    std::uint64_t checked_bytes = 0;
    std::uint64_t mismatch_count = 0;
    std::optional<std::uint64_t> first_mismatch;
    std::uint64_t actual_xor = 0, actual_sum = 0, expected_xor = 0, expected_sum = 0;
    std::array<std::uint64_t, 64> per_bit_errors{};
};

std::string hash_pair(std::uint64_t x, std::uint64_t sum) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << x << std::setw(16) << sum;
    return out.str();
}

CorrectnessCase reduce_verification(const std::string& name, std::uint64_t checked_bytes,
                                    const std::vector<VerifyBlock>& blocks) {
    CorrectnessCase result;
    result.name = name; result.checked_bytes = checked_bytes;
    std::uint64_t first = ~0ULL;
    for (const auto& block : blocks) {
        result.actual_xor ^= block.actual_xor; result.expected_xor ^= block.expected_xor;
        result.actual_sum += block.actual_sum; result.expected_sum += block.expected_sum;
        result.mismatch_count += block.mismatches; first = std::min(first, block.first_mismatch);
    }
    if (result.mismatch_count) result.first_mismatch = first;
    return result;
}

CorrectnessCase verify_pattern(const std::string& name, const std::uint64_t* device,
                               std::uint64_t count, PatternMode mode, std::uint64_t seed,
                               std::uint64_t parameter, bool invert_expected,
                               int blocks, int threads, DeviceBuffer<VerifyBlock>& device_results) {
    DeviceBuffer<unsigned long long> bit_errors(64);
    cuda_check(cudaMemset(bit_errors.get(), 0, 64 * sizeof(unsigned long long)), "clear per-bit errors");
    verify_pattern_kernel<<<blocks, threads>>>(device, count, mode, seed, parameter, invert_expected,
                                               device_results.get(), bit_errors.get());
    cuda_check(cudaGetLastError(), "verify_pattern_kernel");
    std::vector<VerifyBlock> host(static_cast<std::size_t>(blocks));
    cuda_check(cudaMemcpy(host.data(), device_results.get(), host.size() * sizeof(VerifyBlock), cudaMemcpyDeviceToHost),
               "copy verification results");
    auto result = reduce_verification(name, count * sizeof(std::uint64_t), host);
    cuda_check(cudaMemcpy(result.per_bit_errors.data(), bit_errors.get(),
                          result.per_bit_errors.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
               "copy per-bit errors");
    return result;
}

CorrectnessCase verify_triad(const std::string& name, const std::uint64_t* device,
                             std::uint64_t count, std::uint64_t first_seed,
                             std::uint64_t second_seed, std::uint64_t scalar,
                             int blocks, int threads, DeviceBuffer<VerifyBlock>& device_results) {
    DeviceBuffer<unsigned long long> bit_errors(64);
    cuda_check(cudaMemset(bit_errors.get(), 0, 64 * sizeof(unsigned long long)), "clear triad per-bit errors");
    verify_triad_kernel<<<blocks, threads>>>(device, count, first_seed, second_seed, scalar,
                                             device_results.get(), bit_errors.get());
    cuda_check(cudaGetLastError(), "verify_triad_kernel");
    std::vector<VerifyBlock> host(static_cast<std::size_t>(blocks));
    cuda_check(cudaMemcpy(host.data(), device_results.get(), host.size() * sizeof(VerifyBlock), cudaMemcpyDeviceToHost),
               "copy triad verification results");
    auto result = reduce_verification(name, count * sizeof(std::uint64_t), host);
    cuda_check(cudaMemcpy(result.per_bit_errors.data(), bit_errors.get(),
                          result.per_bit_errors.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
               "copy triad per-bit errors");
    return result;
}

std::string correctness_json(const CorrectnessCase& result) {
    std::ostringstream out;
    out << "{\"name\":" << gddrbench::json_string(result.name)
        << ",\"checked_bytes\":" << result.checked_bytes
        << ",\"mismatch_count\":" << result.mismatch_count
        << ",\"first_mismatch\":" << (result.first_mismatch ? std::to_string(*result.first_mismatch) : "null")
        << ",\"actual_hash\":" << gddrbench::json_string(hash_pair(result.actual_xor, result.actual_sum))
        << ",\"expected_hash\":" << gddrbench::json_string(hash_pair(result.expected_xor, result.expected_sum))
        << ",\"per_bit_error_counts\":[";
    for (std::size_t bit = 0; bit < result.per_bit_errors.size(); ++bit) {
        if (bit) out << ',';
        out << result.per_bit_errors[bit];
    }
    out << "],\"error_bit_positions\":[";
    bool first_bit = true;
    for (std::size_t bit = 0; bit < result.per_bit_errors.size(); ++bit) {
        if (result.per_bit_errors[bit] == 0) continue;
        if (!first_bit) out << ',';
        first_bit = false;
        out << bit;
    }
    out << ']'
        << ",\"passed\":" << (result.mismatch_count == 0 && result.actual_xor == result.expected_xor && result.actual_sum == result.expected_sum ? "true" : "false")
        << '}';
    return out.str();
}

std::vector<CorrectnessCase> run_correctness(const Options& options,
                                             DeviceBuffer<std::uint64_t>& first,
                                             DeviceBuffer<std::uint64_t>& second,
                                             DeviceBuffer<std::uint64_t>& third,
                                             int blocks, int threads) {
    const auto count = static_cast<std::uint64_t>(first.count());
    const auto bytes = count * sizeof(std::uint64_t);
    DeviceBuffer<VerifyBlock> verification(static_cast<std::size_t>(blocks));
    std::vector<CorrectnessCase> cases;

    for (int epoch = 0; epoch < options.correctness_epochs; ++epoch) {
        const auto epoch_seed = options.seed ^ mix64(static_cast<std::uint64_t>(epoch) ^ 0x72616e646f6dULL);
        fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::splitmix, epoch_seed, 0);
        copy_kernel<<<blocks, threads>>>(first.get(), second.get(), count);
        cases.push_back(verify_pattern("randomized_fill_copy_verify_epoch_" + std::to_string(epoch), second.get(), count,
                                       PatternMode::splitmix, epoch_seed, 0, false,
                                       blocks, threads, verification));
    }

    fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::address_as_data, options.seed, 0);
    cases.push_back(verify_pattern("address_decoder_address_as_data", first.get(), count,
                                   PatternMode::address_as_data, options.seed, 0, false,
                                   blocks, threads, verification));

    std::vector<int> bits;
    if (options.full_bit_sweep) {
        bits.resize(64); std::iota(bits.begin(), bits.end(), 0);
    } else {
        bits = {0, 1, 7, 15, 31, 47, 62, 63};
    }
    for (const int bit : bits) {
        const auto one = 1ULL << bit;
        fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::constant, 0, one);
        cases.push_back(verify_pattern("walking_one_bit_" + std::to_string(bit), first.get(), count,
                                       PatternMode::constant, 0, one, false, blocks, threads, verification));
        fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::constant, 0, ~one);
        cases.push_back(verify_pattern("walking_zero_bit_" + std::to_string(bit), first.get(), count,
                                       PatternMode::constant, 0, ~one, false, blocks, threads, verification));
    }

    fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::checkerboard, options.seed, 0);
    cases.push_back(verify_pattern("moving_inversions_read_base", first.get(), count,
                                   PatternMode::checkerboard, options.seed, 0, false, blocks, threads, verification));
    invert_kernel<<<blocks, threads>>>(first.get(), count);
    cases.push_back(verify_pattern("moving_inversions_read_inverse", first.get(), count,
                                   PatternMode::checkerboard, options.seed, 0, true, blocks, threads, verification));

    DeviceBuffer<unsigned long long> march_errors(1), march_first(1), march_bit_errors(64);
    cuda_check(cudaMemset(march_errors.get(), 0, sizeof(unsigned long long)), "clear March error count");
    cuda_check(cudaMemset(march_first.get(), 0xff, sizeof(unsigned long long)), "clear March first mismatch");
    cuda_check(cudaMemset(march_bit_errors.get(), 0, 64 * sizeof(unsigned long long)), "clear March per-bit errors");
    fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::constant, 0, 0);
    march_read_write_kernel<<<blocks, threads>>>(first.get(), count, 0, ~0ULL, false, march_errors.get(), march_first.get(), march_bit_errors.get());
    march_read_write_kernel<<<blocks, threads>>>(first.get(), count, ~0ULL, 0, false, march_errors.get(), march_first.get(), march_bit_errors.get());
    march_read_write_kernel<<<blocks, threads>>>(first.get(), count, 0, ~0ULL, true, march_errors.get(), march_first.get(), march_bit_errors.get());
    march_read_write_kernel<<<blocks, threads>>>(first.get(), count, ~0ULL, 0, true, march_errors.get(), march_first.get(), march_bit_errors.get());
    auto march_result = verify_pattern("parallel_partitioned_march_c_minus", first.get(), count,
                                       PatternMode::constant, 0, 0, false, blocks, threads, verification);
    unsigned long long march_error_count = 0, march_first_index = ~0ULL;
    cuda_check(cudaMemcpy(&march_error_count, march_errors.get(), sizeof(march_error_count), cudaMemcpyDeviceToHost), "copy March errors");
    cuda_check(cudaMemcpy(&march_first_index, march_first.get(), sizeof(march_first_index), cudaMemcpyDeviceToHost), "copy March first mismatch");
    march_result.mismatch_count += march_error_count;
    if (march_error_count) march_result.first_mismatch = std::min<std::uint64_t>(march_result.first_mismatch.value_or(~0ULL), march_first_index);
    std::array<std::uint64_t, 64> march_intermediate_bits{};
    cuda_check(cudaMemcpy(march_intermediate_bits.data(), march_bit_errors.get(),
                          march_intermediate_bits.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
               "copy March per-bit errors");
    for (std::size_t bit = 0; bit < march_result.per_bit_errors.size(); ++bit) {
        march_result.per_bit_errors[bit] += march_intermediate_bits[bit];
    }
    march_result.checked_bytes = bytes * 5ULL;
    cases.push_back(march_result);

    for (int epoch = 0; epoch < options.correctness_epochs; ++epoch) {
        const auto epoch_seed = options.seed ^ mix64(static_cast<std::uint64_t>(epoch));
        fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::checkerboard, epoch_seed, 0);
        cases.push_back(verify_pattern("checkerboard_npsf_epoch_" + std::to_string(epoch), first.get(), count,
                                       PatternMode::checkerboard, epoch_seed, 0, false, blocks, threads, verification));
    }

    if (options.retention_ms > 0) {
        fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::checkerboard, options.seed ^ 0x52ULL, 0);
        cuda_check(cudaDeviceSynchronize(), "retention fill synchronize");
        std::this_thread::sleep_for(std::chrono::milliseconds(options.retention_ms));
        cases.push_back(verify_pattern("retention_after_" + std::to_string(options.retention_ms) + "ms", first.get(), count,
                                       PatternMode::checkerboard, options.seed ^ 0x52ULL, 0, false,
                                       blocks, threads, verification));
    }

    const auto second_seed = options.seed ^ 0x7472696164ULL;
    constexpr std::uint64_t scalar = 3;
    fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::splitmix, options.seed, 0);
    fill_pattern_kernel<<<blocks, threads>>>(second.get(), count, PatternMode::splitmix, second_seed, 0);
    triad_kernel<<<blocks, threads>>>(first.get(), second.get(), third.get(), count, scalar);
    cases.push_back(verify_triad("triad_arithmetic_verify", third.get(), count, options.seed,
                                 second_seed, scalar, blocks, threads, verification));
    cuda_check(cudaDeviceSynchronize(), "correctness suite synchronize");
    return cases;
}

struct PcieMetric {
    std::string direction;
    std::uint64_t payload_bytes = 0;
    std::vector<double> elapsed_ns;
    std::vector<double> bandwidth_gbytes_per_s;
};

PcieMetric measure_pcie(const std::string& direction, std::uint64_t bytes, int warmups, int repetitions,
                        const std::function<void()>& copy) {
    for (int i = 0; i < warmups; ++i) { copy(); cuda_check(cudaDeviceSynchronize(), "PCIe warmup synchronize"); }
    EventPair events;
    PcieMetric result{direction, bytes};
    for (int i = 0; i < repetitions; ++i) {
        const double ns = static_cast<double>(events.time_ms(copy)) * 1.0e6;
        result.elapsed_ns.push_back(ns);
        result.bandwidth_gbytes_per_s.push_back(static_cast<double>(bytes) / (ns * 1.0e-9) / 1.0e9);
    }
    return result;
}

std::string pcie_json(const PcieMetric& metric) {
    std::ostringstream out;
    out << "{\"direction\":" << gddrbench::json_string(metric.direction)
        << ",\"namespace\":\"host_pcie\",\"logical_payload_bytes\":" << metric.payload_bytes
        << ",\"elapsed_ns\":[";
    for (std::size_t i = 0; i < metric.elapsed_ns.size(); ++i) { if (i) out << ','; out << gddrbench::json_number(metric.elapsed_ns[i]); }
    out << "],\"host_pcie_bandwidth_gbytes_per_s\":[";
    for (std::size_t i = 0; i < metric.bandwidth_gbytes_per_s.size(); ++i) { if (i) out << ','; out << gddrbench::json_number(metric.bandwidth_gbytes_per_s[i]); }
    out << "],\"median_gbytes_per_s\":" << gddrbench::json_number(median(metric.bandwidth_gbytes_per_s)) << '}';
    return out.str();
}

std::string optional_control_json(const Options& options) {
    const auto value = [](const std::optional<double>& v) { return gddrbench::json_optional(v); };
    std::ostringstream out;
    out << "{\"control_snapshot_id\":" << (options.control.snapshot_id.empty() ? "null" : gddrbench::json_string(options.control.snapshot_id))
        << ",\"control_snapshot_sha256\":" << (options.control.snapshot_path.empty() ? "null" : gddrbench::json_string(gddrbench::sha256_file(options.control.snapshot_path)))
        << ",\"requested_memory_offset_khz\":" << value(options.control.requested_memory_offset_khz)
        << ",\"readback_memory_offset_khz\":" << value(options.control.readback_memory_offset_khz)
        << ",\"physical_mclk_mhz\":" << value(options.control.physical_mclk_mhz)
        << ",\"effective_gddr_gbps\":" << value(options.control.effective_gddr_gbps)
        << ",\"requested_xbar_offset_khz\":" << value(options.control.requested_xbar_offset_khz)
        << ",\"readback_xbar_offset_khz\":" << value(options.control.readback_xbar_offset_khz)
        << ",\"requested_sys_offset_khz\":" << value(options.control.requested_sys_offset_khz)
        << ",\"readback_sys_offset_khz\":" << value(options.control.readback_sys_offset_khz)
        << ",\"requested_video_offset_khz\":" << value(options.control.requested_video_offset_khz)
        << ",\"readback_video_offset_khz\":" << value(options.control.readback_video_offset_khz)
        << ",\"requested_nvvdd_uv\":" << value(options.control.requested_nvvdd_uv)
        << ",\"readback_nvvdd_uv\":" << value(options.control.readback_nvvdd_uv)
        << ",\"requested_msvdd_uv\":" << value(options.control.requested_msvdd_uv)
        << ",\"readback_msvdd_uv\":" << value(options.control.readback_msvdd_uv) << '}';
    return out.str();
}

int run_live(const Options& options) {
    const auto started = utc_now();
    const auto identity = resolve_device(options);
    cuda_check(cudaSetDevice(identity.ordinal), "cudaSetDevice");

    std::size_t free_bytes = 0, total_bytes = 0;
    cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    const std::uint64_t allocation_bytes = options.allocation_mib * 1024ULL * 1024ULL;
    const std::uint64_t aggregate_device_bytes = allocation_bytes * 3ULL;
    if (aggregate_device_bytes > static_cast<std::uint64_t>(static_cast<double>(free_bytes) * options.vram_fraction_limit)) {
        throw std::runtime_error("three-buffer allocation exceeds the declared free-VRAM fraction bound");
    }
    const std::uint64_t count = allocation_bytes / sizeof(std::uint64_t);
    DeviceBuffer<std::uint64_t> first(static_cast<std::size_t>(count));
    DeviceBuffer<std::uint64_t> second(static_cast<std::size_t>(count));
    DeviceBuffer<std::uint64_t> third(static_cast<std::size_t>(count));

    // Concurrent pair/all-card calibration waits only after this exact physical
    // device has been selected and its bounded buffers have been admitted.
    await_concurrency_barrier(options, identity);

    constexpr int threads = 256;
    const int blocks = std::max(1, std::min<int>(static_cast<int>((count + threads - 1) / threads),
                                                    identity.properties.multiProcessorCount * 32));
    DeviceBuffer<std::uint64_t> sinks(static_cast<std::size_t>(blocks));

    const double cuda_memory_clock_mhz = static_cast<double>(identity.memory_clock_khz) / 1000.0;
    const double inferred_effective_gbps_per_pin = cuda_memory_clock_mhz * 2.0 / 1000.0;
    const double theoretical_gbytes_per_s = inferred_effective_gbps_per_pin *
                                            static_cast<double>(identity.properties.memoryBusWidth) / 8.0;

    std::vector<TelemetrySample> before, during, after;
    if (options.telemetry) before.push_back(query_telemetry(identity.uuid));

    fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::splitmix, options.seed, 0);
    fill_pattern_kernel<<<blocks, threads>>>(second.get(), count, PatternMode::splitmix, options.seed ^ 0x1234ULL, 0);
    cuda_check(cudaDeviceSynchronize(), "benchmark initialization");

    std::vector<TimedMetric> metrics;
    metrics.push_back(measure_kernel("device_read", allocation_bytes, 0, allocation_bytes,
        options.warmups, options.repetitions, theoretical_gbytes_per_s,
        [&] { read_kernel<<<blocks, threads, threads * sizeof(std::uint64_t)>>>(first.get(), count, sinks.get()); }));
    if (options.telemetry) during.push_back(query_telemetry(identity.uuid));
    metrics.push_back(measure_kernel("device_write", 0, allocation_bytes, allocation_bytes,
        options.warmups, options.repetitions, theoretical_gbytes_per_s,
        [&] { fill_pattern_kernel<<<blocks, threads>>>(first.get(), count, PatternMode::splitmix, options.seed, 0); }));
    if (options.telemetry) during.push_back(query_telemetry(identity.uuid));
    metrics.push_back(measure_kernel("device_copy", allocation_bytes, allocation_bytes, allocation_bytes,
        options.warmups, options.repetitions, theoretical_gbytes_per_s,
        [&] { copy_kernel<<<blocks, threads>>>(first.get(), second.get(), count); }));
    if (options.telemetry) during.push_back(query_telemetry(identity.uuid));
    metrics.push_back(measure_kernel("device_triad", allocation_bytes * 2ULL, allocation_bytes, allocation_bytes,
        options.warmups, options.repetitions, theoretical_gbytes_per_s,
        [&] { triad_kernel<<<blocks, threads>>>(first.get(), second.get(), third.get(), count, 3); }));
    if (options.telemetry) during.push_back(query_telemetry(identity.uuid));

    std::vector<PcieMetric> pcie;
    if (!options.skip_pcie) {
        const std::uint64_t pcie_bytes = std::min<std::uint64_t>(allocation_bytes, 256ULL * 1024ULL * 1024ULL);
        PinnedBuffer<std::uint8_t> host(static_cast<std::size_t>(pcie_bytes));
        for (std::uint64_t i = 0; i < pcie_bytes; ++i) host.get()[i] = static_cast<std::uint8_t>(mix64(options.seed ^ i));
        pcie.push_back(measure_pcie("host_to_device", pcie_bytes, options.warmups, options.repetitions,
            [&] { cuda_check(cudaMemcpyAsync(first.get(), host.get(), static_cast<std::size_t>(pcie_bytes), cudaMemcpyHostToDevice), "cudaMemcpyAsync H2D"); }));
        pcie.push_back(measure_pcie("device_to_host", pcie_bytes, options.warmups, options.repetitions,
            [&] { cuda_check(cudaMemcpyAsync(host.get(), first.get(), static_cast<std::size_t>(pcie_bytes), cudaMemcpyDeviceToHost), "cudaMemcpyAsync D2H"); }));
    }

    std::optional<double> latency_ns_per_access;
    std::optional<std::uint64_t> latency_working_set_bytes;
    if (!options.skip_latency) {
        std::uint64_t chain_count = std::min<std::uint64_t>(allocation_bytes / sizeof(std::uint32_t), 16ULL * 1024ULL * 1024ULL);
        chain_count = std::bit_floor(chain_count);
        if (chain_count >= 1024) {
            std::vector<std::uint32_t> chain(static_cast<std::size_t>(chain_count));
            std::uint64_t stride = (mix64(options.seed) | 1ULL) & (chain_count - 1ULL);
            if (stride == 0) stride = 1;
            for (std::uint64_t i = 0; i < chain_count; ++i) chain[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>((i + stride) & (chain_count - 1ULL));
            cuda_check(cudaMemcpy(first.get(), chain.data(), chain.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice), "copy latency chain");
            DeviceBuffer<std::uint32_t> latency_sink(1);
            EventPair events;
            latency_chain_kernel<<<1, 1>>>(reinterpret_cast<const std::uint32_t*>(first.get()), std::min<std::uint64_t>(options.latency_accesses, 1024), latency_sink.get());
            cuda_check(cudaDeviceSynchronize(), "latency warmup");
            const double elapsed_ns = static_cast<double>(events.time_ms([&] {
                latency_chain_kernel<<<1, 1>>>(reinterpret_cast<const std::uint32_t*>(first.get()), options.latency_accesses, latency_sink.get());
            })) * 1.0e6;
            latency_ns_per_access = elapsed_ns / static_cast<double>(options.latency_accesses);
            latency_working_set_bytes = chain_count * sizeof(std::uint32_t);
        }
    }

    const auto correctness = run_correctness(options, first, second, third, blocks, threads);
    std::uint64_t total_errors = 0, total_checked = 0;
    std::array<std::uint64_t, 64> aggregate_bit_errors{};
    bool hashes_match = true;
    for (const auto& item : correctness) {
        total_errors += item.mismatch_count; total_checked += item.checked_bytes;
        for (std::size_t bit = 0; bit < aggregate_bit_errors.size(); ++bit) {
            aggregate_bit_errors[bit] += item.per_bit_errors[bit];
        }
        hashes_match = hashes_match && item.actual_xor == item.expected_xor && item.actual_sum == item.expected_sum;
    }
    if (options.telemetry) after.push_back(query_telemetry(identity.uuid));
    const bool passed = total_errors == 0 && hashes_match;

    int runtime_version = 0, driver_api_version = 0;
    cuda_check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
    cuda_check(cudaDriverGetVersion(&driver_api_version), "cudaDriverGetVersion");
    const auto ended = utc_now();
    const auto telemetry_identity = before.empty() ? TelemetrySample{} : before.front();
    const auto find_field = [&](const char* key) -> std::string {
        const auto it = telemetry_identity.fields.find(key);
        return it == telemetry_identity.fields.end() ? std::string{} : it->second;
    };

    std::ostringstream out;
    out << '{'
        << "\"schema_version\":\"forgekeeper.gddr-benchmark.v1\","
        << "\"status\":" << gddrbench::json_string(passed ? "accepted" : "failed_correctness") << ','
        << "\"run_state\":" << gddrbench::json_string(passed ? "WORKLOAD_ACCEPTED" : "FAILED_CORRECTNESS") << ','
        << "\"started_utc\":" << gddrbench::json_string(started) << ','
        << "\"ended_utc\":" << gddrbench::json_string(ended) << ','
        << "\"mutation_performed\":false,\"restore_required\":false,"
        << "\"restore_proof\":\"not_applicable_read_only_harness\","
        << "\"target\":{\"gpu_uuid\":" << gddrbench::json_string(identity.uuid)
        << ",\"pci_bus_id\":" << gddrbench::json_string(identity.pci_bus_id)
        << ",\"pnp_subsystem_id\":" << (find_field("pci.sub_device_id").empty() ? "null" : gddrbench::json_string(find_field("pci.sub_device_id")))
        << ",\"vbios_version\":" << (find_field("vbios_version").empty() ? "null" : gddrbench::json_string(find_field("vbios_version")))
        << ",\"driver_version\":" << (find_field("driver_version").empty() ? "null" : gddrbench::json_string(find_field("driver_version")))
        << ",\"cuda_ordinal_runtime_only\":" << identity.ordinal
        << ",\"name\":" << gddrbench::json_string(identity.properties.name)
        << ",\"compute_capability\":" << identity.properties.major << '.' << identity.properties.minor << "},"
        << "\"build\":{\"cuda_runtime_version\":" << runtime_version
        << ",\"cuda_driver_api_version\":" << driver_api_version
        << ",\"compiled_cuda_version\":" << CUDART_VERSION << "},"
        << "\"bounds\":{\"allocation_bytes_per_buffer\":" << allocation_bytes
        << ",\"aggregate_device_allocation_bytes\":" << aggregate_device_bytes
        << ",\"free_vram_bytes_before\":" << free_bytes
        << ",\"total_vram_bytes\":" << total_bytes
        << ",\"vram_fraction_limit\":" << gddrbench::json_number(options.vram_fraction_limit)
        << ",\"warmups\":" << options.warmups << ",\"repetitions\":" << options.repetitions << "},"
        << "\"concurrency\":{\"barrier_id\":" << (options.barrier_id.empty() ? "null" : gddrbench::json_string(options.barrier_id))
        << ",\"mode\":" << (options.barrier_id.empty() ? "\"isolated_single_card\"" : "\"coordinated_multi_card\"") << "},"
        << "\"clock_model\":{\"cuda_reported_memory_clock_mhz\":" << gddrbench::json_number(cuda_memory_clock_mhz)
        << ",\"effective_gddr_data_rate_gbps_per_pin\":" << gddrbench::json_number(inferred_effective_gbps_per_pin)
        << ",\"effective_rate_derivation\":\"2_x_cuda_peak_memory_clock; inferred_not_control_readback\","
        << "\"memory_bus_width_bits\":" << identity.properties.memoryBusWidth
        << ",\"theoretical_bandwidth_gbytes_per_s\":" << gddrbench::json_number(theoretical_gbytes_per_s)
        << ",\"theoretical_bus_rate_gbits_per_s\":" << gddrbench::json_number(theoretical_gbytes_per_s * 8.0) << "},"
        << "\"control_correlation\":" << optional_control_json(options) << ','
        << "\"device_gddr\":{\"namespace\":\"on_device_gddr\",\"metrics\":[";
    for (std::size_t i = 0; i < metrics.size(); ++i) { if (i) out << ','; out << metric_json(metrics[i]); }
    out << "]},\"host_pcie\":{\"namespace\":\"host_pcie_not_gddr\",\"metrics\":[";
    for (std::size_t i = 0; i < pcie.size(); ++i) { if (i) out << ','; out << pcie_json(pcie[i]); }
    out << "]},\"latency_sensitive\":{\"pointer_chase_ns_per_access\":"
        << (latency_ns_per_access ? gddrbench::json_number(*latency_ns_per_access) : "null")
        << ",\"working_set_bytes\":" << (latency_working_set_bytes ? std::to_string(*latency_working_set_bytes) : "null")
        << ",\"accesses\":" << options.latency_accesses << "},"
        << "\"correctness\":{\"clean_room_independent_implementation\":true,"
        << "\"proprietary_vanta_code_or_schedule_used\":false,\"fail_on_any_mismatch\":true,"
        << "\"checked_bytes\":" << total_checked << ",\"mismatch_count\":" << total_errors
        << ",\"hashes_match\":" << (hashes_match ? "true" : "false")
        << ",\"per_bit_error_counts\":[";
    for (std::size_t bit = 0; bit < aggregate_bit_errors.size(); ++bit) {
        if (bit) out << ',';
        out << aggregate_bit_errors[bit];
    }
    out << "],\"cases\":[";
    for (std::size_t i = 0; i < correctness.size(); ++i) { if (i) out << ','; out << correctness_json(correctness[i]); }
    out << "]},\"telemetry\":{\"source\":\"installed_nvidia_smi_read_only\",\"before\":[";
    for (std::size_t i = 0; i < before.size(); ++i) { if (i) out << ','; out << telemetry_json(before[i]); }
    out << "],\"during\":[";
    for (std::size_t i = 0; i < during.size(); ++i) { if (i) out << ','; out << telemetry_json(during[i]); }
    out << "],\"after\":[";
    for (std::size_t i = 0; i < after.size(); ++i) { if (i) out << ','; out << telemetry_json(after[i]); }
    out << "]},\"event_window\":{\"start_utc\":" << gddrbench::json_string(started)
        << ",\"end_utc\":" << gddrbench::json_string(ended)
        << ",\"windows_driver_whea_correlation\":\"external_forgekeeper_event_collector_required\"}"
        << '}';
    gddrbench::emit_text(out.str(), options.output_path);
    return passed ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = gddrbench::parse_options(argc, argv, false);
        if (options.help) {
            std::cout << gddrbench::usage(false);
            return 0;
        }
        // This branch is deliberately before every CUDA API call.  For a process
        // that cannot even load cudart, use forgegpu_gddr_plan instead.
        if (options.dry_run) {
            gddrbench::emit_text(gddrbench::build_plan_json(options, "cuda_binary_parse_only_no_cuda_api_call"),
                                 options.output_path);
            return 0;
        }
        return run_live(options);
    } catch (const std::exception& error) {
        std::cerr << "forgegpu_gddr_bench: " << error.what() << '\n';
        return 2;
    }
}
