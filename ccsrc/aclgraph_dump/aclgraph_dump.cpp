/* -------------------------------------------------------------------------
 *  This file is part of the MindStudio project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
 *
 * MindStudio is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * ------------------------------------------------------------------------- */

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <pybind11/pybind11.h>
#include <sys/stat.h>
#include <torch/csrc/jit/serialization/export.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/extension.h>
#include <torch/torch.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/npu/Stream.h"

namespace
{
namespace py = pybind11;

static std::atomic<uint64_t> serial_num{0};
static constexpr const char* kForwardStartMarker = "__msprobe_fwd_start__";
static constexpr const char* kAclRuntimeInitError =
    "ACL runtime not initialized (no current context). Ensure NPU backend is initialized before calling acl_save.";
static constexpr const char* kAclSaveLogPrefix = "[acl_save_debug]";

struct SaveTaskPayload
{
    SaveTaskPayload(const at::Tensor& tensor, std::string save_path)
        : device_ptr(tensor.const_data_ptr()),
          nbytes(static_cast<size_t>(tensor.numel()) * static_cast<size_t>(tensor.element_size())),
          shape(tensor.sizes().begin(), tensor.sizes().end()),
          dtype(tensor.scalar_type()),
          save_path(std::move(save_path))
    {
    }

    // Captured graphs replay with stable device addresses. Holding an at::Tensor
    // here retains graph-pool Storage and prevents that pool from being reused.
    const void* device_ptr{nullptr};
    size_t nbytes{0};
    std::vector<int64_t> shape;
    at::ScalarType dtype{at::kFloat};
    std::string save_path;
};

struct TensorSaveTaskPayload
{
    TensorSaveTaskPayload(const at::Tensor& tensor, std::string save_path, std::string api_name, bool is_call_start,
                          const c10::optional<at::Tensor>& switch_tensor)
        : save(tensor, std::move(save_path)),
          switch_tensor(switch_tensor),
          api_name(std::move(api_name)),
          is_call_start(is_call_start)
    {
    }

    SaveTaskPayload save;
    c10::optional<at::Tensor> switch_tensor;
    std::string api_name;
    bool is_call_start{false};
};

using StatSwitch = std::atomic<bool>;

static size_t stat_storage_bytes(const at::Tensor& tensor)
{
    if (tensor.numel() == 0) return 0;
    int64_t elements = 1;
    for (int64_t i = 0; i < tensor.dim(); ++i)
    {
        elements += (tensor.size(i) - 1) * tensor.stride(i);
    }
    return static_cast<size_t>(elements) * tensor.element_size();
}

struct StatTaskPayload
{
    StatTaskPayload(const at::Tensor& tensor, std::string tag, c10::optional<at::Tensor> switch_tensor)
        : device_ptr(tensor.numel() == 0 ? nullptr : tensor.const_data_ptr()),
          nbytes(stat_storage_bytes(tensor)),
          dtype(tensor.scalar_type()),
          shape(tensor.sizes().begin(), tensor.sizes().end()),
          strides(tensor.strides().begin(), tensor.strides().end()),
          tag(std::move(tag)),
          switch_tensor(std::move(switch_tensor))
    {
    }

    // Avoid retaining graph-pool Storage across replay.
    const void* device_ptr{nullptr};
    size_t nbytes{0};
    at::ScalarType dtype{at::kFloat};
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    std::string tag;
    c10::optional<at::Tensor> switch_tensor;
    std::shared_ptr<StatSwitch> control;
};

struct StatRecord
{
    std::string dtype;
    std::vector<int64_t> shape;
    double min{0.0};
    double max{0.0};
    double mean{0.0};
    double norm{0.0};
};

static std::mutex g_stats_mutex;
static std::mutex g_call_index_mutex;
static std::unordered_map<std::string, uint64_t> g_call_indices;
static std::unordered_map<std::string, StatRecord> g_stat_entries;
static std::vector<std::string> g_stat_entry_order;
static std::unordered_map<const void*, std::shared_ptr<StatSwitch>> g_stat_switches;
using StatSnapshot = std::vector<std::pair<aclrtStream, uint32_t>>;
struct DumpTask
{
    StatTaskPayload* statistics{nullptr};
    TensorSaveTaskPayload* tensor{nullptr};
};
struct DumpGroup
{
    std::vector<DumpTask> tasks;
    std::shared_ptr<StatSwitch> control;
};
struct StatGraph
{
    std::vector<DumpGroup*> groups;
    StatSnapshot snapshot;
    aclrtStream source{nullptr};
};
static std::mutex g_stat_graph_mutex;
static std::unordered_map<aclmdlRI, StatGraph> g_stat_graphs;

static std::shared_ptr<StatSwitch> find_stat_switch(const c10::optional<at::Tensor>& value)
{
    if (!value.has_value() || !value->defined() || value->numel() == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    auto it = g_stat_switches.find(value->const_data_ptr());
    return it == g_stat_switches.end() ? nullptr : it->second;
}

static bool get_stat_switch(const at::Tensor& value)
{
    const auto control = find_stat_switch(value);
    TORCH_CHECK(control, "Statistics switch has not been initialized");
    return control->load(std::memory_order_acquire);
}

static void check_acl(aclError err, const char* msg)
{
    if (err != ACL_ERROR_NONE)
    {
        std::ostringstream oss;
        oss << msg << " (aclError=" << static_cast<int>(err) << ")";
        throw std::runtime_error(oss.str());
    }
}

static std::string build_final_path(const std::string& path, uint64_t seq)
{
    size_t last_slash = path.find_last_of("/\\");
    std::string filename = (last_slash == std::string::npos) ? path : path.substr(last_slash + 1);
    size_t dot_pos = filename.find_last_of('.');
    std::string base = (dot_pos == std::string::npos) ? filename : filename.substr(0, dot_pos);
    std::ostringstream oss_name;
    oss_name << base << "_" << seq << ".pt";
    if (last_slash == std::string::npos)
    {
        return oss_name.str();
    }
    return path.substr(0, last_slash + 1) + oss_name.str();
}

static uint64_t get_call_index(const std::string& key, bool is_call_start)
{
    std::lock_guard<std::mutex> lock(g_call_index_mutex);
    auto it = g_call_indices.find(key);
    if (is_call_start || it == g_call_indices.end())
    {
        const uint64_t next_index = (it == g_call_indices.end()) ? 0 : it->second + 1;
        g_call_indices[key] = next_index;
        return next_index;
    }
    return it->second;
}

static void clear_call_indices()
{
    std::lock_guard<std::mutex> lock(g_call_index_mutex);
    g_call_indices.clear();
}

static std::string build_indexed_tensor_path(const std::string& path, const std::string& api_name, uint64_t call_idx)
{
    const size_t last_slash = path.find_last_of("/\\\\");
    const std::string directory = (last_slash == std::string::npos) ? "" : path.substr(0, last_slash + 1);
    std::string filename = (last_slash == std::string::npos) ? path : path.substr(last_slash + 1);
    const size_t dot_pos = filename.find_last_of('.');
    const std::string stem = (dot_pos == std::string::npos) ? filename : filename.substr(0, dot_pos);
    const size_t api_pos = stem.find(api_name);
    std::ostringstream indexed_name;
    if (api_pos != std::string::npos)
    {
        indexed_name << stem.substr(0, api_pos + api_name.size()) << "." << call_idx
                     << stem.substr(api_pos + api_name.size());
    }
    else
    {
        indexed_name << stem << "." << call_idx;
    }
    return directory + indexed_name.str() + ".pt";
}

struct IoSegment
{
    size_t pos{std::string::npos};
    std::string type;
    std::string suffix;
};

static IoSegment ParseIoSegmentFromTag(const std::string& tag)
{
    static const std::vector<std::string> ioTypes = {"input_kwargs", "input", "output"};
    IoSegment best;

    for (const auto& ioType : ioTypes)
    {
        const std::string midMarker = "." + ioType + ".";
        const size_t midPos = tag.rfind(midMarker);
        if (midPos != std::string::npos && (best.pos == std::string::npos || midPos > best.pos))
        {
            best.pos = midPos;
            best.type = ioType;
            best.suffix = tag.substr(midPos + midMarker.size());
        }

        const std::string tailMarker = "." + ioType;
        const size_t tailPos = tag.rfind(tailMarker);
        if (tailPos != std::string::npos && tailPos + tailMarker.size() == tag.size() &&
            (best.pos == std::string::npos || tailPos > best.pos))
        {
            best.pos = tailPos;
            best.type = ioType;
            best.suffix.clear();
        }
    }

    return best;
}

static std::string build_stat_key(const std::string& tag)
{
    if (tag.empty())
    {
        return "__default__";
    }

    const IoSegment io = ParseIoSegmentFromTag(tag);
    if (io.pos == std::string::npos || io.type.empty())
    {
        return tag;
    }

    const std::string module_name = tag.substr(0, io.pos);
    std::string suffix = io.suffix;
    bool is_forward_start = false;
    if (!suffix.empty())
    {
        const std::string marker(kForwardStartMarker);
        if (suffix == marker)
        {
            is_forward_start = true;
            suffix.clear();
        }
        else if (suffix.rfind(marker + ".", 0) == 0)
        {
            is_forward_start = true;
            suffix = suffix.substr(marker.size() + 1);
        }
    }

    const uint64_t call_idx = get_call_index(module_name, is_forward_start);

    std::ostringstream oss;
    oss << module_name << "." << call_idx << ".forward." << io.type;
    if (!suffix.empty())
    {
        oss << "." << suffix;
    }
    return oss.str();
}

static void ensure_acl_runtime_initialized()
{
    aclrtContext ctx = nullptr;
    aclError err = aclrtGetCurrentContext(&ctx);
    if (err != ACL_ERROR_NONE || ctx == nullptr)
    {
        ASCEND_LOGE("%s ACL runtime unavailable, err=%d, ctx=%p", kAclSaveLogPrefix, static_cast<int>(err), ctx);
        throw std::runtime_error(kAclRuntimeInitError);
    }
}

static void validate_save_path(const std::string& path)
{
    static constexpr size_t kMaxPathLength = 4096;
    static constexpr size_t kMaxFileNameLength = 255;

    if (path.empty())
    {
        throw std::runtime_error("Save path is empty");
    }

    if (path.length() > kMaxPathLength)
    {
        throw std::runtime_error("Save path exceeds maximum length: " + path);
    }

    size_t last_sep = path.find_last_of("/\\");
    std::string filename = (last_sep == std::string::npos) ? path : path.substr(last_sep + 1);
    if (filename.empty() || filename.length() > kMaxFileNameLength)
    {
        throw std::runtime_error("Save filename length invalid: " + filename);
    }

    // Single pass: character whitelist + .. traversal detection
    static auto is_valid = [](char c)
    {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' ||
               c == ':' || c == '/' || c == '\\' || c == '-';
    };

    size_t comp_start = 0;
    for (size_t i = 0; i <= path.size(); i++)
    {
        if (i == path.size() || path[i] == '/' || path[i] == '\\')
        {
            if (i - comp_start == 2 && path[comp_start] == '.' && path[comp_start + 1] == '.')
            {
                throw std::runtime_error("Save path contains path traversal '..': " + path);
            }
            comp_start = i + 1;
            if (i == path.size()) break;
        }
        if (!is_valid(path[i]))
        {
            throw std::runtime_error(std::string("Save path contains invalid character '") + path[i] + "': " + path);
        }
    }

    if (last_sep != std::string::npos && last_sep > 0)
    {
        std::string parent_dir = path.substr(0, last_sep);

        struct stat parent_stat;
        if (lstat(parent_dir.c_str(), &parent_stat) != 0)
        {
            throw std::runtime_error("Parent directory does not exist: " + parent_dir);
        }

        if (!S_ISDIR(parent_stat.st_mode))
        {
            throw std::runtime_error("Parent path is not a directory: " + parent_dir);
        }

        if (access(parent_dir.c_str(), W_OK) != 0)
        {
            throw std::runtime_error("Parent directory is not writable: " + parent_dir);
        }
    }
}

static std::vector<char> pickle_tensor_for_python(const at::Tensor& tensor)
{
    const auto dtype = tensor.scalar_type();
    const torch::jit::IValue ivalue(tensor);
    if (!c10::isFloat8Type(dtype)) return torch::pickle_save(ivalue);

    // With one tensor, LibTorch emits the pickle metadata with storage key 0.
    std::string metadata;
    torch::jit::pickle([&metadata](const char* data, size_t size) { metadata.append(data, size); }, ivalue);

    // Match Python torch.save's FP8 format before writing the ZIP archive.
    constexpr std::string_view rebuild_v3 =
        "\x80\x02"
        "ctorch._utils\n_rebuild_tensor_v3\n";
    if (metadata.compare(0, rebuild_v3.size(), rebuild_v3) != 0)
    {
        constexpr std::string_view rebuild_v2 =
            "\x80\x02"
            "ctorch._utils\n_rebuild_tensor_v2\n";
        const std::string legacy_storage = std::string("ctorch\n") + c10::toString(dtype) + "Storage\n";
        const auto storage_pos = metadata.find(legacy_storage);
        // Insert dtype after the empty backward hooks and before the argument tuple closes.
        const auto hooks = metadata.find("ccollections\nOrderedDict\n", storage_pos);
        const auto hooks_reduce = metadata.find(")RtR", hooks);
        if (metadata.compare(0, rebuild_v2.size(), rebuild_v2) != 0 || hooks_reduce == std::string::npos)
        {
            return {};
        }
        const std::string dtype_name(c10::getDtypeNames(dtype).first);
        metadata.insert(hooks_reduce + 2, "ctorch\n" + dtype_name + "\n");
        metadata.replace(0, rebuild_v2.size(), rebuild_v3);
        metadata.replace(storage_pos, legacy_storage.size(), "ctorch.storage\nUntypedStorage\n");
    }

    std::vector<char> archive;
    caffe2::serialize::PyTorchStreamWriter writer(
        [&archive](const void* data, size_t size)
        {
            const auto* bytes = static_cast<const char*>(data);
            archive.insert(archive.end(), bytes, bytes + size);
            return size;
        });
    torch::jit::writeArchiveAndTensors("data", metadata.data(), metadata.size(), {tensor}, writer);
    writer.writeEndOfFile();
    return archive;
}

static void write_pt_or_throw(const at::Tensor& tensor, const std::string& path)
{
    auto data = pickle_tensor_for_python(tensor);
    if (data.empty())
    {
        ASCEND_LOGE("%s unexpected LibTorch FP8 pickle format, path=%s, dtype=%s", kAclSaveLogPrefix, path.c_str(),
                    c10::toString(tensor.scalar_type()));
        return;
    }

    std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs.is_open())
    {
        ASCEND_LOGE("%s failed to open output file, path=%s", kAclSaveLogPrefix, path.c_str());
        std::ostringstream oss;
        oss << "Failed to open tensor save file: " << path;
        throw std::runtime_error(oss.str());
    }

    ofs.write(data.data(), data.size());
    if (!ofs.good())
    {
        ASCEND_LOGE("%s failed while writing file, path=%s, bytes=%llu", kAclSaveLogPrefix, path.c_str(),
                    static_cast<unsigned long long>(data.size()));
        std::ostringstream oss;
        oss << "Failed to save tensor to: " << path;
        throw std::runtime_error(oss.str());
    }

    ofs.close();
    if (!ofs)
    {
        ASCEND_LOGE("%s failed while closing file, path=%s", kAclSaveLogPrefix, path.c_str());
        std::ostringstream oss;
        oss << "Failed to close file after write: " << path;
        throw std::runtime_error(oss.str());
    }
    ASCEND_LOGI("%s file saved successfully, path=%s", kAclSaveLogPrefix, path.c_str());
}

static std::vector<int64_t> shape_to_vector(const at::Tensor& x)
{
    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(x.dim()));
    for (int64_t i = 0; i < x.dim(); ++i)
    {
        shape.push_back(x.size(i));
    }
    return shape;
}

static std::string dtype_to_string(const at::Tensor& x) { return std::string(c10::toString(x.scalar_type())); }

static void acl_save_raw_callback(const SaveTaskPayload& payload, const std::string& path)
{
    auto out = at::empty(payload.shape, at::TensorOptions().dtype(payload.dtype).device(at::kCPU),
                         at::MemoryFormat::Contiguous);
    if (payload.nbytes == 0)
    {
        write_pt_or_throw(out, path);
        return;
    }
    aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
    aclmdlRICaptureThreadExchangeMode(&mode);
    auto memcpy_status =
        aclrtMemcpy(out.data_ptr(), payload.nbytes, payload.device_ptr, payload.nbytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclmdlRICaptureThreadExchangeMode(&mode);
    if (memcpy_status != ACL_ERROR_NONE)
    {
        ASCEND_LOGE("%s raw device_to_host memcpy failed, path=%s, status=%d", kAclSaveLogPrefix, path.c_str(),
                    static_cast<int>(memcpy_status));
        return;
    }
    write_pt_or_throw(out, path);
}

static at::Tensor copy_to_cpu(const at::Tensor& x)
{
    auto out = at::empty_like(x, x.options().device(at::kCPU), at::MemoryFormat::Contiguous);

    const size_t nbytes = static_cast<size_t>(x.numel()) * static_cast<size_t>(x.element_size());
    if (nbytes == 0)
    {
        return out;
    }

    const auto dev_type = x.device().type();

    if (dev_type == at::DeviceType::CPU)
    {
        at::Tensor xc = x.contiguous();
        std::memcpy(out.data_ptr(), xc.const_data_ptr(), nbytes);
        return out;
    }
    return x.to(at::kCPU, /*non_blocking=*/false).contiguous();
}

static bool is_switch_enabled_on_host(const c10::optional<at::Tensor>& switch_tensor)
{
    const auto control = find_stat_switch(switch_tensor);
    if (control) return control->load(std::memory_order_acquire);
    if (!switch_tensor.has_value() || !switch_tensor->defined() || switch_tensor->numel() == 0)
    {
        return true;
    }
    const auto& value = switch_tensor.value();
    const size_t nbytes = static_cast<size_t>(value.element_size());
    if (value.device().type() == at::DeviceType::PrivateUse1)
    {
        auto host = at::empty({1}, at::TensorOptions().dtype(value.scalar_type()).device(at::kCPU),
                              at::MemoryFormat::Contiguous);
        aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
        aclmdlRICaptureThreadExchangeMode(&mode);
        const auto memcpy_status =
            aclrtMemcpy(host.data_ptr(), nbytes, value.const_data_ptr(), nbytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclmdlRICaptureThreadExchangeMode(&mode);
        if (memcpy_status != ACL_ERROR_NONE)
        {
            ASCEND_LOGE("acl_save switch device_to_host memcpy failed, status=%d", static_cast<int>(memcpy_status));
            return true;
        }
        return host.item<int64_t>() != 0;
    }
    auto host = at::empty({1}, at::TensorOptions().dtype(value.scalar_type()).device(at::kCPU));
    auto contiguous = value.contiguous();
    std::memcpy(host.data_ptr(), contiguous.const_data_ptr(), nbytes);
    return host.item<int64_t>() != 0;
}

static void update_stats_map(const std::string& tag, const std::string& dtype, const std::vector<int64_t>& shape,
                             double min_v, double max_v, double mean_v, double norm_v)
{
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    const std::string key = build_stat_key(tag);
    auto it = g_stat_entries.find(key);
    if (it == g_stat_entries.end())
    {
        g_stat_entry_order.push_back(key);
    }
    g_stat_entries[key] = StatRecord{dtype, shape, min_v, max_v, mean_v, norm_v};
}

static void acl_save_host_func(void* user_data)
{
    // aclgraph replay may execute the same callback payload repeatedly, so we
    // intentionally do not reclaim the payload here. Each replay should still
    // execute the callback so replay-time tensor values can be dumped.
    auto* payload = static_cast<SaveTaskPayload*>(user_data);
    if (payload == nullptr)
    {
        std::cout << kAclSaveLogPrefix << " acl_save_host_func received null payload" << std::endl;
        return;
    }
    const uint64_t file_seq = serial_num.fetch_add(1, std::memory_order_relaxed);
    const std::string final_path = build_final_path(payload->save_path, file_seq);
    validate_save_path(final_path);
    acl_save_raw_callback(*payload, final_path);
}

static void update_invalid_stats(const std::string& tag, const std::string& dtype, const std::vector<int64_t>& shape)
{
    const double invalid = std::nan("");
    update_stats_map(tag, dtype, shape, invalid, invalid, invalid, invalid);
}

static void set_stat_switch(const at::Tensor& value, bool enabled)
{
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI graph = nullptr;
    check_acl(aclmdlRICaptureGetInfo(stream, &status, &graph), "Failed to query capture status");
    TORCH_CHECK(status == ACL_MODEL_RI_CAPTURE_STATUS_NONE, "Update statistics switch outside graph capture");
    std::shared_ptr<StatSwitch> control;
    {
        std::lock_guard<std::mutex> lock(g_stats_mutex);
        auto& entry = g_stat_switches[value.const_data_ptr()];
        if (!entry)
        {
            entry = std::make_shared<StatSwitch>(enabled);
            return;
        }
        control = entry;
    }
    if (control->load(std::memory_order_acquire) == enabled) return;
    // Complete queued callbacks with the old value before publishing the new one.
    c10_npu::getCurrentNPUStream().synchronize();
    control->store(enabled, std::memory_order_release);
}

static bool can_compute_statistics(at::ScalarType dtype)
{
    return dtype != at::kChar && dtype != at::kByte && !c10::isQIntType(dtype) &&
           !(c10::isFloatingType(dtype) && c10::elementSize(dtype) <= 1);
}

static void compute_cpu_statistics(const at::Tensor& input, const std::string& tag)
{
    const std::string dtype = dtype_to_string(input);
    const std::vector<int64_t> shape = shape_to_vector(input);
    if (!can_compute_statistics(input.scalar_type()))
    {
        update_invalid_stats(tag, dtype, shape);
        return;
    }
    if (input.numel() == 0)
    {
        update_stats_map(tag, dtype, shape, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    try
    {
        at::Tensor values = input.is_complex() ? at::abs(input) : input;
        values = values.to(at::kFloat);
        update_stats_map(tag, dtype, shape, at::amin(values).item<double>(), at::amax(values).item<double>(),
                         at::mean(values).item<double>(), at::norm(values).item<double>());
    }
    catch (const std::exception& exc)
    {
        ASCEND_LOGE("acl_stat CPU statistics failed, tag=%s, error=%s", tag.c_str(), exc.what());
        update_invalid_stats(tag, dtype, shape);
    }
}

static void compute_stat_task(const StatTaskPayload& payload)
{
    if (!can_compute_statistics(payload.dtype))
    {
        update_invalid_stats(payload.tag, std::string(c10::toString(payload.dtype)), payload.shape);
        return;
    }
    const int64_t elements = static_cast<int64_t>(payload.nbytes / c10::elementSize(payload.dtype));
    at::Tensor storage = at::empty({elements}, at::TensorOptions().dtype(payload.dtype).device(at::kCPU));
    if (payload.nbytes != 0)
    {
        aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
        aclmdlRICaptureThreadExchangeMode(&mode);
        auto memcpy_status = aclrtMemcpy(storage.data_ptr(), payload.nbytes, payload.device_ptr, payload.nbytes,
                                         ACL_MEMCPY_DEVICE_TO_HOST);
        aclmdlRICaptureThreadExchangeMode(&mode);
        if (memcpy_status != ACL_ERROR_NONE)
        {
            ASCEND_LOGE("acl_stat device_to_host memcpy failed, tag=%s, status=%d", payload.tag.c_str(),
                        static_cast<int>(memcpy_status));
            return;
        }
    }
    compute_cpu_statistics(storage.as_strided(payload.shape, payload.strides), payload.tag);
}

static void acl_stat_host_func(void* user_data)
{
    const auto* task = static_cast<StatTaskPayload*>(user_data);
    if (task == nullptr) return;
    if (is_switch_enabled_on_host(task->switch_tensor)) compute_stat_task(*task);
}

static void save_tensor_task(const TensorSaveTaskPayload& payload)
{
    const uint64_t call_idx = get_call_index(payload.api_name, payload.is_call_start);
    const std::string final_path = build_indexed_tensor_path(payload.save.save_path, payload.api_name, call_idx);
    validate_save_path(final_path);
    acl_save_raw_callback(payload.save, final_path);
}

static void acl_tensor_save_host_func(void* user_data)
{
    const auto* payload = static_cast<TensorSaveTaskPayload*>(user_data);
    if (payload == nullptr) return;
    if (is_switch_enabled_on_host(payload->switch_tensor)) save_tensor_task(*payload);
}

static StatSnapshot stat_snapshot(aclmdlRI graph)
{
    uint32_t count = 0;
    check_acl(aclmdlRIGetStreams(graph, nullptr, &count), "Get captured streams");
    std::vector<aclrtStream> streams(count);
    check_acl(aclmdlRIGetStreams(graph, streams.data(), &count), "Get captured streams");
    StatSnapshot result;
    for (const auto stream : streams)
    {
        uint32_t tasks = 0;
        check_acl(aclmdlRIGetTasksByStream(stream, nullptr, &tasks), "Get captured tasks");
        result.emplace_back(stream, tasks);
    }
    return result;
}

static void forget_stat_graph(void* data)
{
    std::lock_guard<std::mutex> lock(g_stat_graph_mutex);
    auto it = g_stat_graphs.find(data);
    if (it == g_stat_graphs.end()) return;
    for (auto* group : it->second.groups)
    {
        for (const auto& task : group->tasks)
        {
            delete task.statistics;
            delete task.tensor;
        }
        delete group;
    }
    g_stat_graphs.erase(it);
}

static void dump_group_callback(void* data)
{
    const auto* group = static_cast<DumpGroup*>(data);
    if (!group->control->load(std::memory_order_acquire)) return;
    for (const auto& task : group->tasks)
    {
        if (task.statistics)
            compute_stat_task(*task.statistics);
        else
            save_tensor_task(*task.tensor);
    }
}

static int launch_dump_callback(aclrtStream stream, DumpTask task)
{
    const auto control = task.statistics ? task.statistics->control : find_stat_switch(task.tensor->switch_tensor);
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI graph = nullptr;
    check_acl(aclmdlRICaptureGetInfo(stream, &status, &graph), "Query dump capture");
    if (status != ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE || !control)
    {
        if (task.statistics) return aclrtLaunchHostFunc(stream, acl_stat_host_func, task.statistics);
        return aclrtLaunchHostFunc(stream, acl_tensor_save_host_func, task.tensor);
    }

    std::lock_guard<std::mutex> lock(g_stat_graph_mutex);
    auto snapshot = stat_snapshot(graph);
    auto& state = g_stat_graphs[graph];
    if (!state.groups.empty() && state.source == stream && state.snapshot == snapshot &&
        state.groups.back()->control == control)
    {
        // No captured model task occurred between these observations.
        state.groups.back()->tasks.push_back(task);
        return 0;
    }
    if (state.groups.empty())
        check_acl(aclmdlRIDestroyRegisterCallback(graph, forget_stat_graph, graph), "Register graph cleanup");

    auto* group = new DumpGroup{{task}, control};
    state.groups.push_back(group);
    check_acl(aclrtLaunchHostFunc(stream, dump_group_callback, group), "Capture dump callback");
    state.source = stream;
    state.snapshot = stat_snapshot(graph);
    return 0;
}

static at::Tensor acl_save_impl(const at::Tensor& x, const std::string& path)
{
    const auto dev_type = x.device().type();
    if (dev_type != at::DeviceType::PrivateUse1)
    {
        const uint64_t file_seq = serial_num.fetch_add(1, std::memory_order_relaxed);
        const std::string final_path = build_final_path(path, file_seq);
        validate_save_path(final_path);
        at::Tensor out = copy_to_cpu(x);
        write_pt_or_throw(out, final_path);
        return out;
    }

    ensure_acl_runtime_initialized();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    auto* payload = new SaveTaskPayload(x, path);
    auto cb_status = aclrtLaunchHostFunc(stream, acl_save_host_func, payload);
    if (cb_status != ACL_ERROR_NONE)
    {
        ASCEND_LOGE("%s failed to schedule host callback, path=%s, status=%d", kAclSaveLogPrefix, path.c_str(),
                    static_cast<int>(cb_status));
        delete payload;
        check_acl(cb_status, "aclrtLaunchHostFunc failed");
    }
    return x;
}

static at::Tensor acl_tensor_save_impl(const at::Tensor& x, const std::string& path, const std::string& api_name,
                                       bool is_call_start, const c10::optional<at::Tensor>& switch_tensor)
{
    const auto dev_type = x.device().type();
    if (dev_type != at::DeviceType::PrivateUse1)
    {
        if (!is_switch_enabled_on_host(switch_tensor)) return x;
        const uint64_t call_idx = get_call_index(api_name, is_call_start);
        const std::string final_path = build_indexed_tensor_path(path, api_name, call_idx);
        validate_save_path(final_path);
        at::Tensor out = copy_to_cpu(x);
        write_pt_or_throw(out, final_path);
        return out;
    }

    ensure_acl_runtime_initialized();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto* payload = new TensorSaveTaskPayload(x, path, api_name, is_call_start, switch_tensor);
    at_npu::native::OpCommand::RunOpApi("acl_tensor_save",
                                        [stream, payload]() -> int
                                        {
                                            const auto status = launch_dump_callback(stream, {nullptr, payload});
                                            if (status != ACL_ERROR_NONE) delete payload;
                                            return status;
                                        });
    return x;
}

static at::Tensor acl_stat_impl(const at::Tensor& x, const c10::optional<at::Tensor>& /*stats_tensor*/,
                                const std::string& tag, const c10::optional<at::Tensor>& switch_tensor)
{
    if (!x.defined())
    {
        return x;
    }

    const auto dev_type = x.device().type();

    if (dev_type != at::DeviceType::PrivateUse1)
    {
        if (!is_switch_enabled_on_host(switch_tensor)) return x;
        compute_cpu_statistics(x, tag);
        return x;
    }

    ensure_acl_runtime_initialized();
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto control = find_stat_switch(switch_tensor);
    if (control && !control->load(std::memory_order_acquire))
    {
        aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
        aclmdlRI graph = nullptr;
        check_acl(aclmdlRICaptureGetInfo(stream, &status, &graph), "Failed to query capture status");
        if (status == ACL_MODEL_RI_CAPTURE_STATUS_NONE) return x;
    }
    auto* payload = new StatTaskPayload(x, tag, switch_tensor);
    payload->control = std::move(control);
    // Queue the launch behind the tensor producers without draining TaskQueue.
    at_npu::native::OpCommand::RunOpApi("acl_stat",
                                        [stream, payload]() -> int
                                        {
                                            const auto status = launch_dump_callback(stream, {payload, nullptr});
                                            if (status != ACL_ERROR_NONE) delete payload;
                                            return status;
                                        });
    return x;
}

static at::Tensor acl_save_meta(const at::Tensor& x, const std::string& /*path*/)
{
    return at::empty_like(x, x.options().device(at::kMeta));
}

static at::Tensor acl_tensor_save_meta(const at::Tensor& x, const std::string& /*path*/,
                                       const std::string& /*api_name*/, bool /*is_call_start*/,
                                       const c10::optional<at::Tensor>& /*switch_tensor*/)
{
    return x;
}

static at::Tensor acl_stat_meta(const at::Tensor& x, const c10::optional<at::Tensor>& /*stats_tensor*/,
                                const std::string& /*tag*/, const c10::optional<at::Tensor>& /*switch_tensor*/)
{
    return x;
}

static py::dict build_stat_record_dict(const StatRecord& record)
{
    py::dict item;
    item["min"] = py::none();
    item["max"] = py::none();
    item["mean"] = py::none();
    item["norm"] = py::none();
    if (std::isfinite(record.min))
    {
        item["min"] = py::float_(record.min);
    }
    if (std::isfinite(record.max))
    {
        item["max"] = py::float_(record.max);
    }
    if (std::isfinite(record.mean))
    {
        item["mean"] = py::float_(record.mean);
    }
    if (std::isfinite(record.norm))
    {
        item["norm"] = py::float_(record.norm);
    }
    item["dtype"] = record.dtype;

    py::list shape;
    for (const auto dim : record.shape)
    {
        shape.append(py::int_(dim));
    }
    item["shape"] = shape;
    return item;
}

static py::dict get_acl_stat_dict_impl(bool clear)
{
    py::dict result;
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    for (const auto& key : g_stat_entry_order)
    {
        auto it = g_stat_entries.find(key);
        if (it == g_stat_entries.end())
        {
            continue;
        }
        result[py::str(key)] = build_stat_record_dict(it->second);
    }

    if (clear)
    {
        g_stat_entries.clear();
        clear_call_indices();
        g_stat_entry_order.clear();
    }
    return result;
}

}  // namespace

TORCH_LIBRARY(my_ns, m)
{
    m.def("acl_save(Tensor x, str path) -> Tensor");
    m.def("acl_tensor_save(Tensor x, str path, str api_name, bool is_call_start=False, Tensor? switch=None) -> Tensor");
    m.def("acl_stat(Tensor x, Tensor? stats, str tag, Tensor? switch=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(my_ns, Meta, m)
{
    m.impl("acl_save", acl_save_meta);
    m.impl("acl_tensor_save", acl_tensor_save_meta);
    m.impl("acl_stat", acl_stat_meta);
}

TORCH_LIBRARY_IMPL(my_ns, CPU, m)
{
    m.impl("acl_save", acl_save_impl);
    m.impl("acl_tensor_save", acl_tensor_save_impl);
    m.impl("acl_stat", acl_stat_impl);
}

TORCH_LIBRARY_IMPL(my_ns, PrivateUse1, m)
{
    m.impl("acl_save", acl_save_impl);
    m.impl("acl_tensor_save", acl_tensor_save_impl);
    m.impl("acl_stat", acl_stat_impl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "aclgraph_dump_ext: acl_save + acl_stat + host dict access";
    m.def("get_acl_stat_dict", &get_acl_stat_dict_impl, py::arg("clear") = false);
    m.def("set_stat_switch", &set_stat_switch);
    m.def("get_stat_switch", &get_stat_switch);
}
