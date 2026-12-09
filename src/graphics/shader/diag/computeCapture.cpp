#include "graphics/shader/diag/computeCapture.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderDiag {

namespace {

using Json = nlohmann::json;

struct CaptureRuntimeConfig {
	bool                         enabled       = false;
	std::unordered_set<uint64_t> hashes;
	bool                         has_min_tick  = false;
	uint64_t                     min_tick      = 0;
	bool                         has_max_tick  = false;
	uint64_t                     max_tick      = 0;
	bool                         has_max_count = false;
	uint64_t                     max_count     = 0;
};

bool ParseUint64(std::string_view text, int base, uint64_t& out_value) noexcept {
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
		text.remove_prefix(1);
	}
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
		text.remove_suffix(1);
	}
	if (text.empty()) {
		return false;
	}
	std::string owned(text);
	char*       end = nullptr;
	errno           = 0;
	const unsigned long long val = std::strtoull(owned.c_str(), &end, base);
	if (errno != 0 || end == owned.c_str() || *end != '\0') {
		return false;
	}
	out_value = static_cast<uint64_t>(val);
	return true;
}

CaptureRuntimeConfig LoadCaptureConfig() {
	CaptureRuntimeConfig cfg;
	const char* dir_env = std::getenv("KYTY_CS_CAPTURE_DIR");
	if (dir_env == nullptr || dir_env[0] == '\0') {
		return cfg;
	}
	cfg.enabled = true;

	if (const char* hashes_env = std::getenv("KYTY_CS_CAPTURE_HASHES");
	    hashes_env != nullptr && hashes_env[0] != '\0') {
		std::string_view sv(hashes_env);
		while (!sv.empty()) {
			const size_t           comma = sv.find(',');
			const std::string_view token = comma == std::string_view::npos ? sv : sv.substr(0, comma);
			uint64_t               hash  = 0;
			if (ParseUint64(token, 16, hash)) {
				cfg.hashes.insert(hash);
			}
			if (comma == std::string_view::npos) {
				break;
			}
			sv.remove_prefix(comma + 1);
		}
	}

	if (const char* min_env = std::getenv("KYTY_CS_CAPTURE_MIN_TICK");
	    min_env != nullptr && min_env[0] != '\0') {
		uint64_t val = 0;
		if (ParseUint64(min_env, 0, val)) {
			cfg.has_min_tick = true;
			cfg.min_tick     = val;
		}
	}

	if (const char* max_env = std::getenv("KYTY_CS_CAPTURE_MAX_TICK");
	    max_env != nullptr && max_env[0] != '\0') {
		uint64_t val = 0;
		if (ParseUint64(max_env, 0, val)) {
			cfg.has_max_tick = true;
			cfg.max_tick     = val;
		}
	}

	if (const char* count_env = std::getenv("KYTY_CS_CAPTURE_MAX_COUNT");
	    count_env != nullptr && count_env[0] != '\0') {
		uint64_t val = 0;
		if (ParseUint64(count_env, 0, val)) {
			cfg.has_max_count = true;
			cfg.max_count     = val;
		}
	}

	return cfg;
}

const CaptureRuntimeConfig& GetCaptureConfig() noexcept {
	static const CaptureRuntimeConfig cfg = LoadCaptureConfig();
	return cfg;
}

std::atomic<uint64_t> g_captured_count {0};

std::mutex                                                   g_artifact_mutex;
std::unordered_map<uint64_t, CompiledShaderCaptureArtifact> g_compiled_artifacts;

bool SetError(std::string* out_error, std::string message) {
	if (out_error != nullptr) {
		*out_error = std::move(message);
	}
	return false;
}

class BinaryWriter {
public:
	explicit BinaryWriter(std::ostream& out): m_out(out) {}

	bool WriteBytes(const void* data, size_t size) {
		if (size == 0) {
			return m_out.good();
		}
		m_out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
		return m_out.good();
	}

	bool WriteU8(uint8_t v) { return WriteBytes(&v, sizeof(v)); }

	bool WriteBool(bool v) { return WriteU8(v ? 1u : 0u); }

	bool WriteU32(uint32_t v) {
		const uint8_t b[4] = {
		    static_cast<uint8_t>(v & 0xffu),
		    static_cast<uint8_t>((v >> 8u) & 0xffu),
		    static_cast<uint8_t>((v >> 16u) & 0xffu),
		    static_cast<uint8_t>((v >> 24u) & 0xffu),
		};
		return WriteBytes(b, sizeof(b));
	}

	bool WriteU64(uint64_t v) {
		const uint8_t b[8] = {
		    static_cast<uint8_t>(v & 0xffu),         static_cast<uint8_t>((v >> 8u) & 0xffu),
		    static_cast<uint8_t>((v >> 16u) & 0xffu), static_cast<uint8_t>((v >> 24u) & 0xffu),
		    static_cast<uint8_t>((v >> 32u) & 0xffu), static_cast<uint8_t>((v >> 40u) & 0xffu),
		    static_cast<uint8_t>((v >> 48u) & 0xffu), static_cast<uint8_t>((v >> 56u) & 0xffu),
		};
		return WriteBytes(b, sizeof(b));
	}

	bool WriteU32Vec(const std::vector<uint32_t>& vec) {
		if (!WriteU64(vec.size())) {
			return false;
		}
		for (const uint32_t v: vec) {
			if (!WriteU32(v)) {
				return false;
			}
		}
		return true;
	}

	bool WriteString(const std::string& str) {
		if (!WriteU64(str.size())) {
			return false;
		}
		return WriteBytes(str.data(), str.size());
	}

private:
	std::ostream& m_out;
};

class BinaryReader {
public:
	BinaryReader(std::istream& in, uint64_t total_size)
	    : m_in(in), m_remaining(total_size) {}

	[[nodiscard]] uint64_t Remaining() const noexcept { return m_remaining; }

	bool ReadBytes(void* data, size_t size) {
		if (size > m_remaining) {
			return false;
		}
		if (size == 0) {
			return true;
		}
		m_in.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
		if (!m_in.good()) {
			return false;
		}
		m_remaining -= size;
		return true;
	}

	bool ReadU8(uint8_t& v) { return ReadBytes(&v, sizeof(v)); }

	bool ReadBool(bool& v) {
		uint8_t raw = 0;
		if (!ReadU8(raw)) {
			return false;
		}
		v = raw != 0;
		return true;
	}

	bool ReadU32(uint32_t& v) {
		uint8_t b[4] {};
		if (!ReadBytes(b, sizeof(b))) {
			return false;
		}
		v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8u) |
		    (static_cast<uint32_t>(b[2]) << 16u) | (static_cast<uint32_t>(b[3]) << 24u);
		return true;
	}

	bool ReadU64(uint64_t& v) {
		uint8_t b[8] {};
		if (!ReadBytes(b, sizeof(b))) {
			return false;
		}
		v = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8u) |
		    (static_cast<uint64_t>(b[2]) << 16u) | (static_cast<uint64_t>(b[3]) << 24u) |
		    (static_cast<uint64_t>(b[4]) << 32u) | (static_cast<uint64_t>(b[5]) << 40u) |
		    (static_cast<uint64_t>(b[6]) << 48u) | (static_cast<uint64_t>(b[7]) << 56u);
		return true;
	}

	bool ReadU32Vec(std::vector<uint32_t>& vec) {
		uint64_t count = 0;
		if (!ReadU64(count) || count > m_remaining / sizeof(uint32_t)) {
			return false;
		}
		vec.resize(static_cast<size_t>(count));
		for (size_t i = 0; i < vec.size(); ++i) {
			if (!ReadU32(vec[i])) {
				return false;
			}
		}
		return true;
	}

	bool ReadString(std::string& str) {
		uint64_t size = 0;
		if (!ReadU64(size) || size > m_remaining) {
			return false;
		}
		str.resize(static_cast<size_t>(size));
		return ReadBytes(str.data(), str.size());
	}

private:
	std::istream& m_in;
	uint64_t      m_remaining = 0;
};

Json FormatHexU32Array(std::span<const uint32_t> values) {
	Json arr = Json::array();
	for (const uint32_t v: values) {
		arr.push_back(fmt::format("0x{:08x}", v));
	}
	return arr;
}

Json FormatFirst16Dwords(std::span<const uint8_t> bytes, size_t start_offset = 0) {
	Json arr = Json::array();
	if (start_offset >= bytes.size()) {
		return arr;
	}
	const auto   sub   = bytes.subspan(start_offset);
	const size_t count = std::min<size_t>(sub.size() / sizeof(uint32_t), 16u);
	for (size_t i = 0; i < count; ++i) {
		uint32_t word = 0;
		std::memcpy(&word, sub.data() + i * sizeof(uint32_t), sizeof(uint32_t));
		arr.push_back(fmt::format("0x{:08x}", word));
	}
	return arr;
}

Json BuildManifestJson(const CapturedComputeDispatch& capture) {
	Json j;
	j["magic"]                    = fmt::format("0x{:08x}", kCaptureMagic);
	j["version"]                  = capture.version;
	j["seq"]                      = capture.seq;
	j["tick"]                     = capture.tick;
	j["shader_id"]                = capture.shader_id;
	j["shader_hash"]              = fmt::format("0x{:016x}", capture.shader_hash);
	j["wave_size"]                = capture.wave_size;
	j["host_subgroup_size"]       = capture.host_subgroup_size;
	j["group_count"]              = {capture.group_count[0], capture.group_count[1],
	                                 capture.group_count[2]};
	j["local_size"]               = {capture.local_size[0], capture.local_size[1],
	                                 capture.local_size[2]};
	j["dispatch_threads_num"]     = {capture.dispatch_threads_num[0],
	                                 capture.dispatch_threads_num[1],
	                                 capture.dispatch_threads_num[2]};
	j["mode"]                     = fmt::format("0x{:08x}", capture.mode);
	j["use_thread_dimensions"]    = capture.use_thread_dimensions;
	j["lds_size_dwords"]          = capture.lds_size_dwords;
	j["scratch_size_dwords"]      = capture.scratch_size_dwords;
	j["user_data_base"]           = capture.user_data_base;
	j["emulate_int64_atomics"]    = capture.emulate_int64_atomics;
	j["scalar_graphics_subgroups"] = capture.scalar_graphics_subgroups;

	j["code_dwords"]           = capture.code.size();
	j["back_code_dwords"]      = capture.back_code.size();
	j["spirv_dwords"]          = capture.spirv.size();
	j["msl_source_bytes"]      = capture.msl_source.size();
	j["msl_entry_point"]       = capture.msl_entry_point;
	j["argument_buffer_slot"]  = capture.argument_buffer_slot;
	j["push_constant_slot"]    = capture.push_constant_slot;
	j["buffer_size_arg_id"]    = capture.buffer_size_arg_id;
	j["buffer_size_count"]     = capture.buffer_size_count;
	j["buffer_size_constants"] = capture.buffer_size_constants;
	j["user_data"]             = FormatHexU32Array(capture.user_data);
	j["push_data"]             = FormatHexU32Array(capture.push_data);
	j["flattened_srt"]         = FormatHexU32Array(capture.flattened_srt);
	j["blob_bytes"]            = capture.blob.size();

	Json srt_pages = Json::array();
	for (const auto& page: capture.srt_pages) {
		Json p;
		p["guest_address"] = fmt::format("0x{:016x}", page.guest_address);
		p["size"]          = page.size;
		p["blob_offset"]   = page.blob_offset;
		srt_pages.push_back(std::move(p));
	}
	j["srt_pages"] = std::move(srt_pages);

	Json buffers = Json::array();
	for (const auto& buf: capture.buffers) {
		Json b;
		b["source_index"]      = buf.source_index;
		b["descriptor_index"]  = buf.descriptor_index;
		b["written"]           = buf.written;
		b["raw_vsharp"]        = FormatHexU32Array(buf.raw_vsharp);
		b["guest_address"]     = fmt::format("0x{:016x}", buf.guest_address);
		b["guest_size"]        = buf.guest_size;
		b["view_offset"]       = buf.view_offset;
		b["view_range"]        = buf.view_range;
		b["align_adj"]         = buf.align_adj;
		b["metal_buffer_size"] = buf.metal_buffer_size;
		b["pre_mtl_offset"]    = buf.pre_mtl_offset == UINT64_MAX ? Json(nullptr) : Json(buf.pre_mtl_offset);
		b["pre_mtl_size"]      = buf.pre_mtl_size;
		b["pre_guest_offset"]  = buf.pre_guest_offset == UINT64_MAX ? Json(nullptr) : Json(buf.pre_guest_offset);
		b["pre_guest_size"]    = buf.pre_guest_size;
		b["post_mtl_offset"]   = buf.post_mtl_offset == UINT64_MAX ? Json(nullptr) : Json(buf.post_mtl_offset);
		b["post_mtl_size"]     = buf.post_mtl_size;

		const auto pre_mtl   = capture.Slice(buf.pre_mtl_offset, buf.pre_mtl_size);
		const auto pre_guest = capture.Slice(buf.pre_guest_offset, buf.pre_guest_size);
		const auto post_mtl  = capture.Slice(buf.post_mtl_offset, buf.post_mtl_size);
		const size_t adj     = buf.align_adj < pre_mtl.size() ? buf.align_adj : 0u;
		b["pre_mtl_first16_dwords"]   = FormatFirst16Dwords(pre_mtl, adj);
		b["pre_guest_first16_dwords"] = FormatFirst16Dwords(pre_guest, 0);
		b["post_mtl_first16_dwords"]  = FormatFirst16Dwords(post_mtl, adj);
		buffers.push_back(std::move(b));
	}
	j["buffers"] = std::move(buffers);
	return j;
}

} // namespace

bool SaveCapturedDispatch(const std::string& dir_path, const CapturedComputeDispatch& capture,
                          std::string* out_error) {
	if (dir_path.empty()) {
		return SetError(out_error, "capture directory path is empty");
	}
	if (capture.magic != kCaptureMagic || capture.version != kCaptureVersion) {
		return SetError(out_error, "invalid capture magic or version");
	}

	std::error_code ec;
	const std::filesystem::path dir(dir_path);
	std::filesystem::create_directories(dir, ec);
	if (ec) {
		return SetError(out_error, fmt::format("failed to create capture directory '{}': {}",
		                                       dir_path, ec.message()));
	}

	const std::string stem      = fmt::format("dispatch_{:06}_{:016x}", capture.seq, capture.shader_hash);
	const auto        kcsd_path = dir / (stem + ".kcsd");
	const auto        json_path = dir / (stem + ".json");

	{
		std::ofstream out(kcsd_path, std::ios::binary | std::ios::trunc);
		if (!out.is_open()) {
			return SetError(out_error, fmt::format("failed to open '{}' for writing",
			                                       kcsd_path.string()));
		}
		BinaryWriter w(out);
		bool         ok = true;
		ok &= w.WriteU32(kCaptureMagic);
		ok &= w.WriteU32(kCaptureVersion);
		ok &= w.WriteU64(capture.seq);
		ok &= w.WriteU64(capture.tick);
		ok &= w.WriteU64(capture.shader_id);
		ok &= w.WriteU64(capture.shader_hash);
		ok &= w.WriteU32(capture.wave_size);
		ok &= w.WriteU32(capture.host_subgroup_size);
		for (uint32_t v: capture.group_count) {
			ok &= w.WriteU32(v);
		}
		for (uint32_t v: capture.local_size) {
			ok &= w.WriteU32(v);
		}
		for (uint32_t v: capture.dispatch_threads_num) {
			ok &= w.WriteU32(v);
		}
		ok &= w.WriteU32(capture.mode);
		ok &= w.WriteBool(capture.use_thread_dimensions);
		ok &= w.WriteU32(capture.lds_size_dwords);
		ok &= w.WriteU32(capture.scratch_size_dwords);
		ok &= w.WriteU32(capture.user_data_base);
		ok &= w.WriteBool(capture.emulate_int64_atomics);
		ok &= w.WriteBool(capture.scalar_graphics_subgroups);

		ok &= w.WriteU32Vec(capture.code);
		ok &= w.WriteU32Vec(capture.back_code);
		ok &= w.WriteU32Vec(capture.user_data);
		ok &= w.WriteU32Vec(capture.push_data);
		ok &= w.WriteU32Vec(capture.flattened_srt);
		ok &= w.WriteU32Vec(capture.spirv);
		ok &= w.WriteString(capture.msl_source);
		ok &= w.WriteString(capture.msl_entry_point);
		ok &= w.WriteU32(capture.argument_buffer_slot);
		ok &= w.WriteU32(capture.push_constant_slot);
		ok &= w.WriteU32(capture.buffer_size_arg_id);
		ok &= w.WriteU32(capture.buffer_size_count);
		ok &= w.WriteU32Vec(capture.buffer_size_constants);

		ok &= w.WriteU64(capture.buffers.size());
		for (const auto& b: capture.buffers) {
			ok &= w.WriteU32(b.source_index);
			ok &= w.WriteU32(b.descriptor_index);
			ok &= w.WriteBool(b.written);
			for (uint32_t v: b.raw_vsharp) {
				ok &= w.WriteU32(v);
			}
			ok &= w.WriteU64(b.guest_address);
			ok &= w.WriteU64(b.guest_size);
			ok &= w.WriteU64(b.view_offset);
			ok &= w.WriteU64(b.view_range);
			ok &= w.WriteU32(b.align_adj);
			ok &= w.WriteU32(b.metal_buffer_size);
			ok &= w.WriteU64(b.pre_mtl_offset);
			ok &= w.WriteU64(b.pre_mtl_size);
			ok &= w.WriteU64(b.pre_guest_offset);
			ok &= w.WriteU64(b.pre_guest_size);
			ok &= w.WriteU64(b.post_mtl_offset);
			ok &= w.WriteU64(b.post_mtl_size);
		}

		ok &= w.WriteU64(capture.srt_pages.size());
		for (const auto& p: capture.srt_pages) {
			ok &= w.WriteU64(p.guest_address);
			ok &= w.WriteU64(p.size);
			ok &= w.WriteU64(p.blob_offset);
		}

		ok &= w.WriteU64(capture.blob.size());
		ok &= w.WriteBytes(capture.blob.data(), capture.blob.size());
		out.flush();
		if (!ok || !out.good()) {
			return SetError(out_error, fmt::format("failed writing '{}'", kcsd_path.string()));
		}
	}

	{
		std::ofstream json_out(json_path, std::ios::binary | std::ios::trunc);
		if (!json_out.is_open()) {
			return SetError(out_error, fmt::format("failed to open '{}' for writing",
			                                       json_path.string()));
		}
		const std::string text = BuildManifestJson(capture).dump(2);
		json_out.write(text.data(), static_cast<std::streamsize>(text.size()));
		json_out.put('\n');
		json_out.flush();
		if (!json_out.good()) {
			return SetError(out_error, fmt::format("failed writing '{}'", json_path.string()));
		}
	}

	return true;
}

bool LoadCapturedDispatchFile(const std::string& file_path, CapturedComputeDispatch& out_capture,
                              std::string* out_error) {
	out_capture = {};
	std::error_code ec;
	const auto      file_size = std::filesystem::file_size(file_path, ec);
	if (ec) {
		return SetError(out_error, fmt::format("failed to stat '{}': {}", file_path, ec.message()));
	}
	std::ifstream in(file_path, std::ios::binary);
	if (!in.is_open()) {
		return SetError(out_error, fmt::format("failed to open '{}'", file_path));
	}

	BinaryReader r(in, file_size);
	uint32_t     magic   = 0;
	uint32_t     version = 0;
	if (!r.ReadU32(magic) || !r.ReadU32(version)) {
		return SetError(out_error, fmt::format("truncated header in '{}'", file_path));
	}
	if (magic != kCaptureMagic || version != kCaptureVersion) {
		return SetError(out_error, fmt::format("unsupported .kcsd magic=0x{:08x} version={} in '{}'",
		                                       magic, version, file_path));
	}
	out_capture.magic   = magic;
	out_capture.version = version;

	bool ok = true;
	ok &= r.ReadU64(out_capture.seq);
	ok &= r.ReadU64(out_capture.tick);
	ok &= r.ReadU64(out_capture.shader_id);
	ok &= r.ReadU64(out_capture.shader_hash);
	ok &= r.ReadU32(out_capture.wave_size);
	ok &= r.ReadU32(out_capture.host_subgroup_size);
	for (uint32_t& v: out_capture.group_count) {
		ok &= r.ReadU32(v);
	}
	for (uint32_t& v: out_capture.local_size) {
		ok &= r.ReadU32(v);
	}
	for (uint32_t& v: out_capture.dispatch_threads_num) {
		ok &= r.ReadU32(v);
	}
	ok &= r.ReadU32(out_capture.mode);
	ok &= r.ReadBool(out_capture.use_thread_dimensions);
	ok &= r.ReadU32(out_capture.lds_size_dwords);
	ok &= r.ReadU32(out_capture.scratch_size_dwords);
	ok &= r.ReadU32(out_capture.user_data_base);
	ok &= r.ReadBool(out_capture.emulate_int64_atomics);
	ok &= r.ReadBool(out_capture.scalar_graphics_subgroups);

	ok &= r.ReadU32Vec(out_capture.code);
	ok &= r.ReadU32Vec(out_capture.back_code);
	ok &= r.ReadU32Vec(out_capture.user_data);
	ok &= r.ReadU32Vec(out_capture.push_data);
	ok &= r.ReadU32Vec(out_capture.flattened_srt);
	ok &= r.ReadU32Vec(out_capture.spirv);
	ok &= r.ReadString(out_capture.msl_source);
	ok &= r.ReadString(out_capture.msl_entry_point);
	ok &= r.ReadU32(out_capture.argument_buffer_slot);
	ok &= r.ReadU32(out_capture.push_constant_slot);
	ok &= r.ReadU32(out_capture.buffer_size_arg_id);
	ok &= r.ReadU32(out_capture.buffer_size_count);
	ok &= r.ReadU32Vec(out_capture.buffer_size_constants);
	if (!ok) {
		return SetError(out_error, fmt::format("corrupt payload in '{}'", file_path));
	}

	constexpr uint64_t kSerializedBufferRecordBytes = 97u;
	uint64_t           buf_count                    = 0;
	if (!r.ReadU64(buf_count) || buf_count > r.Remaining() / kSerializedBufferRecordBytes) {
		return SetError(out_error, fmt::format("corrupt buffer count in '{}'", file_path));
	}
	out_capture.buffers.resize(static_cast<size_t>(buf_count));
	for (auto& b: out_capture.buffers) {
		ok &= r.ReadU32(b.source_index);
		ok &= r.ReadU32(b.descriptor_index);
		ok &= r.ReadBool(b.written);
		for (uint32_t& v: b.raw_vsharp) {
			ok &= r.ReadU32(v);
		}
		ok &= r.ReadU64(b.guest_address);
		ok &= r.ReadU64(b.guest_size);
		ok &= r.ReadU64(b.view_offset);
		ok &= r.ReadU64(b.view_range);
		ok &= r.ReadU32(b.align_adj);
		ok &= r.ReadU32(b.metal_buffer_size);
		ok &= r.ReadU64(b.pre_mtl_offset);
		ok &= r.ReadU64(b.pre_mtl_size);
		ok &= r.ReadU64(b.pre_guest_offset);
		ok &= r.ReadU64(b.pre_guest_size);
		ok &= r.ReadU64(b.post_mtl_offset);
		ok &= r.ReadU64(b.post_mtl_size);
	}
	if (!ok) {
		return SetError(out_error, fmt::format("corrupt buffer table in '{}'", file_path));
	}

	constexpr uint64_t kSerializedPageRecordBytes = 24u;
	uint64_t           page_count                 = 0;
	if (!r.ReadU64(page_count) || page_count > r.Remaining() / kSerializedPageRecordBytes) {
		return SetError(out_error, fmt::format("corrupt SRT page count in '{}'", file_path));
	}
	out_capture.srt_pages.resize(static_cast<size_t>(page_count));
	for (auto& p: out_capture.srt_pages) {
		ok &= r.ReadU64(p.guest_address);
		ok &= r.ReadU64(p.size);
		ok &= r.ReadU64(p.blob_offset);
	}
	if (!ok) {
		return SetError(out_error, fmt::format("corrupt SRT page table in '{}'", file_path));
	}

	uint64_t blob_size = 0;
	if (!r.ReadU64(blob_size) || blob_size > r.Remaining()) {
		return SetError(out_error, fmt::format("corrupt blob size in '{}'", file_path));
	}
	out_capture.blob.resize(static_cast<size_t>(blob_size));
	if (!r.ReadBytes(out_capture.blob.data(), out_capture.blob.size())) {
		return SetError(out_error, fmt::format("truncated blob in '{}'", file_path));
	}

	return true;
}

bool LoadCapturedDispatchDirectory(const std::string&                    dir_path,
                                   std::vector<CapturedComputeDispatch>& out_captures,
                                   std::string*                          out_error) {
	out_captures.clear();
	std::error_code             ec;
	const std::filesystem::path dir(dir_path);
	if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
		return SetError(out_error, fmt::format("capture directory '{}' does not exist", dir_path));
	}

	std::vector<std::filesystem::path> files;
	for (const auto& entry: std::filesystem::directory_iterator(dir, ec)) {
		if (ec) {
			return SetError(out_error, fmt::format("error iterating '{}': {}", dir_path, ec.message()));
		}
		if (entry.is_regular_file() && entry.path().extension() == ".kcsd") {
			files.push_back(entry.path());
		}
	}
	std::sort(files.begin(), files.end());

	out_captures.reserve(files.size());
	for (const auto& path: files) {
		CapturedComputeDispatch cap;
		if (!LoadCapturedDispatchFile(path.string(), cap, out_error)) {
			out_captures.clear();
			return false;
		}
		out_captures.push_back(std::move(cap));
	}
	std::stable_sort(out_captures.begin(), out_captures.end(),
	                 [](const CapturedComputeDispatch& a, const CapturedComputeDispatch& b) {
		                 return a.seq < b.seq;
	                 });
	return true;
}

bool ComputeCaptureEnabled() noexcept {
	return GetCaptureConfig().enabled;
}

bool ShouldCaptureComputeDispatch(uint64_t shader_hash, uint64_t tick) noexcept {
	const auto& cfg = GetCaptureConfig();
	if (!cfg.enabled) {
		return false;
	}
	if (!cfg.hashes.empty() && !cfg.hashes.contains(shader_hash)) {
		return false;
	}
	if (cfg.has_min_tick && tick < cfg.min_tick) {
		return false;
	}
	if (cfg.has_max_tick && tick > cfg.max_tick) {
		return false;
	}
	if (cfg.has_max_count) {
		uint64_t cur = g_captured_count.load(std::memory_order_relaxed);
		while (cur < cfg.max_count) {
			if (g_captured_count.compare_exchange_weak(cur, cur + 1, std::memory_order_relaxed)) {
				return true;
			}
		}
		return false;
	}
	return true;
}

void RegisterCompiledComputeArtifact(CompiledShaderCaptureArtifact artifact) {
	std::lock_guard lock(g_artifact_mutex);
	g_compiled_artifacts[artifact.shader_id] = std::move(artifact);
}

bool LookupCompiledComputeArtifact(uint64_t shader_id, CompiledShaderCaptureArtifact& out_artifact) {
	std::lock_guard lock(g_artifact_mutex);
	const auto      it = g_compiled_artifacts.find(shader_id);
	if (it == g_compiled_artifacts.end()) {
		return false;
	}
	out_artifact = it->second;
	return true;
}

} // namespace Libs::Graphics::ShaderDiag
