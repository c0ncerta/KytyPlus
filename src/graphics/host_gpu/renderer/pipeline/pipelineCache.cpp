#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/diag/computeCapture.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/presentation/performanceHud.h"
#include "kernel/memory.h"
#if defined(__APPLE__)
#include "graphics/metal/metalRuntime.h"
#endif
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto     DriverCacheSaveInterval  = std::chrono::minutes {5};
constexpr auto     MetalCacheSaveInterval   = std::chrono::seconds {5};
constexpr uint64_t MetalCacheCheckpointAdds = 4u;

#if defined(__APPLE__)
void WriteMetalArchiveMeta(const std::filesystem::path& meta_path, void* metal_device) {
	const auto   sig = MetalDeviceArchiveSignature(metal_device);
	auto         meta_tmp = meta_path;
	meta_tmp += ".tmp";
	Common::File meta_file;
	uint32_t     written = 0;
	if (meta_file.Create(meta_tmp)) {
		meta_file.Write(sig.data(), static_cast<uint32_t>(sig.size()), &written);
	}
	const bool flushed = !meta_file.IsInvalid() && meta_file.Flush();
	meta_file.Close();
	std::error_code ec;
	if (written == sig.size() && flushed) {
		std::filesystem::rename(meta_tmp, meta_path, ec);
	} else {
		std::filesystem::remove(meta_tmp, ec);
	}
}
#endif

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// CxPrimitiveSetup::PolygonMode disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

void DumpShaderSpirv(const char* stage_name, uint64_t shader_hash,
                     const std::vector<uint32_t>& spirv) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	static std::atomic_int id = 0;
	const auto path = Config::GetShaderLogFolder() / fmt::format("{:04d}_new_shader_{}_{:016x}.spv",
	                                                             id++, stage_name, shader_hash);
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(spirv.data(), spirv.size() * sizeof(uint32_t));
}

void DumpShaderOriginal(const char* stage_name, uint64_t shader_hash,
                        std::span<const uint32_t> code) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	EXIT_IF(code.empty());
	static std::atomic_int id = 0;
	const auto path = Config::GetShaderLogFolder() / "original" /
	                  fmt::format("{:04d}_new_shader_{}_{:016x}.bin", id++, stage_name, shader_hash);
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(code.data(), code.size_bytes());
}

bool ValidateShaderSpirv(const char* label, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return true;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return true;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF_COLOR(Log::Color::BrightRed, "%s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s",
	           label, shader_hash, messages.c_str());
	LOGF("%s\n", text.c_str());
	return false;
}

} // namespace

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	std::size_t hash = 0;
	PipelineKeyHash::Mix(hash, key.rendering.color_count);
	for (uint32_t i = 0; i < key.rendering.color_count; i++) {
		PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.color_formats[i]));
	}
	PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.depth_format));
	PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.stencil_format));
	for (const auto id: key.vertex_shader_ids) {
		PipelineKeyHash::Mix(hash, id);
	}
	PipelineKeyHash::Mix(hash, key.ps_shader_id);
	PipelineKeyHash::Mix(hash, key.vertex_input.binding_count);
	for (uint32_t i = 0; i < key.vertex_input.binding_count; i++) {
		PipelineKeyHash::Mix(hash, key.vertex_input.bindings[i].stride);
		PipelineKeyHash::Mix(hash, key.vertex_input.bindings[i].instance);
	}
	PipelineKeyHash::Mix(hash, key.vertex_input.attribute_count);
	for (uint32_t i = 0; i < key.vertex_input.attribute_count; i++) {
		PipelineKeyHash::Mix(hash, key.vertex_input.attributes[i].offset);
		PipelineKeyHash::Mix(hash, key.vertex_input.attributes[i].binding);
	}
	PipelineKeyHash::Mix(hash, XXH3_64bits(&key.static_params, sizeof(key.static_params)));
#if defined(__APPLE__)
	PipelineKeyHash::Mix(hash, key.metal_flip_y ? 1u : 0u);
#endif
	return hash;
}

#if defined(__APPLE__)
namespace {

constexpr uint32_t kMslAbiCacheMagic   = 0x4c534d4bu; // "KMSL"
constexpr uint32_t kMslAbiCacheVersion = 1u;

struct MslAbiDiskHeader {
	uint32_t magic        = 0;
	uint32_t version      = 0;
	uint64_t payload_xxh3 = 0;
	uint32_t payload_size = 0;
	uint32_t reserved     = 0;
};
static_assert(sizeof(MslAbiDiskHeader) == 24);

std::filesystem::path ComputeMetalAbiCachePath(const std::filesystem::path& msl_cache_dir,
                                               std::span<const uint32_t>    spirv,
                                               const MetalAbiOptions&       opts) {
	if (msl_cache_dir.empty() || spirv.empty()) {
		return {};
	}
	struct PackedKey {
		uint32_t magic                                  = kMslAbiCacheMagic;
		uint32_t version                                = kMslAbiCacheVersion;
		uint32_t msl_major                              = 0;
		uint32_t eff_msl_minor                          = 0;
		uint8_t  use_argument_buffers                   = 0;
		uint8_t  flip_vert_y                            = 0;
		uint8_t  fixup_clipspace                        = 0;
		uint8_t  force_active_argument_buffer_resources = 0;
		uint32_t argument_buffer_slot                   = 0;
		uint32_t push_constant_slot                     = 0;
		uint32_t vertex_buffer_base_slot                = 0;
		uint64_t spirv_words                            = 0;
	};
	PackedKey key {};
	key.msl_major            = opts.msl_major;
	key.eff_msl_minor        = EffectiveMetalMslMinor(opts.msl_major, opts.msl_minor);
	key.use_argument_buffers = opts.use_argument_buffers ? 1u : 0u;
	key.flip_vert_y          = opts.flip_vert_y ? 1u : 0u;
	key.fixup_clipspace      = opts.fixup_clipspace ? 1u : 0u;
	key.force_active_argument_buffer_resources =
	    opts.force_active_argument_buffer_resources ? 1u : 0u;
	key.argument_buffer_slot    = opts.argument_buffer_slot;
	key.push_constant_slot      = opts.push_constant_slot;
	key.vertex_buffer_base_slot = opts.vertex_buffer_base_slot;
	key.spirv_words             = spirv.size();

	const uint64_t     seed = XXH3_64bits(&key, sizeof(key));
	const XXH128_hash_t h   = XXH3_128bits_withSeed(spirv.data(), spirv.size_bytes(), seed);
	return msl_cache_dir /
	       fmt::format("{:016x}_{:016x}_{}.mslabi", h.high64, h.low64, spirv.size());
}

void AppendPodBytes(std::vector<uint8_t>& out, const void* data, size_t size) {
	const auto* p = static_cast<const uint8_t*>(data);
	out.insert(out.end(), p, p + size);
}

template <typename T>
void AppendPod(std::vector<uint8_t>& out, const T& v) {
	AppendPodBytes(out, &v, sizeof(T));
}

void AppendString(std::vector<uint8_t>& out, std::string_view s) {
	const uint32_t len = static_cast<uint32_t>(s.size());
	AppendPod(out, len);
	if (len > 0) {
		AppendPodBytes(out, s.data(), len);
	}
}

template <typename T>
bool ReadPod(std::span<const uint8_t> bytes, size_t& pos, T& out) {
	if (sizeof(T) > bytes.size() - pos) {
		return false;
	}
	std::memcpy(&out, bytes.data() + pos, sizeof(T));
	pos += sizeof(T);
	return true;
}

bool ReadString(std::span<const uint8_t> bytes, size_t& pos, std::string& out) {
	uint32_t len = 0;
	if (!ReadPod(bytes, pos, len) || len > bytes.size() - pos) {
		return false;
	}
	out.assign(reinterpret_cast<const char*>(bytes.data() + pos), len);
	pos += len;
	return true;
}

bool TryLoadCachedMetalAbi(const std::filesystem::path& path, MetalAbiTranslatedShader& out) {
	if (path.empty()) {
		return false;
	}
	std::error_code ec;
	const auto      fsize = std::filesystem::file_size(path, ec);
	if (ec || fsize < sizeof(MslAbiDiskHeader) || fsize > 128ull * 1024ull * 1024ull) {
		return false;
	}
	std::ifstream file(path, std::ios::binary);
	if (!file.is_open()) {
		return false;
	}
	std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
	if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize))) {
		return false;
	}

	MslAbiDiskHeader hdr {};
	std::memcpy(&hdr, bytes.data(), sizeof(hdr));
	if (hdr.magic != kMslAbiCacheMagic || hdr.version != kMslAbiCacheVersion ||
	    hdr.payload_size != bytes.size() - sizeof(hdr)) {
		std::filesystem::remove(path, ec);
		return false;
	}
	const std::span<const uint8_t> payload(bytes.data() + sizeof(hdr), hdr.payload_size);
	if (XXH3_64bits(payload.data(), payload.size()) != hdr.payload_xxh3) {
		std::filesystem::remove(path, ec);
		return false;
	}

	size_t                   pos = 0;
	MetalAbiTranslatedShader parsed {};
	uint8_t                  stage_u8 = 0;
	uint8_t                  u_arg = 0, u_pc = 0, u_psb = 0, u_bsb = 0;
	if (!ReadPod(payload, pos, stage_u8) || !ReadString(payload, pos, parsed.entry_point) ||
	    !ReadString(payload, pos, parsed.msl_source) || !ReadPod(payload, pos, u_arg) ||
	    !ReadPod(payload, pos, u_pc) || !ReadPod(payload, pos, u_psb) ||
	    !ReadPod(payload, pos, u_bsb) ||
	    !ReadPod(payload, pos, parsed.argument_buffer_slot) ||
	    !ReadPod(payload, pos, parsed.push_constant_slot) ||
	    !ReadPod(payload, pos, parsed.buffer_size_arg_id) ||
	    !ReadPod(payload, pos, parsed.buffer_size_count) ||
	    !ReadPod(payload, pos, parsed.vertex_buffer_base_slot) ||
	    !ReadPod(payload, pos, parsed.workgroup_size) ||
	    !ReadPod(payload, pos, parsed.msl_major) || !ReadPod(payload, pos, parsed.msl_minor)) {
		std::filesystem::remove(path, ec);
		return false;
	}
	if (stage_u8 > static_cast<uint8_t>(MetalShaderStage::Task)) {
		std::filesystem::remove(path, ec);
		return false;
	}
	parsed.stage                       = static_cast<MetalShaderStage>(stage_u8);
	parsed.uses_argument_buffer        = (u_arg != 0);
	parsed.uses_push_constants         = (u_pc != 0);
	parsed.uses_physical_storage_buffer = (u_psb != 0);
	parsed.uses_buffer_size_buffer     = (u_bsb != 0);

	uint32_t binding_cnt = 0;
	if (!ReadPod(payload, pos, binding_cnt) || binding_cnt > 4096u) {
		std::filesystem::remove(path, ec);
		return false;
	}
	parsed.bindings.resize(binding_cnt);
	for (uint32_t i = 0; i < binding_cnt; ++i) {
		auto&   b       = parsed.bindings[i];
		uint8_t kind_u8 = 0, wr_u8 = 0, used_u8 = 0;
		if (!ReadPod(payload, pos, kind_u8) ||
		    kind_u8 > static_cast<uint8_t>(MetalBindingKind::PushConstant) ||
		    !ReadPod(payload, pos, b.descriptor_set) || !ReadPod(payload, pos, b.binding) ||
		    !ReadPod(payload, pos, b.msl_index) || !ReadPod(payload, pos, b.msl_sampler_index) ||
		    !ReadPod(payload, pos, b.count) || !ReadPod(payload, pos, wr_u8) ||
		    !ReadPod(payload, pos, used_u8) || !ReadString(payload, pos, b.name)) {
			std::filesystem::remove(path, ec);
			return false;
		}
		b.kind        = static_cast<MetalBindingKind>(kind_u8);
		b.is_writable = (wr_u8 != 0);
		b.is_used     = (used_u8 != 0);
	}

	uint32_t spec_cnt = 0;
	if (!ReadPod(payload, pos, spec_cnt) || spec_cnt > 4096u) {
		std::filesystem::remove(path, ec);
		return false;
	}
	parsed.spec_constants.resize(spec_cnt);
	for (uint32_t i = 0; i < spec_cnt; ++i) {
		auto&   sc     = parsed.spec_constants[i];
		uint8_t b_u8   = 0;
		if (!ReadPod(payload, pos, sc.constant_id) || !ReadPod(payload, pos, sc.default_u32) ||
		    !ReadPod(payload, pos, b_u8)) {
			std::filesystem::remove(path, ec);
			return false;
		}
		sc.is_bool = (b_u8 != 0);
	}

	if (pos != payload.size() || parsed.msl_source.empty()) {
		std::filesystem::remove(path, ec);
		return false;
	}
	parsed.ok = true;
	out       = std::move(parsed);
	return true;
}

void SaveCachedMetalAbiAtomic(const std::filesystem::path& path,
                              const MetalAbiTranslatedShader& shader) {
	if (path.empty() || !shader.ok || shader.msl_source.empty()) {
		return;
	}
	std::error_code ec;
	if (std::filesystem::exists(path, ec) &&
	    std::filesystem::file_size(path, ec) >= sizeof(MslAbiDiskHeader) && !ec) {
		return;
	}
	std::filesystem::create_directories(path.parent_path(), ec);

	std::vector<uint8_t> buf;
	buf.reserve(sizeof(MslAbiDiskHeader) + 256u + shader.msl_source.size());
	buf.resize(sizeof(MslAbiDiskHeader), 0u);

	const uint8_t stage_u8 = static_cast<uint8_t>(shader.stage);
	const uint8_t u_arg    = shader.uses_argument_buffer ? 1u : 0u;
	const uint8_t u_pc     = shader.uses_push_constants ? 1u : 0u;
	const uint8_t u_psb    = shader.uses_physical_storage_buffer ? 1u : 0u;
	const uint8_t u_bsb    = shader.uses_buffer_size_buffer ? 1u : 0u;
	AppendPod(buf, stage_u8);
	AppendString(buf, shader.entry_point);
	AppendString(buf, shader.msl_source);
	AppendPod(buf, u_arg);
	AppendPod(buf, u_pc);
	AppendPod(buf, u_psb);
	AppendPod(buf, u_bsb);
	AppendPod(buf, shader.argument_buffer_slot);
	AppendPod(buf, shader.push_constant_slot);
	AppendPod(buf, shader.buffer_size_arg_id);
	AppendPod(buf, shader.buffer_size_count);
	AppendPod(buf, shader.vertex_buffer_base_slot);
	AppendPod(buf, shader.workgroup_size);
	AppendPod(buf, shader.msl_major);
	AppendPod(buf, shader.msl_minor);

	const uint32_t binding_cnt = static_cast<uint32_t>(shader.bindings.size());
	AppendPod(buf, binding_cnt);
	for (const auto& b: shader.bindings) {
		const uint8_t kind_u8 = static_cast<uint8_t>(b.kind);
		const uint8_t wr_u8   = b.is_writable ? 1u : 0u;
		const uint8_t used_u8 = b.is_used ? 1u : 0u;
		AppendPod(buf, kind_u8);
		AppendPod(buf, b.descriptor_set);
		AppendPod(buf, b.binding);
		AppendPod(buf, b.msl_index);
		AppendPod(buf, b.msl_sampler_index);
		AppendPod(buf, b.count);
		AppendPod(buf, wr_u8);
		AppendPod(buf, used_u8);
		AppendString(buf, b.name);
	}

	const uint32_t spec_cnt = static_cast<uint32_t>(shader.spec_constants.size());
	AppendPod(buf, spec_cnt);
	for (const auto& sc: shader.spec_constants) {
		const uint8_t b_u8 = sc.is_bool ? 1u : 0u;
		AppendPod(buf, sc.constant_id);
		AppendPod(buf, sc.default_u32);
		AppendPod(buf, b_u8);
	}

	const size_t payload_sz = buf.size() - sizeof(MslAbiDiskHeader);
	if (payload_sz > std::numeric_limits<uint32_t>::max()) {
		return;
	}
	MslAbiDiskHeader hdr {};
	hdr.magic        = kMslAbiCacheMagic;
	hdr.version      = kMslAbiCacheVersion;
	hdr.payload_size = static_cast<uint32_t>(payload_sz);
	hdr.payload_xxh3 = XXH3_64bits(buf.data() + sizeof(MslAbiDiskHeader), payload_sz);
	std::memcpy(buf.data(), &hdr, sizeof(hdr));

	static std::atomic<uint64_t> g_tmp_seq {0};
	std::filesystem::path        tmp_path = path;
	tmp_path += fmt::format(".tmp.{}", g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
	bool wrote = false;
	{
		std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
		if (out.is_open()) {
			out.write(reinterpret_cast<const char*>(buf.data()),
			          static_cast<std::streamsize>(buf.size()));
			out.flush();
			wrote = out.good();
		}
	}
	if (wrote) {
		std::filesystem::rename(tmp_path, path, ec);
		if (ec) {
			std::filesystem::remove(tmp_path, ec);
		}
	} else {
		std::filesystem::remove(tmp_path, ec);
	}
}

} // namespace

PipelineCache::Pipeline::~Pipeline() = default;

MetalAbiTranslatedShader TranslateMetalAbiVariant(std::span<const uint32_t> spirv,
                                                  bool flip_vert_y, bool fixup_clipspace,
                                                  uint64_t shader_id,
                                                  const std::filesystem::path& msl_cache_dir) {
	MetalAbiOptions opts {};
	opts.msl_major            = 3;
	opts.msl_minor            = 2;
	opts.use_argument_buffers = true;
	opts.flip_vert_y          = flip_vert_y;
	opts.fixup_clipspace      = fixup_clipspace;
	const auto cache_path     = ComputeMetalAbiCachePath(msl_cache_dir, spirv, opts);
	if (!cache_path.empty()) {
		MetalAbiTranslatedShader cached;
		if (TryLoadCachedMetalAbi(cache_path, cached)) {
			return cached;
		}
	}
	const auto t_trans0       = std::chrono::steady_clock::now();
	auto translated           = TranslateSpirvToMslWithAbi(spirv, opts);
	const auto trans_ms       = std::chrono::duration_cast<std::chrono::milliseconds>(
	                          std::chrono::steady_clock::now() - t_trans0)
	                          .count();
	if (trans_ms >= 200) {
		LOGF("MetalTranslateAbiSlow: id=%" PRIu64 " spv_words=%zu msl_kb=%zu ms=%" PRId64 "\n",
		     shader_id, spirv.size(), translated.msl_source.size() / 1024u,
		     static_cast<int64_t>(trans_ms));
	}
	if (!translated.ok) {
		EXIT("Metal SPIRV-Cross translation failed (shader id=%" PRIu64 "): %s\n", shader_id,
		     translated.error.c_str());
	}
	if (!cache_path.empty()) {
		SaveCachedMetalAbiAtomic(cache_path, translated);
	}
	return translated;
}

const MetalAbiTranslatedShader& GetOrTranslateMetalShader(const ShaderProgram& program,
                                                          bool flip_vert_y, bool fixup_clipspace) {
	EXIT_IF(program.metal_data == nullptr || program.metal_data->spirv.empty());
	const size_t idx =
	    (flip_vert_y ? 1u : 0u) | (fixup_clipspace ? 2u : 0u);
	std::lock_guard<std::mutex> lock(program.metal_data->mutex);
	auto& slot = program.metal_data->variants[idx];
	if (!slot.has_value()) {
		slot = TranslateMetalAbiVariant(program.metal_data->spirv, flip_vert_y, fixup_clipspace,
		                                program.id, program.metal_data->msl_cache_dir);
	}
	return *slot;
}

bool HasTranslatedMetalShaderVariant(const ShaderProgram& program, bool flip_vert_y,
                                     bool fixup_clipspace) {
	if (program.metal_data == nullptr) {
		return false;
	}
	const size_t idx =
	    (flip_vert_y ? 1u : 0u) | (fixup_clipspace ? 2u : 0u);
	std::lock_guard<std::mutex> lock(program.metal_data->mutex);
	return program.metal_data->variants[idx].has_value();
}
#endif

struct PipelineCache::ProgramCache {
	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		uint32_t              code_size       = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	struct Permutation {
		std::vector<uint32_t>                       function_code;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		ShaderRecompiler::IR::CompiledShaderInfo     program;
		ShaderProgram                                handle;
	};

	struct SourceEntry {
		SourceEntry(ShaderRecompiler::IR::ResourcePlan plan,
		            std::unique_ptr<ShaderRecompiler::ShaderSource> call_source)
		    : call_source(std::move(call_source)), resource_plan(std::move(plan)) {
			permutations.reserve(8);
		}

		std::span<const uint32_t> FunctionCode() const {
			return call_source
			    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
			    : std::span<const uint32_t>{};
		}

		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
			const auto revision = call_source->revision;
			ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
			resource_plan.source_reads = call_source->reads;
			return revision != call_source->revision;
		}

		template <bool HasCalls>
		Permutation* FindPermutation(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                             uint32_t push_data_cursor) {
			EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
			    resource_plan, runtime, resources, specialization));
			for (auto& candidate: permutations) {
				const auto& layout = candidate.program.bindings;
				if (layout.push_data_start_dword != ShaderRecompiler::IR::PushData::StartFor(
				        push_data_cursor, layout.ShaderDataDwords()) ||
				    candidate.specialization != specialization) {
					continue;
				}
				if constexpr (HasCalls) {
					if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
				}
				return &candidate;
			}
			return nullptr;
		}

		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan           resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<Permutation>                    permutations;
	};

	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const {
			std::size_t hash = static_cast<std::size_t>(key.stage);
			PipelineKeyHash::Mix(hash, static_cast<std::size_t>(key.hash));
			if constexpr (sizeof(std::size_t) < sizeof(uint64_t)) {
				PipelineKeyHash::Mix(hash, static_cast<std::size_t>(key.hash >> 32u));
			}
			PipelineKeyHash::Mix(hash, key.user_data_count);
			PipelineKeyHash::Mix(hash, key.code_size);
			PipelineKeyHash::Mix(hash, key.static_state.size());
			// Bucket same-shape static variants by source. ProgramKey equality performs the one
			// exact state comparison needed on a stable hit without hashing the full state first.
			return hash;
		}
	};

	static constexpr std::size_t MaxStaticKeyWords = 32 + ShaderVertexInputInfo::RES_MAX * 6;

	Permutation CompilePermutation(const char*                                  stage_name,
	                               const ShaderRecompiler::CompileOptions&      options,
	                               ShaderRecompiler::TranslateResult            translated,
	                               ShaderRecompiler::IR::ResourceSpecialization specialization,
	                               uint32_t push_data_start_dword,
	                               std::span<const uint32_t> function_code,
	                               [[maybe_unused]] std::span<const uint32_t> primary_code) {
		auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
		                                               specialization, push_data_start_dword);
		if (!ValidateShaderSpirv(options.dump_label, options.shader_hash, result.spirv,
		                         options.maintenance8_enabled)) {
			DumpShaderSpirv(stage_name, options.shader_hash, result.spirv);
			EXIT("%s failed hash=0x%016" PRIx64 ": SPIR-V validation failed\n", options.dump_label,
			     options.shader_hash);
		}
		DumpShaderSpirv(stage_name, options.shader_hash, result.spirv);

#if defined(__APPLE__)
		if (graphics.use_metal) {
			auto data           = std::make_shared<MetalShaderVariants>();
			data->spirv         = std::move(result.spirv);
			data->msl_cache_dir = msl_cache_dir;
			ShaderProgram prog {.id = ++next_shader_id, .module = nullptr, .metal_data = data};
			data->flat_alias_locations_mask = CollectMetalFlatAliasLocationMask(data->spirv);
			if (ShaderDiag::ComputeCaptureEnabled() && options.stage == ShaderType::Compute) {
				const auto& translated_msl = GetOrTranslateMetalShader(prog, false, false);
				ShaderDiag::CompiledShaderCaptureArtifact artifact;
				artifact.shader_id                 = prog.id;
				artifact.shader_hash               = options.shader_hash;
				artifact.wave_size                 = result.program.wave_size;
				artifact.host_subgroup_size        = options.input_info.compute != nullptr
				                                         ? options.input_info.compute->host_subgroup_size
				                                         : 32u;
				artifact.lds_size_dwords           = options.input_info.compute != nullptr
				                                         ? options.input_info.compute->lds_size_dwords
				                                         : 0u;
				artifact.scratch_size_dwords       = result.program.scratch_dwords;
				artifact.user_data_base            = result.program.user_data_base;
				artifact.emulate_int64_atomics     = options.emulate_int64_atomics;
				artifact.scalar_graphics_subgroups = options.scalar_graphics_subgroups;
				artifact.code.reserve(primary_code.size() + function_code.size());
				artifact.code.insert(artifact.code.end(), primary_code.begin(), primary_code.end());
				artifact.code.insert(artifact.code.end(), function_code.begin(), function_code.end());
				artifact.back_code.assign(options.back_code.begin(), options.back_code.end());
				artifact.spirv                = data->spirv;
				artifact.msl_source           = translated_msl.msl_source;
				artifact.msl_entry_point      = translated_msl.entry_point;
				artifact.argument_buffer_slot = translated_msl.argument_buffer_slot;
				artifact.push_constant_slot   = translated_msl.push_constant_slot;
				artifact.buffer_size_arg_id   = translated_msl.buffer_size_arg_id;
				artifact.buffer_size_count    = translated_msl.buffer_size_count;
				ShaderDiag::RegisterCompiledComputeArtifact(std::move(artifact));
			}
			return {
			    .function_code  = {function_code.begin(), function_code.end()},
			    .specialization = std::move(specialization),
			    .program        = std::move(result.program).TakeCompiledInfo(),
			    .handle         = std::move(prog),
			};
		}
#endif
		const auto module = CompileSPV(result.spirv, graphics.device);
		EXIT_IF(module == nullptr);
		return {
		    .function_code  = {function_code.begin(), function_code.end()},
		    .specialization = std::move(specialization),
		    .program        = std::move(result.program).TakeCompiledInfo(),
		    .handle         = {.id = ++next_shader_id, .module = module},
		};
	}

	template <typename InputInfo>
	ShaderProgram Get(const ShaderParams& params, InputInfo& input_info,
	                  uint32_t& push_data_cursor) {
		ShaderType stage;
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			stage = input_info.logical_stage;
		} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			stage = ShaderType::Pixel;
		} else {
			static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
			stage = ShaderType::Compute;
		}

		const auto user_data = std::span(params.user_data).first(params.user_data_count);
		lookup_key.stage           = stage;
		lookup_key.hash            = params.hash;
		lookup_key.user_data_count = params.user_data_count;
		lookup_key.code_size       = static_cast<uint32_t>(params.code.size());
		BuildStageStaticKey(input_info, lookup_key.static_state);
		auto                                         entry = programs.find(lookup_key);
		ShaderRecompiler::IR::SrtRuntime             runtime {
		    .user_data                  = user_data,
		    .shader_base                = params.Base(),
		    .read_specialization_memory = ReadShaderGuestMemory,
		};
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			runtime.workgroup_counts = input_info.workgroup_counts;
			runtime.indirect_args_address = input_info.indirect_args_address;
		}
		bool source_changed = false;
		if (entry != programs.end()) {
			auto& cached = entry->second;
			Permutation* permutation = nullptr;
			if (cached.call_source) {
				source_changed = cached.RefreshCallSource(runtime);
				if (!source_changed) permutation = cached.FindPermutation<true>(runtime, push_data_cursor);
			} else {
				permutation = cached.FindPermutation<false>(runtime, push_data_cursor);
			}
			if (permutation != nullptr) {
				input_info.stage = {.program = &permutation->program, .resources = &entry->second.resources};
				permutation->program.bindings.AdvancePushData(push_data_cursor);
				return permutation->handle;
			}
		}

		ShaderStageInputInfo stage_input {};
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			stage_input.vertex = &input_info;
		} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			stage_input.pixel = &input_info;
		} else {
			stage_input.compute = &input_info;
		}
		const char* label = nullptr;
		const char* stage_name = nullptr;
		switch (stage) {
			case ShaderType::Vertex: label = "ShaderRecompiler VS"; stage_name = "vs"; break;
			case ShaderType::Mesh: label = "ShaderRecompiler MS"; stage_name = "ms"; break;
			case ShaderType::Local: label = "ShaderRecompiler LS"; stage_name = "ls"; break;
			case ShaderType::TessellationControl: label = "ShaderRecompiler HS"; stage_name = "hs"; break;
			case ShaderType::TessellationEvaluation: label = "ShaderRecompiler DS"; stage_name = "ds"; break;
			case ShaderType::Pixel: label = "ShaderRecompiler PS"; stage_name = "ps"; break;
			case ShaderType::Compute: label = "ShaderRecompiler CS"; stage_name = "cs"; break;
			default: EXIT("invalid pipeline shader stage\n");
		}
		ShaderRecompiler::CompileOptions options;
		options.stage                = stage;
		options.maintenance8_enabled = graphics.maintenance8_enabled;
#if defined(__APPLE__)
		options.split_per_vertex_inputs = graphics.use_metal;
		options.scalar_graphics_subgroups = graphics.use_metal;
		options.emulate_int64_atomics = graphics.use_metal;
#endif
		options.shader_hash          = params.hash;
		options.user_data   = user_data;
		options.back_code      = params.back_code;
		options.dump_ir     = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
		options.early_dump  = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
		options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
		options.dump_label  = label;
		options.input_info  = stage_input;

		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			options.user_data_base = 8;
			options.wave_size = input_info.wave_size;
			if (stage == ShaderType::Mesh || stage == ShaderType::TessellationControl) {
				options.user_data_base = 0;
				options.wave_size = stage == ShaderType::Mesh ? input_info.mesh.wave_size : 64u;
			}
		} else {
			options.wave_size = input_info.wave_size;
		}
		DumpShaderOriginal(stage_name, options.shader_hash, params.code);
		ShaderRecompiler::ShaderSource source;
		if (entry == programs.end()) source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		auto* current = entry == programs.end() ? &source : entry->second.call_source.get();
		ShaderRecompiler::TranslateResult translated;
		if (current != nullptr) {
			if (!current->calls.empty()) {
				if (entry == programs.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
				translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
				translated.program.source_reads = current->reads;
			} else {
				translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
			}
		} else {
			translated = ShaderRecompiler::TranslateProgram(params.code, options);
		}
		if (entry == programs.end()) {
			auto retained = !source.calls.empty() ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source)) : nullptr;
			entry = programs.try_emplace(lookup_key,
			    ShaderRecompiler::IR::ExtractResourcePlan(translated.program), std::move(retained)).first;
			EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
			    entry->second.resource_plan, runtime, entry->second.resources,
			    entry->second.specialization));
		} else if (source_changed) {
			entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
			if (const auto* permutation = entry->second.FindPermutation<true>(runtime, push_data_cursor)) {
				input_info.stage = {.program = &permutation->program, .resources = &entry->second.resources};
				permutation->program.bindings.AdvancePushData(push_data_cursor);
				return permutation->handle;
			}
		}
		entry->second.permutations.push_back(CompilePermutation(
		    stage_name, options, std::move(translated), entry->second.specialization, push_data_cursor,
		    entry->second.FunctionCode(), params.code));
		g_shader_permutations.fetch_add(1, std::memory_order_relaxed);
		const auto& permutation = entry->second.permutations.back();
		input_info.stage = {.program = &permutation.program, .resources = &entry->second.resources};
		permutation.program.bindings.AdvancePushData(push_data_cursor);

		std::array<size_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> counts {};
		for (const auto& [key, source]: programs) {
			counts[static_cast<size_t>(key.stage)] += source.permutations.size();
		}
		// Guest geometry shaders are compiled through the host mesh stage.
		std::printf("Shaders: VS %zu | PS %zu | CS %zu | GS %zu | LS %zu | HS %zu | TES %zu\n",
		            counts[static_cast<size_t>(ShaderType::Vertex)],
		            counts[static_cast<size_t>(ShaderType::Pixel)],
		            counts[static_cast<size_t>(ShaderType::Compute)],
		            counts[static_cast<size_t>(ShaderType::Mesh)],
		            counts[static_cast<size_t>(ShaderType::Local)],
		            counts[static_cast<size_t>(ShaderType::TessellationControl)],
		            counts[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
		return permutation.handle;
	}

	explicit ProgramCache(GraphicContext& graphics): graphics(graphics) {
		lookup_key.static_state.reserve(MaxStaticKeyWords);
	}
	~ProgramCache() {
#if defined(__APPLE__)
		if (graphics.use_metal) {
			programs.clear();
			return;
		}
#endif
		for (const auto& [key, entry]: programs) {
			(void)key;
			for (const auto& permutation: entry.permutations) {
				graphics.device.destroyShaderModule(permutation.handle.module, nullptr);
			}
		}
	}

	std::unordered_map<ProgramKey, SourceEntry, ProgramKeyHash> programs;
	ProgramKey                                                  lookup_key;
	GraphicContext&                                             graphics;
#if defined(__APPLE__)
	std::filesystem::path                                       msl_cache_dir;
#endif
	uint64_t                                                    next_shader_id = 0;
};

PipelineCache::PipelineCache(GraphicContext& graphics)
    : m_graphics(graphics), m_program_cache(std::make_unique<ProgramCache>(graphics)),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval)
#if defined(__APPLE__)
      , m_next_metal_cache_save(std::chrono::steady_clock::now() + MetalCacheSaveInterval)
#endif
{
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
}

PipelineCache::~PipelineCache() {
	Save();
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		m_graphics_pipelines.clear();
		m_compute_pipelines.clear();
		m_metal_binary_archive.reset();
		return;
	}
#endif
	auto destroy = [this](const auto& pipelines) {
		for (const auto& [key, pipeline]: pipelines) {
			(void)key;
			m_graphics.device.destroyPipeline(pipeline->pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline->pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline->descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	if (m_driver_cache != nullptr) {
		m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
	}
}

void PipelineCache::InitializeDriverCache() {
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		const auto title_id = PipelineCacheTitleId();
		if (title_id.empty() || m_graphics.metal_device == nullptr) {
			return;
		}
		m_driver_cache_path =
		    std::filesystem::path("_PipelineCache") / (title_id + ".metal_archive");
		m_metal_meta_path =
		    std::filesystem::path("_PipelineCache") / (title_id + ".metal_archive.meta");
		const auto path = Common::PathToString(m_driver_cache_path);
		const auto sig  = MetalDeviceArchiveSignature(m_graphics.metal_device);

		bool       valid_existing = false;
		const bool has_archives   = MetalPipelineBinaryArchive::HasOnDiskArchives(path.c_str());
		if (has_archives && Common::File::IsFileExisting(m_metal_meta_path)) {
			Common::File meta_file(m_metal_meta_path, Common::File::Mode::Read);
			const auto   meta_size = meta_file.IsInvalid() ? 0 : meta_file.Size();
			if (meta_size == sig.size() && meta_size > 0 && meta_size <= 4096) {
				std::string cached_sig(meta_size, '\0');
				uint32_t    read_bytes = 0;
				meta_file.Read(cached_sig.data(), static_cast<uint32_t>(cached_sig.size()),
				               &read_bytes);
				valid_existing = (read_bytes == cached_sig.size() && cached_sig == sig);
			}
			meta_file.Close();
		}

		std::string load_err;
		if (valid_existing) {
			PipelineCacheLog("Metal binary archive: loading {}", path);
			m_metal_binary_archive = MetalPipelineBinaryArchive::OpenOrCreate(
			    m_graphics.metal_device, path.c_str(), &load_err);
		} else {
			if (has_archives) {
				PipelineCacheLog("Metal binary archive: invalidating {} (signature mismatch)",
				                 path);
				MetalPipelineBinaryArchive::RemoveOnDiskArchives(path.c_str());
			} else {
				PipelineCacheLog("Metal binary archive: initializing {}", path);
			}
			m_metal_binary_archive =
			    MetalPipelineBinaryArchive::OpenOrCreate(m_graphics.metal_device, nullptr, &load_err);
		}
		if (m_metal_binary_archive == nullptr) {
			PipelineCacheLog("Metal binary archive: disabled ({})", load_err);
		} else {
			const auto air_dir = path + ".air";
			m_metal_binary_archive->SetAirCacheDirectory(air_dir.c_str());
			m_metal_msl_cache_dir = path + ".msl";
			std::error_code msl_ec;
			std::filesystem::create_directories(m_metal_msl_cache_dir, msl_ec);
			for (const auto& entry:
			     std::filesystem::directory_iterator(m_metal_msl_cache_dir, msl_ec)) {
				if (msl_ec) {
					break;
				}
				std::error_code item_ec;
				const auto      fname = entry.path().filename().string();
				if (entry.is_regular_file(item_ec) && fname.find(".tmp.") != std::string::npos) {
					std::filesystem::remove(entry.path(), item_ec);
				}
			}
			m_program_cache->msl_cache_dir = m_metal_msl_cache_dir;
			m_metal_saved_add_count        = 0;
			m_next_metal_cache_save = std::chrono::steady_clock::now() + MetalCacheSaveInterval;
		}
		return;
	}
#endif
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {} bytes from {}", initial_data.size(),
		                 path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
#if defined(__APPLE__)
	if (m_metal_binary_archive != nullptr) {
		const uint64_t added     = m_metal_binary_archive->AddedCount();
		const bool     flush_now = m_metal_binary_archive->ConsumeFlushRequest();
		if (added > m_metal_saved_add_count) {
			m_driver_cache_dirty = true;
			const auto now       = std::chrono::steady_clock::now();
			if (flush_now || (added - m_metal_saved_add_count) >= MetalCacheCheckpointAdds ||
			    now >= m_next_metal_cache_save) {
				m_next_metal_cache_save = now + MetalCacheSaveInterval;
				if (!Common::File::IsFileExisting(m_metal_meta_path)) {
					WriteMetalArchiveMeta(m_metal_meta_path, m_graphics.metal_device);
				}
				const auto path = Common::PathToString(m_driver_cache_path);
				m_metal_binary_archive->RequestShardSaveAsync(path.c_str());
				m_metal_saved_add_count = added;
			}
		}
		return;
	}
#endif
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (std::chrono::steady_clock::now() >= m_next_driver_cache_save) {
		Save();
	}
}

void PipelineCache::Save() {
#if defined(__APPLE__)
	if (m_metal_binary_archive != nullptr) {
		m_next_metal_cache_save = std::chrono::steady_clock::now() + MetalCacheSaveInterval;
		const auto  path        = Common::PathToString(m_driver_cache_path);
		uint64_t    saved_adds  = 0;
		std::string err;
		if (!m_metal_binary_archive->SavePendingDeltaAtomic(path.c_str(), &saved_adds, &err)) {
			PipelineCacheLog("Metal binary archive: save failed ({})", err);
			return;
		}
		if (saved_adds > 0 ||
		    (m_driver_cache_dirty && !Common::File::IsFileExisting(m_metal_meta_path))) {
			WriteMetalArchiveMeta(m_metal_meta_path, m_graphics.metal_device);
		}
		m_metal_saved_add_count = m_metal_binary_archive->AddedCount();
		m_driver_cache_dirty    = false;
		if (saved_adds > 0) {
			PipelineCacheLog("Metal binary archive: saved delta (+{} pipelines, total +{}) to {}",
			                 saved_adds, m_metal_saved_add_count, path);
		}
		return;
	}
#endif
	if (m_driver_cache == nullptr || !m_driver_cache_dirty) {
		return;
	}
	m_next_driver_cache_save = std::chrono::steady_clock::now() + DriverCacheSaveInterval;

	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {} bytes)",
		                 vk::to_string(result), size);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {} bytes to {}", payload.size(),
	                 Common::PathToString(m_driver_cache_path));
	m_driver_cache_dirty = false;
}

PipelineCache::GraphicsPrograms PipelineCache::GetGraphicsPrograms(
    const HW::VertexShaderInfo& vertex_regs, const HW::PixelShaderInfo& pixel_regs,
    const HW::ShaderRegisters& sh, const HW::Context& context, const HW::UserConfig& user_config,
    std::span<const Prospero::ColorComponentMapping, 8> target_export_mapping, bool pixel_active,
    std::array<ShaderVertexInputInfo, 3>& vertex_info, ShaderPixelInputInfo& pixel_info) {
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	const bool object_primitive_id = context.HasObjectPrimitiveIdOutput();
	if (object_primitive_id) {
		// CxObjectIdMode: register source plus a 32-bit pipelined primitive-ID addition.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || mesh_active || tess_active ||
		                     !pixel_active || (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     user_config.GetPrimType() != Prospero::PrimitiveType::kTriList);
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			EXIT("mesh shader exceeds host limits: threads=%u vertices=%u primitives=%u LDS=%u\n",
			     host_threads, mesh.max_vertices, mesh.max_primitives, mesh.lds_size_dwords);
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.IsValid()) {
				switch (Prospero::SampledTextureNumericClass(format.buffer_format)) {
					case Prospero::TextureNumericClass::Uint:
						pixel_info.target_uint_mask |= static_cast<uint8_t>(1u << export_index);
						break;
					case Prospero::TextureNumericClass::Sint:
						pixel_info.target_sint_mask |= static_cast<uint8_t>(1u << export_index);
						break;
					default: break;
				}
			}
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           pixel_info.target_output_mode[0] != 8 &&
		           ((pixel_info.target_uint_mask | pixel_info.target_sint_mask) & 1u) == 0u &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	if (context.GetClipControl().clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = vertex_info[tess_active ? 2u : 0u].clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	}
	uint32_t push_data_cursor = ShaderRecompiler::IR::PushData::GraphicsDrawDwords(
	    mesh_active, object_primitive_id);
	GraphicsPrograms  result;
	if (pixel_active) {
		result.pixel = m_program_cache->Get(pixel_params, pixel_info, push_data_cursor);
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		result.vertex[i] = m_program_cache->Get(vertex_params[i], vertex_info[i], push_data_cursor);
	}
	return result;
}

ShaderProgram PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                               const HW::ShaderRegisters&   sh,
                                               ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, sh, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	uint32_t          push_data_cursor = 0;
	return m_program_cache->Get(params, input_info, push_data_cursor);
}

bool PipelineStaticParameters::operator==(const PipelineStaticParameters& other) const noexcept {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(
    std::span<const RenderColorInfo> colors, const RenderDepthInfo& depth,
    std::span<const ShaderVertexInputInfo> vertex_info, CommandBuffer& command,
    const ShaderPixelInputInfo* ps_input_info, vk::PrimitiveTopology topology,
    bool primitive_restart_enable, const GraphicsPrograms& programs) {
	const auto& vs_input_info  = vertex_info.front();
	const auto& vertex_program = programs.vertex[0];
	const auto& pixel_program  = programs.pixel;
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	EXIT_IF(colors.size() > RENDER_COLOR_ATTACHMENTS_MAX);
	EXIT_IF(!vertex_program);
	const bool ps_active = ps_input_info != nullptr;
	EXIT_IF(ps_active && !pixel_program);
	const auto color_count = static_cast<uint32_t>(colors.size());

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	const auto vs_id = vertex_program.id;
	const auto ps_id = ps_active ? pixel_program.id : 0;

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < programs.vertex.size(); i++) {
		key.vertex_shader_ids[i] = programs.vertex[i].id;
	}
	key.ps_shader_id            = ps_id;
	auto& static_params         = key.static_params;
	auto& rendering             = key.rendering;
	rendering.color_count       = 0;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_input_info != nullptr) {
			alpha_source = ps_input_info->alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = ImageViewOps::DepthAspectMask(depth.desc.view_info.format);
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	if (ps_active && depth.depth_test_enable && ps_input_info->ps_execute_on_noop) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 16) {
			LOGF("Pipeline: temporary: accepting EXEC_ON_NOOP with depth test enabled\n");
		}
	}

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = topology;
	static_params.primitive_restart_enable = primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info->ps_sample_shading;
	if (static_params.sample_shading_enable && !m_graphics.sample_rate_shading_enabled) {
		EXIT("Pipeline: sample-rate shading is required but unsupported by the host\n");
	}
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.cull_back  = !rect_list && mc.cull_back;
	static_params.cull_front = !rect_list && mc.cull_front;
	static_params.face       = mc.face;
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, static_params.cull_front, static_params.cull_back);

	if (vs_input_info.stage.program->stage != ShaderType::Mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			};
		}
	}

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		key.metal_flip_y =
		    clip_control.clip_disable || ctx.GetScreenViewport().viewports[0].yscale > 0.0f;
	}
#endif
	if (auto iter = m_graphics_pipelines.find(key); iter != m_graphics_pipelines.end()) {
		return *iter->second;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(*ps_input_info);
		}
		LOGF("PipelineTrace: shader modules VS=%" PRIu64 " module=%p PS=%" PRIu64 " module=%p\n",
		     vs_id, static_cast<void*>(vertex_program.module), ps_id,
		     static_cast<void*>(pixel_program.module));
	}

	auto cached = std::make_unique<Pipeline>();
#if defined(__APPLE__)
	cached->metal_flip_vert_y = key.metal_flip_y;
#endif
	LogPipelineTrace("CreatePipelineInternal begin", vs_id, ps_id);
	CreatePipelineInternal(m_graphics, *cached, rendering, key.vertex_input, vertex_info,
	                       ps_input_info, programs, static_params, m_driver_cache
#if defined(__APPLE__)
	                       , m_metal_binary_archive.get()
#endif
	);
	LogPipelineTrace("CreatePipelineInternal done", vs_id, ps_id);

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		EXIT_NOT_IMPLEMENTED(cached->metal_render == nullptr);
	} else {
		EXIT_NOT_IMPLEMENTED(cached->pipeline == nullptr);
		EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);
	}
#else
	EXIT_NOT_IMPLEMENTED(cached->pipeline == nullptr);
	EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);
#endif

	auto [iter, inserted] = m_graphics_pipelines.emplace(std::move(key), std::move(cached));
	EXIT_IF(!inserted);
	CheckpointDriverCache();

	return *iter->second;
}

PipelineCache::Pipeline&
PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info,
                                  const ShaderProgram&          compute_program) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	EXIT_IF(!compute_program);

	if (auto iter = m_compute_pipelines.find(compute_program.id);
	    iter != m_compute_pipelines.end()) {
		return *iter->second;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	auto cached = std::make_unique<Pipeline>();
	CreatePipelineInternal(m_graphics, *cached, input_info, compute_program, m_driver_cache
#if defined(__APPLE__)
	                       , m_metal_binary_archive.get()
#endif
	);

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		EXIT_NOT_IMPLEMENTED(cached->metal_compute == nullptr);
	} else {
		EXIT_NOT_IMPLEMENTED(cached->pipeline == nullptr);
		EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);
	}
#else
	EXIT_NOT_IMPLEMENTED(cached->pipeline == nullptr);
	EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);
#endif

	auto [iter, inserted] = m_compute_pipelines.emplace(compute_program.id, std::move(cached));
	EXIT_IF(!inserted);
	CheckpointDriverCache();

	return *iter->second;
}

void PipelineCache::PrewarmComputePipelines(std::span<const PrewarmComputeRequest> requests) {
#if defined(__APPLE__)
	if (!m_graphics.use_metal || requests.size() < 2) {
		return;
	}
	struct PendingJob {
		ShaderProgram             program;
		ShaderComputeInputInfo    input_info;
		std::unique_ptr<Pipeline> pipeline;
	};
	std::vector<PendingJob> jobs;
	jobs.reserve(requests.size());
	for (const auto& req: requests) {
		if (req.cs_regs == nullptr || req.sh_regs == nullptr ||
		    req.cs_regs->cs_regs.data_addr == 0) {
			continue;
		}
		uint32_t probe = 0;
		if (!Libs::LibKernel::Memory::TryReadBufferBacking(req.cs_regs->cs_regs.data_addr, &probe,
		                                                   sizeof(probe))) {
			continue;
		}
		auto       input_info = req.input_info;
		const auto prog       = GetComputeProgram(*req.cs_regs, *req.sh_regs, input_info);
		input_info.stage      = {};
		if (!prog || m_compute_pipelines.contains(prog.id)) {
			continue;
		}
		const bool duplicate = std::ranges::any_of(
		    jobs, [&](const PendingJob& j) { return j.program.id == prog.id; });
		if (duplicate) {
			continue;
		}
		jobs.push_back({prog, input_info, std::make_unique<Pipeline>()});
	}
	if (jobs.size() < 2) {
		return;
	}

	const auto                t0           = std::chrono::steady_clock::now();
	std::atomic<size_t>       next_idx {0};
	const size_t              hw_threads =
	    std::max<size_t>(6u, std::min<size_t>(std::thread::hardware_concurrency(), 8u));
	const size_t              worker_count = std::min<size_t>(jobs.size(), hw_threads);
	std::mutex                flush_meta_mutex;
	std::vector<std::thread>  workers;
	workers.reserve(worker_count);
	for (size_t w = 0; w < worker_count; ++w) {
		workers.emplace_back([&] {
			for (;;) {
				const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
				if (idx >= jobs.size()) {
					break;
				}
				auto& job = jobs[idx];
				CreatePipelineInternal(m_graphics, *job.pipeline, job.input_info, job.program,
				                       m_driver_cache, m_metal_binary_archive.get());
				if (m_metal_binary_archive != nullptr && !m_driver_cache_path.empty() &&
				    m_metal_binary_archive->ConsumeFlushRequest()) {
					{
						std::lock_guard<std::mutex> meta_lock(flush_meta_mutex);
						if (!Common::File::IsFileExisting(m_metal_meta_path)) {
							WriteMetalArchiveMeta(m_metal_meta_path, m_graphics.metal_device);
						}
					}
					const auto path = Common::PathToString(m_driver_cache_path);
					m_metal_binary_archive->RequestShardSaveAsync(path.c_str());
				}
			}
		});
	}
	for (auto& t: workers) {
		t.join();
	}
	for (auto& job: jobs) {
		if (job.pipeline != nullptr && job.pipeline->metal_compute != nullptr) {
			m_compute_pipelines.emplace(job.program.id, std::move(job.pipeline));
		}
	}
	CheckpointDriverCache();
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                    std::chrono::steady_clock::now() - t0)
	                    .count();
	if (ms >= 250) {
		LOGF("PrewarmCS: parallel compiled %zu compute pipelines (%zu workers) in %" PRId64 " ms\n",
		     jobs.size(), worker_count, static_cast<int64_t>(ms));
	}
#else
	static_cast<void>(requests);
#endif
}
} // namespace Libs::Graphics
