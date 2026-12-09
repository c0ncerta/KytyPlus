#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_COMPUTE_CAPTURE_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_COMPUTE_CAPTURE_H_

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::ShaderDiag {

constexpr uint32_t kCaptureMagic   = 0x4B435344u; // 'KCSD'
constexpr uint32_t kCaptureVersion = 1u;

struct CapturedBufferDesc {
	uint32_t                source_index     = 0;
	uint32_t                descriptor_index = 0;
	bool                    written          = false;
	std::array<uint32_t, 4> raw_vsharp {};
	uint64_t                guest_address     = 0;
	uint64_t                guest_size        = 0;
	uint64_t                view_offset       = 0;
	uint64_t                view_range        = 0;
	uint32_t                align_adj         = 0;
	uint32_t                metal_buffer_size = 0;
	uint64_t                pre_mtl_offset    = UINT64_MAX;
	uint64_t                pre_mtl_size      = 0;
	uint64_t                pre_guest_offset  = UINT64_MAX;
	uint64_t                pre_guest_size    = 0;
	uint64_t                post_mtl_offset   = UINT64_MAX;
	uint64_t                post_mtl_size     = 0;
};

struct CapturedGuestPage {
	uint64_t guest_address = 0;
	uint64_t size          = 0;
	uint64_t blob_offset   = UINT64_MAX;
};

struct CapturedComputeDispatch {
	uint32_t magic                      = kCaptureMagic;
	uint32_t version                    = kCaptureVersion;
	uint64_t seq                        = 0;
	uint64_t tick                       = 0;
	uint64_t shader_id                  = 0;
	uint64_t shader_hash                = 0;
	uint32_t wave_size                  = 64;
	uint32_t host_subgroup_size         = 32;
	uint32_t group_count[3]             = {1, 1, 1};
	uint32_t local_size[3]              = {1, 1, 1};
	uint32_t dispatch_threads_num[3]    = {0, 0, 0};
	uint32_t mode                       = 0;
	bool     use_thread_dimensions      = false;
	uint32_t lds_size_dwords            = 0;
	uint32_t scratch_size_dwords        = 0;
	uint32_t user_data_base             = 0;
	bool     emulate_int64_atomics      = false;
	bool     scalar_graphics_subgroups  = false;

	std::vector<uint32_t> code;
	std::vector<uint32_t> back_code;
	std::vector<uint32_t> user_data;
	std::vector<uint32_t> push_data;
	std::vector<uint32_t> flattened_srt;
	std::vector<uint32_t> spirv;
	std::string           msl_source;
	std::string           msl_entry_point;
	uint32_t              argument_buffer_slot = 0;
	uint32_t              push_constant_slot   = 1;
	uint32_t              buffer_size_arg_id   = UINT32_MAX;
	uint32_t              buffer_size_count    = 0;
	std::vector<uint32_t> buffer_size_constants;

	std::vector<CapturedBufferDesc> buffers;
	std::vector<CapturedGuestPage>  srt_pages;
	std::vector<uint8_t>            blob;

	[[nodiscard]] std::span<const uint8_t> Slice(uint64_t offset, uint64_t size) const noexcept {
		if (offset == UINT64_MAX || size == 0 || offset > blob.size() || size > blob.size() - offset) {
			return {};
		}
		return std::span<const uint8_t>(blob.data() + offset, static_cast<size_t>(size));
	}
};

// Serialization helpers (usable offline by shader_differential_tests without GPU/runtime).
[[nodiscard]] bool SaveCapturedDispatch(const std::string& dir_path,
                                        const CapturedComputeDispatch& capture,
                                        std::string* out_error = nullptr);
[[nodiscard]] bool LoadCapturedDispatchFile(const std::string& file_path,
                                            CapturedComputeDispatch& out_capture,
                                            std::string* out_error = nullptr);
[[nodiscard]] bool LoadCapturedDispatchDirectory(const std::string& dir_path,
                                                 std::vector<CapturedComputeDispatch>& out_captures,
                                                 std::string* out_error = nullptr);

// Opt-in runtime hooks controlled via KYTY_CS_CAPTURE_DIR (+ optional KYTY_CS_CAPTURE_HASHES,
// KYTY_CS_CAPTURE_MIN_TICK, KYTY_CS_CAPTURE_MAX_TICK, KYTY_CS_CAPTURE_MAX_COUNT).
[[nodiscard]] bool ComputeCaptureEnabled() noexcept;
[[nodiscard]] bool ShouldCaptureComputeDispatch(uint64_t shader_hash, uint64_t tick) noexcept;

struct CompiledShaderCaptureArtifact {
	uint64_t              shader_id                 = 0;
	uint64_t              shader_hash               = 0;
	uint32_t              wave_size                 = 64;
	uint32_t              host_subgroup_size        = 32;
	uint32_t              lds_size_dwords           = 0;
	uint32_t              scratch_size_dwords       = 0;
	uint32_t              user_data_base            = 0;
	bool                  emulate_int64_atomics     = false;
	bool                  scalar_graphics_subgroups = false;
	std::vector<uint32_t> code;
	std::vector<uint32_t> back_code;
	std::vector<uint32_t> spirv;
	std::string           msl_source;
	std::string           msl_entry_point;
	uint32_t              argument_buffer_slot = 0;
	uint32_t              push_constant_slot   = 1;
	uint32_t              buffer_size_arg_id   = UINT32_MAX;
	uint32_t              buffer_size_count    = 0;
};

void RegisterCompiledComputeArtifact(CompiledShaderCaptureArtifact artifact);
[[nodiscard]] bool LookupCompiledComputeArtifact(uint64_t shader_id,
                                                 CompiledShaderCaptureArtifact& out_artifact);

} // namespace Libs::Graphics::ShaderDiag

#endif // EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_COMPUTE_CAPTURE_H_

