#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALSHADERTRANSLATOR_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALSHADERTRANSLATOR_H_

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace spirv_cross {
class CompilerMSL;
}

namespace Libs::Graphics {

enum class MetalShaderStage {
	Unknown,
	Vertex,
	Fragment,
	Compute,
	Mesh,
	Task,
};

enum class MetalBindingKind {
	UniformBuffer,
	StorageBuffer,
	StorageImage,
	SampledImage,
	SeparateImage,
	SeparateSampler,
	PushConstant,
};

struct MetalResourceBinding {
	MetalBindingKind kind              = MetalBindingKind::UniformBuffer;
	uint32_t         descriptor_set    = 0;
	uint32_t         binding           = 0;
	uint32_t         msl_index         = 0;
	uint32_t         msl_sampler_index = 0;
	std::string      name;
};

struct MetalSpecConstant {
	uint32_t constant_id = 0;
	uint32_t default_u32 = 0;
	bool     is_bool     = false;
};

struct MetalShaderTranslateOptions {
	uint32_t msl_major        = 3;
	uint32_t msl_minor        = 2;
	bool     flip_vert_y      = false;
	bool     fixup_clipspace  = false;
	bool     argument_buffers = false;
};

struct MetalTranslatedShader {
	bool                              ok                 = false;
	MetalShaderStage                  stage              = MetalShaderStage::Unknown;
	std::string                       entry_point;
	std::string                       msl_source;
	std::string                       error;
	std::vector<MetalResourceBinding> bindings;
	std::vector<MetalSpecConstant>    spec_constants;
	uint32_t                          workgroup_size[3]  = {1, 1, 1};
	uint32_t                          msl_major          = 3;
	uint32_t                          msl_minor          = 2;
};

[[nodiscard]] MetalTranslatedShader TranslateSpirvToMsl(
    std::span<const uint32_t>          spirv,
    const MetalShaderTranslateOptions& options = {});

// Returns bitmask of stage input locations L (0..31) marked with sentinel flat-alias location 64+L.
[[nodiscard]] uint32_t CollectMetalFlatAliasLocationMask(std::span<const uint32_t> spirv);

// Remaps fragment sentinel 64+L flat-alias inputs and clones matching producer outputs onto free locations.
[[nodiscard]] bool PatchMetalFlatAliasStageIo(std::span<const uint32_t> producer_spirv,
                                              std::span<const uint32_t> pixel_spirv,
                                              std::vector<uint32_t>&    out_producer_spirv,
                                              std::vector<uint32_t>&    out_pixel_spirv);

// Strips invalid LOD arguments emitted by SPIRV-Cross on texture1d/1d_array/texture_buffer get_width().
void StripNonMipmappedMslTextureWidthLodArgs(const spirv_cross::CompilerMSL& compiler,
                                             std::string&                    msl_source);

// Clamps requested MSL minor version down when running on pre-macOS 15 hosts without MSL 3.2.
[[nodiscard]] uint32_t EffectiveMetalMslMinor(uint32_t major, uint32_t minor) noexcept;

// Splits subgroup-execution OpControlBarrier with wider (device/workgroup) memory scope into
// OpMemoryBarrier + subgroup-only OpControlBarrier so MSL 3.2 emits atomic_thread_fence +
// simdgroup_barrier instead of deadlocking divergent threadgroups on threadgroup_barrier.
[[nodiscard]] bool PatchMetalSubgroupMemoryBarriers(std::span<const uint32_t> spirv,
                                                  std::vector<uint32_t>&    out_spirv);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALSHADERTRANSLATOR_H_
