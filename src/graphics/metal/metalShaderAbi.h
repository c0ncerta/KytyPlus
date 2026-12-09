#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALSHADERABI_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALSHADERABI_H_

#include "graphics/metal/metalShaderTranslator.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct MetalAbiOptions {
	uint32_t msl_major                             = 3;
	uint32_t msl_minor                             = 2;
	bool     use_argument_buffers                  = true;
	bool     flip_vert_y                           = false;
	bool     fixup_clipspace                       = false;
	bool     force_active_argument_buffer_resources = false;
	uint32_t argument_buffer_slot                  = 0;
	uint32_t push_constant_slot                    = 1;
	uint32_t vertex_buffer_base_slot               = 2;
};

struct MetalAbiBinding {
	MetalBindingKind kind              = MetalBindingKind::StorageBuffer;
	uint32_t         descriptor_set    = 0;
	uint32_t         binding           = 0;
	uint32_t         msl_index         = 0; // [[id(N)]] in Tier 2 argbuf, or [[buffer/texture/sampler(N)]] in discrete
	uint32_t         msl_sampler_index = 0; // Only for SampledImage
	uint32_t         count             = 1;
	bool             is_writable       = false;
	bool             is_used           = false;
	std::string      name;
};

struct MetalAbiTranslatedShader {
	bool                              ok                          = false;
	MetalShaderStage                  stage                       = MetalShaderStage::Unknown;
	std::string                       entry_point;
	std::string                       msl_source;
	std::string                       error;
	bool                              uses_argument_buffer        = false;
	bool                              uses_push_constants         = false;
	bool                              uses_physical_storage_buffer = false;
	bool                              uses_buffer_size_buffer     = false;
	uint32_t                          argument_buffer_slot        = UINT32_MAX;
	uint32_t                          push_constant_slot          = UINT32_MAX;
	uint32_t                          buffer_size_arg_id          = UINT32_MAX;
	uint32_t                          buffer_size_count           = 0;
	uint32_t                          vertex_buffer_base_slot     = 2;
	uint32_t                          workgroup_size[3]           = {1, 1, 1};
	uint32_t                          msl_major                   = 3;
	uint32_t                          msl_minor                   = 2;
	std::vector<MetalAbiBinding>      bindings;
	std::vector<MetalSpecConstant>    spec_constants;
};

[[nodiscard]] MetalAbiTranslatedShader TranslateSpirvToMslWithAbi(
    std::span<const uint32_t> spirv,
    const MetalAbiOptions&    options = {});

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALSHADERABI_H_
