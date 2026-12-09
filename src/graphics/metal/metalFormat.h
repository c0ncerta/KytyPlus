#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALFORMAT_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALFORMAT_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

struct MetalFormatLayout {
	uint32_t bytes_per_block = 0;
	uint32_t block_width     = 1;
	uint32_t block_height    = 1;
	bool     is_depth        = false;
	bool     has_stencil     = false;
};

[[nodiscard]] uint32_t MetalPixelFormatFromVk(
    vk::Format format, vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor) noexcept;

[[nodiscard]] MetalFormatLayout MetalGetFormatLayout(vk::Format format) noexcept;

[[nodiscard]] uint32_t MetalTextureTypeFromImageType(vk::ImageType type, uint32_t array_layers,
                                                     uint32_t samples) noexcept;

[[nodiscard]] uint32_t MetalTextureTypeFromViewType(vk::ImageViewType type,
                                                    uint32_t samples) noexcept;

[[nodiscard]] std::array<uint8_t, 4> MetalSwizzleFromVk(const vk::ComponentMapping& mapping) noexcept;

void MetalQueryFormatProperties(void* mtl_device, vk::Format format, vk::FormatProperties& out);

[[nodiscard]] vk::Result MetalQueryImageFormatProperties(void* mtl_device, vk::Format format,
                                                         vk::ImageType type,
                                                         vk::ImageUsageFlags usage,
                                                         vk::ImageCreateFlags flags,
                                                         vk::ImageFormatProperties* out);

[[nodiscard]] uint32_t MetalVertexFormatFromVk(vk::Format format) noexcept;
[[nodiscard]] uint32_t MetalCompareFuncFromVk(vk::CompareOp op) noexcept;
[[nodiscard]] uint32_t MetalStencilOpFromVk(vk::StencilOp op) noexcept;
[[nodiscard]] uint32_t MetalBlendFactorFromVk(vk::BlendFactor factor) noexcept;
[[nodiscard]] uint32_t MetalBlendOpFromVk(vk::BlendOp op) noexcept;
[[nodiscard]] uint32_t MetalPrimitiveTypeFromVk(vk::PrimitiveTopology topology) noexcept;
[[nodiscard]] uint32_t MetalCullModeFromVk(bool cull_front, bool cull_back) noexcept;
[[nodiscard]] uint32_t MetalWindingFromVk(bool clockwise) noexcept;

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALFORMAT_H_
