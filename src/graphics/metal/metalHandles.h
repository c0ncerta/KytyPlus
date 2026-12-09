#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALHANDLES_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALHANDLES_H_

#include "graphics/host_gpu/vulkanCommon.h"

namespace Libs::Graphics {

class MetalBuffer;
class MetalTexture;
class MetalSampler;

[[nodiscard]] inline vk::Buffer AsVkBuffer(MetalBuffer* buffer) noexcept {
	return vk::Buffer {reinterpret_cast<VkBuffer>(buffer)};
}

[[nodiscard]] inline MetalBuffer* ToMetalBuffer(vk::Buffer buffer) noexcept {
	return reinterpret_cast<MetalBuffer*>(static_cast<VkBuffer>(buffer));
}

[[nodiscard]] inline vk::Image AsVkImage(MetalTexture* texture) noexcept {
	return vk::Image {reinterpret_cast<VkImage>(texture)};
}

[[nodiscard]] inline MetalTexture* ToMetalTexture(vk::Image image) noexcept {
	return reinterpret_cast<MetalTexture*>(static_cast<VkImage>(image));
}

[[nodiscard]] inline vk::ImageView AsVkImageView(MetalTexture* texture_view) noexcept {
	return vk::ImageView {reinterpret_cast<VkImageView>(texture_view)};
}

[[nodiscard]] inline MetalTexture* ToMetalTextureView(vk::ImageView view) noexcept {
	return reinterpret_cast<MetalTexture*>(static_cast<VkImageView>(view));
}

[[nodiscard]] inline vk::Sampler AsVkSampler(MetalSampler* sampler) noexcept {
	return vk::Sampler {reinterpret_cast<VkSampler>(sampler)};
}

[[nodiscard]] inline MetalSampler* ToMetalSampler(vk::Sampler sampler) noexcept {
	return reinterpret_cast<MetalSampler*>(static_cast<VkSampler>(sampler));
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALHANDLES_H_
