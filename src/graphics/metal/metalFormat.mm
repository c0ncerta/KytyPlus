#include "graphics/metal/metalFormat.h"

#import <Metal/Metal.h>

namespace Libs::Graphics {

uint32_t MetalPixelFormatFromVk(vk::Format format, vk::ImageAspectFlags aspect) noexcept {
	switch (format) {
		case vk::Format::eR8Unorm: return MTLPixelFormatR8Unorm;
		case vk::Format::eR8Snorm: return MTLPixelFormatR8Snorm;
		case vk::Format::eR8Uint: return MTLPixelFormatR8Uint;
		case vk::Format::eR8Sint: return MTLPixelFormatR8Sint;
		case vk::Format::eR8Srgb: return MTLPixelFormatR8Unorm_sRGB;

		case vk::Format::eR16Unorm: return MTLPixelFormatR16Unorm;
		case vk::Format::eR16Snorm: return MTLPixelFormatR16Snorm;
		case vk::Format::eR16Uint: return MTLPixelFormatR16Uint;
		case vk::Format::eR16Sint: return MTLPixelFormatR16Sint;
		case vk::Format::eR16Sfloat: return MTLPixelFormatR16Float;

		case vk::Format::eR8G8Unorm: return MTLPixelFormatRG8Unorm;
		case vk::Format::eR8G8Snorm: return MTLPixelFormatRG8Snorm;
		case vk::Format::eR8G8Uint: return MTLPixelFormatRG8Uint;
		case vk::Format::eR8G8Sint: return MTLPixelFormatRG8Sint;
		case vk::Format::eR8G8Srgb: return MTLPixelFormatRG8Unorm_sRGB;

		case vk::Format::eR32Uint: return MTLPixelFormatR32Uint;
		case vk::Format::eR32Sint: return MTLPixelFormatR32Sint;
		case vk::Format::eR32Sfloat: return MTLPixelFormatR32Float;

		case vk::Format::eR16G16Unorm: return MTLPixelFormatRG16Unorm;
		case vk::Format::eR16G16Snorm: return MTLPixelFormatRG16Snorm;
		case vk::Format::eR16G16Uint: return MTLPixelFormatRG16Uint;
		case vk::Format::eR16G16Sint: return MTLPixelFormatRG16Sint;
		case vk::Format::eR16G16Sfloat: return MTLPixelFormatRG16Float;

		case vk::Format::eB10G11R11UfloatPack32: return MTLPixelFormatRG11B10Float;
		case vk::Format::eE5B9G9R9UfloatPack32: return MTLPixelFormatRGB9E5Float;
		case vk::Format::eA2B10G10R10UnormPack32: return MTLPixelFormatRGB10A2Unorm;
		case vk::Format::eA2B10G10R10UintPack32: return MTLPixelFormatRGB10A2Uint;
		case vk::Format::eA2R10G10B10UnormPack32: return MTLPixelFormatBGR10A2Unorm;

		case vk::Format::eB5G6R5UnormPack16: return MTLPixelFormatB5G6R5Unorm;
		case vk::Format::eA1R5G5B5UnormPack16: return MTLPixelFormatA1BGR5Unorm;
		case vk::Format::eR5G5B5A1UnormPack16: return MTLPixelFormatBGR5A1Unorm;
		case vk::Format::eR4G4B4A4UnormPack16: return MTLPixelFormatABGR4Unorm;

		case vk::Format::eR8G8B8A8Unorm: return MTLPixelFormatRGBA8Unorm;
		case vk::Format::eR8G8B8A8Snorm: return MTLPixelFormatRGBA8Snorm;
		case vk::Format::eR8G8B8A8Uint: return MTLPixelFormatRGBA8Uint;
		case vk::Format::eR8G8B8A8Sint: return MTLPixelFormatRGBA8Sint;
		case vk::Format::eR8G8B8A8Srgb: return MTLPixelFormatRGBA8Unorm_sRGB;

		case vk::Format::eB8G8R8A8Unorm: return MTLPixelFormatBGRA8Unorm;
		case vk::Format::eB8G8R8A8Srgb: return MTLPixelFormatBGRA8Unorm_sRGB;

		case vk::Format::eR32G32Uint: return MTLPixelFormatRG32Uint;
		case vk::Format::eR32G32Sint: return MTLPixelFormatRG32Sint;
		case vk::Format::eR32G32Sfloat: return MTLPixelFormatRG32Float;

		case vk::Format::eR16G16B16A16Unorm: return MTLPixelFormatRGBA16Unorm;
		case vk::Format::eR16G16B16A16Snorm: return MTLPixelFormatRGBA16Snorm;
		case vk::Format::eR16G16B16A16Uint: return MTLPixelFormatRGBA16Uint;
		case vk::Format::eR16G16B16A16Sint: return MTLPixelFormatRGBA16Sint;
		case vk::Format::eR16G16B16A16Sfloat: return MTLPixelFormatRGBA16Float;

		case vk::Format::eR32G32B32A32Uint: return MTLPixelFormatRGBA32Uint;
		case vk::Format::eR32G32B32A32Sint: return MTLPixelFormatRGBA32Sint;
		case vk::Format::eR32G32B32A32Sfloat: return MTLPixelFormatRGBA32Float;

		case vk::Format::eBc1RgbUnormBlock:
		case vk::Format::eBc1RgbaUnormBlock: return MTLPixelFormatBC1_RGBA;
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaSrgbBlock: return MTLPixelFormatBC1_RGBA_sRGB;
		case vk::Format::eBc2UnormBlock: return MTLPixelFormatBC2_RGBA;
		case vk::Format::eBc2SrgbBlock: return MTLPixelFormatBC2_RGBA_sRGB;
		case vk::Format::eBc3UnormBlock: return MTLPixelFormatBC3_RGBA;
		case vk::Format::eBc3SrgbBlock: return MTLPixelFormatBC3_RGBA_sRGB;
		case vk::Format::eBc4UnormBlock: return MTLPixelFormatBC4_RUnorm;
		case vk::Format::eBc4SnormBlock: return MTLPixelFormatBC4_RSnorm;
		case vk::Format::eBc5UnormBlock: return MTLPixelFormatBC5_RGUnorm;
		case vk::Format::eBc5SnormBlock: return MTLPixelFormatBC5_RGSnorm;
		case vk::Format::eBc6HUfloatBlock: return MTLPixelFormatBC6H_RGBUfloat;
		case vk::Format::eBc6HSfloatBlock: return MTLPixelFormatBC6H_RGBFloat;
		case vk::Format::eBc7UnormBlock: return MTLPixelFormatBC7_RGBAUnorm;
		case vk::Format::eBc7SrgbBlock: return MTLPixelFormatBC7_RGBAUnorm_sRGB;

		case vk::Format::eD16Unorm: return MTLPixelFormatDepth16Unorm;
		case vk::Format::eD32Sfloat: return MTLPixelFormatDepth32Float;
		case vk::Format::eS8Uint: return MTLPixelFormatStencil8;
		case vk::Format::eD32SfloatS8Uint:
			if (aspect == vk::ImageAspectFlagBits::eStencil) {
				return MTLPixelFormatX32_Stencil8;
			}
			return MTLPixelFormatDepth32Float_Stencil8;

		default: return MTLPixelFormatInvalid;
	}
}

MetalFormatLayout MetalGetFormatLayout(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8Snorm:
		case vk::Format::eR8Uint:
		case vk::Format::eR8Sint:
		case vk::Format::eR8Srgb:
		case vk::Format::eS8Uint: return {1, 1, 1, false, format == vk::Format::eS8Uint};

		case vk::Format::eR16Unorm:
		case vk::Format::eR16Snorm:
		case vk::Format::eR16Uint:
		case vk::Format::eR16Sint:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8Snorm:
		case vk::Format::eR8G8Uint:
		case vk::Format::eR8G8Sint:
		case vk::Format::eR8G8Srgb:
		case vk::Format::eB5G6R5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G5B5A1UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16: return {2, 1, 1, false, false};
		case vk::Format::eD16Unorm: return {2, 1, 1, true, false};

		case vk::Format::eR32Uint:
		case vk::Format::eR32Sint:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16Snorm:
		case vk::Format::eR16G16Uint:
		case vk::Format::eR16G16Sint:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eB10G11R11UfloatPack32:
		case vk::Format::eE5B9G9R9UfloatPack32:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2B10G10R10UintPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Snorm:
		case vk::Format::eR8G8B8A8Uint:
		case vk::Format::eR8G8B8A8Sint:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb: return {4, 1, 1, false, false};
		case vk::Format::eD32Sfloat: return {4, 1, 1, true, false};

		case vk::Format::eD32SfloatS8Uint: return {4, 1, 1, true, true};

		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32Sint:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16G16B16A16Snorm:
		case vk::Format::eR16G16B16A16Uint:
		case vk::Format::eR16G16B16A16Sint:
		case vk::Format::eR16G16B16A16Sfloat: return {8, 1, 1, false, false};

		case vk::Format::eR32G32B32A32Uint:
		case vk::Format::eR32G32B32A32Sint:
		case vk::Format::eR32G32B32A32Sfloat: return {16, 1, 1, false, false};

		case vk::Format::eBc1RgbUnormBlock:
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaUnormBlock:
		case vk::Format::eBc1RgbaSrgbBlock:
		case vk::Format::eBc4UnormBlock:
		case vk::Format::eBc4SnormBlock: return {8, 4, 4, false, false};

		case vk::Format::eBc2UnormBlock:
		case vk::Format::eBc2SrgbBlock:
		case vk::Format::eBc3UnormBlock:
		case vk::Format::eBc3SrgbBlock:
		case vk::Format::eBc5UnormBlock:
		case vk::Format::eBc5SnormBlock:
		case vk::Format::eBc6HUfloatBlock:
		case vk::Format::eBc6HSfloatBlock:
		case vk::Format::eBc7UnormBlock:
		case vk::Format::eBc7SrgbBlock: return {16, 4, 4, false, false};

		default: return {};
	}
}

uint32_t MetalTextureTypeFromImageType(vk::ImageType type, uint32_t array_layers,
                                       uint32_t samples) noexcept {
	switch (type) {
		case vk::ImageType::e1D:
			return array_layers > 1 ? MTLTextureType1DArray : MTLTextureType1D;
		case vk::ImageType::e2D:
			if (samples > 1) {
				return array_layers > 1 ? MTLTextureType2DMultisampleArray
				                        : MTLTextureType2DMultisample;
			}
			return array_layers > 1 ? MTLTextureType2DArray : MTLTextureType2D;
		case vk::ImageType::e3D: return MTLTextureType3D;
		default: return MTLTextureType2D;
	}
}

uint32_t MetalTextureTypeFromViewType(vk::ImageViewType type, uint32_t samples) noexcept {
	switch (type) {
		case vk::ImageViewType::e1D: return MTLTextureType1D;
		case vk::ImageViewType::e1DArray: return MTLTextureType1DArray;
		case vk::ImageViewType::e2D:
			return samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
		case vk::ImageViewType::e2DArray:
			return samples > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DArray;
		case vk::ImageViewType::eCube: return MTLTextureTypeCube;
		case vk::ImageViewType::eCubeArray: return MTLTextureTypeCubeArray;
		case vk::ImageViewType::e3D: return MTLTextureType3D;
		default: return MTLTextureType2D;
	}
}

std::array<uint8_t, 4> MetalSwizzleFromVk(const vk::ComponentMapping& mapping) noexcept {
	const auto convert = [](vk::ComponentSwizzle swizzle, MTLTextureSwizzle identity) -> uint8_t {
		switch (swizzle) {
			case vk::ComponentSwizzle::eIdentity: return static_cast<uint8_t>(identity);
			case vk::ComponentSwizzle::eZero: return MTLTextureSwizzleZero;
			case vk::ComponentSwizzle::eOne: return MTLTextureSwizzleOne;
			case vk::ComponentSwizzle::eR: return MTLTextureSwizzleRed;
			case vk::ComponentSwizzle::eG: return MTLTextureSwizzleGreen;
			case vk::ComponentSwizzle::eB: return MTLTextureSwizzleBlue;
			case vk::ComponentSwizzle::eA: return MTLTextureSwizzleAlpha;
			default: return static_cast<uint8_t>(identity);
		}
	};
	return {
	    convert(mapping.r, MTLTextureSwizzleRed),
	    convert(mapping.g, MTLTextureSwizzleGreen),
	    convert(mapping.b, MTLTextureSwizzleBlue),
	    convert(mapping.a, MTLTextureSwizzleAlpha),
	};
}

namespace {

bool IsBlockFormat(vk::Format format) noexcept {
	return MetalGetFormatLayout(format).block_width > 1;
}

bool IsDepthFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD32Sfloat:
		case vk::Format::eS8Uint:
		case vk::Format::eD32SfloatS8Uint: return true;
		default: return false;
	}
}

bool IsSrgbFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eR8Srgb:
		case vk::Format::eR8G8Srgb:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaSrgbBlock:
		case vk::Format::eBc2SrgbBlock:
		case vk::Format::eBc3SrgbBlock:
		case vk::Format::eBc7SrgbBlock: return true;
		default: return false;
	}
}

bool SupportsRenderTarget(vk::Format format) noexcept {
	if (IsBlockFormat(format) || IsDepthFormat(format)) {
		return false;
	}
	switch (format) {
		case vk::Format::eE5B9G9R9UfloatPack32:
		case vk::Format::eB5G6R5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G5B5A1UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16: return false;
		default: return MetalPixelFormatFromVk(format) != MTLPixelFormatInvalid;
	}
}

bool SupportsStorage(vk::Format format) noexcept {
	if (IsBlockFormat(format) || IsDepthFormat(format) || IsSrgbFormat(format)) {
		return false;
	}
	switch (format) {
		case vk::Format::eE5B9G9R9UfloatPack32:
		case vk::Format::eB5G6R5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G5B5A1UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eA2R10G10B10UnormPack32: return false;
		default: return MetalPixelFormatFromVk(format) != MTLPixelFormatInvalid;
	}
}

} // namespace

void MetalQueryFormatProperties(void* mtl_device, vk::Format format, vk::FormatProperties& out) {
	out = {};
	(void)mtl_device;
	if (MetalPixelFormatFromVk(format) == MTLPixelFormatInvalid) {
		return;
	}

	vk::FormatFeatureFlags features = vk::FormatFeatureFlagBits::eSampledImage |
	                                  vk::FormatFeatureFlagBits::eTransferSrc |
	                                  vk::FormatFeatureFlagBits::eTransferDst |
	                                  vk::FormatFeatureFlagBits::eBlitSrc |
	                                  vk::FormatFeatureFlagBits::eBlitDst;

	if (!IsDepthFormat(format)) {
		features |= vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
	} else {
		features |= vk::FormatFeatureFlagBits::eDepthStencilAttachment;
	}
	if (SupportsRenderTarget(format)) {
		features |= vk::FormatFeatureFlagBits::eColorAttachment |
		            vk::FormatFeatureFlagBits::eColorAttachmentBlend;
	}
	if (SupportsStorage(format)) {
		features |= vk::FormatFeatureFlagBits::eStorageImage |
		            vk::FormatFeatureFlagBits::eStorageImageAtomic;
	}
	out.optimalTilingFeatures = features;
	out.linearTilingFeatures  = features;
}

vk::Result MetalQueryImageFormatProperties(void* mtl_device, vk::Format format, vk::ImageType type,
                                           vk::ImageUsageFlags usage, vk::ImageCreateFlags flags,
                                           vk::ImageFormatProperties* out) {
	if (MetalPixelFormatFromVk(format) == MTLPixelFormatInvalid) {
		return vk::Result::eErrorFormatNotSupported;
	}
	if (IsDepthFormat(format) && type != vk::ImageType::e2D) {
		return vk::Result::eErrorFormatNotSupported;
	}
	if (IsBlockFormat(format) && static_cast<bool>(usage & vk::ImageUsageFlagBits::eStorage)) {
		// Apple Silicon Metal does not create storage-writable block-compressed textures directly.
		return vk::Result::eErrorFormatNotSupported;
	}
	if (static_cast<bool>(usage & vk::ImageUsageFlagBits::eColorAttachment) &&
	    !SupportsRenderTarget(format)) {
		return vk::Result::eErrorFormatNotSupported;
	}
	if (static_cast<bool>(usage & vk::ImageUsageFlagBits::eDepthStencilAttachment) &&
	    !IsDepthFormat(format)) {
		return vk::Result::eErrorFormatNotSupported;
	}
	if (IsBlockFormat(format) &&
	    static_cast<bool>(flags & vk::ImageCreateFlagBits::eBlockTexelViewCompatible)) {
		// Apple Silicon Metal cannot create uncompressed views over compressed textures.
		return vk::Result::eErrorFormatNotSupported;
	}

	if (out != nullptr) {
		*out                = {};
		out->maxExtent      = type == vk::ImageType::e3D ? vk::Extent3D {2048, 2048, 2048}
		                                                 : vk::Extent3D {16384, 16384, 1};
		out->maxMipLevels   = type == vk::ImageType::e3D ? 12 : 15;
		out->maxArrayLayers = type == vk::ImageType::e3D ? 1 : 2048;
		vk::SampleCountFlags samples = vk::SampleCountFlagBits::e1;
		if (type == vk::ImageType::e2D && !IsBlockFormat(format)) {
			id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
			if (device == nil || [device supportsTextureSampleCount:2]) {
				samples |= vk::SampleCountFlagBits::e2;
			}
			if (device == nil || [device supportsTextureSampleCount:4]) {
				samples |= vk::SampleCountFlagBits::e4;
			}
			if (device != nil && [device supportsTextureSampleCount:8]) {
				samples |= vk::SampleCountFlagBits::e8;
			}
		}
		out->sampleCounts     = samples;
		out->maxResourceSize  = UINT64_MAX;
	}
	return vk::Result::eSuccess;
}

uint32_t MetalVertexFormatFromVk(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eR8Unorm: return MTLVertexFormatUCharNormalized;
		case vk::Format::eR8Snorm: return MTLVertexFormatCharNormalized;
		case vk::Format::eR8Uint: return MTLVertexFormatUChar;
		case vk::Format::eR8Sint: return MTLVertexFormatChar;
		case vk::Format::eR8G8Unorm: return MTLVertexFormatUChar2Normalized;
		case vk::Format::eR8G8Snorm: return MTLVertexFormatChar2Normalized;
		case vk::Format::eR8G8Uint: return MTLVertexFormatUChar2;
		case vk::Format::eR8G8Sint: return MTLVertexFormatChar2;
		case vk::Format::eR8G8B8A8Unorm: return MTLVertexFormatUChar4Normalized;
		case vk::Format::eR8G8B8A8Snorm: return MTLVertexFormatChar4Normalized;
		case vk::Format::eR8G8B8A8Uint: return MTLVertexFormatUChar4;
		case vk::Format::eR8G8B8A8Sint: return MTLVertexFormatChar4;
		case vk::Format::eB8G8R8A8Unorm: return MTLVertexFormatUChar4Normalized_BGRA;
		case vk::Format::eR16Unorm: return MTLVertexFormatUShortNormalized;
		case vk::Format::eR16Snorm: return MTLVertexFormatShortNormalized;
		case vk::Format::eR16Uint: return MTLVertexFormatUShort;
		case vk::Format::eR16Sint: return MTLVertexFormatShort;
		case vk::Format::eR16Sfloat: return MTLVertexFormatHalf;
		case vk::Format::eR16G16Unorm: return MTLVertexFormatUShort2Normalized;
		case vk::Format::eR16G16Snorm: return MTLVertexFormatShort2Normalized;
		case vk::Format::eR16G16Uint: return MTLVertexFormatUShort2;
		case vk::Format::eR16G16Sint: return MTLVertexFormatShort2;
		case vk::Format::eR16G16Sfloat: return MTLVertexFormatHalf2;
		case vk::Format::eR16G16B16A16Unorm: return MTLVertexFormatUShort4Normalized;
		case vk::Format::eR16G16B16A16Snorm: return MTLVertexFormatShort4Normalized;
		case vk::Format::eR16G16B16A16Uint: return MTLVertexFormatUShort4;
		case vk::Format::eR16G16B16A16Sint: return MTLVertexFormatShort4;
		case vk::Format::eR16G16B16A16Sfloat: return MTLVertexFormatHalf4;
		case vk::Format::eR32Uint: return MTLVertexFormatUInt;
		case vk::Format::eR32Sint: return MTLVertexFormatInt;
		case vk::Format::eR32Sfloat: return MTLVertexFormatFloat;
		case vk::Format::eR32G32Uint: return MTLVertexFormatUInt2;
		case vk::Format::eR32G32Sint: return MTLVertexFormatInt2;
		case vk::Format::eR32G32Sfloat: return MTLVertexFormatFloat2;
		case vk::Format::eR32G32B32Uint: return MTLVertexFormatUInt3;
		case vk::Format::eR32G32B32Sint: return MTLVertexFormatInt3;
		case vk::Format::eR32G32B32Sfloat: return MTLVertexFormatFloat3;
		case vk::Format::eR32G32B32A32Uint: return MTLVertexFormatUInt4;
		case vk::Format::eR32G32B32A32Sint: return MTLVertexFormatInt4;
		case vk::Format::eR32G32B32A32Sfloat: return MTLVertexFormatFloat4;
		case vk::Format::eA2B10G10R10UnormPack32: return MTLVertexFormatUInt1010102Normalized;
		case vk::Format::eA2B10G10R10SnormPack32: return MTLVertexFormatInt1010102Normalized;
		case vk::Format::eB10G11R11UfloatPack32:
			if (@available(macOS 14.0, *)) {
				return MTLVertexFormatFloatRG11B10;
			}
			return MTLVertexFormatInvalid;
		case vk::Format::eE5B9G9R9UfloatPack32:
			if (@available(macOS 14.0, *)) {
				return MTLVertexFormatFloatRGB9E5;
			}
			return MTLVertexFormatInvalid;
		default: return MTLVertexFormatInvalid;
	}
}

uint32_t MetalCompareFuncFromVk(vk::CompareOp op) noexcept {
	switch (op) {
		case vk::CompareOp::eNever: return MTLCompareFunctionNever;
		case vk::CompareOp::eLess: return MTLCompareFunctionLess;
		case vk::CompareOp::eEqual: return MTLCompareFunctionEqual;
		case vk::CompareOp::eLessOrEqual: return MTLCompareFunctionLessEqual;
		case vk::CompareOp::eGreater: return MTLCompareFunctionGreater;
		case vk::CompareOp::eNotEqual: return MTLCompareFunctionNotEqual;
		case vk::CompareOp::eGreaterOrEqual: return MTLCompareFunctionGreaterEqual;
		case vk::CompareOp::eAlways: return MTLCompareFunctionAlways;
		default: return MTLCompareFunctionNever;
	}
}

uint32_t MetalStencilOpFromVk(vk::StencilOp op) noexcept {
	switch (op) {
		case vk::StencilOp::eKeep: return MTLStencilOperationKeep;
		case vk::StencilOp::eZero: return MTLStencilOperationZero;
		case vk::StencilOp::eReplace: return MTLStencilOperationReplace;
		case vk::StencilOp::eIncrementAndClamp: return MTLStencilOperationIncrementClamp;
		case vk::StencilOp::eDecrementAndClamp: return MTLStencilOperationDecrementClamp;
		case vk::StencilOp::eInvert: return MTLStencilOperationInvert;
		case vk::StencilOp::eIncrementAndWrap: return MTLStencilOperationIncrementWrap;
		case vk::StencilOp::eDecrementAndWrap: return MTLStencilOperationDecrementWrap;
		default: return MTLStencilOperationKeep;
	}
}

uint32_t MetalBlendFactorFromVk(vk::BlendFactor factor) noexcept {
	switch (factor) {
		case vk::BlendFactor::eZero: return MTLBlendFactorZero;
		case vk::BlendFactor::eOne: return MTLBlendFactorOne;
		case vk::BlendFactor::eSrcColor: return MTLBlendFactorSourceColor;
		case vk::BlendFactor::eOneMinusSrcColor: return MTLBlendFactorOneMinusSourceColor;
		case vk::BlendFactor::eDstColor: return MTLBlendFactorDestinationColor;
		case vk::BlendFactor::eOneMinusDstColor: return MTLBlendFactorOneMinusDestinationColor;
		case vk::BlendFactor::eSrcAlpha: return MTLBlendFactorSourceAlpha;
		case vk::BlendFactor::eOneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
		case vk::BlendFactor::eDstAlpha: return MTLBlendFactorDestinationAlpha;
		case vk::BlendFactor::eOneMinusDstAlpha: return MTLBlendFactorOneMinusDestinationAlpha;
		case vk::BlendFactor::eConstantColor: return MTLBlendFactorBlendColor;
		case vk::BlendFactor::eOneMinusConstantColor: return MTLBlendFactorOneMinusBlendColor;
		case vk::BlendFactor::eConstantAlpha: return MTLBlendFactorBlendAlpha;
		case vk::BlendFactor::eOneMinusConstantAlpha: return MTLBlendFactorOneMinusBlendAlpha;
		case vk::BlendFactor::eSrcAlphaSaturate: return MTLBlendFactorSourceAlphaSaturated;
		case vk::BlendFactor::eSrc1Color: return MTLBlendFactorSource1Color;
		case vk::BlendFactor::eOneMinusSrc1Color: return MTLBlendFactorOneMinusSource1Color;
		case vk::BlendFactor::eSrc1Alpha: return MTLBlendFactorSource1Alpha;
		case vk::BlendFactor::eOneMinusSrc1Alpha: return MTLBlendFactorOneMinusSource1Alpha;
		default: return MTLBlendFactorOne;
	}
}

uint32_t MetalBlendOpFromVk(vk::BlendOp op) noexcept {
	switch (op) {
		case vk::BlendOp::eAdd: return MTLBlendOperationAdd;
		case vk::BlendOp::eSubtract: return MTLBlendOperationSubtract;
		case vk::BlendOp::eReverseSubtract: return MTLBlendOperationReverseSubtract;
		case vk::BlendOp::eMin: return MTLBlendOperationMin;
		case vk::BlendOp::eMax: return MTLBlendOperationMax;
		default: return MTLBlendOperationAdd;
	}
}

uint32_t MetalPrimitiveTypeFromVk(vk::PrimitiveTopology topology) noexcept {
	switch (topology) {
		case vk::PrimitiveTopology::ePointList: return MTLPrimitiveTypePoint;
		case vk::PrimitiveTopology::eLineList: return MTLPrimitiveTypeLine;
		case vk::PrimitiveTopology::eLineStrip: return MTLPrimitiveTypeLineStrip;
		case vk::PrimitiveTopology::eTriangleList: return MTLPrimitiveTypeTriangle;
		case vk::PrimitiveTopology::eTriangleStrip: return MTLPrimitiveTypeTriangleStrip;
		default: return MTLPrimitiveTypeTriangle;
	}
}

uint32_t MetalCullModeFromVk(bool cull_front, bool cull_back) noexcept {
	if (cull_front && !cull_back) return MTLCullModeFront;
	if (cull_back && !cull_front) return MTLCullModeBack;
	return MTLCullModeNone;
}

uint32_t MetalWindingFromVk(bool clockwise) noexcept {
	return clockwise ? MTLWindingClockwise : MTLWindingCounterClockwise;
}

} // namespace Libs::Graphics
