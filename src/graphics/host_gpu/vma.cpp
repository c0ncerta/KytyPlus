#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/emulatorConfig.h"
#include "common/bandwidthController.h"
#include "graphics/host_gpu/graphicContext.h"
#if defined(__APPLE__)
#include "graphics/metal/metalContext.h"
#include "graphics/metal/metalHandles.h"
#endif

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <vector>

namespace Libs::Graphics {

#if defined(__APPLE__)
void GraphicContext::InitializeMetalContext(MetalBackend& backend) {
	KYTY_PROFILER_FUNCTION();
	use_metal      = true;
	metal_backend  = &backend;
	metal_device   = backend.DeviceHandle();
	metal_queue    = backend.CommandQueueHandle();
	EXIT_IF(metal_device == nullptr || metal_queue == nullptr);

	const auto& caps = backend.Capabilities();
	physical_device_properties = {};
	physical_device_properties.apiVersion    = VULKAN_TARGET_API_VERSION;
	physical_device_properties.vendorID      = 0x106Bu;
	physical_device_properties.deviceID      = 0x0001u;
	physical_device_properties.deviceType    = caps.has_unified_memory
	                                               ? vk::PhysicalDeviceType::eIntegratedGpu
	                                               : vk::PhysicalDeviceType::eDiscreteGpu;
	std::strncpy(physical_device_properties.deviceName, caps.name.c_str(),
	             sizeof(physical_device_properties.deviceName) - 1u);

	auto& limits                          = physical_device_properties.limits;
	limits.maxImageDimension1D            = 16384u;
	limits.maxImageDimension2D            = 16384u;
	limits.maxImageDimension3D            = 2048u;
	limits.maxImageDimensionCube          = 16384u;
	limits.maxImageArrayLayers            = 2048u;
	limits.maxTexelBufferElements         = 128u * 1024u * 1024u;
	limits.maxUniformBufferRange          = 64u * 1024u * 1024u;
	limits.maxStorageBufferRange          = 1024u * 1024u * 1024u;
	limits.maxPushConstantsSize           = 4096u;
	limits.maxMemoryAllocationCount       = 1048576u;
	limits.maxSamplerAllocationCount      = 65536u;
	limits.maxComputeSharedMemorySize     = 32768u;
	limits.maxComputeWorkGroupCount[0]    = 65535u;
	limits.maxComputeWorkGroupCount[1]    = 65535u;
	limits.maxComputeWorkGroupCount[2]    = 65535u;
	limits.maxComputeWorkGroupInvocations = caps.max_threads_per_threadgroup;
	limits.maxComputeWorkGroupSize[0]     = 1024u;
	limits.maxComputeWorkGroupSize[1]     = 1024u;
	limits.maxComputeWorkGroupSize[2]     = 1024u;
	limits.maxViewportDimensions[0]       = 16384u;
	limits.maxViewportDimensions[1]       = 16384u;
	limits.maxFramebufferWidth            = 16384u;
	limits.maxFramebufferHeight           = 16384u;
	limits.maxFramebufferLayers           = 2048u;
	limits.minUniformBufferOffsetAlignment = 16u;
	limits.minStorageBufferOffsetAlignment = 16u;
	limits.minTexelBufferOffsetAlignment   = 16u;
	limits.maxSamplerLodBias              = 16.0f;
	limits.maxSamplerAnisotropy           = 16.0f;
	limits.nonCoherentAtomSize            = 1u;
	limits.maxColorAttachments            = 8u;
	vk::SampleCountFlags sample_counts {};
	if ((caps.supported_sample_counts_mask & 1u) != 0u) sample_counts |= vk::SampleCountFlagBits::e1;
	if ((caps.supported_sample_counts_mask & 2u) != 0u) sample_counts |= vk::SampleCountFlagBits::e2;
	if ((caps.supported_sample_counts_mask & 4u) != 0u) sample_counts |= vk::SampleCountFlagBits::e4;
	if ((caps.supported_sample_counts_mask & 8u) != 0u) sample_counts |= vk::SampleCountFlagBits::e8;
	limits.framebufferColorSampleCounts         = sample_counts;
	limits.framebufferDepthSampleCounts         = sample_counts;
	limits.framebufferStencilSampleCounts       = sample_counts;
	limits.framebufferNoAttachmentsSampleCounts = sample_counts;
	limits.sampledImageColorSampleCounts        = sample_counts;
	limits.sampledImageIntegerSampleCounts      = sample_counts;
	limits.sampledImageDepthSampleCounts        = sample_counts;
	limits.sampledImageStencilSampleCounts      = sample_counts;
	limits.storageImageSampleCounts             = vk::SampleCountFlagBits::e1;

	maintenance8_enabled                  = true;
	sample_rate_shading_enabled           = true;
	attachment_feedback_loop_enabled      = false;
	provoking_vertex_last_enabled         = true;
	image_view_min_lod_enabled            = false;
	subgroup_size                         = 32u;
	min_subgroup_size                     = 32u;
	max_subgroup_size                     = 32u;
	compute_subgroup_size_control_enabled = false;
	shader_image_int64_atomics_enabled    = false;
	mesh_shader_enabled                   = caps.supports_mesh_shaders;
	mesh_shader_properties                = {};
	if (mesh_shader_enabled) {
		// Apple Silicon Metal 3 (Apple8+/M4) mesh shader hardware limits.
		mesh_shader_properties.maxTaskWorkGroupTotalCount            = 0xFFFFFFFFu;
		mesh_shader_properties.maxTaskWorkGroupCount.fill(65535u);
		mesh_shader_properties.maxTaskWorkGroupInvocations           = caps.max_threads_per_threadgroup;
		mesh_shader_properties.maxTaskWorkGroupSize.fill(1024u);
		mesh_shader_properties.maxTaskPayloadSize                    = 16384u;
		mesh_shader_properties.maxTaskSharedMemorySize               = 32768u;
		mesh_shader_properties.maxTaskPayloadAndSharedMemorySize     = 32768u;
		mesh_shader_properties.maxMeshWorkGroupTotalCount            = 0xFFFFFFFFu;
		mesh_shader_properties.maxMeshWorkGroupCount.fill(65535u);
		mesh_shader_properties.maxMeshWorkGroupInvocations           = caps.max_threads_per_threadgroup;
		mesh_shader_properties.maxMeshWorkGroupSize.fill(1024u);
		mesh_shader_properties.maxMeshSharedMemorySize               = 32768u;
		mesh_shader_properties.maxMeshPayloadAndSharedMemorySize     = 32768u;
		mesh_shader_properties.maxMeshOutputMemorySize               = 16384u;
		mesh_shader_properties.maxMeshPayloadAndOutputMemorySize     = 16384u;
		mesh_shader_properties.maxMeshOutputComponents               = 128u;
		mesh_shader_properties.maxMeshOutputVertices                 = 256u;
		mesh_shader_properties.maxMeshOutputPrimitives               = 512u;
		mesh_shader_properties.maxMeshOutputLayers                   = 8u;
		mesh_shader_properties.maxMeshMultiviewViewCount             = 1u;
		mesh_shader_properties.meshOutputPerVertexGranularity        = 1u;
		mesh_shader_properties.meshOutputPerPrimitiveGranularity     = 1u;
		mesh_shader_properties.maxPreferredTaskWorkGroupInvocations  = 32u;
		mesh_shader_properties.maxPreferredMeshWorkGroupInvocations  = 32u;
		LOGF("Metal Mesh3: invocations=%u vertices=%u primitives=%u shared=%u\n",
		     mesh_shader_properties.maxMeshWorkGroupInvocations,
		     mesh_shader_properties.maxMeshOutputVertices,
		     mesh_shader_properties.maxMeshOutputPrimitives,
		     mesh_shader_properties.maxMeshSharedMemorySize);
	}

	Config::ApplyIgpuDefaults(caps.has_unified_memory || Config::ForceIgpuMode());
	Config::BandwidthControllerInstance().Initialize(
	    caps.has_unified_memory || Config::ForceIgpuMode(), Config::GetTextureLodBias());
	if (caps.has_unified_memory && !Config::UmaStagingBypass()) {
		Config::SetUmaStagingBypass(true);
		LOGF("Metal: unified-memory (UMA) GPU '{}' detected — UMA staging-bypass flag set\n",
		     caps.name);
	}
}
#endif

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}

	// iGPU auto-detection: once the physical-device properties are known, apply the
	// integrated-GPU performance floor (FSR 1.0 upscaler + texture LOD bias). force_igpu_mode
	// lets users opt in on discrete GPUs for testing.
	const bool is_integrated =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu ||
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eVirtualGpu;
	Config::ApplyIgpuDefaults(is_integrated || Config::ForceIgpuMode());

	// Initialize the bandwidth-aware adaptive LOD controller. It reads the base bias
	// (after iGPU defaults were applied above) so it can relax back toward it when the
	// iGPU has headroom, and ramp up when bandwidth-starved.
	Config::BandwidthControllerInstance().Initialize(is_integrated || Config::ForceIgpuMode(),
	                                                 Config::GetTextureLodBias());

	// UMA detection: scan the memory types for one that is simultaneously device-local,
	// host-visible and host-coherent. That combination only exists on unified-memory
	// architectures (iGPUs / APU laptops / mini-PCs like the Minisforum UM870), where the
	// CPU and GPU share the same physical memory. On such devices a staging-buffer copy is
	// pure overhead — the GPU can read host-writable memory directly — so auto-enable the
	// staging bypass. An explicit user choice (UmaStagingBypass() already true/false) wins
	// over auto-detection: we only flip the flag when it is still at its default (false).
	if (!Config::UmaStagingBypass()) {
		const auto& mem_props = physical_device_memory_properties;
		bool        uma_heap = false;
		for (uint32_t i = 0; i < mem_props.memoryTypeCount && !uma_heap; i++) {
			const auto flags = mem_props.memoryTypes[i].propertyFlags;
			const bool device_local  = static_cast<bool>(flags & vk::MemoryPropertyFlagBits::eDeviceLocal);
			const bool host_visible  = static_cast<bool>(flags & vk::MemoryPropertyFlagBits::eHostVisible);
			const bool host_coherent = static_cast<bool>(flags & vk::MemoryPropertyFlagBits::eHostCoherent);
			if (device_local && host_visible && host_coherent) {
				uma_heap = true;
			}
		}
		if (uma_heap) {
			Config::SetUmaStagingBypass(true);
			LOGF("VMA: unified-memory (UMA) heap detected — UMA staging-bypass flag set\n");
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
#if defined(__APPLE__)
	if (use_metal && metal_backend != nullptr) {
		LOGF("Metal memory: allocated=%" PRIu64 ", recommended_max=%" PRIu64 "\n",
		     MetalGetCurrentAllocatedSize(metal_device),
		     metal_backend->Capabilities().recommended_max_working_set_size);
		return;
	}
#endif
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = GetPhysicalDeviceMemoryProperties();
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

// The driver keeps its own record of what the GPU was executing when it hung, and a device loss
// cannot be reproduced on demand, so this is the only chance to read it. The entry point is looked
// up rather than called through the generated bindings because the vendored C++ header does not
// wrap this extension.
void GraphicContext::LogDeviceFault() const {
	if (!device_fault_ext_enabled || device == nullptr) {
		LOGF("Device fault: not reported, the driver does not offer VK_EXT_device_fault\n");
		return;
	}
	auto query = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(static_cast<VkDevice>(device),
	                                                      "vkGetDeviceFaultInfoEXT"));
	if (query == nullptr) {
		LOGF("Device fault: enabled but vkGetDeviceFaultInfoEXT could not be resolved\n");
		return;
	}
	VkDeviceFaultCountsEXT counts {};
	counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
	if (query(static_cast<VkDevice>(device), &counts, nullptr) != VK_SUCCESS) {
		LOGF("Device fault: the driver recorded nothing\n");
		return;
	}
	std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<VkDeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
	VkDeviceFaultInfoEXT                     info {};
	info.sType         = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
	info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
	info.pVendorInfos  = vendors.empty() ? nullptr : vendors.data();
	if (query(static_cast<VkDevice>(device), &counts, &info) != VK_SUCCESS) {
		LOGF("Device fault: counts=%u/%u but the details could not be read\n",
		     counts.addressInfoCount, counts.vendorInfoCount);
		return;
	}
	LOGF("Device fault: %s (addresses=%u, vendor=%u)\n", info.description, counts.addressInfoCount,
	     counts.vendorInfoCount);
	for (const auto& address: addresses) {
		LOGF("\tdevice fault address: type=%d reported=0x%016" PRIx64 " precision=0x%016" PRIx64 "\n",
		     static_cast<int>(address.addressType), address.reportedAddress,
		     static_cast<uint64_t>(address.addressPrecision));
	}
	for (const auto& vendor: vendors) {
		LOGF("\tdevice fault vendor: \"%s\" code=0x%016" PRIx64 " data=0x%016" PRIx64 "\n",
		     vendor.description, vendor.vendorFaultCode, vendor.vendorFaultData);
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
#if defined(__APPLE__)
	if (use_metal) {
		return MetalGetCurrentAllocatedSize(metal_device);
	}
#endif
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
#if defined(__APPLE__)
	if (use_metal && metal_backend != nullptr) {
		// recommended_max_working_set_size is the total usable GPU working set (not headroom);
		// keep the same ~1 GiB reserve as discrete heaps so callers compare usage against total.
		const auto budget = metal_backend->Capabilities().recommended_max_working_set_size;
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
#endif
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 vk::Result* out_result) {
	KYTY_PROFILER_FUNCTION();
#if defined(__APPLE__)
	if (use_metal) {
		EXIT_IF(metal_device == nullptr || image.image != nullptr || image.metal_texture != nullptr);
		const uint32_t mtl_format = MetalPixelFormatFromVk(image_info.format);
		if (mtl_format == 0u) {
			if (out_result != nullptr) {
				*out_result = vk::Result::eErrorFormatNotSupported;
			}
			return false;
		}
		MetalTextureDesc desc {};
		desc.pixel_format = mtl_format;
		desc.texture_type = MetalTextureTypeFromImageType(
		    image_info.imageType, image_info.arrayLayers,
		    static_cast<uint32_t>(image_info.samples));
		desc.width        = image_info.extent.width;
		desc.height       = image_info.extent.height;
		desc.depth        = image_info.extent.depth;
		const uint32_t max_host_extent = image_info.imageType == vk::ImageType::e3D
		                                     ? std::max({desc.width, desc.height, desc.depth})
		                                     : std::max(desc.width, desc.height);
		const uint32_t max_host_mips =
		    std::max(1u, static_cast<uint32_t>(std::bit_width(max_host_extent)));
		desc.mip_levels   = std::min(std::max(1u, image_info.mipLevels), max_host_mips);
		desc.array_layers = image_info.imageType == vk::ImageType::e3D ? 1u
		                                                               : image_info.arrayLayers;
		desc.sample_count = static_cast<uint32_t>(image_info.samples);
		vk::FormatProperties fmt_props {};
		MetalQueryFormatProperties(metal_device, image_info.format, fmt_props);
		const auto fmt_layout       = MetalGetFormatLayout(image_info.format);
		const bool supports_storage = static_cast<bool>(
		    fmt_props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eStorageImage);
		desc.usage_shader_read =
		    static_cast<bool>(image_info.usage & vk::ImageUsageFlagBits::eSampled);
		desc.usage_shader_write =
		    supports_storage &&
		    static_cast<bool>(image_info.usage & vk::ImageUsageFlagBits::eStorage);
		desc.usage_render_target = static_cast<bool>(
		    image_info.usage & (vk::ImageUsageFlagBits::eColorAttachment |
		                        vk::ImageUsageFlagBits::eDepthStencilAttachment));
		desc.usage_pixel_format_view =
		    static_cast<bool>(image_info.flags & vk::ImageCreateFlagBits::eMutableFormat) ||
		    (fmt_layout.is_depth && fmt_layout.has_stencil);
		// Keep textures Private on Metal: Depth/Stencil, MSAA, and RenderTargets require Private or
		// perform far better on Apple Silicon GPUs, and all host transfers go through BlitEncoder.
		desc.shared_storage = false;

		std::string err;
		image.metal_texture = MetalTexture::Create(metal_device, desc, &err);
		if (image.metal_texture == nullptr) {
			LOGF("Metal CreateImage failed: %s\n", err.c_str());
			LogMemoryBudget();
			if (out_result != nullptr) {
				*out_result = vk::Result::eErrorOutOfDeviceMemory;
			}
			return false;
		}
		if (out_result != nullptr) {
			*out_result = vk::Result::eSuccess;
		}
		image.image      = AsVkImage(image.metal_texture.get());
		image.format     = image_info.format;
		image.image_type = image_info.imageType;
		image.extent     = image_info.extent;
		image.layers     = image_info.arrayLayers;
		image.mip_levels = desc.mip_levels;
		image.samples    = static_cast<uint32_t>(image_info.samples);
		image.usage      = image_info.usage;
		image.flags      = image_info.flags;
		image.state      = {.layout = image_info.initialLayout};
		image.subresource_states.clear();
		return true;
	}
#endif
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

	vk::Image::CType native_image = VK_NULL_HANDLE;
	const auto        result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
	                   &alloc_info, &native_image, &image.allocation, nullptr));
	image.image = native_image;
	if (out_result != nullptr) {
		*out_result = result;
	}
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
#if defined(__APPLE__)
	if (use_metal) {
		EXIT_IF(image.metal_texture == nullptr && image.image == nullptr);
		image.metal_texture.reset();
		image.image      = nullptr;
		image.allocation = nullptr;
		return;
	}
#endif
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	vmaDestroyImage(allocator, image.image, image.allocation);
	image.image      = nullptr;
	image.allocation = nullptr;
}

} // namespace Libs::Graphics
