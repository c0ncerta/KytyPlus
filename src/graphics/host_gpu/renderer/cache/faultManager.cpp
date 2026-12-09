#include "graphics/host_gpu/renderer/cache/faultManager.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/vulkanCommon.h"
#if defined(__APPLE__)
#include "graphics/metal/metalShaderAbi.h"
#endif

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <limits>

namespace Libs::Graphics {

namespace {

constexpr size_t MaxPageFaults    = 1024;
constexpr size_t PageFaultAreaSize = MaxPageFaults * sizeof(uint64_t);

} // namespace

FaultManager::FaultManager(GraphicContext& graphics, CommandScheduler& scheduler,
                           BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_buffer_cache(buffer_cache),
      m_fault_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                     BufferCache::CACHING_NUMPAGES / 8),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
                        MaxPendingFaults * PageFaultAreaSize) {
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		MetalAbiOptions abi {};
		abi.use_argument_buffers = true;
		const auto translated    = TranslateSpirvToMslWithAbi(FAULT_BUFFER_PROCESS_SPV, abi);
		EXIT_NOT_IMPLEMENTED(!translated.ok || translated.bindings.size() < 2);
		for (const auto& b: translated.bindings) {
			if (b.descriptor_set == 0 && b.binding == 0) m_metal_fault_id = b.msl_index;
			if (b.descriptor_set == 0 && b.binding == 1) m_metal_download_id = b.msl_index;
		}
		m_metal_arg_slot = translated.argument_buffer_slot;
		std::string err;
		m_metal_pipeline = MetalComputePipeline::Compile(m_graphics.metal_device, translated, {}, &err);
		if (m_metal_pipeline == nullptr) {
			LOGF("Metal FaultManager compile failed: %s\n", err.c_str());
		}
		EXIT_NOT_IMPLEMENTED(m_metal_pipeline == nullptr);
		const uint64_t arg_len =
		    std::max<uint64_t>(256u, m_metal_pipeline->ArgumentBufferLength(m_metal_arg_slot));
		for (size_t i = 0; i < MaxPendingFaults; ++i) {
			m_metal_arg_buffers[i] =
			    MetalBuffer::Create(m_graphics.metal_device, arg_len, true, "FaultArgBuf", &err);
			EXIT_NOT_IMPLEMENTED(m_metal_arg_buffers[i] == nullptr);
		}
		return;
	}
#endif
	SetVulkanObjectNameF(m_graphics.device, m_fault_buffer.Handle(), "Fault Buffer");

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
	                                                &m_fault_process_desc_layout),
	    "create fault-buffer descriptor layout");

	const auto module = CompileSPV(FAULT_BUFFER_PROCESS_SPV, m_graphics.device);

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount = 1;
	pipeline_layout_info.pSetLayouts    = &m_fault_process_desc_layout;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                           &m_fault_process_pipeline_layout),
	    "create fault-buffer pipeline layout");

	vk::PipelineShaderStageCreateInfo stage {};
	stage.stage  = vk::ShaderStageFlagBits::eCompute;
	stage.module = module;
	stage.pName  = "main";
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.stage  = stage;
	pipeline_info.layout = m_fault_process_pipeline_layout;
	const auto result = m_graphics.device.createComputePipelines(
	    nullptr, 1, &pipeline_info, nullptr, &m_fault_process_pipeline);
	m_graphics.device.destroyShaderModule(module, nullptr);
	RequireVulkanSuccess(result, "create fault-buffer pipeline");
	SetVulkanObjectNameF(m_graphics.device, m_fault_process_pipeline, "Fault Buffer Parser");
}

FaultManager::~FaultManager() {
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		m_metal_pipeline.reset();
		for (auto& buf: m_metal_arg_buffers) {
			buf.reset();
		}
		return;
	}
#endif
	m_graphics.device.destroyPipeline(m_fault_process_pipeline, nullptr);
	m_graphics.device.destroyPipelineLayout(m_fault_process_pipeline_layout, nullptr);
	m_graphics.device.destroyDescriptorSetLayout(m_fault_process_desc_layout, nullptr);
}

void FaultManager::ProcessFaultBuffer() {
	if (const auto wait_tick = m_fault_areas[m_current_area]; wait_tick != 0) {
		m_scheduler.Wait(wait_tick);
		m_scheduler.PopPendingOperations();
	}

	const auto offset = m_current_area * PageFaultAreaSize;
	auto*      mapped = m_download_buffer.Mapped().data() + offset;
	std::memset(mapped, 0, PageFaultAreaSize);
	m_download_buffer.Flush(offset, PageFaultAreaSize);

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		m_scheduler.EndRendering();
		auto*       session    = m_scheduler.Current().MetalSession();
		auto*       arg_buf    = m_metal_arg_buffers[m_current_area].get();
		auto*       fault_mtl  = m_fault_buffer.Metal();
		auto*       dl_mtl     = m_download_buffer.Metal();
		EXIT_IF(session == nullptr || arg_buf == nullptr || fault_mtl == nullptr ||
		        dl_mtl == nullptr);
		const MetalArgumentBufferItem items[] = {
		    {MetalArgumentBufferItem::Type::Buffer, m_metal_fault_id, fault_mtl->NativeHandle(), 0},
		    {MetalArgumentBufferItem::Type::Buffer, m_metal_download_id, dl_mtl->NativeHandle(),
		     offset},
		};
		std::string err;
		const bool  encoded = m_metal_pipeline->EncodeArgumentBuffer(
		    m_metal_arg_slot, items, arg_buf->NativeHandle(), 0, nullptr, &err);
		EXIT_NOT_IMPLEMENTED(!encoded);

		session->ComputeMemoryBarrier(true, false);
		session->SetComputePipeline(*m_metal_pipeline);
		session->SetComputeBuffer(arg_buf->NativeHandle(), 0, m_metal_arg_slot);
		void* used[] = {fault_mtl->NativeHandle(), dl_mtl->NativeHandle()};
		session->UseComputeResources(used, true);
		const auto num_threads    = BufferCache::CACHING_NUMPAGES / 32;
		const auto num_workgroups = (num_threads + 63) / 64;
		session->DispatchThreadgroups(static_cast<uint32_t>(num_workgroups), 1, 1);
		session->ComputeMemoryBarrier(true, false);

		const auto area = m_current_area;
		m_scheduler.DeferOperation([this, mapped, offset, area] {
			m_download_buffer.Invalidate(offset, PageFaultAreaSize);
			RangeSet    fault_ranges;
			const auto* faults = std::bit_cast<const uint64_t*>(mapped);
			const auto  count  = static_cast<uint32_t>(faults[0]);
			for (uint32_t index = 1; index <= count; ++index) {
				const auto address = BufferCache::GuestAddress(faults[index]);
				fault_ranges.Add(address, BufferCache::CACHING_PAGESIZE);
				LOGF("Accessed non-GPU cached memory at 0x%016" PRIx64 "\n", address);
			}
			fault_ranges.ForEach([this](uint64_t start, uint64_t end) {
				EXIT_IF(end - start > std::numeric_limits<uint32_t>::max());
				(void)m_buffer_cache.FindBuffer(start, end - start);
			});
			m_fault_areas[area] = 0;
		});

		m_fault_areas[m_current_area++] = m_scheduler.CurrentTick();
		m_current_area %= MaxPendingFaults;
		return;
	}
#endif

	vk::BufferMemoryBarrier2 pre_barrier {};
	pre_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	pre_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	pre_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	pre_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderRead;
	pre_barrier.buffer        = m_fault_buffer.Handle();
	pre_barrier.offset        = 0;
	pre_barrier.size           = m_fault_buffer.Size();
	auto post_barrier         = pre_barrier;
	post_barrier.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader;
	post_barrier.srcAccessMask = vk::AccessFlagBits2::eShaderWrite;
	post_barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	post_barrier.dstAccessMask = vk::AccessFlagBits2::eShaderWrite;

	const vk::DescriptorBufferInfo infos[] {
	    {m_fault_buffer.Handle(), 0, m_fault_buffer.Size()},
	    {m_download_buffer.Handle(), offset, PageFaultAreaSize},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}

	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	vk::DependencyInfo dependency {};
	dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
	dependency.bufferMemoryBarrierCount = 1;
	dependency.pBufferMemoryBarriers    = &pre_barrier;
	command.pipelineBarrier2(dependency);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_fault_process_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute,
	                             m_fault_process_pipeline_layout, 0, writes);
	const auto num_threads    = BufferCache::CACHING_NUMPAGES / 32;
	const auto num_workgroups = (num_threads + 63) / 64;
	command.dispatch(static_cast<uint32_t>(num_workgroups), 1, 1);
	dependency.pBufferMemoryBarriers = &post_barrier;
	command.pipelineBarrier2(dependency);

	const auto area = m_current_area;
	m_scheduler.DeferOperation([this, mapped, offset, area] {
		m_download_buffer.Invalidate(offset, PageFaultAreaSize);
		RangeSet    fault_ranges;
		const auto* faults = std::bit_cast<const uint64_t*>(mapped);
		const auto  count  = static_cast<uint32_t>(faults[0]);
		for (uint32_t index = 1; index <= count; ++index) {
			const auto address = BufferCache::GuestAddress(faults[index]);
			fault_ranges.Add(address, BufferCache::CACHING_PAGESIZE);
			LOGF("Accessed non-GPU cached memory at 0x%016" PRIx64 "\n", address);
		}
		fault_ranges.ForEach([this](uint64_t start, uint64_t end) {
			EXIT_IF(end - start > std::numeric_limits<uint32_t>::max());
			(void)m_buffer_cache.FindBuffer(start, end - start);
		});
		m_fault_areas[area] = 0;
	});

	m_fault_areas[m_current_area++] = m_scheduler.CurrentTick();
	m_current_area %= MaxPendingFaults;
}

} // namespace Libs::Graphics
