#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"

namespace Libs::Graphics {

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		std::string err;
		m_metal_event = MetalTimelineEvent::Create(m_graphics.metal_device, 0, &err);
		EXIT_NOT_IMPLEMENTED(m_metal_event == nullptr);
		return;
	}
#endif
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
#if defined(__APPLE__)
	m_metal_event.reset();
#endif
	if (m_semaphore != nullptr) {
		m_graphics.device.destroySemaphore(m_semaphore, nullptr);
	}
}

void MasterSemaphore::Refresh() {
	uint64_t counter = 0;
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		counter = m_metal_event->SignaledValue();
	} else
#endif
	{
		const auto result = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
		EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	}

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		uint32_t waits = 0;
		while (!m_metal_event->WaitUntilSignaled(tick, 5000u)) {
			++waits;
			if (waits == 1u || waits % 3u == 0u) {
				MetalDumpPendingCommandBuffers(m_metal_event.get(), tick, waits * 5u);
			}
		}
		Refresh();
		return;
	}
#endif

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh();
}

} // namespace Libs::Graphics
