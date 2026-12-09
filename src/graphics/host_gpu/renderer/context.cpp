#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#if defined(__APPLE__)
#include "graphics/metal/metalHandles.h"
#endif

#include <algorithm>
#include <bit>
#include <cstring>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()), m_scheduler(scheduler) {}

bool CommandBuffer::IsInvalid() const {
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		return m_metal_session == nullptr || !m_metal_session->IsActive();
	}
#endif
	return m_buffer == nullptr;
}

vk::CommandBuffer CommandBuffer::Handle() const {
	EXIT_IF(IsInvalid());
	return m_buffer;
}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering);
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		EXIT_IF(!IsInvalid());
		m_metal_session = std::make_unique<MetalCommandSession>();
		std::string err;
		const bool ok = m_metal_session->Begin(m_graphics.metal_queue, nullptr, 0, &err);
		if (!ok) {
			LOGF("Metal command buffer Begin failed: %s\n", err.c_str());
		}
		EXIT_NOT_IMPLEMENTED(!ok);
		return;
	}
#endif
	EXIT_IF(IsInvalid());
	auto buffer = Handle();

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::End() const {
	EndRendering();
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		EXIT_IF(IsInvalid());
		m_metal_session->EndActiveEncoder();
		return;
	}
#endif
	auto buffer = Handle();

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::SetDebugInfo(uint32_t op, uint64_t submit_id, uint32_t arg0, uint32_t arg1,
                                 uint32_t arg2, uint32_t arg3, uint64_t arg4) {
	m_debug_op        = op;
	m_debug_submit_id = submit_id;
	m_debug_arg0      = arg0;
	m_debug_arg1      = arg1;
	m_debug_arg2      = arg2;
	m_debug_arg3      = arg3;
	m_debug_arg4      = arg4;
}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	if (m_rendering && m_render_state == state) {
		return;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.num_color_attachments > RENDER_COLOR_ATTACHMENTS_MAX);
	EndRendering();

#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		EXIT_IF(IsInvalid());
		MetalRenderPassDesc rp {};
		rp.width                = state.width;
		rp.height               = state.height;
		rp.layers               = state.num_layers;
		rp.color_count          = state.num_color_attachments;
		rp.default_sample_count = state.default_sample_count;
		for (uint32_t i = 0; i < state.num_color_attachments; ++i) {
			const auto& attachment = state.color_attachments[i];
			auto*       tex_view   = ToMetalTextureView(attachment.image_view);
			rp.colors[i].texture_view  = tex_view != nullptr ? tex_view->NativeHandle() : nullptr;
			rp.colors[i].clear         = attachment.is_clear;
			rp.colors[i].has_clear_u32 = true;
			for (uint32_t c = 0; c < 4; ++c) {
				rp.colors[i].clear_u32[c]  = attachment.clear_value[c];
				rp.colors[i].clear_rgba[c] =
				    static_cast<double>(std::bit_cast<float>(attachment.clear_value[c]));
			}
		}
		const auto& depth_stencil = state.depth_stencil_attachment;
		if (depth_stencil.image_view != nullptr &&
		    (depth_stencil.has_depth || depth_stencil.has_stencil)) {
			auto* tex_view                 = ToMetalTextureView(depth_stencil.image_view);
			rp.depth_stencil.texture_view  = tex_view != nullptr ? tex_view->NativeHandle() : nullptr;
			rp.depth_stencil.has_depth     = depth_stencil.has_depth;
			rp.depth_stencil.clear_depth   = depth_stencil.depth_clear;
			rp.depth_stencil.depth_clear   =
			    static_cast<double>(std::bit_cast<float>(depth_stencil.clear_value[0]));
			rp.depth_stencil.has_stencil   = depth_stencil.has_stencil;
			rp.depth_stencil.clear_stencil = depth_stencil.stencil_clear;
			rp.depth_stencil.stencil_clear = depth_stencil.clear_value[1];
		}
		m_metal_session->BeginRenderPass(rp);
		m_render_state = state;
		m_rendering    = true;
		return;
	}
#endif

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp =
		    attachment.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp                 = vk::AttachmentStoreOp::eStore;
		colors[i].clearValue.color.uint32 = attachment.clear_value;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	Handle().beginRendering(rendering);
	m_render_state = state;
	m_rendering    = true;
}

void CommandBuffer::EndRendering() const {
	if (!m_rendering) {
		return;
	}
#if defined(__APPLE__)
	if (m_graphics.use_metal) {
		if (m_metal_session != nullptr) {
			m_metal_session->EndRenderPass();
		}
		m_rendering    = false;
		m_render_state = {};
		return;
	}
#endif
	Handle().endRendering();
	m_rendering    = false;
	m_render_state = {};
}

} // namespace Libs::Graphics
