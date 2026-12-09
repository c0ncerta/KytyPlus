#include "graphics/host_gpu/renderer/dynamicState.h"

#include "graphics/host_gpu/graphicContext.h"
#if defined(__APPLE__)
#include "graphics/metal/metalFormat.h"
#include "graphics/metal/metalRuntime.h"
#endif

namespace Libs::Graphics {

void DynamicState::Commit(const GraphicContext& graphics, vk::CommandBuffer cmdbuf) {
	if (dirty_state.viewports) {
		dirty_state.viewports = false;
		cmdbuf.setViewportWithCount(num_viewports, viewports.data());
	}
	if (dirty_state.scissors) {
		dirty_state.scissors = false;
		cmdbuf.setScissorWithCount(num_scissors, scissors.data());
	}
	if (dirty_state.depth_test_enabled) {
		dirty_state.depth_test_enabled = false;
		cmdbuf.setDepthTestEnable(depth_test_enabled);
	}
	if (dirty_state.depth_write_enabled) {
		dirty_state.depth_write_enabled = false;
		// Note that this must be set in a command buffer even if depth test is disabled.
		cmdbuf.setDepthWriteEnable(depth_write_enabled);
	}
	if (depth_test_enabled && dirty_state.depth_compare_op) {
		dirty_state.depth_compare_op = false;
		cmdbuf.setDepthCompareOp(depth_compare_op);
	}
	if (dirty_state.depth_bounds_test_enabled) {
		dirty_state.depth_bounds_test_enabled = false;
#if !defined(__APPLE__)
		cmdbuf.setDepthBoundsTestEnable(depth_bounds_test_enabled);
#endif
	}
	if (depth_bounds_test_enabled && dirty_state.depth_bounds) {
		dirty_state.depth_bounds = false;
#if !defined(__APPLE__)
		cmdbuf.setDepthBounds(depth_bounds_min, depth_bounds_max);
#endif
	}
	if (dirty_state.depth_bias_enabled) {
		dirty_state.depth_bias_enabled = false;
		cmdbuf.setDepthBiasEnable(depth_bias_enabled);
	}
	if (depth_bias_enabled && dirty_state.depth_bias) {
		dirty_state.depth_bias = false;
		cmdbuf.setDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
	}
	if (dirty_state.stencil_test_enabled) {
		dirty_state.stencil_test_enabled = false;
		cmdbuf.setStencilTestEnable(stencil_test_enabled);
	}
	if (stencil_test_enabled) {
		if (dirty_state.stencil_front_ops && dirty_state.stencil_back_ops &&
		    stencil_front_ops == stencil_back_ops) {
			dirty_state.stencil_front_ops = false;
			dirty_state.stencil_back_ops  = false;
			cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFrontAndBack, stencil_front_ops.fail_op,
			                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
			                    stencil_front_ops.compare_op);
		} else {
			if (dirty_state.stencil_front_ops) {
				dirty_state.stencil_front_ops = false;
				cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFront, stencil_front_ops.fail_op,
				                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
				                    stencil_front_ops.compare_op);
			}
			if (dirty_state.stencil_back_ops) {
				dirty_state.stencil_back_ops = false;
				cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eBack, stencil_back_ops.fail_op,
				                    stencil_back_ops.pass_op, stencil_back_ops.depth_fail_op,
				                    stencil_back_ops.compare_op);
			}
		}
		if (dirty_state.stencil_front_reference && dirty_state.stencil_back_reference &&
		    stencil_front_reference == stencil_back_reference) {
			dirty_state.stencil_front_reference = false;
			dirty_state.stencil_back_reference  = false;
			cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack,
			                           stencil_front_reference);
		} else {
			if (dirty_state.stencil_front_reference) {
				dirty_state.stencil_front_reference = false;
				cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFront,
				                           stencil_front_reference);
			}
			if (dirty_state.stencil_back_reference) {
				dirty_state.stencil_back_reference = false;
				cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eBack, stencil_back_reference);
			}
		}
		if (dirty_state.stencil_front_write_mask && dirty_state.stencil_back_write_mask &&
		    stencil_front_write_mask == stencil_back_write_mask) {
			dirty_state.stencil_front_write_mask = false;
			dirty_state.stencil_back_write_mask  = false;
			cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,
			                           stencil_front_write_mask);
		} else {
			if (dirty_state.stencil_front_write_mask) {
				dirty_state.stencil_front_write_mask = false;
				cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFront,
				                           stencil_front_write_mask);
			}
			if (dirty_state.stencil_back_write_mask) {
				dirty_state.stencil_back_write_mask = false;
				cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eBack, stencil_back_write_mask);
			}
		}
		if (dirty_state.stencil_front_compare_mask && dirty_state.stencil_back_compare_mask &&
		    stencil_front_compare_mask == stencil_back_compare_mask) {
			dirty_state.stencil_front_compare_mask = false;
			dirty_state.stencil_back_compare_mask  = false;
			cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,
			                             stencil_front_compare_mask);
		} else {
			if (dirty_state.stencil_front_compare_mask) {
				dirty_state.stencil_front_compare_mask = false;
				cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFront,
				                             stencil_front_compare_mask);
			}
			if (dirty_state.stencil_back_compare_mask) {
				dirty_state.stencil_back_compare_mask = false;
				cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eBack,
				                             stencil_back_compare_mask);
			}
		}
	}
	if (dirty_state.blend_constants) {
		dirty_state.blend_constants = false;
		cmdbuf.setBlendConstants(blend_constants.data());
	}
	if (dirty_state.color_write_enables) {
		dirty_state.color_write_enables = false;
#if !defined(__APPLE__)
		if (num_color_write_enables != 0) {
			cmdbuf.setColorWriteEnableEXT(num_color_write_enables, color_write_enables.data());
		}
#endif
	}
	if (dirty_state.line_width) {
		dirty_state.line_width = false;
		cmdbuf.setLineWidth(line_width);
	}
	if (dirty_state.feedback_loop_aspects && graphics.attachment_feedback_loop_enabled) {
		dirty_state.feedback_loop_aspects = false;
		cmdbuf.setAttachmentFeedbackLoopEnableEXT(feedback_loop_aspects);
	}
}

#if defined(__APPLE__)
void DynamicState::CommitMetal(const GraphicContext& graphics, MetalCommandSession& session,
                               uint32_t rp_width, uint32_t rp_height) {
	if (dirty_state.viewports) {
		dirty_state.viewports = false;
		if (num_viewports != 0) {
			const auto&  vp   = viewports[0];
			const double vp_y = vp.height < 0.0f ? (vp.y + vp.height) : vp.y;
			const double vp_h = vp.height < 0.0f ? -vp.height : vp.height;
			session.SetViewport(vp.x, vp_y, std::max<double>(vp.width, 0.0),
			                    std::max<double>(vp_h, 0.0), vp.minDepth, vp.maxDepth);
		}
	}
	if (dirty_state.scissors) {
		dirty_state.scissors = false;
		if (num_scissors != 0) {
			const auto&    sc = scissors[0];
			const uint32_t sx =
			    static_cast<uint32_t>(std::clamp(sc.offset.x, 0, static_cast<int32_t>(rp_width)));
			const uint32_t sy =
			    static_cast<uint32_t>(std::clamp(sc.offset.y, 0, static_cast<int32_t>(rp_height)));
			const uint32_t sw = std::min(sc.extent.width, rp_width - sx);
			const uint32_t sh = std::min(sc.extent.height, rp_height - sy);
			session.SetScissor(sx, sy, sw, sh);
		} else {
			session.SetScissor(0, 0, rp_width, rp_height);
		}
	}
	const bool ds_dirty = dirty_state.depth_test_enabled || dirty_state.depth_write_enabled ||
	                      dirty_state.depth_compare_op || dirty_state.stencil_test_enabled ||
	                      dirty_state.stencil_front_ops || dirty_state.stencil_back_ops ||
	                      dirty_state.stencil_front_write_mask ||
	                      dirty_state.stencil_back_write_mask ||
	                      dirty_state.stencil_front_compare_mask ||
	                      dirty_state.stencil_back_compare_mask;
	dirty_state.depth_test_enabled         = false;
	dirty_state.depth_write_enabled        = false;
	dirty_state.depth_compare_op           = false;
	dirty_state.depth_bounds_test_enabled  = false;
	dirty_state.depth_bounds               = false;
	dirty_state.stencil_test_enabled       = false;
	dirty_state.stencil_front_ops          = false;
	dirty_state.stencil_back_ops           = false;
	dirty_state.stencil_front_write_mask   = false;
	dirty_state.stencil_back_write_mask    = false;
	dirty_state.stencil_front_compare_mask = false;
	dirty_state.stencil_back_compare_mask  = false;
	if (ds_dirty) {
		MetalDepthStencilDesc ds {};
		ds.depth_test_enable  = depth_test_enabled;
		ds.depth_write_enable = depth_test_enabled && depth_write_enabled;
		ds.depth_compare      = depth_test_enabled ? MetalCompareFuncFromVk(depth_compare_op)
		                                           : 7u; // MTLCompareFunctionAlways
		ds.stencil_enable     = stencil_test_enabled;
		if (stencil_test_enabled) {
			ds.front.fail_op       = MetalStencilOpFromVk(stencil_front_ops.fail_op);
			ds.front.pass_op       = MetalStencilOpFromVk(stencil_front_ops.pass_op);
			ds.front.depth_fail_op = MetalStencilOpFromVk(stencil_front_ops.depth_fail_op);
			ds.front.compare_func  = MetalCompareFuncFromVk(stencil_front_ops.compare_op);
			ds.front.read_mask     = stencil_front_compare_mask;
			ds.front.write_mask    = stencil_front_write_mask;

			ds.back.fail_op       = MetalStencilOpFromVk(stencil_back_ops.fail_op);
			ds.back.pass_op       = MetalStencilOpFromVk(stencil_back_ops.pass_op);
			ds.back.depth_fail_op = MetalStencilOpFromVk(stencil_back_ops.depth_fail_op);
			ds.back.compare_func  = MetalCompareFuncFromVk(stencil_back_ops.compare_op);
			ds.back.read_mask     = stencil_back_compare_mask;
			ds.back.write_mask    = stencil_back_write_mask;
		}
		session.SetDepthStencilState(graphics.metal_device, ds);
	}
	if (dirty_state.depth_bias_enabled || (depth_bias_enabled && dirty_state.depth_bias)) {
		dirty_state.depth_bias_enabled = false;
		dirty_state.depth_bias         = false;
		if (depth_bias_enabled) {
			session.SetDepthBias(depth_bias_constant, depth_bias_slope, depth_bias_clamp);
		} else {
			session.SetDepthBias(0.0f, 0.0f, 0.0f);
		}
	}
	if (stencil_test_enabled &&
	    (dirty_state.stencil_front_reference || dirty_state.stencil_back_reference)) {
		dirty_state.stencil_front_reference = false;
		dirty_state.stencil_back_reference  = false;
		session.SetStencilReferences(stencil_front_reference, stencil_back_reference);
	}
	if (dirty_state.blend_constants) {
		dirty_state.blend_constants = false;
		session.SetBlendColor(blend_constants[0], blend_constants[1], blend_constants[2],
		                      blend_constants[3]);
	}
	dirty_state.color_write_enables   = false;
	dirty_state.line_width            = false;
	dirty_state.feedback_loop_aspects = false;
}
#endif

} // namespace Libs::Graphics
