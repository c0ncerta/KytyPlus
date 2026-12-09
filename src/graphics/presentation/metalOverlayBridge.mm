#include "graphics/presentation/metalOverlayBridge.h"

#include "graphics/metal/metalRuntime.h"
#include "imgui.h"
#include "imgui_impl_metal.h"

#import <Metal/Metal.h>

namespace Libs::Graphics {

bool MetalImGuiInit(void* mtl_device) {
	if (mtl_device == nullptr) {
		return false;
	}
	@autoreleasepool {
		return ImGui_ImplMetal_Init((__bridge id<MTLDevice>)mtl_device);
	}
}

void MetalImGuiShutdown() {
	@autoreleasepool {
		ImGui_ImplMetal_Shutdown();
	}
}

void MetalImGuiNewFrame(void* target_mtl_texture) {
	if (target_mtl_texture == nullptr) {
		return;
	}
	@autoreleasepool {
		MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = (__bridge id<MTLTexture>)target_mtl_texture;
		ImGui_ImplMetal_NewFrame(rp);
	}
}

void MetalImGuiRender(MetalCommandSession& session, void* target_mtl_texture,
                      uint32_t width, uint32_t height, void* imgui_draw_data) {
	if (target_mtl_texture == nullptr || imgui_draw_data == nullptr || width == 0 || height == 0) {
		return;
	}
	void* raw_cmd = session.NativeCommandBuffer();
	if (raw_cmd == nullptr) {
		return;
	}
	@autoreleasepool {
		session.EndActiveEncoder();
		id<MTLCommandBuffer>     cmd = (__bridge id<MTLCommandBuffer>)raw_cmd;
		MTLRenderPassDescriptor* rp  = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture     = (__bridge id<MTLTexture>)target_mtl_texture;
		rp.colorAttachments[0].loadAction  = MTLLoadActionLoad;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.renderTargetWidth               = width;
		rp.renderTargetHeight              = height;
		id<MTLRenderCommandEncoder> enc    = [cmd renderCommandEncoderWithDescriptor:rp];
		if (enc == nil) {
			return;
		}
		ImGui_ImplMetal_RenderDrawData(static_cast<ImDrawData*>(imgui_draw_data), cmd, enc);
		[enc endEncoding];
	}
}

} // namespace Libs::Graphics
