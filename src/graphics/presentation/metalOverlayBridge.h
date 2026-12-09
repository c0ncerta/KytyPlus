#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_METALOVERLAYBRIDGE_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_METALOVERLAYBRIDGE_H_

#if defined(__APPLE__)

#include <cstdint>

namespace Libs::Graphics {

class MetalCommandSession;

[[nodiscard]] bool MetalImGuiInit(void* mtl_device);
void               MetalImGuiShutdown();
void               MetalImGuiNewFrame(void* target_mtl_texture);
void               MetalImGuiRender(MetalCommandSession& session, void* target_mtl_texture,
                                    uint32_t width, uint32_t height, void* imgui_draw_data);

} // namespace Libs::Graphics

#endif

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_METALOVERLAYBRIDGE_H_
