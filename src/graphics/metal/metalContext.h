#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALCONTEXT_H_

#include "common/common.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct SDL_Window;

namespace Libs::Graphics {

struct MetalTranslatedShader;

enum class MetalPixelFormat {
	BGRA8Unorm,
	RGBA8Unorm,
	R8Unorm,
};

enum class MetalFilterMode {
	Nearest,
	Linear,
};

struct MetalDeviceCapabilities {
	std::string name;
	uint64_t    registry_id                      = 0;
	uint64_t    recommended_max_working_set_size = 0;
	uint32_t    max_threads_per_threadgroup      = 0;
	uint32_t    supported_sample_counts_mask     = 1u;
	bool        has_unified_memory               = false;
	bool        supports_apple8                  = false;
	bool        supports_apple9                  = false;
	bool        supports_metal3                  = false;
	bool        supports_metal4                  = false;
	bool        supports_mesh_shaders            = false;
	bool        supports_barycentric             = false;
};

class MetalBackend final {
public:
	static std::unique_ptr<MetalBackend> Create(std::string* out_error = nullptr);
	~MetalBackend();
	KYTY_CLASS_NO_COPY(MetalBackend);

	[[nodiscard]] const MetalDeviceCapabilities& Capabilities() const noexcept;
	[[nodiscard]] bool AttachWindow(SDL_Window* window, uint32_t width, uint32_t height,
	                                std::string* out_error = nullptr);
	void               DetachWindow();
	void               Resize(uint32_t width, uint32_t height);
	[[nodiscard]] bool RenderSolidClearFrame(float r, float g, float b, float a,
	                                         bool         wait_until_completed = true,
	                                         std::string* out_error            = nullptr);
	[[nodiscard]] bool DispatchComputeSmoke(uint32_t count, uint32_t* out_sum,
	                                        std::string* out_error = nullptr);
	[[nodiscard]] bool CompileMeshShaderSmokePipeline(std::string* out_error = nullptr);

	// Hito 1 primitives: compile SPIRV-Cross MSL shaders, manage UMA textures, compose frames.
	[[nodiscard]] bool CompileTranslatedShader(const MetalTranslatedShader& shader,
	                                           std::string*                 out_error = nullptr);
	[[nodiscard]] uint64_t CreateTexture2D(uint32_t width, uint32_t height, MetalPixelFormat format,
	                                       const void*  initial_pixels = nullptr,
	                                       uint32_t     bytes_per_row  = 0,
	                                       std::string* out_error      = nullptr);
	[[nodiscard]] bool     UploadTexture2D(uint64_t texture_id, uint32_t width, uint32_t height,
	                                       const void* pixels, uint32_t bytes_per_row,
	                                       std::string* out_error = nullptr);
	void                   DestroyTexture(uint64_t texture_id);
	[[nodiscard]] bool     BuildTexturedPresentPipeline(const MetalTranslatedShader& vs,
	                                                    const MetalTranslatedShader& fs,
	                                                    std::string* out_error = nullptr);
	[[nodiscard]] bool     RenderTexturedPresentFrame(uint64_t texture_id, uint32_t overlay_flags,
	                                                  MetalFilterMode       filter,
	                                                  bool                  wait_until_completed,
	                                                  std::vector<uint8_t>* out_readback_bgra = nullptr,
	                                                  uint32_t*             out_readback_w    = nullptr,
	                                                  uint32_t*             out_readback_h    = nullptr,
	                                                  std::string*          out_error         = nullptr);

	[[nodiscard]] uint64_t PresentedFrames() const noexcept;
	[[nodiscard]] void*    DeviceHandle() const noexcept;
	[[nodiscard]] void*    CommandQueueHandle() const noexcept;
	[[nodiscard]] void*    MetalLayerHandle() const noexcept;

private:
	struct Impl;
	explicit MetalBackend(std::unique_ptr<Impl> impl);

	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALCONTEXT_H_
