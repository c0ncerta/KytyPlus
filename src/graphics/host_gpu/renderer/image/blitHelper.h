#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"
#if defined(__APPLE__)
#include "graphics/metal/metalShaderAbi.h"
#endif

#include <compare>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
class MetalRenderPipeline;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);

private:
	struct PipelineKey {
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
#if defined(__APPLE__)
	struct MetalPipeline {
		PipelineKey                          key;
		std::unique_ptr<MetalRenderPipeline> handle;
	};
	[[nodiscard]] const MetalRenderPipeline& GetMetalPipeline(PipelineKey key);
#endif

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	std::vector<Pipeline>   m_pipelines;
#if defined(__APPLE__)
	MetalAbiTranslatedShader   m_metal_vs;
	MetalAbiTranslatedShader   m_metal_fs;
	std::vector<MetalPipeline> m_metal_pipelines;
#endif
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
