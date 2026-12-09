#ifndef EMULATOR_SRC_GRAPHICS_METAL_METALRUNTIME_H_
#define EMULATOR_SRC_GRAPHICS_METAL_METALRUNTIME_H_

#include "common/common.h"
#include "graphics/metal/metalShaderAbi.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

struct MetalSpecConstantValue {
	uint32_t constant_id = 0;
	uint32_t value_u32   = 0;
	bool     is_bool     = false;
};

struct MetalArgumentBufferItem {
	enum class Type : uint8_t { Buffer, Texture, Sampler };
	Type     type     = Type::Buffer;
	uint32_t arg_id   = 0;
	void*    resource = nullptr;
	uint64_t offset   = 0;
};

struct MetalTextureDesc {
	uint32_t    pixel_format        = 70; // MTLPixelFormatRGBA8Unorm
	uint32_t    texture_type        = 2;  // MTLTextureType2D
	uint32_t    width               = 1;
	uint32_t    height              = 1;
	uint32_t    depth               = 1;
	uint32_t    mip_levels          = 1;
	uint32_t    array_layers        = 1;
	uint32_t    sample_count        = 1;
	bool        usage_shader_read   = true;
	bool        usage_shader_write  = false;
	bool        usage_render_target = false;
	bool        usage_pixel_format_view = false;
	bool        shared_storage      = true;
	const char* label               = nullptr;
};

struct MetalSamplerDesc {
	uint32_t min_filter     = 1; // 0=Nearest, 1=Linear
	uint32_t mag_filter     = 1;
	uint32_t mip_filter     = 2; // 0=NotMipmapped, 1=Nearest, 2=Linear
	uint32_t address_u      = 0; // MTLMapMode: 0=ClampToEdge, 2=Repeat, 3=MirrorRepeat, 4=ClampToZero, 5=ClampToBorderColor
	uint32_t address_v      = 0;
	uint32_t address_w      = 0;
	uint32_t max_anisotropy = 1;
	bool     compare_enable = false;
	uint32_t compare_func   = 0; // MTLCompareFunction (0..7)
	uint32_t border_color   = 0; // 0=TransparentBlack, 1=OpaqueBlack, 2=OpaqueWhite
	bool     lod_clamp      = true;
	float    min_lod        = 0.0f;
	float    max_lod        = 1000.0f;
};

class MetalTimelineEvent final {
public:
	static std::unique_ptr<MetalTimelineEvent> Create(void* mtl_device,
	                                                  uint64_t initial_value = 0,
	                                                  std::string* out_error = nullptr);
	~MetalTimelineEvent();
	KYTY_CLASS_NO_COPY(MetalTimelineEvent);

	[[nodiscard]] uint64_t SignaledValue() const noexcept;
	[[nodiscard]] bool     WaitUntilSignaled(uint64_t value,
	                                         uint64_t timeout_ms = UINT64_MAX) const noexcept;
	[[nodiscard]] void*    NativeHandle() const noexcept { return m_handle; }

private:
	explicit MetalTimelineEvent(void* handle): m_handle(handle) {}
	void* m_handle = nullptr;
};

class MetalBuffer final {
public:
	static std::unique_ptr<MetalBuffer> Create(void* mtl_device, uint64_t size, bool shared,
	                                           const char*  label     = nullptr,
	                                           std::string* out_error = nullptr);
	~MetalBuffer();
	KYTY_CLASS_NO_COPY(MetalBuffer);

	[[nodiscard]] uint64_t Size() const noexcept { return m_size; }
	[[nodiscard]] uint8_t* Mapped() const noexcept { return m_mapped; }
	[[nodiscard]] uint64_t GpuAddress() const noexcept { return m_gpu_address; }
	[[nodiscard]] void*    NativeHandle() const noexcept { return m_handle; }

private:
	MetalBuffer(void* handle, uint64_t size, uint8_t* mapped, uint64_t gpu_address)
	    : m_handle(handle), m_size(size), m_mapped(mapped), m_gpu_address(gpu_address) {}

	void*    m_handle      = nullptr;
	uint64_t m_size        = 0;
	uint8_t* m_mapped      = nullptr;
	uint64_t m_gpu_address = 0;
};

class MetalSampler final {
public:
	static std::unique_ptr<MetalSampler> Create(void* mtl_device, const MetalSamplerDesc& desc,
	                                            std::string* out_error = nullptr);
	~MetalSampler();
	KYTY_CLASS_NO_COPY(MetalSampler);

	[[nodiscard]] uint64_t GpuResourceID() const noexcept { return m_gpu_resource_id; }
	[[nodiscard]] void*    NativeHandle() const noexcept { return m_handle; }

private:
	MetalSampler(void* handle, uint64_t gpu_resource_id)
	    : m_handle(handle), m_gpu_resource_id(gpu_resource_id) {}

	void*    m_handle          = nullptr;
	uint64_t m_gpu_resource_id = 0;
};

class MetalTexture final {
public:
	static std::unique_ptr<MetalTexture> Create(void* mtl_device, const MetalTextureDesc& desc,
	                                            std::string* out_error = nullptr);
	static std::unique_ptr<MetalTexture> CreateView(void* base_mtl_texture,
	                                                uint32_t pixel_format,
	                                                uint32_t texture_type,
	                                                uint32_t base_mip, uint32_t mip_levels,
	                                                uint32_t base_layer, uint32_t layer_count,
	                                                std::string* out_error = nullptr);
	static std::unique_ptr<MetalTexture> CreateViewWithSwizzle(
	    void* base_mtl_texture, uint32_t pixel_format, uint32_t texture_type, uint32_t base_mip,
	    uint32_t mip_levels, uint32_t base_layer, uint32_t layer_count,
	    const uint8_t swizzle[4], std::string* out_error = nullptr);
	~MetalTexture();
	KYTY_CLASS_NO_COPY(MetalTexture);

	[[nodiscard]] uint64_t GpuResourceID() const noexcept { return m_gpu_resource_id; }
	[[nodiscard]] void*    NativeHandle() const noexcept { return m_handle; }
	[[nodiscard]] uint32_t Width() const noexcept { return m_width; }
	[[nodiscard]] uint32_t Height() const noexcept { return m_height; }
	[[nodiscard]] uint32_t MipLevels() const noexcept { return m_mip_levels; }
	[[nodiscard]] uint32_t ArrayLayers() const noexcept { return m_array_layers; }
	[[nodiscard]] uint32_t PixelFormat() const noexcept { return m_pixel_format; }

private:
	MetalTexture(void* handle, uint64_t gpu_resource_id, uint32_t width, uint32_t height,
	             uint32_t mip_levels, uint32_t array_layers, uint32_t pixel_format)
	    : m_handle(handle), m_gpu_resource_id(gpu_resource_id), m_width(width), m_height(height),
	      m_mip_levels(mip_levels), m_array_layers(array_layers), m_pixel_format(pixel_format) {}

	void*    m_handle          = nullptr;
	uint64_t m_gpu_resource_id = 0;
	uint32_t m_width           = 0;
	uint32_t m_height          = 0;
	uint32_t m_mip_levels      = 1;
	uint32_t m_array_layers    = 1;
	uint32_t m_pixel_format    = 0;
};

class MetalPipelineBinaryArchive final {
public:
	struct Impl;

	[[nodiscard]] static std::unique_ptr<MetalPipelineBinaryArchive>
	OpenOrCreate(void* mtl_device, const char* file_path = nullptr,
	             std::string* out_error = nullptr);
	[[nodiscard]] static bool HasOnDiskArchives(const char* base_file_path);
	static void               RemoveOnDiskArchives(const char* base_file_path);

	~MetalPipelineBinaryArchive();
	KYTY_CLASS_NO_COPY(MetalPipelineBinaryArchive);

	[[nodiscard]] void*    NativeHandle() const noexcept;
	[[nodiscard]] bool     HasLoadedArchive() const noexcept;
	void                   SetAirCacheDirectory(const char* dir_path);
	[[nodiscard]] bool     HasAirCache() const noexcept;
	[[nodiscard]] uint64_t AddedCount() const noexcept {
		return m_added_count.load(std::memory_order_acquire);
	}
	void MarkAdded(bool flush_soon = false) noexcept {
		m_added_count.fetch_add(1, std::memory_order_acq_rel);
		if (flush_soon) {
			m_flush_requested.store(true, std::memory_order_release);
		}
	}
	void               RequestFlushSoon() noexcept { m_flush_requested.store(true, std::memory_order_release); }
	[[nodiscard]] bool ConsumeFlushRequest() noexcept {
		return m_flush_requested.exchange(false, std::memory_order_acq_rel);
	}
	void RequestShardSaveAsync(const char* base_file_path);
	[[nodiscard]] bool SavePendingDeltaAtomic(const char*  base_file_path,
	                                          uint64_t*    out_saved_adds = nullptr,
	                                          std::string* out_error      = nullptr);
	[[nodiscard]] bool SaveAtomic(const char*  file_path,
	                              std::string* out_error = nullptr) const;

private:
	explicit MetalPipelineBinaryArchive(std::unique_ptr<Impl> impl);

	std::unique_ptr<Impl>  m_impl;
	std::atomic<uint64_t>  m_added_count {0};
	std::atomic<bool>      m_flush_requested {false};

	friend class MetalComputePipeline;
	friend class MetalRenderPipeline;
};

class MetalComputePipeline final {
public:
	static std::unique_ptr<MetalComputePipeline> Compile(
	    void* mtl_device, const MetalAbiTranslatedShader& shader,
	    std::span<const MetalSpecConstantValue> spec_values    = {},
	    std::string*                            out_error      = nullptr,
	    MetalPipelineBinaryArchive*             binary_archive = nullptr,
	    bool*                                   out_cache_hit  = nullptr,
	    bool                                    safe_math      = false);
	~MetalComputePipeline();
	KYTY_CLASS_NO_COPY(MetalComputePipeline);

	[[nodiscard]] bool EncodeArgumentBuffer(uint32_t arg_buffer_slot,
	                                        std::span<const MetalArgumentBufferItem> items,
	                                        void* dst_mtl_buffer, uint64_t dst_offset,
	                                        uint64_t*    out_encoded_length = nullptr,
	                                        std::string* out_error          = nullptr) const;
	[[nodiscard]] uint64_t ArgumentBufferLength(uint32_t arg_buffer_slot) const;
	[[nodiscard]] void*    PipelineHandle() const noexcept { return m_pso; }
	[[nodiscard]] void*    FunctionHandle() const noexcept { return m_function; }
	[[nodiscard]] uint32_t ThreadgroupX() const noexcept { return m_tg_x; }
	[[nodiscard]] uint32_t ThreadgroupY() const noexcept { return m_tg_y; }
	[[nodiscard]] uint32_t ThreadgroupZ() const noexcept { return m_tg_z; }
	void                   SetDebugHash(uint64_t hash) noexcept { m_debug_hash = hash; }
	[[nodiscard]] uint64_t DebugHash() const noexcept { return m_debug_hash; }

private:
	MetalComputePipeline(void* pso, void* fn, uint32_t tg_x, uint32_t tg_y, uint32_t tg_z)
	    : m_pso(pso), m_function(fn), m_tg_x(tg_x), m_tg_y(tg_y), m_tg_z(tg_z) {}

	void*    m_pso        = nullptr;
	void*    m_function   = nullptr;
	uint32_t m_tg_x       = 1;
	uint32_t m_tg_y       = 1;
	uint32_t m_tg_z       = 1;
	uint64_t m_debug_hash = 0;
};

struct MetalVertexAttributeDesc {
	uint32_t location     = 0;
	uint32_t buffer_index = 0;
	uint32_t format       = 0; // MTLVertexFormat
	uint32_t offset       = 0;
};

struct MetalVertexBufferLayoutDesc {
	uint32_t buffer_index  = 0;
	uint32_t stride        = 0;
	bool     per_instance  = false;
};

struct MetalRenderPipelineDesc {
	uint32_t                                color_formats[8]       = {};
	uint32_t                                color_count            = 0;
	uint32_t                                depth_format           = 0; // MTLPixelFormat
	uint32_t                                stencil_format         = 0; // MTLPixelFormat
	uint32_t                                sample_count           = 1;
	uint8_t                                 color_write_masks[8]   = {}; // MTLColorWriteMask
	bool                                    blend_enable[8]        = {};
	uint32_t                                src_color_blend[8]     = {};
	uint32_t                                dst_color_blend[8]     = {};
	uint32_t                                color_blend_op[8]      = {};
	uint32_t                                src_alpha_blend[8]     = {};
	uint32_t                                dst_alpha_blend[8]     = {};
	uint32_t                                alpha_blend_op[8]      = {};
	std::span<const MetalVertexAttributeDesc>    vertex_attributes;
	std::span<const MetalVertexBufferLayoutDesc> vertex_layouts;
	std::span<const MetalSpecConstantValue>      vertex_spec;
	std::span<const MetalSpecConstantValue>      fragment_spec;
	uint32_t                                max_mesh_threads_per_threadgroup = 0;
	bool                                    is_rect_list                     = false;
	MetalPipelineBinaryArchive*             binary_archive                   = nullptr;
	bool*                                   out_cache_hit                    = nullptr;
	const char*                             label                            = nullptr;
};

struct MetalRectListParamMap {
	uint32_t input_location  = 0;
	uint32_t output_location = 0;
	bool     flat            = false;
};

[[nodiscard]] MetalAbiTranslatedShader BuildMetalRectListVertexShader(
    const MetalAbiTranslatedShader&              vs_shader,
    std::span<const MetalVertexAttributeDesc>    vertex_attributes,
    std::span<const MetalVertexBufferLayoutDesc> vertex_layouts,
    std::span<const MetalRectListParamMap>       param_map,
    bool                                         has_pixel_shader);

[[nodiscard]] std::string MetalDeviceArchiveSignature(void* mtl_device);

class MetalRenderPipeline final {
public:
	static std::unique_ptr<MetalRenderPipeline> Compile(
	    void* mtl_device, const MetalAbiTranslatedShader& vertex_or_mesh,
	    const MetalAbiTranslatedShader* fragment, const MetalRenderPipelineDesc& desc,
	    std::string* out_error = nullptr);
	~MetalRenderPipeline();
	KYTY_CLASS_NO_COPY(MetalRenderPipeline);

	[[nodiscard]] bool EncodeArgumentBuffer(bool for_fragment, uint32_t arg_buffer_slot,
	                                        std::span<const MetalArgumentBufferItem> items,
	                                        void* dst_mtl_buffer, uint64_t dst_offset,
	                                        uint64_t*    out_encoded_length = nullptr,
	                                        std::string* out_error          = nullptr) const;
	[[nodiscard]] uint64_t ArgumentBufferLength(bool for_fragment,
	                                            uint32_t arg_buffer_slot) const;
	[[nodiscard]] void*    PipelineHandle() const noexcept { return m_pso; }
	[[nodiscard]] bool     IsMesh() const noexcept { return m_is_mesh; }
	[[nodiscard]] uint32_t MeshThreadgroupX() const noexcept { return m_mesh_tg_x; }
	[[nodiscard]] uint32_t MeshThreadgroupY() const noexcept { return m_mesh_tg_y; }
	[[nodiscard]] uint32_t MeshThreadgroupZ() const noexcept { return m_mesh_tg_z; }
	void                   SetDebugHashes(uint64_t vs_hash, uint64_t fs_hash) noexcept {
		m_vs_hash = vs_hash;
		m_fs_hash = fs_hash;
	}
	[[nodiscard]] uint64_t VertexOrMeshHash() const noexcept { return m_vs_hash; }
	[[nodiscard]] uint64_t FragmentHash() const noexcept { return m_fs_hash; }

private:
	MetalRenderPipeline(void* pso, void* vs_fn, void* fs_fn, bool is_mesh, uint32_t mesh_tg_x,
	                    uint32_t mesh_tg_y, uint32_t mesh_tg_z)
	    : m_pso(pso),
	      m_vs_fn(vs_fn),
	      m_fs_fn(fs_fn),
	      m_is_mesh(is_mesh),
	      m_mesh_tg_x(mesh_tg_x),
	      m_mesh_tg_y(mesh_tg_y),
	      m_mesh_tg_z(mesh_tg_z) {}

	void*    m_pso       = nullptr;
	void*    m_vs_fn     = nullptr;
	void*    m_fs_fn     = nullptr;
	bool     m_is_mesh   = false;
	uint32_t m_mesh_tg_x = 1;
	uint32_t m_mesh_tg_y = 1;
	uint32_t m_mesh_tg_z = 1;
	uint64_t m_vs_hash   = 0;
	uint64_t m_fs_hash   = 0;
};

struct MetalRenderColorAttachmentDesc {
	void*    texture_view    = nullptr;
	bool     clear           = false;
	double   clear_rgba[4]   = {};
	bool     has_clear_u32   = false;
	uint32_t clear_u32[4]    = {};
};

struct MetalRenderDepthAttachmentDesc {
	void*    texture_view  = nullptr;
	bool     has_depth     = false;
	bool     clear_depth   = false;
	double   depth_clear   = 0.0;
	bool     has_stencil   = false;
	bool     clear_stencil = false;
	uint32_t stencil_clear = 0;
};

struct MetalRenderPassDesc {
	MetalRenderColorAttachmentDesc colors[8] {};
	uint32_t                       color_count = 0;
	MetalRenderDepthAttachmentDesc depth_stencil;
	uint32_t                       width  = 0;
	uint32_t                       height = 0;
	uint32_t                       layers = 1;
	uint32_t                       default_sample_count = 1;
};

struct MetalDepthStencilDesc {
	bool     depth_test_enable  = false;
	bool     depth_write_enable = false;
	uint32_t depth_compare      = 7; // MTLCompareFunctionAlways
	bool     stencil_enable     = false;
	struct StencilFace {
		uint32_t fail_op       = 0;
		uint32_t pass_op       = 0;
		uint32_t depth_fail_op = 0;
		uint32_t compare_func  = 7;
		uint32_t read_mask     = 0xffu;
		uint32_t write_mask    = 0xffu;
	} front, back;
};

struct MetalDebugCommandOp {
	uint8_t  kind = 0;
	uint64_t id   = 0;
	uint64_t id2  = 0;
	uint32_t a    = 0;
	uint32_t b    = 0;
	uint32_t c    = 0;
};

class MetalCommandSession final {
public:
	MetalCommandSession() = default;
	~MetalCommandSession();
	KYTY_CLASS_NO_COPY(MetalCommandSession);

	[[nodiscard]] bool Begin(void* mtl_command_queue,
	                         const MetalTimelineEvent* wait_event = nullptr,
	                         uint64_t wait_tick = 0, std::string* out_error = nullptr);
	[[nodiscard]] bool IsActive() const noexcept { return m_cmd_buffer != nullptr; }
	[[nodiscard]] bool IsRenderPassActive() const noexcept { return m_render_encoder != nullptr; }
	[[nodiscard]] void* NativeCommandBuffer() const noexcept { return m_cmd_buffer; }

	void WaitForEvent(const MetalTimelineEvent* wait_event, uint64_t wait_tick);
	void PresentDrawable(void* mtl_drawable);
	void EndActiveEncoder();
	void CopyBuffer(void* dst_mtl_buffer, uint64_t dst_offset, void* src_mtl_buffer,
	                uint64_t src_offset, uint64_t size);
	[[nodiscard]] bool FillBuffer32(void* mtl_device, MetalBuffer& dst_buffer, uint64_t dst_offset,
	                                uint64_t size, uint32_t value,
	                                std::string* out_error = nullptr);
	void UploadTexture2D(void* src_mtl_buffer, uint64_t src_offset, uint64_t bytes_per_row,
	                     uint64_t bytes_per_image, void* dst_mtl_texture, uint32_t mip,
	                     uint32_t slice, uint32_t width, uint32_t height, uint32_t depth);
	void CopyBufferToTextureRegion(void* src_mtl_buffer, uint64_t src_offset,
	                               uint64_t bytes_per_row, uint64_t bytes_per_image,
	                               void* dst_mtl_texture, uint32_t mip, uint32_t slice,
	                               uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
	                               uint32_t width, uint32_t height, uint32_t depth,
	                               uint32_t blit_option = 0);
	void CopyTextureToBufferRegion(void* src_mtl_texture, uint32_t mip, uint32_t slice,
	                               uint32_t src_x, uint32_t src_y, uint32_t src_z,
	                               uint32_t width, uint32_t height, uint32_t depth,
	                               void* dst_mtl_buffer, uint64_t dst_offset,
	                               uint64_t bytes_per_row, uint64_t bytes_per_image,
	                               uint32_t blit_option = 0);
	void CopyTextureRegion(void* src_mtl_texture, uint32_t src_slice, uint32_t src_mip,
	                       uint32_t src_x, uint32_t src_y, uint32_t src_z,
	                       void* dst_mtl_texture, uint32_t dst_slice, uint32_t dst_mip,
	                       uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
	                       uint32_t width, uint32_t height, uint32_t depth);
	void ResolveTexture2D(void* src_mtl_texture, uint32_t src_slice, uint32_t src_mip,
	                      void* dst_mtl_texture, uint32_t dst_slice, uint32_t dst_mip,
	                      uint32_t width, uint32_t height, uint32_t layer_count);
	void ClearTextureColor(void* mtl_texture_view, uint32_t width, uint32_t height,
	                       uint32_t base_mip, uint32_t mip_levels, uint32_t base_slice,
	                       uint32_t slice_count, bool is_3d, const double rgba[4]);
	void ClearTextureDepthStencil(void* mtl_texture_view, uint32_t width, uint32_t height,
	                              uint32_t base_mip, uint32_t mip_levels, uint32_t base_slice,
	                              uint32_t slice_count, bool clear_depth, double depth_val,
	                              bool clear_stencil, uint32_t stencil_val);
	void ReadbackTexture2D(void* src_mtl_texture, uint32_t mip, uint32_t slice, uint32_t width,
	                       uint32_t height, void* dst_mtl_buffer, uint64_t dst_offset,
	                       uint64_t bytes_per_row);

	void BeginRenderPass(const MetalRenderPassDesc& desc);
	void EndRenderPass();
	void SetRenderPipeline(const MetalRenderPipeline& pipeline);
	void SetDepthStencilState(void* mtl_device, const MetalDepthStencilDesc& desc);
	void SetViewport(double x, double y, double w, double h, double znear, double zfar);
	void SetScissor(uint32_t x, uint32_t y, uint32_t w, uint32_t h);
	void SetStencilReferences(uint32_t front_ref, uint32_t back_ref);
	void SetBlendColor(float r, float g, float b, float a);
	void SetDepthBias(float constant_bias, float slope_scale, float clamp);
	void SetCullMode(uint32_t cull_mode);
	void SetFrontFacing(uint32_t winding);
	void SetFillMode(bool wireframe);
	void SetDepthClip(bool clip_enable);
	void SetVertexBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot);
	void SetVertexBytes(const void* data, size_t size, uint32_t slot);
	void SetMeshBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot);
	void SetMeshBytes(const void* data, size_t size, uint32_t slot);
	void SetMeshTexture(void* mtl_texture, uint32_t slot);
	void SetMeshSampler(void* mtl_sampler, uint32_t slot);
	void SetFragmentBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot);
	void SetFragmentBytes(const void* data, size_t size, uint32_t slot);
	void SetFragmentTexture(void* mtl_texture, uint32_t slot);
	void SetFragmentSampler(void* mtl_sampler, uint32_t slot);
	void UseRenderResources(std::span<void* const> mtl_resources, bool writable,
	                        bool vertex_stage, bool fragment_stage, bool mesh_stage = false);
	void DrawPrimitives(uint32_t primitive_type, uint32_t vertex_start, uint32_t vertex_count,
	                    uint32_t instance_count, uint32_t base_instance);
	void DrawIndexedPrimitives(uint32_t primitive_type, uint32_t index_count,
	                           uint32_t index_type_is_u32, void* index_mtl_buffer,
	                           uint64_t index_offset, uint32_t instance_count,
	                           int32_t base_vertex, uint32_t base_instance);
	void DrawMeshThreadgroups(uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);

	void SetComputePipeline(const MetalComputePipeline& pipeline);
	void SetComputeBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot);
	void SetComputeBytes(const void* data, size_t size, uint32_t slot);
	void SetComputeTexture(void* mtl_texture, uint32_t slot);
	void SetComputeSampler(void* mtl_sampler, uint32_t slot);
	void UseComputeResource(void* mtl_resource, bool writable);
	void UseComputeResources(std::span<void* const> mtl_resources, bool writable);
	void ComputeMemoryBarrier(bool buffers, bool textures);
	void DispatchThreadgroups(uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
	void DispatchThreadgroupsIndirect(void* indirect_mtl_buffer, uint64_t offset);

	[[nodiscard]] bool AllocateArgumentSlice(void* mtl_device, uint64_t size,
	                                         void*&    out_mtl_buffer,
	                                         uint64_t& out_offset,
	                                         void**    out_mapped_ptr = nullptr);

	[[nodiscard]] bool Commit(const MetalTimelineEvent* signal_event, uint64_t signal_tick,
	                          bool wait_until_completed, std::string* out_error = nullptr);

private:
	void* EnsureBlitEncoder();
	void* EnsureComputeEncoder();

	void*    m_cmd_buffer      = nullptr;
	void*    m_blit_encoder    = nullptr;
	void*    m_compute_encoder = nullptr;
	void*    m_render_encoder  = nullptr;
	uint32_t m_compute_tg_x    = 1;
	uint32_t m_compute_tg_y    = 1;
	uint32_t m_compute_tg_z    = 1;
	uint32_t m_mesh_tg_x       = 1;
	uint32_t m_mesh_tg_y       = 1;
	uint32_t m_mesh_tg_z       = 1;
	void*              m_arg_slab        = nullptr;
	uint64_t           m_arg_slab_offset = 0;
	uint64_t           m_arg_slab_size   = 0;
	std::vector<void*> m_retired_arg_slabs;
	void*              m_present_drawable = nullptr;
	std::vector<std::pair<void*, uint64_t>> m_debug_waits;
	uint64_t           m_active_cs_hash   = 0;
	uint64_t           m_active_vs_hash   = 0;
	uint64_t           m_active_fs_hash   = 0;
	static constexpr uint32_t MaxDebugOps = 64;
	std::array<MetalDebugCommandOp, MaxDebugOps> m_debug_ops {};
	uint32_t           m_debug_op_total   = 0;

	void RecordDebugOp(uint8_t kind, uint64_t id, uint64_t id2, uint32_t a, uint32_t b,
	                   uint32_t c) noexcept {
		m_debug_ops[m_debug_op_total % MaxDebugOps] = {kind, id, id2, a, b, c};
		++m_debug_op_total;
	}
};

[[nodiscard]] uint64_t MetalGetCurrentAllocatedSize(void* mtl_device) noexcept;
void                   MetalGetLayerDrawableSize(void* ca_metal_layer, uint32_t* out_width,
                                                 uint32_t* out_height) noexcept;
void                   MetalSetLayerDisplaySync(void* ca_metal_layer, bool enabled) noexcept;
[[nodiscard]] bool     MetalAcquireNextDrawable(void* ca_metal_layer, void** out_drawable,
                                                void** out_texture, uint32_t* out_width,
                                                uint32_t* out_height) noexcept;
void                   MetalReleaseDrawable(void** in_out_drawable) noexcept;
void                   MetalWaitQueueIdle(void* mtl_command_queue) noexcept;
void                   MetalDumpPendingCommandBuffers(const MetalTimelineEvent* wait_event,
                                                      uint64_t target_tick,
                                                      uint32_t waited_seconds) noexcept;

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_METAL_METALRUNTIME_H_
