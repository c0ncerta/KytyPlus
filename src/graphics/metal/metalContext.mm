#include "graphics/metal/metalContext.h"
#include "graphics/metal/metalShaderTranslator.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_metal.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>

namespace Libs::Graphics {

namespace {

std::string DescribeNsError(NSError* error, const char* fallback) {
	if (error != nil && error.localizedDescription != nil) {
		return std::string([error.localizedDescription UTF8String]);
	}
	return fallback != nullptr ? std::string(fallback) : std::string("unknown Metal error");
}

MTLPixelFormat ToMtlPixelFormat(MetalPixelFormat format) noexcept {
	switch (format) {
		case MetalPixelFormat::BGRA8Unorm: return MTLPixelFormatBGRA8Unorm;
		case MetalPixelFormat::RGBA8Unorm: return MTLPixelFormatRGBA8Unorm;
		case MetalPixelFormat::R8Unorm: return MTLPixelFormatR8Unorm;
	}
	return MTLPixelFormatRGBA8Unorm;
}

uint32_t BytesPerPixel(MetalPixelFormat format) noexcept {
	switch (format) {
		case MetalPixelFormat::R8Unorm: return 1;
		case MetalPixelFormat::BGRA8Unorm:
		case MetalPixelFormat::RGBA8Unorm: return 4;
	}
	return 4;
}

MTLLanguageVersion ToMtlLanguageVersion(uint32_t major, uint32_t minor) noexcept {
	if (major >= 3) {
		if (minor >= 2) {
			if (@available(macOS 15.0, *)) {
				return MTLLanguageVersion3_2;
			}
		}
		if (minor >= 1) {
			if (@available(macOS 14.0, *)) {
				return MTLLanguageVersion3_1;
			}
		}
		if (@available(macOS 13.0, *)) {
			return MTLLanguageVersion3_0;
		}
	}
	return MTLLanguageVersion2_4;
}

void PopulateCapabilities(id<MTLDevice> device, MetalDeviceCapabilities& caps) {
	caps.name = device.name != nil ? std::string([device.name UTF8String]) : std::string("Metal");
	caps.registry_id                      = device.registryID;
	caps.recommended_max_working_set_size = device.recommendedMaxWorkingSetSize;
	caps.max_threads_per_threadgroup =
	    static_cast<uint32_t>(device.maxThreadsPerThreadgroup.width);
	caps.has_unified_memory = device.hasUnifiedMemory != NO;
	caps.supported_sample_counts_mask = 1u;
	for (uint32_t samples : {2u, 4u, 8u}) {
		if ([device supportsTextureSampleCount:samples] != NO) {
			caps.supported_sample_counts_mask |= samples;
		}
	}

	if (@available(macOS 13.0, *)) {
		caps.supports_apple8       = [device supportsFamily:MTLGPUFamilyApple8] != NO;
		caps.supports_metal3       = [device supportsFamily:MTLGPUFamilyMetal3] != NO;
		caps.supports_mesh_shaders = caps.supports_metal3;
	}
	if (@available(macOS 14.0, *)) {
		caps.supports_apple9 = [device supportsFamily:MTLGPUFamilyApple9] != NO;
	}
#if defined(__MAC_26_0)
	if (@available(macOS 26.0, *)) {
		caps.supports_metal4 = [device supportsFamily:MTLGPUFamilyMetal4] != NO;
	}
#endif
	if (@available(macOS 10.15, *)) {
		caps.supports_barycentric = device.supportsShaderBarycentricCoordinates != NO;
	}
}

id<MTLFunction> CompileMetalFunction(id<MTLDevice> device, const MetalTranslatedShader& shader,
                                     std::string* out_error) {
	if (!shader.ok || shader.msl_source.empty() || shader.entry_point.empty()) {
		if (out_error != nullptr) {
			*out_error = shader.error.empty() ? "shader translation failed" : shader.error;
		}
		return nil;
	}

	NSString* source = [[NSString alloc] initWithBytes:shader.msl_source.data()
	                                            length:shader.msl_source.size()
	                                          encoding:NSUTF8StringEncoding];
	if (source == nil) {
		if (out_error != nullptr) {
			*out_error = "failed to encode MSL source as NSString";
		}
		return nil;
	}

	MTLCompileOptions* opts = [MTLCompileOptions new];
	opts.languageVersion    = ToMtlLanguageVersion(shader.msl_major, shader.msl_minor);

	NSError*       error   = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:source options:opts error:&error];
	if (library == nil) {
		if (out_error != nullptr) {
			*out_error = DescribeNsError(error, "Metal shader library compile failed");
		}
		return nil;
	}

	NSString* entry_name = [NSString stringWithUTF8String:shader.entry_point.c_str()];
	if (entry_name == nil) {
		if (out_error != nullptr) {
			*out_error = "invalid entry point UTF-8 name";
		}
		return nil;
	}
	id<MTLFunction> fn = [library newFunctionWithName:entry_name];
	if (fn == nil) {
		if (out_error != nullptr) {
			*out_error = "compiled MTLLibrary missing entry point: " + shader.entry_point;
		}
		return nil;
	}

	if (fn.functionConstantsDictionary.count > 0 || !shader.spec_constants.empty()) {
		MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
		for (const auto& sc: shader.spec_constants) {
			if (sc.is_bool) {
				const bool b = sc.default_u32 != 0;
				[cv setConstantValue:&b type:MTLDataTypeBool atIndex:sc.constant_id];
			} else {
				[cv setConstantValue:&sc.default_u32 type:MTLDataTypeUInt atIndex:sc.constant_id];
			}
		}
		fn = [library newFunctionWithName:entry_name constantValues:cv error:&error];
		if (fn == nil && out_error != nullptr) {
			*out_error = DescribeNsError(error, "Metal function constant specialization failed");
		}
	}
	return fn;
}

} // namespace

struct MetalBackend::Impl {
	struct TextureEntry {
		id<MTLTexture>   texture = nil;
		uint32_t         width   = 0;
		uint32_t         height  = 0;
		MetalPixelFormat format  = MetalPixelFormat::RGBA8Unorm;
	};

	id<MTLDevice>                       device                = nil;
	id<MTLCommandQueue>                 command_queue         = nil;
	SDL_MetalView                       metal_view            = nullptr;
	CAMetalLayer*                       layer                 = nil;
	SDL_Window*                         window                = nullptr;
	MetalDeviceCapabilities             capabilities          = {};
	uint64_t                            presented_frames      = 0;
	uint64_t                            next_texture_id       = 1;
	std::unordered_map<uint64_t, TextureEntry> textures;
	id<MTLRenderPipelineState>          present_pso           = nil;
	id<MTLSamplerState>                 nearest_sampler       = nil;
	id<MTLSamplerState>                 linear_sampler        = nil;
	uint32_t                            present_tex_slot      = 0;
	uint32_t                            present_sampler_slot  = 0;
	uint32_t                            present_push_slot     = 0;
	bool                                has_present_push_slot = false;

	~Impl() {
		textures.clear();
		present_pso     = nil;
		nearest_sampler = nil;
		linear_sampler  = nil;
		if (metal_view != nullptr) {
			SDL_Metal_DestroyView(metal_view);
			metal_view = nullptr;
			layer      = nil;
			window     = nullptr;
		}
	}
};

MetalBackend::MetalBackend(std::unique_ptr<Impl> impl): m_impl(std::move(impl)) {}

MetalBackend::~MetalBackend() = default;

std::unique_ptr<MetalBackend> MetalBackend::Create(std::string* out_error) {
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			if (out_error != nullptr) {
				*out_error = "MTLCreateSystemDefaultDevice() returned nil";
			}
			return nullptr;
		}

		id<MTLCommandQueue> queue = [device newCommandQueue];
		if (queue == nil) {
			if (out_error != nullptr) {
				*out_error = "newCommandQueue returned nil";
			}
			return nullptr;
		}

		auto impl           = std::make_unique<Impl>();
		impl->device        = device;
		impl->command_queue = queue;
		PopulateCapabilities(device, impl->capabilities);

		MTLSamplerDescriptor* nearest_desc = [MTLSamplerDescriptor new];
		nearest_desc.minFilter             = MTLSamplerMinMagFilterNearest;
		nearest_desc.magFilter             = MTLSamplerMinMagFilterNearest;
		nearest_desc.sAddressMode          = MTLSamplerAddressModeClampToEdge;
		nearest_desc.tAddressMode          = MTLSamplerAddressModeClampToEdge;
		impl->nearest_sampler              = [device newSamplerStateWithDescriptor:nearest_desc];

		MTLSamplerDescriptor* linear_desc = [MTLSamplerDescriptor new];
		linear_desc.minFilter             = MTLSamplerMinMagFilterLinear;
		linear_desc.magFilter             = MTLSamplerMinMagFilterLinear;
		linear_desc.sAddressMode          = MTLSamplerAddressModeClampToEdge;
		linear_desc.tAddressMode          = MTLSamplerAddressModeClampToEdge;
		impl->linear_sampler              = [device newSamplerStateWithDescriptor:linear_desc];

		return std::unique_ptr<MetalBackend>(new MetalBackend(std::move(impl)));
	}
}

const MetalDeviceCapabilities& MetalBackend::Capabilities() const noexcept {
	return m_impl->capabilities;
}

bool MetalBackend::AttachWindow(SDL_Window* window, uint32_t width, uint32_t height,
                                std::string* out_error) {
	if (window == nullptr) {
		if (out_error != nullptr) {
			*out_error = "AttachWindow called with null SDL_Window";
		}
		return false;
	}

	@autoreleasepool {
		DetachWindow();

		SDL_MetalView view = SDL_Metal_CreateView(window);
		if (view == nullptr) {
			if (out_error != nullptr) {
				const char* sdl_err = SDL_GetError();
				*out_error =
				    std::string("SDL_Metal_CreateView failed: ") + (sdl_err ? sdl_err : "unknown");
			}
			return false;
		}

		void* raw_layer = SDL_Metal_GetLayer(view);
		if (raw_layer == nullptr) {
			SDL_Metal_DestroyView(view);
			if (out_error != nullptr) {
				*out_error = "SDL_Metal_GetLayer returned null";
			}
			return false;
		}

		CAMetalLayer* layer   = (__bridge CAMetalLayer*)raw_layer;
		layer.device          = m_impl->device;
		layer.pixelFormat     = MTLPixelFormatBGRA8Unorm;
		layer.framebufferOnly = NO;
		if (@available(macOS 10.13, *)) {
			layer.displaySyncEnabled = YES;
		}

		m_impl->metal_view = view;
		m_impl->layer      = layer;
		m_impl->window     = window;
		Resize(width, height);
		return true;
	}
}

void MetalBackend::DetachWindow() {
	@autoreleasepool {
		if (m_impl->metal_view != nullptr) {
			SDL_Metal_DestroyView(m_impl->metal_view);
			m_impl->metal_view = nullptr;
			m_impl->layer      = nil;
			m_impl->window     = nullptr;
		}
	}
}

void MetalBackend::Resize(uint32_t width, uint32_t height) {
	if (m_impl->layer == nil) {
		return;
	}

	@autoreleasepool {
		int px_w = static_cast<int>(width);
		int px_h = static_cast<int>(height);
		if (m_impl->window != nullptr) {
			int sdl_w = 0;
			int sdl_h = 0;
			if (SDL_GetWindowSizeInPixels(m_impl->window, &sdl_w, &sdl_h) && sdl_w > 0 &&
			    sdl_h > 0) {
				px_w = sdl_w;
				px_h = sdl_h;
			}
		}
		px_w                       = std::max(px_w, 1);
		px_h                       = std::max(px_h, 1);
		m_impl->layer.drawableSize = CGSizeMake(static_cast<CGFloat>(px_w), static_cast<CGFloat>(px_h));
	}
}

bool MetalBackend::RenderSolidClearFrame(float r, float g, float b, float a,
                                         bool wait_until_completed, std::string* out_error) {
	if (m_impl->layer == nil) {
		if (out_error != nullptr) {
			*out_error = "RenderSolidClearFrame called before AttachWindow";
		}
		return false;
	}

	@autoreleasepool {
		id<CAMetalDrawable> drawable = [m_impl->layer nextDrawable];
		if (drawable == nil) {
			if (out_error != nullptr) {
				*out_error = "CAMetalLayer nextDrawable returned nil";
			}
			return false;
		}

		MTLRenderPassDescriptor* pass        = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = drawable.texture;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor  = MTLClearColorMake(r, g, b, a);

		id<MTLCommandBuffer> cmd = [m_impl->command_queue commandBuffer];
		if (cmd == nil) {
			if (out_error != nullptr) {
				*out_error = "MTLCommandQueue commandBuffer returned nil";
			}
			return false;
		}

		id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
		if (enc == nil) {
			if (out_error != nullptr) {
				*out_error = "renderCommandEncoderWithDescriptor returned nil";
			}
			return false;
		}
		[enc endEncoding];
		[cmd presentDrawable:drawable];
		[cmd commit];
		if (wait_until_completed) {
			[cmd waitUntilCompleted];
			if (cmd.status != MTLCommandBufferStatusCompleted) {
				if (out_error != nullptr) {
					*out_error = DescribeNsError(cmd.error, "clear command buffer did not complete");
				}
				return false;
			}
		}
		m_impl->presented_frames++;
		return true;
	}
}

bool MetalBackend::DispatchComputeSmoke(uint32_t count, uint32_t* out_sum, std::string* out_error) {
	if (count == 0) {
		if (out_sum != nullptr) {
			*out_sum = 0;
		}
		return true;
	}

	@autoreleasepool {
		static NSString* const kComputeSource = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void kyty_smoke_iota(device uint* out_values [[buffer(0)]],
                            constant uint& count [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
	if (gid < count) {
		out_values[gid] = gid + 1u;
	}
}
)";
		NSError*       error   = nil;
		id<MTLLibrary> library = [m_impl->device newLibraryWithSource:kComputeSource
                                                              options:nil
                                                                error:&error];
		if (library == nil) {
			if (out_error != nullptr) {
				*out_error = DescribeNsError(error, "failed to compile compute smoke library");
			}
			return false;
		}

		id<MTLFunction> fn = [library newFunctionWithName:@"kyty_smoke_iota"];
		if (fn == nil) {
			if (out_error != nullptr) {
				*out_error = "missing kyty_smoke_iota function";
			}
			return false;
		}

		id<MTLComputePipelineState> pso =
		    [m_impl->device newComputePipelineStateWithFunction:fn error:&error];
		if (pso == nil) {
			if (out_error != nullptr) {
				*out_error = DescribeNsError(error, "failed to create compute PSO");
			}
			return false;
		}

		const NSUInteger byte_size = static_cast<NSUInteger>(count) * sizeof(uint32_t);
		id<MTLBuffer>    buffer =
		    [m_impl->device newBufferWithLength:byte_size options:MTLResourceStorageModeShared];
		if (buffer == nil) {
			if (out_error != nullptr) {
				*out_error = "failed to allocate shared MTLBuffer";
			}
			return false;
		}
		std::memset(buffer.contents, 0, byte_size);

		id<MTLCommandBuffer>         cmd = [m_impl->command_queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
		if (cmd == nil || enc == nil) {
			if (out_error != nullptr) {
				*out_error = "failed to create Metal compute command encoder";
			}
			return false;
		}

		[enc setComputePipelineState:pso];
		[enc setBuffer:buffer offset:0 atIndex:0];
		[enc setBytes:&count length:sizeof(count) atIndex:1];

		const NSUInteger tg_width =
		    std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, std::max<NSUInteger>(count, 1));
		const MTLSize grid_size = MTLSizeMake(count, 1, 1);
		const MTLSize tg_size   = MTLSizeMake(tg_width, 1, 1);
		[enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
		[enc endEncoding];
		[cmd commit];
		[cmd waitUntilCompleted];

		if (cmd.status != MTLCommandBufferStatusCompleted) {
			if (out_error != nullptr) {
				*out_error = DescribeNsError(cmd.error, "compute command buffer failed");
			}
			return false;
		}

		uint32_t    sum    = 0;
		const auto* values = static_cast<const uint32_t*>(buffer.contents);
		for (uint32_t i = 0; i < count; ++i) {
			sum += values[i];
		}
		if (out_sum != nullptr) {
			*out_sum = sum;
		}
		return true;
	}
}

bool MetalBackend::CompileMeshShaderSmokePipeline(std::string* out_error) {
	if (!m_impl->capabilities.supports_mesh_shaders) {
		if (out_error != nullptr) {
			*out_error = "device does not report Metal 3 mesh shader support";
		}
		return false;
	}

	if (@available(macOS 13.0, *)) {
		@autoreleasepool {
			static NSString* const kMeshSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct SmokeVertex {
	float4 position [[position]];
	float4 color;
};

using SmokeMesh = metal::mesh<SmokeVertex, void, 3, 1, metal::topology::triangle>;

[[mesh]] void kyty_smoke_mesh(SmokeMesh output, uint tid [[thread_index_in_threadgroup]]) {
	if (tid < 3) {
		SmokeVertex v;
		v.position = float4(tid == 1 ? 0.5f : -0.5f, tid == 2 ? 0.5f : -0.5f, 0.0f, 1.0f);
		v.color    = float4(0.15f, 0.65f, 0.95f, 1.0f);
		output.set_vertex(tid, v);
		output.set_index(tid, tid);
	}
	if (tid == 0) {
		output.set_primitive_count(1);
	}
}

[[fragment]] float4 kyty_smoke_frag(SmokeVertex in [[stage_in]]) {
	return in.color;
}
)";
			MTLCompileOptions* opts = [MTLCompileOptions new];
			opts.languageVersion    = MTLLanguageVersion3_0;

			NSError*       error   = nil;
			id<MTLLibrary> library = [m_impl->device newLibraryWithSource:kMeshSource
                                                                  options:opts
                                                                    error:&error];
			if (library == nil) {
				if (out_error != nullptr) {
					*out_error = DescribeNsError(error, "failed to compile MSL3 mesh smoke library");
				}
				return false;
			}

			id<MTLFunction> mesh_fn = [library newFunctionWithName:@"kyty_smoke_mesh"];
			id<MTLFunction> frag_fn = [library newFunctionWithName:@"kyty_smoke_frag"];
			if (mesh_fn == nil || frag_fn == nil) {
				if (out_error != nullptr) {
					*out_error = "missing mesh or fragment function in smoke library";
				}
				return false;
			}

			MTLMeshRenderPipelineDescriptor* desc  = [MTLMeshRenderPipelineDescriptor new];
			desc.meshFunction                      = mesh_fn;
			desc.fragmentFunction                  = frag_fn;
			desc.colorAttachments[0].pixelFormat   = MTLPixelFormatBGRA8Unorm;
			desc.maxTotalThreadsPerMeshThreadgroup = 32;

			id<MTLRenderPipelineState> pso =
			    [m_impl->device newRenderPipelineStateWithMeshDescriptor:desc
			                                                     options:MTLPipelineOptionNone
			                                                  reflection:nil
			                                                       error:&error];
			if (pso == nil) {
				if (out_error != nullptr) {
					*out_error = DescribeNsError(error, "newRenderPipelineStateWithMeshDescriptor failed");
				}
				return false;
			}
			return true;
		}
	}

	if (out_error != nullptr) {
		*out_error = "macOS 13.0+ is required for MTLMeshRenderPipelineDescriptor";
	}
	return false;
}

bool MetalBackend::CompileTranslatedShader(const MetalTranslatedShader& shader,
                                           std::string*                 out_error) {
	@autoreleasepool {
		id<MTLFunction> fn = CompileMetalFunction(m_impl->device, shader, out_error);
		if (fn == nil) {
			return false;
		}
		if (shader.stage == MetalShaderStage::Compute) {
			NSError*                    error = nil;
			id<MTLComputePipelineState> pso =
			    [m_impl->device newComputePipelineStateWithFunction:fn error:&error];
			if (pso == nil) {
				if (out_error != nullptr) {
					*out_error = DescribeNsError(error, "newComputePipelineStateWithFunction failed");
				}
				return false;
			}
		}
		return true;
	}
}

uint64_t MetalBackend::CreateTexture2D(uint32_t width, uint32_t height, MetalPixelFormat format,
                                       const void* initial_pixels, uint32_t bytes_per_row,
                                       std::string* out_error) {
	if (width == 0 || height == 0) {
		if (out_error != nullptr) {
			*out_error = "CreateTexture2D requires positive dimensions";
		}
		return 0;
	}

	@autoreleasepool {
		MTLTextureDescriptor* desc =
		    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:ToMtlPixelFormat(format)
		                                                       width:width
		                                                      height:height
		                                                   mipmapped:NO];
		desc.storageMode = MTLStorageModeShared;
		desc.usage       = MTLTextureUsageShaderRead;

		id<MTLTexture> tex = [m_impl->device newTextureWithDescriptor:desc];
		if (tex == nil) {
			if (out_error != nullptr) {
				*out_error = "newTextureWithDescriptor returned nil";
			}
			return 0;
		}

		const uint64_t id             = m_impl->next_texture_id++;
		m_impl->textures[id]          = Impl::TextureEntry {tex, width, height, format};
		if (initial_pixels != nullptr) {
			const uint32_t row_bytes =
			    bytes_per_row != 0 ? bytes_per_row : width * BytesPerPixel(format);
			if (!UploadTexture2D(id, width, height, initial_pixels, row_bytes, out_error)) {
				m_impl->textures.erase(id);
				return 0;
			}
		}
		return id;
	}
}

bool MetalBackend::UploadTexture2D(uint64_t texture_id, uint32_t width, uint32_t height,
                                   const void* pixels, uint32_t bytes_per_row,
                                   std::string* out_error) {
	if (pixels == nullptr) {
		if (out_error != nullptr) {
			*out_error = "UploadTexture2D called with null pixel buffer";
		}
		return false;
	}

	auto it = m_impl->textures.find(texture_id);
	if (it == m_impl->textures.end() || it->second.texture == nil) {
		if (out_error != nullptr) {
			*out_error = "unknown texture handle";
		}
		return false;
	}
	if (width > it->second.width || height > it->second.height || width == 0 || height == 0) {
		if (out_error != nullptr) {
			*out_error = "UploadTexture2D region out of texture bounds";
		}
		return false;
	}

	@autoreleasepool {
		const uint32_t row_bytes =
		    bytes_per_row != 0 ? bytes_per_row : width * BytesPerPixel(it->second.format);
		[it->second.texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
		                      mipmapLevel:0
		                        withBytes:pixels
		                      bytesPerRow:row_bytes];
		return true;
	}
}

void MetalBackend::DestroyTexture(uint64_t texture_id) {
	@autoreleasepool {
		m_impl->textures.erase(texture_id);
	}
}

bool MetalBackend::BuildTexturedPresentPipeline(const MetalTranslatedShader& vs,
                                                const MetalTranslatedShader& fs,
                                                std::string*                 out_error) {
	@autoreleasepool {
		id<MTLFunction> vert_fn = CompileMetalFunction(m_impl->device, vs, out_error);
		if (vert_fn == nil) {
			return false;
		}
		id<MTLFunction> frag_fn = CompileMetalFunction(m_impl->device, fs, out_error);
		if (frag_fn == nil) {
			return false;
		}

		MTLRenderPipelineDescriptor* desc   = [MTLRenderPipelineDescriptor new];
		desc.vertexFunction                 = vert_fn;
		desc.fragmentFunction               = frag_fn;
		desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

		NSError*                   error = nil;
		id<MTLRenderPipelineState> pso =
		    [m_impl->device newRenderPipelineStateWithDescriptor:desc error:&error];
		if (pso == nil) {
			if (out_error != nullptr) {
				*out_error = DescribeNsError(error, "newRenderPipelineStateWithDescriptor failed");
			}
			return false;
		}

		m_impl->present_pso           = pso;
		m_impl->present_tex_slot      = 0;
		m_impl->present_sampler_slot  = 0;
		m_impl->present_push_slot     = 0;
		m_impl->has_present_push_slot = false;
		for (const auto& binding: fs.bindings) {
			if (binding.kind == MetalBindingKind::SampledImage ||
			    binding.kind == MetalBindingKind::SeparateImage) {
				m_impl->present_tex_slot = binding.msl_index;
				if (binding.kind == MetalBindingKind::SampledImage) {
					m_impl->present_sampler_slot = binding.msl_sampler_index;
				}
			} else if (binding.kind == MetalBindingKind::SeparateSampler) {
				m_impl->present_sampler_slot = binding.msl_index;
			} else if (binding.kind == MetalBindingKind::PushConstant &&
			           binding.msl_index != std::numeric_limits<uint32_t>::max()) {
				m_impl->present_push_slot     = binding.msl_index;
				m_impl->has_present_push_slot = true;
			}
		}
		return true;
	}
}

bool MetalBackend::RenderTexturedPresentFrame(uint64_t texture_id, uint32_t overlay_flags,
                                              MetalFilterMode       filter,
                                              bool                  wait_until_completed,
                                              std::vector<uint8_t>* out_readback_bgra,
                                              uint32_t*             out_readback_w,
                                              uint32_t*             out_readback_h,
                                              std::string*          out_error) {
	if (m_impl->layer == nil || m_impl->present_pso == nil) {
		if (out_error != nullptr) {
			*out_error = "window layer or present pipeline not initialized";
		}
		return false;
	}
	auto it = m_impl->textures.find(texture_id);
	if (it == m_impl->textures.end() || it->second.texture == nil) {
		if (out_error != nullptr) {
			*out_error = "RenderTexturedPresentFrame called with invalid texture_id";
		}
		return false;
	}

	@autoreleasepool {
		id<CAMetalDrawable> drawable = [m_impl->layer nextDrawable];
		if (drawable == nil) {
			if (out_error != nullptr) {
				*out_error = "CAMetalLayer nextDrawable returned nil";
			}
			return false;
		}

		id<MTLTexture>           dst_tex = drawable.texture;
		MTLRenderPassDescriptor* pass    = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = dst_tex;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

		id<MTLCommandBuffer> cmd = [m_impl->command_queue commandBuffer];
		if (cmd == nil) {
			if (out_error != nullptr) {
				*out_error = "MTLCommandQueue commandBuffer returned nil";
			}
			return false;
		}

		id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
		if (enc == nil) {
			if (out_error != nullptr) {
				*out_error = "renderCommandEncoderWithDescriptor returned nil";
			}
			return false;
		}

		[enc setRenderPipelineState:m_impl->present_pso];
		[enc setFragmentTexture:it->second.texture atIndex:m_impl->present_tex_slot];
		id<MTLSamplerState> sampler =
		    (filter == MetalFilterMode::Nearest) ? m_impl->nearest_sampler : m_impl->linear_sampler;
		[enc setFragmentSamplerState:sampler atIndex:m_impl->present_sampler_slot];
		if (m_impl->has_present_push_slot) {
			[enc setFragmentBytes:&overlay_flags
			               length:sizeof(overlay_flags)
			              atIndex:m_impl->present_push_slot];
		}
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[enc endEncoding];

		id<MTLBuffer> readback_buf = nil;
		const uint32_t dst_w        = static_cast<uint32_t>(dst_tex.width);
		const uint32_t dst_h        = static_cast<uint32_t>(dst_tex.height);
		const uint32_t dst_stride   = dst_w * 4u;
		const size_t   dst_bytes    = static_cast<size_t>(dst_stride) * dst_h;
		if (out_readback_bgra != nullptr && dst_bytes > 0) {
			readback_buf =
			    [m_impl->device newBufferWithLength:dst_bytes options:MTLResourceStorageModeShared];
			id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
			if (readback_buf != nil && blit != nil) {
				[blit copyFromTexture:dst_tex
				                  sourceSlice:0
				                  sourceLevel:0
				                 sourceOrigin:MTLOriginMake(0, 0, 0)
				                   sourceSize:MTLSizeMake(dst_w, dst_h, 1)
				                     toBuffer:readback_buf
				            destinationOffset:0
				       destinationBytesPerRow:dst_stride
				     destinationBytesPerImage:dst_bytes];
				[blit endEncoding];
			}
		}

		[cmd presentDrawable:drawable];
		[cmd commit];
		if (wait_until_completed || out_readback_bgra != nullptr) {
			[cmd waitUntilCompleted];
			if (cmd.status != MTLCommandBufferStatusCompleted) {
				if (out_error != nullptr) {
					*out_error = DescribeNsError(cmd.error, "textured present command buffer failed");
				}
				return false;
			}
		}

		if (out_readback_bgra != nullptr && readback_buf != nil) {
			out_readback_bgra->resize(dst_bytes);
			std::memcpy(out_readback_bgra->data(), readback_buf.contents, dst_bytes);
			if (out_readback_w != nullptr) {
				*out_readback_w = dst_w;
			}
			if (out_readback_h != nullptr) {
				*out_readback_h = dst_h;
			}
		}

		m_impl->presented_frames++;
		return true;
	}
}

uint64_t MetalBackend::PresentedFrames() const noexcept {
	return m_impl->presented_frames;
}

void* MetalBackend::DeviceHandle() const noexcept {
	return (__bridge void*)m_impl->device;
}

void* MetalBackend::CommandQueueHandle() const noexcept {
	return (__bridge void*)m_impl->command_queue;
}

void* MetalBackend::MetalLayerHandle() const noexcept {
	return (__bridge void*)m_impl->layer;
}

} // namespace Libs::Graphics
