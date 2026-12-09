#include "graphics/metal/metalContext.h"
#include "graphics/metal/metalShaderTranslator.h"

#include "fsr_shaders/fsr_easu_spv.h"
#include "fsr_shaders/fsr_rcas_spv.h"
#include "gpu_blit_shaders/gpu_blit_color_to_ms_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_imgui_hdr_spv.h"
#include "gpu_blit_shaders/gpu_video_out_overlay_spv.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_color_transform_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_demote_d16_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_depth_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_promote_d16_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_prt_3d_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_prt_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_render_target_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard256_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard4_3d_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard4_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard64_3d_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard64_spv.h"

#include <SDL3/SDL.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_failed_tests = 0;

void Check(const char* name, bool cond, const std::string& msg) {
	if (!cond) {
		std::fprintf(stderr, "[fail] %s: %s\n", name, msg.c_str());
		g_failed_tests++;
	}
}

void TestMetalDeviceAndCapabilities() {
	const char* test = "MetalDeviceAndCapabilities";
	std::string error;
	auto        metal = Libs::Graphics::MetalBackend::Create(&error);
	Check(test, metal != nullptr, error.empty() ? "Create returned null" : error);
	if (metal == nullptr) {
		return;
	}

	const auto& caps = metal->Capabilities();
	Check(test, !caps.name.empty(), "device name is empty");
	Check(test, caps.has_unified_memory, "expected Apple Silicon unified memory");
	Check(test, caps.supports_metal3, "expected Metal 3 GPU family support");
	Check(test, caps.supports_mesh_shaders, "expected native Metal mesh shader support");
	Check(test, metal->DeviceHandle() != nullptr && metal->CommandQueueHandle() != nullptr,
	      "missing native device or command queue handles");

	std::printf(
	    "[host]    Metal device: %s (UMA=%d apple8=%d apple9=%d metal3=%d metal4=%d mesh=%d "
	    "barycentric=%d) ok\n",
	    caps.name.c_str(), caps.has_unified_memory ? 1 : 0, caps.supports_apple8 ? 1 : 0,
	    caps.supports_apple9 ? 1 : 0, caps.supports_metal3 ? 1 : 0, caps.supports_metal4 ? 1 : 0,
	    caps.supports_mesh_shaders ? 1 : 0, caps.supports_barycentric ? 1 : 0);
}

void TestMetalComputeUnifiedMemory() {
	const char* test = "MetalComputeUnifiedMemory";
	std::string error;
	auto        metal = Libs::Graphics::MetalBackend::Create(&error);
	Check(test, metal != nullptr, error);
	if (metal == nullptr) {
		return;
	}

	constexpr uint32_t count        = 64;
	constexpr uint32_t expected_sum = count * (count + 1u) / 2u;
	uint32_t           sum          = 0;
	const bool         ok           = metal->DispatchComputeSmoke(count, &sum, &error);
	Check(test, ok, error);
	Check(test, sum == expected_sum,
	      "unexpected UMA compute sum: " + std::to_string(sum) + " vs " +
	          std::to_string(expected_sum));
	if (ok && sum == expected_sum) {
		std::printf("[host]    Metal UMA compute dispatch (%u threads, sum=%u) ok\n", count, sum);
	}
}

void TestMetalMeshShaderPipelineCompile() {
	const char* test = "MetalMeshShaderPipelineCompile";
	std::string error;
	auto        metal = Libs::Graphics::MetalBackend::Create(&error);
	Check(test, metal != nullptr, error);
	if (metal == nullptr) {
		return;
	}

	const bool ok = metal->CompileMeshShaderSmokePipeline(&error);
	Check(test, ok, error);
	if (ok) {
		std::printf("[host]    Metal native [[mesh]] render pipeline compile ok\n");
	}
}

void TestAllEmbeddedSpirvShadersToMetal() {
	const char* test = "AllEmbeddedSpirvShadersToMetal";
	std::string error;
	auto        metal = Libs::Graphics::MetalBackend::Create(&error);
	Check(test, metal != nullptr, error);
	if (metal == nullptr) {
		return;
	}

	struct NamedSpirv {
		const char*               name;
		std::span<const uint32_t> words;
		bool                      flip_y;
	};
	const NamedSpirv shaders[] = {
	    {"gpu_blit_fs_triangle", GPU_BLIT_FS_TRIANGLE_SPV, true},
	    {"gpu_blit_color_to_ms_depth", GPU_BLIT_COLOR_TO_MS_DEPTH_SPV, false},
	    {"gpu_video_out_overlay", GPU_VIDEO_OUT_OVERLAY_SPV, false},
	    {"gpu_imgui_hdr", GPU_IMGUI_HDR_SPV, false},
	    {"fsr_easu", FSR_EASU_SPV, false},
	    {"fsr_rcas", FSR_RCAS_SPV, false},
	    {"fault_buffer_process", FAULT_BUFFER_PROCESS_SPV, false},
	    {"gpu_tiler_standard256", GPU_TILER_STANDARD256_SPV, false},
	    {"gpu_tiler_standard4", GPU_TILER_STANDARD4_SPV, false},
	    {"gpu_tiler_standard4_3d", GPU_TILER_STANDARD4_3D_SPV, false},
	    {"gpu_tiler_standard64", GPU_TILER_STANDARD64_SPV, false},
	    {"gpu_tiler_standard64_3d", GPU_TILER_STANDARD64_3D_SPV, false},
	    {"gpu_tiler_prt", GPU_TILER_PRT_SPV, false},
	    {"gpu_tiler_prt_3d", GPU_TILER_PRT_3D_SPV, false},
	    {"gpu_tiler_render_target", GPU_TILER_RENDER_TARGET_SPV, false},
	    {"gpu_tiler_depth", GPU_TILER_DEPTH_SPV, false},
	    {"gpu_tiler_promote_d16", GPU_TILER_PROMOTE_D16_SPV, false},
	    {"gpu_tiler_demote_d16", GPU_TILER_DEMOTE_D16_SPV, false},
	    {"gpu_tiler_color_transform", GPU_TILER_COLOR_TRANSFORM_SPV, false},
	};

	uint32_t compiled = 0;
	for (const auto& entry: shaders) {
		Libs::Graphics::MetalShaderTranslateOptions opts {};
		opts.msl_major   = 3;
		opts.msl_minor   = 1;
		opts.flip_vert_y = entry.flip_y;

		const auto translated = Libs::Graphics::TranslateSpirvToMsl(entry.words, opts);
		Check(test, translated.ok,
		      std::string(entry.name) + " translate failed: " + translated.error);
		if (!translated.ok) {
			continue;
		}
		std::string compile_err;
		const bool  ok = metal->CompileTranslatedShader(translated, &compile_err);
		Check(test, ok,
		      std::string(entry.name) + " Metal compile failed: " + compile_err + "\n" +
		          translated.msl_source);
		if (ok) {
			compiled++;
		}
	}
	if (compiled == sizeof(shaders) / sizeof(shaders[0])) {
		std::printf("[host]    SPIRV-Cross -> MSL + Metal compile (%u/%u shaders) ok\n", compiled,
		            static_cast<unsigned>(sizeof(shaders) / sizeof(shaders[0])));
	}
}

void TestMetalTexturedPresentFromSpirv() {
	const char* test = "MetalTexturedPresentFromSpirv";
	if (!SDL_Init(SDL_INIT_VIDEO)) {
		Check(test, false, std::string("SDL_Init failed: ") + SDL_GetError());
		return;
	}

	std::string error;
	auto        metal = Libs::Graphics::MetalBackend::Create(&error);
	Check(test, metal != nullptr, error);
	if (metal == nullptr) {
		SDL_Quit();
		return;
	}

	Libs::Graphics::MetalShaderTranslateOptions vs_opts {};
	vs_opts.flip_vert_y = true;
	const auto vs       = Libs::Graphics::TranslateSpirvToMsl(GPU_BLIT_FS_TRIANGLE_SPV, vs_opts);
	const auto fs       = Libs::Graphics::TranslateSpirvToMsl(GPU_VIDEO_OUT_OVERLAY_SPV);
	Check(test, vs.ok && fs.ok, "blit/overlay SPIRV translation failed");

	const uint32_t flags = SDL_WINDOW_METAL | SDL_WINDOW_BORDERLESS | SDL_WINDOW_HIDDEN;
	SDL_Window*    win   = SDL_CreateWindow("KytyPlus Metal Present", 64, 64, flags);
	Check(test, win != nullptr, std::string("SDL_CreateWindow failed: ") + SDL_GetError());
	if (win != nullptr && vs.ok && fs.ok) {
		const bool attached = metal->AttachWindow(win, 64, 64, &error);
		Check(test, attached, error);
		const bool pso_ok = attached && metal->BuildTexturedPresentPipeline(vs, fs, &error);
		Check(test, pso_ok, error);

		// 2x2 RGBA test pattern: top-left=Red, top-right=Green, bottom-left=Blue, bottom-right=White.
		const uint32_t rgba_2x2[4] = {
		    0xff0000ffu, // RGBA: R=255, G=0,   B=0,   A=255 (little-endian ABGR)
		    0xff00ff00u, // RGBA: R=0,   G=255, B=0,   A=255
		    0xffff0000u, // RGBA: R=0,   G=0,   B=255, A=255
		    0xffffffffu, // RGBA: R=255, G=255, B=255, A=255
		};
		const uint64_t tex_id = metal->CreateTexture2D(
		    2, 2, Libs::Graphics::MetalPixelFormat::RGBA8Unorm, rgba_2x2, 8, &error);
		Check(test, tex_id != 0, error);

		if (pso_ok && tex_id != 0) {
			std::vector<uint8_t> readback;
			uint32_t             out_w = 0;
			uint32_t             out_h = 0;
			// overlay_flags = 1 (premultiplied/opaque SDR passthrough)
			const bool drawn = metal->RenderTexturedPresentFrame(
			    tex_id, 1u, Libs::Graphics::MetalFilterMode::Nearest, true, &readback, &out_w,
			    &out_h, &error);
			Check(test, drawn, error);
			Check(test, out_w >= 64 && out_h >= 64 && readback.size() == out_w * out_h * 4u,
			      "invalid readback dimensions");
			if (drawn && out_w >= 64 && out_h >= 64) {
				auto sample_pixel = [&](uint32_t x, uint32_t y) {
					const size_t idx = (static_cast<size_t>(y) * out_w + x) * 4u;
					// Output is BGRA8Unorm: b=idx+0, g=idx+1, r=idx+2, a=idx+3.
					return std::tuple<uint8_t, uint8_t, uint8_t, uint8_t> {
					    readback[idx + 2], readback[idx + 1], readback[idx + 0], readback[idx + 3]};
				};
				const auto [r_tl, g_tl, b_tl, a_tl] = sample_pixel(out_w / 4, out_h / 4);
				const auto [r_tr, g_tr, b_tr, a_tr] = sample_pixel((out_w * 3) / 4, out_h / 4);
				const auto [r_bl, g_bl, b_bl, a_bl] = sample_pixel(out_w / 4, (out_h * 3) / 4);
				const auto [r_br, g_br, b_br, a_br] = sample_pixel((out_w * 3) / 4, (out_h * 3) / 4);

				const bool tl_ok = r_tl > 240 && g_tl < 15 && b_tl < 15 && a_tl > 240;
				const bool tr_ok = r_tr < 15 && g_tr > 240 && b_tr < 15 && a_tr > 240;
				const bool bl_ok = r_bl < 15 && g_bl < 15 && b_bl > 240 && a_bl > 240;
				const bool br_ok = r_br > 240 && g_br > 240 && b_br > 240 && a_br > 240;
				Check(test, tl_ok && tr_ok && bl_ok && br_ok,
				      "quadrant color mismatch after SPIR-V->MSL render");
				if (tl_ok && tr_ok && bl_ok && br_ok) {
					std::printf(
					    "[host]    Metal SPIR-V blit+overlay present & pixel readback (%ux%u) ok\n",
					    out_w, out_h);
				}
			}
		}
		if (tex_id != 0) {
			metal->DestroyTexture(tex_id);
		}
		metal->DetachWindow();
		SDL_DestroyWindow(win);
	}
	SDL_Quit();
}

} // namespace

int main() {
	TestMetalDeviceAndCapabilities();
	TestMetalComputeUnifiedMemory();
	TestMetalMeshShaderPipelineCompile();
	TestAllEmbeddedSpirvShadersToMetal();
	TestMetalTexturedPresentFromSpirv();
	return g_failed_tests == 0 ? 0 : 1;
}
