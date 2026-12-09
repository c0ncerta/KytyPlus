#include "graphics/metal/metalContext.h"
#include "graphics/metal/metalFormat.h"
#include "graphics/metal/metalRuntime.h"
#include "graphics/metal/metalShaderAbi.h"

#include "gpu_blit_shaders/gpu_blit_color_to_ms_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_tiler_shaders/fault_buffer_process_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_render_target_spv.h"
#include "gpu_tiler_shaders/gpu_tiler_standard64_spv.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/utsname.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace Libs::Graphics;

bool Require(bool cond, const char* expr, int line) {
	if (!cond) {
		std::fprintf(stderr, "macos_metal_hito2_tests FAILED at line %d: %s\n", line, expr);
		return false;
	}
	return true;
}

#define REQUIRE(x)                     \
	do {                               \
		if (!Require((x), #x, __LINE__)) { \
			return false;              \
		}                              \
	} while (false)

const MetalAbiBinding* FindBinding(const MetalAbiTranslatedShader& shader, uint32_t set,
                                   uint32_t binding) {
	for (const auto& b: shader.bindings) {
		if (b.descriptor_set == set && b.binding == binding) {
			return &b;
		}
	}
	return nullptr;
}

bool TestTimelineEventAndFillAndCopy(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	auto event = MetalTimelineEvent::Create(device, 0, &error);
	REQUIRE(event != nullptr);
	REQUIRE(event->SignaledValue() == 0);
	REQUIRE(event->WaitUntilSignaled(0, 100));

	constexpr uint64_t kBytes = 4096;
	auto buf_a = MetalBuffer::Create(device, kBytes, true, "Hito2BufA", &error);
	auto buf_b = MetalBuffer::Create(device, kBytes, true, "Hito2BufB", &error);
	auto buf_c = MetalBuffer::Create(device, kBytes, true, "Hito2BufC", &error);
	REQUIRE(buf_a != nullptr && buf_b != nullptr && buf_c != nullptr);
	REQUIRE(buf_a->Mapped() != nullptr);
	REQUIRE(buf_a->GpuAddress() != 0);
	REQUIRE(buf_a->GpuAddress() != buf_b->GpuAddress());

	std::memset(buf_a->Mapped(), 0xAA, kBytes);
	std::memset(buf_b->Mapped(), 0x00, kBytes);
	std::memset(buf_c->Mapped(), 0x00, kBytes);

	// Cmd 1: fill buf_a with repeating byte (0x11111111) + non-uniform 32-bit pattern (0x12345678),
	// copy to buf_b, signal tick 1 (async commit without host wait).
	MetalCommandSession cmd1;
	REQUIRE(cmd1.Begin(queue, nullptr, 0, &error));
	REQUIRE(cmd1.FillBuffer32(device, *buf_a, 0, 2048, 0x11111111u, &error));
	REQUIRE(cmd1.FillBuffer32(device, *buf_a, 2048, 2048, 0x12345678u, &error));
	cmd1.CopyBuffer(buf_b->NativeHandle(), 0, buf_a->NativeHandle(), 0, kBytes);
	REQUIRE(cmd1.Commit(event.get(), 1, false, &error));

	// Cmd 2: wait on tick 1 inside GPU queue, copy buf_b -> buf_c, signal tick 2.
	MetalCommandSession cmd2;
	REQUIRE(cmd2.Begin(queue, event.get(), 1, &error));
	cmd2.CopyBuffer(buf_c->NativeHandle(), 0, buf_b->NativeHandle(), 0, kBytes);
	REQUIRE(cmd2.Commit(event.get(), 2, false, &error));

	REQUIRE(event->WaitUntilSignaled(2, 5000));
	REQUIRE(event->SignaledValue() >= 2);

	const auto* words_c = reinterpret_cast<const uint32_t*>(buf_c->Mapped());
	for (uint32_t i = 0; i < 512; ++i) {
		REQUIRE(words_c[i] == 0x11111111u);
	}
	for (uint32_t i = 512; i < 1024; ++i) {
		REQUIRE(words_c[i] == 0x12345678u);
	}

	std::printf("Metal Hito2a Timeline+Fill32+Copy OK (gpuAddr_A=0x%llx signaled=%llu)\n",
	            static_cast<unsigned long long>(buf_a->GpuAddress()),
	            static_cast<unsigned long long>(event->SignaledValue()));
	return true;
}

bool TestFaultBufferProcessDispatch(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	// fault_buffer_process.comp has aliased binding 1 (uint64_t[] & uint32_t[]).
	// Test Tier 2 Argument Buffers mode.
	MetalAbiOptions abi_opts;
	abi_opts.use_argument_buffers = true;
	const auto translated =
	    TranslateSpirvToMslWithAbi(FAULT_BUFFER_PROCESS_SPV, abi_opts);
	if (!translated.ok) {
		std::fprintf(stderr, "fault_buffer_process translate failed: %s\n", translated.error.c_str());
		return false;
	}
	REQUIRE(translated.uses_argument_buffer);
	const auto* b_fault    = FindBinding(translated, 0, 0);
	const auto* b_download = FindBinding(translated, 0, 1);
	REQUIRE(b_fault != nullptr && b_download != nullptr);

	auto pso = MetalComputePipeline::Compile(device, translated, {}, &error);
	if (!pso) {
		std::fprintf(stderr, "fault_buffer_process Metal compile failed:\n%s\n", error.c_str());
		return false;
	}

	constexpr uint32_t kNumWords  = 64; // 64 * 32 = 2048 pages
	auto fault_buf    = MetalBuffer::Create(device, kNumWords * sizeof(uint32_t), true, "FaultBuf", &error);
	auto download_buf = MetalBuffer::Create(device, 1024 * sizeof(uint64_t), true, "DownloadBuf", &error);
	const uint64_t arg_len = std::max<uint64_t>(256, pso->ArgumentBufferLength(translated.argument_buffer_slot));
	auto arg_buf      = MetalBuffer::Create(device, arg_len, true, "FaultArgBuf", &error);
	REQUIRE(fault_buf && download_buf && arg_buf);

	auto* fault_u32 = reinterpret_cast<uint32_t*>(fault_buf->Mapped());
	std::memset(fault_u32, 0, fault_buf->Size());
	std::memset(download_buf->Mapped(), 0, download_buf->Size());

	// Set fault bits: word 0 bit 3 (page 3), word 5 bit 7 (page 5*32+7 = 167).
	fault_u32[0] = (1u << 3u);
	fault_u32[5] = (1u << 7u);

	const MetalArgumentBufferItem items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b_fault->msl_index, fault_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_download->msl_index, download_buf->NativeHandle(), 0},
	};
	REQUIRE(pso->EncodeArgumentBuffer(translated.argument_buffer_slot, items, arg_buf->NativeHandle(), 0,
	                                  nullptr, &error));

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	cmd.SetComputePipeline(*pso);
	cmd.SetComputeBuffer(arg_buf->NativeHandle(), 0, translated.argument_buffer_slot);
	void* used_res[] = {fault_buf->NativeHandle(), download_buf->NativeHandle()};
	cmd.UseComputeResources(used_res, true);
	cmd.DispatchThreadgroups(kNumWords / 64u, 1, 1);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	// Verify fault words were cleared and download buffer decoded both shifted addresses.
	REQUIRE(fault_u32[0] == 0);
	REQUIRE(fault_u32[5] == 0);
	const auto* dl_u32 = reinterpret_cast<const uint32_t*>(download_buf->Mapped());
	const auto* dl_u64 = reinterpret_cast<const uint64_t*>(download_buf->Mapped());
	REQUIRE(dl_u32[0] == 2u);
	std::array<uint64_t, 2> addrs {dl_u64[1], dl_u64[2]};
	std::sort(addrs.begin(), addrs.end());
	REQUIRE(addrs[0] == (uint64_t {3} << 14u));
	REQUIRE(addrs[1] == (uint64_t {167} << 14u));

	std::printf("Metal Hito2a fault_buffer_process Tier2 dispatch OK (count=%u, 0x%llx, 0x%llx)\n",
	            dl_u32[0], static_cast<unsigned long long>(addrs[0]),
	            static_cast<unsigned long long>(addrs[1]));
	return true;
}

bool TestTilerStandard64Roundtrip(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	MetalAbiOptions abi_opts;
	abi_opts.use_argument_buffers = true;
	const auto translated =
	    TranslateSpirvToMslWithAbi(GPU_TILER_STANDARD64_SPV, abi_opts);
	if (!translated.ok) {
		std::fprintf(stderr, "gpu_tiler_standard64 translate failed: %s\n", translated.error.c_str());
		return false;
	}
	const auto rt_translated =
	    TranslateSpirvToMslWithAbi(GPU_TILER_RENDER_TARGET_SPV, abi_opts);
	REQUIRE(rt_translated.ok);

	const auto* b_in   = FindBinding(translated, 0, 0);
	const auto* b_out  = FindBinding(translated, 0, 1);
	const auto* b_info = FindBinding(translated, 0, 2);
	REQUIRE(b_in && b_out && b_info);

	// Specialize two pipelines: TILE=1 (linear->tiled) and TILE=0 (tiled->linear), ELEMENT_BYTES=4.
	const MetalSpecConstantValue spec_tile[] = {
	    {.constant_id = 0, .value_u32 = 4u, .is_bool = false},
	    {.constant_id = 1, .value_u32 = 1u, .is_bool = false},
	};
	const MetalSpecConstantValue spec_detile[] = {
	    {.constant_id = 0, .value_u32 = 4u, .is_bool = false},
	    {.constant_id = 1, .value_u32 = 0u, .is_bool = false},
	};
	auto pso_tile   = MetalComputePipeline::Compile(device, translated, spec_tile, &error);
	auto pso_detile = MetalComputePipeline::Compile(device, translated, spec_detile, &error);
	auto pso_rt     = MetalComputePipeline::Compile(device, rt_translated, spec_detile, &error);
	if (!pso_tile || !pso_detile || !pso_rt) {
		std::fprintf(stderr, "tiler compile failed: %s\n", error.c_str());
		return false;
	}

	// 128 x 128 x 4 bytes = 65536 bytes (exact one 64KB standard64 block!)
	constexpr uint32_t kW          = 128;
	constexpr uint32_t kH          = 128;
	constexpr uint32_t kTexels     = kW * kH;
	constexpr uint64_t kBufferSize = kTexels * 4u;

	struct Mip {
		uint32_t src_base;
		uint32_t dst_base;
		uint32_t width;
		uint32_t height;
		uint32_t pitch_bytes;
		uint32_t slice_bytes;
		uint32_t tiled_slice_bytes;
		uint32_t blocks_per_row;
		uint32_t surface_z;
		uint32_t tail_x;
		uint32_t tail_y;
		uint32_t num_texels;
	};
	struct TilingInfo {
		uint32_t num_texels      = 0;
		uint32_t color_transform = 0;
		uint32_t padding[2] {};
		Mip      mips[16] {};
	};

	auto src_linear = MetalBuffer::Create(device, kBufferSize, true, "TilerSrcLinear", &error);
	auto tiled_buf  = MetalBuffer::Create(device, kBufferSize, true, "TilerTiled", &error);
	auto dst_linear = MetalBuffer::Create(device, kBufferSize, true, "TilerDstLinear", &error);
	auto info_buf   = MetalBuffer::Create(device, sizeof(TilingInfo), true, "TilingInfo", &error);
	const uint64_t arg_len = std::max<uint64_t>(256, pso_tile->ArgumentBufferLength(translated.argument_buffer_slot));
	auto arg_tile   = MetalBuffer::Create(device, arg_len, true, "TilerArgTile", &error);
	auto arg_detile = MetalBuffer::Create(device, arg_len, true, "TilerArgDetile", &error);
	REQUIRE(src_linear && tiled_buf && dst_linear && info_buf && arg_tile && arg_detile);

	auto* src_u32 = reinterpret_cast<uint32_t*>(src_linear->Mapped());
	for (uint32_t y = 0; y < kH; ++y) {
		for (uint32_t x = 0; x < kW; ++x) {
			src_u32[y * kW + x] = 0xA5000000u ^ (y * 131u + x * 17u);
		}
	}
	std::memset(tiled_buf->Mapped(), 0, kBufferSize);
	std::memset(dst_linear->Mapped(), 0, kBufferSize);

	TilingInfo info {};
	info.num_texels                = kTexels;
	info.color_transform           = 0;
	info.mips[0].src_base          = 0;
	info.mips[0].dst_base          = 0;
	info.mips[0].width             = kW;
	info.mips[0].height            = kH;
	info.mips[0].pitch_bytes       = kW * 4u;
	info.mips[0].slice_bytes       = kBufferSize;
	info.mips[0].tiled_slice_bytes = kBufferSize;
	info.mips[0].blocks_per_row    = 1;
	info.mips[0].surface_z         = 0;
	info.mips[0].tail_x            = 0;
	info.mips[0].tail_y            = 0;
	info.mips[0].num_texels        = kTexels;
	std::memcpy(info_buf->Mapped(), &info, sizeof(info));

	const MetalArgumentBufferItem tile_items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b_in->msl_index, src_linear->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_out->msl_index, tiled_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_info->msl_index, info_buf->NativeHandle(), 0},
	};
	const MetalArgumentBufferItem detile_items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b_in->msl_index, tiled_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_out->msl_index, dst_linear->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_info->msl_index, info_buf->NativeHandle(), 0},
	};
	REQUIRE(pso_tile->EncodeArgumentBuffer(translated.argument_buffer_slot, tile_items,
	                                       arg_tile->NativeHandle(), 0, nullptr, &error));
	REQUIRE(pso_detile->EncodeArgumentBuffer(translated.argument_buffer_slot, detile_items,
	                                         arg_detile->NativeHandle(), 0, nullptr, &error));

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));

	cmd.SetComputePipeline(*pso_tile);
	cmd.SetComputeBuffer(arg_tile->NativeHandle(), 0, translated.argument_buffer_slot);
	void* tile_res[] = {src_linear->NativeHandle(), tiled_buf->NativeHandle(), info_buf->NativeHandle()};
	cmd.UseComputeResources(tile_res, true);
	cmd.DispatchThreadgroups((kTexels + 63u) / 64u, 1, 1);

	cmd.ComputeMemoryBarrier(true, false);

	cmd.SetComputePipeline(*pso_detile);
	cmd.SetComputeBuffer(arg_detile->NativeHandle(), 0, translated.argument_buffer_slot);
	void* detile_res[] = {tiled_buf->NativeHandle(), dst_linear->NativeHandle(), info_buf->NativeHandle()};
	cmd.UseComputeResources(detile_res, true);
	cmd.DispatchThreadgroups((kTexels + 63u) / 64u, 1, 1);

	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	// Verify tiled layout differs from linear (swizzled!) AND final detiled == exact original!
	REQUIRE(std::memcmp(src_linear->Mapped(), tiled_buf->Mapped(), kBufferSize) != 0);
	REQUIRE(std::memcmp(src_linear->Mapped(), dst_linear->Mapped(), kBufferSize) == 0);

	std::printf("Metal Hito2a gpu_tiler_standard64 linear->tiled->linear roundtrip OK (128x128 16384 texels)\n");
	return true;
}

bool TestPs5BdaAndAliasedArraysAndTextures(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	// Assemble a SPIR-V shader mirroring KytyPlus's SpirvEmitter PS5 ABI:
	// - PhysicalStorageBuffer64 + bda_pagetable[page] -> OpConvertUToPtr -> device load
	// - DescriptorSet 0:
	//   - binding 0: TWO aliased storage buffer arrays: uint32[2] & uint64[2] (DecorationAliased)
	//   - binding 1: sampled texture2d<float>[1]
	//   - binding 49: sampler[1]
	//   - binding 51: bda_pagetable (uint64_t[])
	// - PushConstant block (16 bytes): { page_idx, offset_bytes, xor_val, pad }
	static constexpr const char* kSpvAsm = R"(
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpExtension "SPV_KHR_physical_storage_buffer"
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %gl_GlobalInvocationID %buf32_arr %buf64_arr %tex_arr %samp_arr %bda_pt %push
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %gl_GlobalInvocationID BuiltIn GlobalInvocationId

               OpDecorate %buf32_arr DescriptorSet 0
               OpDecorate %buf32_arr Binding 0
               OpDecorate %buf32_arr Aliased
               OpDecorate %buf64_arr DescriptorSet 0
               OpDecorate %buf64_arr Binding 0
               OpDecorate %buf64_arr Aliased
               OpDecorate %tex_arr DescriptorSet 0
               OpDecorate %tex_arr Binding 1
               OpDecorate %samp_arr DescriptorSet 0
               OpDecorate %samp_arr Binding 49
               OpDecorate %bda_pt DescriptorSet 0
               OpDecorate %bda_pt Binding 51

               OpDecorate %rt_u32 ArrayStride 4
               OpMemberDecorate %ssbo32 0 Offset 0
               OpDecorate %ssbo32 Block
               OpDecorate %rt_u64 ArrayStride 8
               OpMemberDecorate %ssbo64 0 Offset 0
               OpDecorate %ssbo64 Block
               OpMemberDecorate %ssbo_bda 0 Offset 0
               OpDecorate %ssbo_bda Block

               OpMemberDecorate %push_t 0 Offset 0
               OpMemberDecorate %push_t 1 Offset 4
               OpMemberDecorate %push_t 2 Offset 8
               OpMemberDecorate %push_t 3 Offset 12
               OpDecorate %push_t Block

       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
        %f32 = OpTypeFloat 32
      %v3u32 = OpTypeVector %u32 3
      %v2f32 = OpTypeVector %f32 2
      %v4f32 = OpTypeVector %f32 4

      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2
      %u32_3 = OpConstant %u32 3
     %f32_05 = OpConstant %f32 0.5
     %f32_00 = OpConstant %f32 0.0
     %f32_255 = OpConstant %f32 255.0
   %uv_center = OpConstantComposite %v2f32 %f32_05 %f32_05

   %ptr_in_v3 = OpTypePointer Input %v3u32
%gl_GlobalInvocationID = OpVariable %ptr_in_v3 Input

     %rt_u32 = OpTypeRuntimeArray %u32
     %ssbo32 = OpTypeStruct %rt_u32
 %arr_ssbo32 = OpTypeArray %ssbo32 %u32_2
 %ptr_ssbo32 = OpTypePointer StorageBuffer %arr_ssbo32
  %buf32_arr = OpVariable %ptr_ssbo32 StorageBuffer

     %rt_u64 = OpTypeRuntimeArray %u64
     %ssbo64 = OpTypeStruct %rt_u64
 %arr_ssbo64 = OpTypeArray %ssbo64 %u32_2
 %ptr_ssbo64 = OpTypePointer StorageBuffer %arr_ssbo64
  %buf64_arr = OpVariable %ptr_ssbo64 StorageBuffer

   %ptr_u32_sb = OpTypePointer StorageBuffer %u32
   %ptr_u64_sb = OpTypePointer StorageBuffer %u64

  %ssbo_bda  = OpTypeStruct %rt_u64
%ptr_bda_pt  = OpTypePointer StorageBuffer %ssbo_bda
     %bda_pt = OpVariable %ptr_bda_pt StorageBuffer

     %img_t  = OpTypeImage %f32 2D 0 0 0 1 Unknown
  %arr_img_t = OpTypeArray %img_t %u32_1
  %ptr_img_t = OpTypePointer UniformConstant %arr_img_t
    %tex_arr = OpVariable %ptr_img_t UniformConstant

    %samp_t  = OpTypeSampler
 %arr_samp_t = OpTypeArray %samp_t %u32_1
 %ptr_samp_t = OpTypePointer UniformConstant %arr_samp_t
   %samp_arr = OpVariable %ptr_samp_t UniformConstant

%sampled_img = OpTypeSampledImage %img_t
%ptr_u_img   = OpTypePointer UniformConstant %img_t
%ptr_u_samp  = OpTypePointer UniformConstant %samp_t

     %push_t = OpTypeStruct %u32 %u32 %u32 %u32
 %ptr_push_t = OpTypePointer PushConstant %push_t
       %push = OpVariable %ptr_push_t PushConstant
%ptr_u32_pc  = OpTypePointer PushConstant %u32

  %phys_u32_p = OpTypePointer PhysicalStorageBuffer %u32

       %main = OpFunction %void None %func
      %entry = OpLabel

      %p_page = OpAccessChain %ptr_u32_pc %push %u32_0
       %page  = OpLoad %u32 %p_page
      %p_off  = OpAccessChain %ptr_u32_pc %push %u32_1
       %off   = OpLoad %u32 %p_off
      %p_xor  = OpAccessChain %ptr_u32_pc %push %u32_2
       %xval  = OpLoad %u32 %p_xor

  ; 1) Look up base gpuAddress in bda_pagetable[page], add offset, cast OpConvertUToPtr, read u32
     %p_bbase = OpAccessChain %ptr_u64_sb %bda_pt %u32_0 %page
       %bbase = OpLoad %u64 %p_bbase
       %off64 = OpUConvert %u64 %off
        %addr = OpIAdd %u64 %bbase %off64
    %phys_ptr = OpConvertUToPtr %phys_u32_p %addr
     %bda_val = OpLoad %u32 %phys_ptr Aligned 4

  ; 2) Sample texture[0] with sampler[0]
   %p_tex     = OpAccessChain %ptr_u_img %tex_arr %u32_0
   %tex_val   = OpLoad %img_t %p_tex
   %p_samp    = OpAccessChain %ptr_u_samp %samp_arr %u32_0
   %samp_val  = OpLoad %samp_t %p_samp
   %si_val    = OpSampledImage %sampled_img %tex_val %samp_val
   %rgba      = OpImageSampleExplicitLod %v4f32 %si_val %uv_center Lod %f32_00
   %r_f       = OpCompositeExtract %f32 %rgba 0
   %r_scaled  = OpFMul %f32 %r_f %f32_255
   %r_u32     = OpConvertFToU %u32 %r_scaled

  ; 3) Write result into buffers[0][0] (32-bit view) and aliased buffers_u64[1][0] (64-bit view)
   %out0_val  = OpBitwiseXor %u32 %bda_val %xval
   %p_out32_0 = OpAccessChain %ptr_u32_sb %buf32_arr %u32_0 %u32_0 %u32_0
                OpStore %p_out32_0 %out0_val
   %p_out32_1 = OpAccessChain %ptr_u32_sb %buf32_arr %u32_0 %u32_0 %u32_1
                OpStore %p_out32_1 %r_u32

   %out64_lo  = OpUConvert %u64 %out0_val
   %out64_hi  = OpShiftLeftLogical %u64 %bbase %u32_0
   %combined  = OpBitwiseXor %u64 %out64_hi %out64_lo
   %p_out64   = OpAccessChain %ptr_u64_sb %buf64_arr %u32_1 %u32_0 %u32_0
                OpStore %p_out64 %combined

                OpReturn
                OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*,
	                             const spv_position_t& pos, const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> spirv;
	if (!tools.Assemble(kSpvAsm, &spirv)) {
		std::fprintf(stderr, "SPIR-V Assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(spirv)) {
		std::fprintf(stderr, "SPIR-V Validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions abi_opts;
	abi_opts.use_argument_buffers = true;
	const auto translated         = TranslateSpirvToMslWithAbi(spirv, abi_opts);
	if (!translated.ok) {
		std::fprintf(stderr, "PS5 ABI translate failed: %s\n", translated.error.c_str());
		return false;
	}
	REQUIRE(translated.uses_argument_buffer);
	REQUIRE(translated.uses_push_constants);
	REQUIRE(translated.uses_physical_storage_buffer);

	const auto* b_bufs = FindBinding(translated, 0, 0);
	const auto* b_tex  = FindBinding(translated, 0, 1);
	const auto* b_samp = FindBinding(translated, 0, 49);
	const auto* b_bda  = FindBinding(translated, 0, 51);
	REQUIRE(b_bufs && b_bufs->count == 2);
	REQUIRE(b_tex && b_samp && b_bda);

	auto pso = MetalComputePipeline::Compile(device, translated, {}, &error);
	if (!pso) {
		std::fprintf(stderr, "PS5 ABI Metal compile failed:\n%s\n", error.c_str());
		return false;
	}

	// Allocate backing buffers: BDA target buffer, out0, out1 (alias target), bda_pagetable, arg_buf.
	auto bda_target = MetalBuffer::Create(device, 4096, true, "BdaTarget", &error);
	auto out0_buf   = MetalBuffer::Create(device, 256, true, "Out0Buf", &error);
	auto out1_buf   = MetalBuffer::Create(device, 256, true, "Out1Buf", &error);
	auto bda_pt_buf = MetalBuffer::Create(device, 64 * sizeof(uint64_t), true, "BdaPagetable", &error);
	const uint64_t arg_len = std::max<uint64_t>(512, pso->ArgumentBufferLength(translated.argument_buffer_slot));
	auto arg_buf    = MetalBuffer::Create(device, arg_len, true, "Ps5ArgBuf", &error);
	REQUIRE(bda_target && out0_buf && out1_buf && bda_pt_buf && arg_buf);

	// Write payload at offset 64 inside BDA target buffer.
	constexpr uint32_t kPageIdx      = 7;
	constexpr uint32_t kByteOffset   = 64;
	constexpr uint32_t kMagicPayload = 0xCAFEBABEu;
	constexpr uint32_t kXorVal       = 0x00FF00FFu;
	std::memset(bda_target->Mapped(), 0, bda_target->Size());
	std::memcpy(bda_target->Mapped() + kByteOffset, &kMagicPayload, sizeof(kMagicPayload));

	std::memset(bda_pt_buf->Mapped(), 0, bda_pt_buf->Size());
	auto* pt_u64        = reinterpret_cast<uint64_t*>(bda_pt_buf->Mapped());
	pt_u64[kPageIdx]    = bda_target->GpuAddress();
	std::memset(out0_buf->Mapped(), 0, out0_buf->Size());
	std::memset(out1_buf->Mapped(), 0, out1_buf->Size());

	// 2x2 RGBA8Unorm texture filled with (200, 100, 50, 255).
	MetalTextureDesc tdesc;
	tdesc.width              = 2;
	tdesc.height             = 2;
	tdesc.pixel_format       = 70; // MTLPixelFormatRGBA8Unorm
	tdesc.usage_shader_read  = true;
	tdesc.shared_storage     = true;
	auto tex                 = MetalTexture::Create(device, tdesc, &error);
	REQUIRE(tex != nullptr);
	auto tex_staging = MetalBuffer::Create(device, 2 * 2 * 4, true, "TexStage", &error);
	REQUIRE(tex_staging != nullptr);
	for (uint32_t i = 0; i < 4; ++i) {
		tex_staging->Mapped()[i * 4 + 0] = 200;
		tex_staging->Mapped()[i * 4 + 1] = 100;
		tex_staging->Mapped()[i * 4 + 2] = 50;
		tex_staging->Mapped()[i * 4 + 3] = 255;
	}

	MetalSamplerDesc sdesc;
	sdesc.min_filter = 0; // Nearest
	sdesc.mag_filter = 0;
	sdesc.mip_filter = 0;
	auto samp        = MetalSampler::Create(device, sdesc, &error);
	REQUIRE(samp != nullptr);

	const MetalArgumentBufferItem items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b_bufs->msl_index + 0, out0_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_bufs->msl_index + 1, out1_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Texture, b_tex->msl_index, tex->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Sampler, b_samp->msl_index, samp->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_bda->msl_index, bda_pt_buf->NativeHandle(), 0},
	};
	REQUIRE(pso->EncodeArgumentBuffer(translated.argument_buffer_slot, items, arg_buf->NativeHandle(),
	                                  0, nullptr, &error));

	struct PushArgs {
		uint32_t page;
		uint32_t offset;
		uint32_t xor_val;
		uint32_t pad;
	} push_args {kPageIdx, kByteOffset, kXorVal, 0};

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	cmd.UploadTexture2D(tex_staging->NativeHandle(), 0, 2 * 4, 2 * 2 * 4, tex->NativeHandle(),
	                    0, 0, 2, 2, 1);
	cmd.SetComputePipeline(*pso);
	cmd.SetComputeBuffer(arg_buf->NativeHandle(), 0, translated.argument_buffer_slot);
	cmd.SetComputeBytes(&push_args, sizeof(push_args), translated.push_constant_slot);
	void* used_res[] = {
	    out0_buf->NativeHandle(),
	    out1_buf->NativeHandle(),
	    bda_pt_buf->NativeHandle(),
	    bda_target->NativeHandle(), // CRITICAL: BDA target buffer marked resident!
	    tex->NativeHandle(),
	};
	cmd.UseComputeResources(used_res, true);
	cmd.DispatchThreadgroups(1, 1, 1);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* out0_u32 = reinterpret_cast<const uint32_t*>(out0_buf->Mapped());
	const auto* out1_u64 = reinterpret_cast<const uint64_t*>(out1_buf->Mapped());
	const uint32_t expected_out0 = kMagicPayload ^ kXorVal;
	const uint64_t expected_out1 = bda_target->GpuAddress() ^ uint64_t {expected_out0};

	REQUIRE(out0_u32[0] == expected_out0);
	REQUIRE(out0_u32[1] == 200u);
	REQUIRE(out1_u64[0] == expected_out1);

	std::printf("Metal Hito2a PS5 BDA+AliasedArrays+Tier2+Texture+PushConst OK "
	            "(out0=0x%08x texR=%u out64=0x%llx)\n",
	            out0_u32[0], out0_u32[1], static_cast<unsigned long long>(out1_u64[0]));
	return true;
}

bool TestHito2bImageClearSwizzleResolveAndRender(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	// 1) sRGB PixelFormatView -> linear view + swizzle view.
	MetalTextureDesc srgb_desc;
	srgb_desc.pixel_format            = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Srgb);
	srgb_desc.texture_type            = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	srgb_desc.width                   = 4;
	srgb_desc.height                  = 4;
	srgb_desc.mip_levels              = 2;
	srgb_desc.usage_shader_read       = true;
	srgb_desc.usage_render_target     = true;
	srgb_desc.usage_pixel_format_view = true;
	srgb_desc.shared_storage          = false;
	auto srgb_tex                     = MetalTexture::Create(device, srgb_desc, &error);
	if (!srgb_tex) {
		std::fprintf(stderr, "sRGB texture create failed: %s\n", error.c_str());
		return false;
	}
	const auto swizzle = MetalSwizzleFromVk(
	    {vk::ComponentSwizzle::eB, vk::ComponentSwizzle::eG, vk::ComponentSwizzle::eR,
	     vk::ComponentSwizzle::eOne});
	auto linear_view = MetalTexture::CreateViewWithSwizzle(
	    srgb_tex->NativeHandle(), MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm),
	    MetalTextureTypeFromViewType(vk::ImageViewType::e2D, 1), 1, 1, 0, 1, swizzle.data(),
	    &error);
	if (!linear_view) {
		std::fprintf(stderr, "sRGB->linear swizzle view failed: %s\n", error.c_str());
		return false;
	}

	// 2) Depth32Float_Stencil8 + X32_Stencil8 view (matching vma.cpp + imageView.cpp).
	MetalTextureDesc ds_desc;
	ds_desc.pixel_format            = MetalPixelFormatFromVk(vk::Format::eD32SfloatS8Uint);
	ds_desc.texture_type            = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	ds_desc.width                   = 4;
	ds_desc.height                  = 4;
	ds_desc.usage_shader_read       = true;
	ds_desc.usage_render_target     = true;
	ds_desc.usage_pixel_format_view = true;
	ds_desc.shared_storage          = false;
	auto ds_tex                     = MetalTexture::Create(device, ds_desc, &error);
	if (!ds_tex) {
		std::fprintf(stderr, "D32S8 texture create failed: %s\n", error.c_str());
		return false;
	}
	auto stencil_view = MetalTexture::CreateView(
	    ds_tex->NativeHandle(),
	    MetalPixelFormatFromVk(vk::Format::eD32SfloatS8Uint, vk::ImageAspectFlagBits::eStencil),
	    MetalTextureTypeFromViewType(vk::ImageViewType::e2D, 1), 0, 1, 0, 1, &error);
	if (!stencil_view) {
		std::fprintf(stderr, "X32_Stencil8 view create failed: %s\n", error.c_str());
		return false;
	}

	// 3) 4x MSAA color + depth textures, plus BlitHelper pipeline (GPU_BLIT_FS_TRIANGLE + COLOR_TO_MS_DEPTH).
	MetalTextureDesc msaa_color_desc;
	msaa_color_desc.pixel_format        = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	msaa_color_desc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 4);
	msaa_color_desc.width               = 4;
	msaa_color_desc.height              = 4;
	msaa_color_desc.sample_count        = 4;
	msaa_color_desc.usage_render_target = true;
	msaa_color_desc.shared_storage      = false;
	auto msaa_color                     = MetalTexture::Create(device, msaa_color_desc, &error);
	REQUIRE(msaa_color != nullptr);

	MetalTextureDesc msaa_depth_desc = msaa_color_desc;
	msaa_depth_desc.pixel_format     = MetalPixelFormatFromVk(vk::Format::eD32Sfloat);
	auto msaa_depth                  = MetalTexture::Create(device, msaa_depth_desc, &error);
	REQUIRE(msaa_depth != nullptr);

	MetalTextureDesc resolved_desc;
	resolved_desc.pixel_format        = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	resolved_desc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	resolved_desc.width               = 4;
	resolved_desc.height              = 4;
	resolved_desc.usage_shader_read   = true;
	resolved_desc.usage_render_target = true;
	resolved_desc.shared_storage      = false;
	auto resolved_tex                 = MetalTexture::Create(device, resolved_desc, &error);
	REQUIRE(resolved_tex != nullptr);

	// 1x RGBA8Unorm source color texture encoding depth=0.25 (via R32Float source for color_to_ms_depth).
	MetalTextureDesc r32f_desc;
	r32f_desc.pixel_format      = MetalPixelFormatFromVk(vk::Format::eR32Sfloat);
	r32f_desc.texture_type      = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	r32f_desc.width             = 4;
	r32f_desc.height            = 4;
	r32f_desc.usage_shader_read = true;
	r32f_desc.shared_storage    = false;
	auto r32f_src               = MetalTexture::Create(device, r32f_desc, &error);
	REQUIRE(r32f_src != nullptr);

	auto r32f_stage    = MetalBuffer::Create(device, 4 * 4 * 4, true, "R32FStage", &error);
	auto readback_rgba = MetalBuffer::Create(device, 4 * 4 * 4, true, "ReadbackRGBA", &error);
	auto readback_d32  = MetalBuffer::Create(device, 4 * 4 * 4, true, "ReadbackD32", &error);
	auto readback_s8   = MetalBuffer::Create(device, 4 * 4, true, "ReadbackS8", &error);
	REQUIRE(r32f_stage && readback_rgba && readback_d32 && readback_s8);
	auto* f32 = reinterpret_cast<float*>(r32f_stage->Mapped());
	for (uint32_t i = 0; i < 16; ++i) {
		f32[i] = 0.625f;
	}

	MetalAbiOptions vs_opts {};
	vs_opts.use_argument_buffers = false;
	vs_opts.flip_vert_y          = true;
	MetalAbiOptions fs_opts {};
	fs_opts.use_argument_buffers = false;
	const auto blit_vs = TranslateSpirvToMslWithAbi(GPU_BLIT_FS_TRIANGLE_SPV, vs_opts);
	const auto blit_fs = TranslateSpirvToMslWithAbi(GPU_BLIT_COLOR_TO_MS_DEPTH_SPV, fs_opts);
	REQUIRE(blit_vs.ok && blit_fs.ok);

	MetalRenderPipelineDesc blit_desc {};
	blit_desc.color_count  = 0;
	blit_desc.depth_format = MetalPixelFormatFromVk(vk::Format::eD32Sfloat);
	blit_desc.sample_count = 4;
	blit_desc.label        = "Hito2bBlitHelperTest";
	auto blit_pso          = MetalRenderPipeline::Compile(device, blit_vs, &blit_fs, blit_desc, &error);
	if (!blit_pso) {
		std::fprintf(stderr, "BlitHelper MetalRenderPipeline failed: %s\n", error.c_str());
		return false;
	}

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	// Clear mip 1 of sRGB texture via linear_view, and full RGBA8 -> readback check.
	const double clear_rgba[4] = {0.25, 0.5, 1.0, 1.0};
	cmd.ClearTextureColor(linear_view->NativeHandle(), 2, 2, 0, 1, 0, 1, false, clear_rgba);

	// Clear MSAA color -> resolve -> readback.
	const double msaa_rgba[4] = {0.0, 1.0, 0.0, 1.0};
	cmd.ClearTextureColor(msaa_color->NativeHandle(), 4, 4, 0, 1, 0, 1, false, msaa_rgba);
	cmd.ResolveTexture2D(msaa_color->NativeHandle(), 0, 0, resolved_tex->NativeHandle(), 0, 0, 4, 4,
	                     1);
	cmd.ReadbackTexture2D(resolved_tex->NativeHandle(), 0, 0, 4, 4, readback_rgba->NativeHandle(),
	                      0, 4 * 4);

	// Clear D32S8 depth & stencil -> readback both depth and stencil aspects cleanly.
	cmd.ClearTextureDepthStencil(ds_tex->NativeHandle(), 4, 4, 0, 1, 0, 1, true, 0.375, true,
	                             0x5Au);
	cmd.CopyTextureToBufferRegion(ds_tex->NativeHandle(), 0, 0, 0, 0, 0, 4, 4, 1,
	                              readback_d32->NativeHandle(), 0, 4 * 4, 4 * 4 * 4, 1);
	cmd.CopyTextureToBufferRegion(ds_tex->NativeHandle(), 0, 0, 0, 0, 0, 4, 4, 1,
	                              readback_s8->NativeHandle(), 0, 4, 16, 2);

	// Exercise BlitHelper render pass into 4x MSAA depth.
	cmd.UploadTexture2D(r32f_stage->NativeHandle(), 0, 4 * 4, 4 * 4 * 4, r32f_src->NativeHandle(),
	                    0, 0, 4, 4, 1);
	MetalRenderPassDesc rp {};
	rp.depth_stencil.texture_view = msaa_depth->NativeHandle();
	rp.depth_stencil.has_depth    = true;
	rp.depth_stencil.clear_depth  = true;
	rp.depth_stencil.depth_clear  = 0.0;
	rp.width                      = 4;
	rp.height                     = 4;
	rp.layers                     = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*blit_pso);
	MetalDepthStencilDesc ds_state {};
	ds_state.depth_test_enable  = true;
	ds_state.depth_write_enable = true;
	ds_state.depth_compare      = 7; // Always
	cmd.SetDepthStencilState(device, ds_state);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);
	cmd.SetFragmentTexture(r32f_src->NativeHandle(),
	                       blit_fs.bindings.empty() ? 0u : blit_fs.bindings[0].msl_index);
	cmd.DrawPrimitives(3 /*Triangle*/, 0, 3, 1, 0);
	cmd.EndRenderPass();

	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* rgba_bytes = readback_rgba->Mapped();
	for (uint32_t i = 0; i < 16; ++i) {
		REQUIRE(rgba_bytes[i * 4 + 0] == 0);
		REQUIRE(rgba_bytes[i * 4 + 1] == 255);
		REQUIRE(rgba_bytes[i * 4 + 2] == 0);
		REQUIRE(rgba_bytes[i * 4 + 3] == 255);
	}
	const auto* d32_vals = reinterpret_cast<const float*>(readback_d32->Mapped());
	const auto* s8_vals  = readback_s8->Mapped();
	for (uint32_t i = 0; i < 16; ++i) {
		REQUIRE(d32_vals[i] == 0.375f);
		REQUIRE(s8_vals[i] == 0x5Au);
	}

	std::printf("Metal Hito2b sRGBView+D32S8+Clear+Resolve+BlitRender OK (rgba=0x%08x d=%.3f s=0x%02x)\n",
	            *reinterpret_cast<const uint32_t*>(rgba_bytes), d32_vals[0], s8_vals[0]);
	return true;
}

bool TestHito2cGraphicsPipelineDynamicStateAndDraw(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	// Vertex SPIR-V: location 0 (vec2 pos), location 1 (vec4 color), push constant (vec4 scale_bias_z)
	static constexpr const char* kVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_Position %in_pos %in_col %out_col %push
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %in_pos Location 0
               OpDecorate %in_col Location 1
               OpDecorate %out_col Location 0
               OpMemberDecorate %push_t 0 Offset 0
               OpDecorate %push_t Block
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
      %v2f32 = OpTypeVector %f32 2
      %v4f32 = OpTypeVector %f32 4
      %u32_0 = OpConstant %u32 0
     %f32_1  = OpConstant %f32 1.0
  %ptr_out4  = OpTypePointer Output %v4f32
  %ptr_in2   = OpTypePointer Input %v2f32
  %ptr_in4   = OpTypePointer Input %v4f32
 %gl_Position = OpVariable %ptr_out4 Output
    %in_pos  = OpVariable %ptr_in2 Input
    %in_col  = OpVariable %ptr_in4 Input
   %out_col  = OpVariable %ptr_out4 Output
     %push_t = OpTypeStruct %v4f32
 %ptr_push_t = OpTypePointer PushConstant %push_t
       %push = OpVariable %ptr_push_t PushConstant
%ptr_pc_v4   = OpTypePointer PushConstant %v4f32
       %main = OpFunction %void None %func
      %entry = OpLabel
        %pos = OpLoad %v2f32 %in_pos
        %col = OpLoad %v4f32 %in_col
      %p_pc  = OpAccessChain %ptr_pc_v4 %push %u32_0
         %pc = OpLoad %v4f32 %p_pc
         %px = OpCompositeExtract %f32 %pos 0
         %py = OpCompositeExtract %f32 %pos 1
         %sx = OpCompositeExtract %f32 %pc 0
         %sy = OpCompositeExtract %f32 %pc 1
         %pz = OpCompositeExtract %f32 %pc 2
         %nx = OpFMul %f32 %px %sx
         %ny = OpFMul %f32 %py %sy
       %clip = OpCompositeConstruct %v4f32 %nx %ny %pz %f32_1
               OpStore %gl_Position %clip
               OpStore %out_col %col
               OpReturn
               OpFunctionEnd
)";

	// Fragment SPIR-V: Tier 2 SSBO binding 56 + PushConstant + vtx out_col -> MRT 0
	static constexpr const char* kFsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_col %out_mrt0 %fs_ssbo %push
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %in_col Location 0
               OpDecorate %out_mrt0 Location 0
               OpDecorate %fs_ssbo DescriptorSet 0
               OpDecorate %fs_ssbo Binding 56
               OpDecorate %rt_f32 ArrayStride 4
               OpMemberDecorate %ssbo_t 0 Offset 0
               OpDecorate %ssbo_t Block
               OpMemberDecorate %push_t 0 Offset 0
               OpDecorate %push_t Block
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
      %v4f32 = OpTypeVector %f32 4
      %u32_0 = OpConstant %u32 0
   %ptr_in4  = OpTypePointer Input %v4f32
  %ptr_out4  = OpTypePointer Output %v4f32
     %in_col = OpVariable %ptr_in4 Input
   %out_mrt0 = OpVariable %ptr_out4 Output
     %rt_f32 = OpTypeRuntimeArray %f32
     %ssbo_t = OpTypeStruct %rt_f32
 %ptr_ssbo_t = OpTypePointer StorageBuffer %ssbo_t
    %fs_ssbo = OpVariable %ptr_ssbo_t StorageBuffer
    %ptr_sb  = OpTypePointer StorageBuffer %f32
     %push_t = OpTypeStruct %v4f32
 %ptr_push_t = OpTypePointer PushConstant %push_t
       %push = OpVariable %ptr_push_t PushConstant
  %ptr_pc_v4 = OpTypePointer PushConstant %v4f32
       %main = OpFunction %void None %func
      %entry = OpLabel
        %col = OpLoad %v4f32 %in_col
      %p_sb  = OpAccessChain %ptr_sb %fs_ssbo %u32_0 %u32_0
       %gain = OpLoad %f32 %p_sb
      %p_pc  = OpAccessChain %ptr_pc_v4 %push %u32_0
         %pc = OpLoad %v4f32 %p_pc
       %b_add = OpCompositeExtract %f32 %pc 3
         %r0 = OpCompositeExtract %f32 %col 0
         %g0 = OpCompositeExtract %f32 %col 1
         %b0 = OpCompositeExtract %f32 %col 2
         %a0 = OpCompositeExtract %f32 %col 3
         %r1 = OpFMul %f32 %r0 %gain
         %b1 = OpFAdd %f32 %b0 %b_add
       %out4 = OpCompositeConstruct %v4f32 %r1 %g0 %b1 %a0
               OpStore %out_mrt0 %out4
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*,
	                             const spv_position_t& pos, const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> vs_spv, fs_spv;
	if (!tools.Assemble(kVsAsm, &vs_spv) || !tools.Assemble(kFsAsm, &fs_spv)) {
		std::fprintf(stderr, "Hito2c SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	REQUIRE(tools.Validate(vs_spv) && tools.Validate(fs_spv));

	MetalAbiOptions abi_opts {};
	abi_opts.use_argument_buffers = true;
	const auto vs_abi = TranslateSpirvToMslWithAbi(vs_spv, abi_opts);
	const auto fs_abi = TranslateSpirvToMslWithAbi(fs_spv, abi_opts);
	REQUIRE(vs_abi.ok && fs_abi.ok);
	REQUIRE(vs_abi.uses_push_constants && fs_abi.uses_argument_buffer && fs_abi.uses_push_constants);

	const MetalVertexAttributeDesc vattrs[] = {
	    {0, vs_abi.vertex_buffer_base_slot, MetalVertexFormatFromVk(vk::Format::eR32G32Sfloat), 0},
	    {1, vs_abi.vertex_buffer_base_slot, MetalVertexFormatFromVk(vk::Format::eR8G8B8A8Unorm),
	     8},
	};
	const MetalVertexBufferLayoutDesc vlayouts[] = {
	    {vs_abi.vertex_buffer_base_slot, 12, false},
	};

	MetalRenderPipelineDesc pdesc {};
	pdesc.color_count          = 1;
	pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc.color_write_masks[0] = 0x0Fu;
	pdesc.depth_format         = MetalPixelFormatFromVk(vk::Format::eD32SfloatS8Uint,
	                                                    vk::ImageAspectFlagBits::eDepth);
	pdesc.stencil_format       = MetalPixelFormatFromVk(
        vk::Format::eD32SfloatS8Uint,
        vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil);
	pdesc.sample_count      = 1;
	pdesc.vertex_attributes = vattrs;
	pdesc.vertex_layouts    = vlayouts;
	pdesc.label             = "Hito2cTier2RenderPipeline";
	auto pso                = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
	if (!pso) {
		std::fprintf(stderr, "Hito2c MetalRenderPipeline compile failed: %s\n", error.c_str());
		return false;
	}

	struct Vertex {
		float   x, y;
		uint8_t r, g, b, a;
	};
	// Fullscreen quad via 2 indexed triangles: vertex rgba=(128, 64, 0, 255)
	const Vertex verts[4] = {
	    {-1.0f, -1.0f, 128, 64, 0, 255},
	    {1.0f, -1.0f, 128, 64, 0, 255},
	    {-1.0f, 1.0f, 128, 64, 0, 255},
	    {1.0f, 1.0f, 128, 64, 0, 255},
	};
	const uint16_t indices[6] = {0, 1, 2, 2, 1, 3};

	auto vb       = MetalBuffer::Create(device, sizeof(verts), true, "Hito2cVB", &error);
	auto ib       = MetalBuffer::Create(device, sizeof(indices), true, "Hito2cIB", &error);
	auto fs_ssbo  = MetalBuffer::Create(device, 64, true, "Hito2cFsSSBO", &error);
	auto rb_color = MetalBuffer::Create(device, 4 * 4 * 4, true, "Hito2cRBColor", &error);
	auto rb_depth = MetalBuffer::Create(device, 4 * 4 * 4, true, "Hito2cRBDepth", &error);
	REQUIRE(vb && ib && fs_ssbo && rb_color && rb_depth);
	std::memcpy(vb->Mapped(), verts, sizeof(verts));
	std::memcpy(ib->Mapped(), indices, sizeof(indices));
	const float gain = 0.5f; // halves R 128 -> ~64
	std::memcpy(fs_ssbo->Mapped(), &gain, sizeof(gain));

	MetalTextureDesc col_tdesc;
	col_tdesc.pixel_format        = pdesc.color_formats[0];
	col_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	col_tdesc.width               = 4;
	col_tdesc.height              = 4;
	col_tdesc.usage_render_target = true;
	col_tdesc.shared_storage      = false;
	auto col_rt                   = MetalTexture::Create(device, col_tdesc, &error);
	REQUIRE(col_rt != nullptr);

	MetalTextureDesc ds_tdesc;
	ds_tdesc.pixel_format        = pdesc.depth_format;
	ds_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	ds_tdesc.width               = 4;
	ds_tdesc.height              = 4;
	ds_tdesc.usage_render_target = true;
	ds_tdesc.shared_storage      = false;
	auto ds_rt                   = MetalTexture::Create(device, ds_tdesc, &error);
	REQUIRE(ds_rt != nullptr);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));

	MetalRenderPassDesc rp {};
	rp.color_count                 = 1;
	rp.colors[0].texture_view      = col_rt->NativeHandle();
	rp.colors[0].clear             = true;
	rp.colors[0].clear_rgba[3]     = 1.0;
	rp.depth_stencil.texture_view  = ds_rt->NativeHandle();
	rp.depth_stencil.has_depth     = true;
	rp.depth_stencil.clear_depth   = true;
	rp.depth_stencil.depth_clear   = 1.0;
	rp.depth_stencil.has_stencil   = true;
	rp.depth_stencil.clear_stencil = true;
	rp.depth_stencil.stencil_clear = 0;
	rp.width                       = 4;
	rp.height                      = 4;
	rp.layers                      = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*pso);
	cmd.SetCullMode(0);
	cmd.SetFrontFacing(1);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);

	MetalDepthStencilDesc ds_state {};
	ds_state.depth_test_enable  = true;
	ds_state.depth_write_enable = true;
	ds_state.depth_compare      = 1; // MTLCompareFunctionLess
	cmd.SetDepthStencilState(device, ds_state);

	const float push_pc[4] = {1.0f, 1.0f, 0.25f /*depth*/, 0.75f /*blue_add*/};
	cmd.SetVertexBuffer(vb->NativeHandle(), 0, vs_abi.vertex_buffer_base_slot);
	cmd.SetVertexBytes(push_pc, sizeof(push_pc), vs_abi.push_constant_slot);

	const auto* fs_b_ssbo = FindBinding(fs_abi, 0, 56);
	REQUIRE(fs_b_ssbo != nullptr);
	const uint64_t arg_len = pso->ArgumentBufferLength(true, fs_abi.argument_buffer_slot);
	REQUIRE(arg_len > 0);
	void*    arg_mtl = nullptr;
	uint64_t arg_off = 0;
	REQUIRE(cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off));
	const MetalArgumentBufferItem fs_items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, fs_b_ssbo->msl_index, fs_ssbo->NativeHandle(), 0},
	};
	REQUIRE(pso->EncodeArgumentBuffer(true, fs_abi.argument_buffer_slot, fs_items, arg_mtl, arg_off,
	                                  nullptr, &error));
	cmd.SetFragmentBuffer(arg_mtl, arg_off, fs_abi.argument_buffer_slot);
	cmd.SetFragmentBytes(push_pc, sizeof(push_pc), fs_abi.push_constant_slot);
	void* res[] = {fs_ssbo->NativeHandle()};
	cmd.UseRenderResources(res, false, false, true);

	cmd.DrawIndexedPrimitives(3 /*Triangle*/, 6, 0 /*u16*/, ib->NativeHandle(), 0, 1, 0, 0);
	cmd.EndRenderPass();

	cmd.ReadbackTexture2D(col_rt->NativeHandle(), 0, 0, 4, 4, rb_color->NativeHandle(), 0, 4 * 4);
	cmd.CopyTextureToBufferRegion(ds_rt->NativeHandle(), 0, 0, 0, 0, 0, 4, 4, 1,
	                              rb_depth->NativeHandle(), 0, 4 * 4, 4 * 4 * 4, 1);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* px = rb_color->Mapped();
	const auto* dz = reinterpret_cast<const float*>(rb_depth->Mapped());
	for (uint32_t i = 0; i < 16; ++i) {
		// R: 0.5 * (128/255) ~= 64, G: 64, B: 0.75 * 255 ~= 191, A: 255
		REQUIRE(px[i * 4 + 0] >= 62 && px[i * 4 + 0] <= 66);
		REQUIRE(px[i * 4 + 1] >= 63 && px[i * 4 + 1] <= 65);
		REQUIRE(px[i * 4 + 2] >= 189 && px[i * 4 + 2] <= 193);
		REQUIRE(px[i * 4 + 3] == 255);
		REQUIRE(dz[i] == 0.25f);
	}

	std::printf("Metal Hito2c Tier2 RenderPipeline+StageIn+DepthStencil+Push+IndexedDraw OK "
	            "(px=%u,%u,%u,%u z=%.2f)\n",
	            px[0], px[1], px[2], px[3], dz[0]);
	return true;
}

bool TestPs5BufferSizeConstantsOpArrayLength(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	static constexpr const char* kSpvAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf_a %buf_b %out_buf
               OpExecutionMode %main LocalSize 1 1 1

               OpDecorate %buf_a DescriptorSet 0
               OpDecorate %buf_a Binding 0
               OpDecorate %buf_b DescriptorSet 0
               OpDecorate %buf_b Binding 1
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 2

               OpDecorate %rt_u32 ArrayStride 4
               OpMemberDecorate %ssbo_plain 0 Offset 0
               OpDecorate %ssbo_plain Block
               OpMemberDecorate %ssbo_header 0 Offset 0
               OpMemberDecorate %ssbo_header 1 Offset 16
               OpDecorate %ssbo_header Block

       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %u32 = OpTypeInt 32 0
      %v4u32 = OpTypeVector %u32 4
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2

     %rt_u32 = OpTypeRuntimeArray %u32
 %ssbo_plain = OpTypeStruct %rt_u32
%ssbo_header = OpTypeStruct %v4u32 %rt_u32

  %ptr_plain = OpTypePointer StorageBuffer %ssbo_plain
 %ptr_header = OpTypePointer StorageBuffer %ssbo_header
 %ptr_u32_sb = OpTypePointer StorageBuffer %u32

      %buf_a = OpVariable %ptr_plain StorageBuffer
      %buf_b = OpVariable %ptr_header StorageBuffer
    %out_buf = OpVariable %ptr_plain StorageBuffer

       %main = OpFunction %void None %func
      %entry = OpLabel
      %len_a = OpArrayLength %u32 %buf_a 0
      %len_b = OpArrayLength %u32 %buf_b 1
    %len_out = OpArrayLength %u32 %out_buf 0
       %p_o0 = OpAccessChain %ptr_u32_sb %out_buf %u32_0 %u32_0
               OpStore %p_o0 %len_a
       %p_o1 = OpAccessChain %ptr_u32_sb %out_buf %u32_0 %u32_1
               OpStore %p_o1 %len_b
       %p_o2 = OpAccessChain %ptr_u32_sb %out_buf %u32_0 %u32_2
               OpStore %p_o2 %len_out
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*,
	                             const spv_position_t& pos, const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> spv;
	if (!tools.Assemble(kSpvAsm, &spv)) {
		std::fprintf(stderr, "OpArrayLength SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(spv)) {
		std::fprintf(stderr, "1DQuerySize SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions abi_opts {};
	abi_opts.use_argument_buffers = true;
	const auto translated         = TranslateSpirvToMslWithAbi(spv, abi_opts);
	if (!translated.ok) {
		std::fprintf(stderr, "OpArrayLength ABI translate failed: %s\n",
		             translated.error.c_str());
		return false;
	}
	REQUIRE(translated.uses_argument_buffer);
	REQUIRE(translated.uses_buffer_size_buffer);
	REQUIRE(translated.buffer_size_arg_id != UINT32_MAX);
	REQUIRE(translated.buffer_size_count > 0);

	const auto* b0   = FindBinding(translated, 0, 0);
	const auto* b1   = FindBinding(translated, 0, 1);
	const auto* b_out = FindBinding(translated, 0, 2);
	REQUIRE(b0 != nullptr && b1 != nullptr && b_out != nullptr);

	auto pso = MetalComputePipeline::Compile(device, translated, {}, &error);
	if (!pso) {
		std::fprintf(stderr, "OpArrayLength compute PSO failed: %s\n", error.c_str());
		return false;
	}

	constexpr uint32_t kSizeA    = 256u;
	constexpr uint32_t kBackingB = 768u;
	constexpr uint32_t kOffsetB  = 256u;
	constexpr uint32_t kRangeB   = 512u;
	constexpr uint32_t kSizeOut  = 128u;

	auto buf_a   = MetalBuffer::Create(device, kSizeA, true, "BufSizeA", &error);
	auto buf_b   = MetalBuffer::Create(device, kBackingB, true, "BufSizeB", &error);
	auto out_buf = MetalBuffer::Create(device, kSizeOut, true, "BufSizeOut", &error);
	REQUIRE(buf_a && buf_b && out_buf);
	std::memset(buf_a->Mapped(), 0, kSizeA);
	std::memset(buf_b->Mapped(), 0, kBackingB);
	std::memset(out_buf->Mapped(), 0, kSizeOut);

	const uint32_t size_entries =
	    std::max<uint32_t>({translated.buffer_size_count, b0->msl_index + 1u,
	                        b1->msl_index + 1u, b_out->msl_index + 1u});
	std::vector<uint32_t> buffer_sizes(size_entries, 0u);
	buffer_sizes[b0->msl_index]    = kSizeA;
	buffer_sizes[b1->msl_index]    = kRangeB;
	buffer_sizes[b_out->msl_index] = kSizeOut;

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	cmd.SetComputePipeline(*pso);

	void*    size_mtl = nullptr;
	uint64_t size_off = 0;
	void*    size_cpu = nullptr;
	REQUIRE(cmd.AllocateArgumentSlice(device, buffer_sizes.size() * sizeof(uint32_t), size_mtl,
	                                  size_off, &size_cpu));
	REQUIRE(size_cpu != nullptr);
	std::memcpy(size_cpu, buffer_sizes.data(), buffer_sizes.size() * sizeof(uint32_t));

	const uint64_t arg_len = pso->ArgumentBufferLength(translated.argument_buffer_slot);
	REQUIRE(arg_len > 0);
	void*    arg_mtl = nullptr;
	uint64_t arg_off = 0;
	REQUIRE(cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off));

	const MetalArgumentBufferItem items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b0->msl_index, buf_a->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b1->msl_index, buf_b->NativeHandle(), kOffsetB},
	    {MetalArgumentBufferItem::Type::Buffer, b_out->msl_index, out_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, translated.buffer_size_arg_id, size_mtl, size_off},
	};
	REQUIRE(pso->EncodeArgumentBuffer(translated.argument_buffer_slot, items, arg_mtl, arg_off,
	                                  nullptr, &error));
	cmd.SetComputeBuffer(arg_mtl, arg_off, translated.argument_buffer_slot);
	void* ro_res[] = {buf_a->NativeHandle(), buf_b->NativeHandle(), size_mtl};
	void* rw_res[] = {out_buf->NativeHandle()};
	cmd.UseComputeResources(ro_res, false);
	cmd.UseComputeResources(rw_res, true);
	cmd.DispatchThreadgroups(1, 1, 1);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* out_u32 = reinterpret_cast<const uint32_t*>(out_buf->Mapped());
	// buf_a: 256 / 4 = 64; buf_b: (512 - 16) / 4 = 124; out_buf: 128 / 4 = 32
	REQUIRE(out_u32[0] == 64u);
	REQUIRE(out_u32[1] == 124u);
	REQUIRE(out_u32[2] == 32u);

	std::printf("Metal spvBufferSizeConstants OpArrayLength OK (lens=%u, %u, %u)\n", out_u32[0],
	            out_u32[1], out_u32[2]);
	return true;
}

bool TestMetalBlockTexelViewAndCrossBlockCopy(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	vk::ImageFormatProperties props {};
	REQUIRE(MetalQueryImageFormatProperties(
	            device, vk::Format::eBc3SrgbBlock, vk::ImageType::e2D,
	            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
	            vk::ImageCreateFlagBits::eBlockTexelViewCompatible |
	                vk::ImageCreateFlagBits::eMutableFormat,
	            &props) == vk::Result::eErrorFormatNotSupported);
	REQUIRE(MetalQueryImageFormatProperties(
	            device, vk::Format::eBc3SrgbBlock, vk::ImageType::e2D,
	            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage,
	            vk::ImageCreateFlagBits::eMutableFormat,
	            &props) == vk::Result::eErrorFormatNotSupported);
	REQUIRE(MetalQueryImageFormatProperties(
	            device, vk::Format::eBc3SrgbBlock, vk::ImageType::e2D,
	            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc |
	                vk::ImageUsageFlagBits::eTransferDst,
	            vk::ImageCreateFlagBits::eMutableFormat, &props) == vk::Result::eSuccess);
	REQUIRE(MetalQueryImageFormatProperties(
	            device, vk::Format::eR32G32B32A32Uint, vk::ImageType::e2D,
	            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
	                vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst,
	            {}, &props) == vk::Result::eSuccess);

	// Cross-block roundtrip: Buffer -> RGBA32Uint (2x2) -> Buffer -> BC3_RGBA_sRGB (8x8 mips 0..1) -> Buffer.
	MetalTextureDesc u32x4_desc;
	u32x4_desc.pixel_format      = MetalPixelFormatFromVk(vk::Format::eR32G32B32A32Uint);
	u32x4_desc.texture_type      = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	u32x4_desc.width             = 2;
	u32x4_desc.height            = 2;
	u32x4_desc.mip_levels        = 1;
	u32x4_desc.usage_shader_read = true;
	u32x4_desc.shared_storage    = false;
	auto u32x4_tex               = MetalTexture::Create(device, u32x4_desc, &error);
	REQUIRE(u32x4_tex != nullptr);

	MetalTextureDesc bc3_desc;
	bc3_desc.pixel_format            = MetalPixelFormatFromVk(vk::Format::eBc3SrgbBlock);
	bc3_desc.texture_type            = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	bc3_desc.width                   = 8;
	bc3_desc.height                  = 8;
	bc3_desc.mip_levels              = 2;
	bc3_desc.usage_shader_read       = true;
	bc3_desc.usage_pixel_format_view = true;
	bc3_desc.shared_storage          = false;
	auto bc3_tex                     = MetalTexture::Create(device, bc3_desc, &error);
	REQUIRE(bc3_tex != nullptr);

	// 8x8 BC3 mip 0 = 4 blocks = 64B (bpr=32); 4x4 mip 1 = 1 block = 16B (bpr=16).
	constexpr uint32_t kTotalBytes = 80u;
	auto src_buf = MetalBuffer::Create(device, kTotalBytes, true, "BC3Src", &error);
	auto mid_buf = MetalBuffer::Create(device, 64u, true, "BC3Mid", &error);
	auto dst_buf = MetalBuffer::Create(device, kTotalBytes, true, "BC3Dst", &error);
	REQUIRE(src_buf && mid_buf && dst_buf);
	for (uint32_t i = 0; i < kTotalBytes; ++i) {
		src_buf->Mapped()[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
	}
	std::memset(mid_buf->Mapped(), 0, 64u);
	std::memset(dst_buf->Mapped(), 0, kTotalBytes);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	cmd.CopyBufferToTextureRegion(src_buf->NativeHandle(), 0, 32, 64, u32x4_tex->NativeHandle(),
	                              0, 0, 0, 0, 0, 2, 2, 1);
	cmd.CopyTextureToBufferRegion(u32x4_tex->NativeHandle(), 0, 0, 0, 0, 0, 2, 2, 1,
	                              mid_buf->NativeHandle(), 0, 32, 64);
	cmd.CopyBufferToTextureRegion(mid_buf->NativeHandle(), 0, 32, 64, bc3_tex->NativeHandle(), 0,
	                              0, 0, 0, 0, 8, 8, 1);
	cmd.CopyBufferToTextureRegion(src_buf->NativeHandle(), 64, 16, 16, bc3_tex->NativeHandle(), 1,
	                              0, 0, 0, 0, 4, 4, 1);
	cmd.CopyTextureToBufferRegion(bc3_tex->NativeHandle(), 0, 0, 0, 0, 0, 8, 8, 1,
	                              dst_buf->NativeHandle(), 0, 32, 64);
	cmd.CopyTextureToBufferRegion(bc3_tex->NativeHandle(), 1, 0, 0, 0, 0, 4, 4, 1,
	                              dst_buf->NativeHandle(), 64, 16, 16);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	REQUIRE(std::memcmp(src_buf->Mapped(), mid_buf->Mapped(), 64u) == 0);
	REQUIRE(std::memcmp(src_buf->Mapped(), dst_buf->Mapped(), kTotalBytes) == 0);

	std::printf("Metal BlockTexelView rejection + BC3<->RGBA32Uint cross-block copy OK\n");
	return true;
}


bool TestHito3MeshPipelineAndDraw(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	REQUIRE(backend.Capabilities().supports_mesh_shaders);

	// Mesh SPIR-V (SPV_EXT_mesh_shader): Tier 2 SSBO (set 0 binding 0) + PushConstant
	// Emits a fullscreen quad (4 vertices, 2 triangles) via drawMeshThreadgroups.
	static constexpr const char* kMeshAsm = R"(
               OpCapability Shader
               OpCapability MeshShadingEXT
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %main "main" %lidx %positions %out_col %indices %ms_ssbo %push
               OpExecutionMode %main LocalSize 32 1 1
               OpExecutionMode %main OutputVertices 4
               OpExecutionMode %main OutputPrimitivesEXT 2
               OpExecutionMode %main OutputTrianglesEXT
               OpDecorate %lidx BuiltIn LocalInvocationIndex
               OpDecorate %positions BuiltIn Position
               OpDecorate %out_col Location 0
               OpDecorate %indices BuiltIn PrimitiveTriangleIndicesEXT
               OpDecorate %ms_ssbo DescriptorSet 0
               OpDecorate %ms_ssbo Binding 0
               OpDecorate %rt_f32 ArrayStride 4
               OpMemberDecorate %ssbo_t 0 Offset 0
               OpDecorate %ssbo_t Block
               OpMemberDecorate %push_t 0 Offset 0
               OpDecorate %push_t Block
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
       %bool = OpTypeBool
      %v4f32 = OpTypeVector %f32 4
      %v3u32 = OpTypeVector %u32 3
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2
      %u32_3 = OpConstant %u32 3
      %u32_4 = OpConstant %u32 4
      %f32_0 = OpConstant %f32 0.0
      %f32_1 = OpConstant %f32 1.0
      %f32_m = OpConstant %f32 -1.0
     %tri0_c = OpConstantComposite %v3u32 %u32_0 %u32_1 %u32_2
     %tri1_c = OpConstantComposite %v3u32 %u32_2 %u32_1 %u32_3
     %arr4v4 = OpTypeArray %v4f32 %u32_4
     %arr2v3 = OpTypeArray %v3u32 %u32_2
    %ptr_in  = OpTypePointer Input %u32
   %ptr_pos  = OpTypePointer Output %arr4v4
   %ptr_idx  = OpTypePointer Output %arr2v3
   %ptr_ov4  = OpTypePointer Output %v4f32
   %ptr_ov3u = OpTypePointer Output %v3u32
       %lidx = OpVariable %ptr_in Input
  %positions = OpVariable %ptr_pos Output
    %out_col = OpVariable %ptr_pos Output
    %indices = OpVariable %ptr_idx Output
     %rt_f32 = OpTypeRuntimeArray %f32
     %ssbo_t = OpTypeStruct %rt_f32
 %ptr_ssbo_t = OpTypePointer StorageBuffer %ssbo_t
    %ms_ssbo = OpVariable %ptr_ssbo_t StorageBuffer
     %ptr_sb = OpTypePointer StorageBuffer %f32
     %push_t = OpTypeStruct %v4f32
 %ptr_push_t = OpTypePointer PushConstant %push_t
       %push = OpVariable %ptr_push_t PushConstant
  %ptr_pc_v4 = OpTypePointer PushConstant %v4f32
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpSetMeshOutputsEXT %u32_4 %u32_2
        %tid = OpLoad %u32 %lidx
        %is0 = OpIEqual %bool %tid %u32_0
               OpSelectionMerge %merge None
               OpBranchConditional %is0 %if0 %merge
        %if0 = OpLabel
       %p_sb = OpAccessChain %ptr_sb %ms_ssbo %u32_0 %u32_0
       %gain = OpLoad %f32 %p_sb
       %p_pc = OpAccessChain %ptr_pc_v4 %push %u32_0
         %pc = OpLoad %v4f32 %p_pc
         %r0 = OpCompositeExtract %f32 %pc 0
         %g0 = OpCompositeExtract %f32 %pc 1
         %b0 = OpCompositeExtract %f32 %pc 2
         %a0 = OpCompositeExtract %f32 %pc 3
         %r1 = OpFMul %f32 %r0 %gain
        %col = OpCompositeConstruct %v4f32 %r1 %g0 %b0 %a0
        %pos0 = OpCompositeConstruct %v4f32 %f32_m %f32_m %f32_0 %f32_1
        %pos1 = OpCompositeConstruct %v4f32 %f32_1 %f32_m %f32_0 %f32_1
        %pos2 = OpCompositeConstruct %v4f32 %f32_m %f32_1 %f32_0 %f32_1
        %pos3 = OpCompositeConstruct %v4f32 %f32_1 %f32_1 %f32_0 %f32_1
         %p0 = OpAccessChain %ptr_ov4 %positions %u32_0
         %p1 = OpAccessChain %ptr_ov4 %positions %u32_1
         %p2 = OpAccessChain %ptr_ov4 %positions %u32_2
         %p3 = OpAccessChain %ptr_ov4 %positions %u32_3
               OpStore %p0 %pos0
               OpStore %p1 %pos1
               OpStore %p2 %pos2
               OpStore %p3 %pos3
         %c0 = OpAccessChain %ptr_ov4 %out_col %u32_0
         %c1 = OpAccessChain %ptr_ov4 %out_col %u32_1
         %c2 = OpAccessChain %ptr_ov4 %out_col %u32_2
         %c3 = OpAccessChain %ptr_ov4 %out_col %u32_3
               OpStore %c0 %col
               OpStore %c1 %col
               OpStore %c2 %col
               OpStore %c3 %col
         %i0 = OpAccessChain %ptr_ov3u %indices %u32_0
         %i1 = OpAccessChain %ptr_ov3u %indices %u32_1
               OpStore %i0 %tri0_c
               OpStore %i1 %tri1_c
               OpBranch %merge
      %merge = OpLabel
               OpReturn
               OpFunctionEnd
)";

	static constexpr const char* kFsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_col %out_mrt0
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %in_col Location 0
               OpDecorate %out_mrt0 Location 0
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
      %v4f32 = OpTypeVector %f32 4
    %ptr_in4 = OpTypePointer Input %v4f32
   %ptr_out4 = OpTypePointer Output %v4f32
     %in_col = OpVariable %ptr_in4 Input
   %out_mrt0 = OpVariable %ptr_out4 Output
       %main = OpFunction %void None %func
      %entry = OpLabel
        %col = OpLoad %v4f32 %in_col
               OpStore %out_mrt0 %col
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*,
	                             const spv_position_t& pos, const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> ms_spv, fs_spv;
	if (!tools.Assemble(kMeshAsm, &ms_spv) || !tools.Assemble(kFsAsm, &fs_spv)) {
		std::fprintf(stderr, "Hito3 Mesh SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(ms_spv) || !tools.Validate(fs_spv)) {
		std::fprintf(stderr, "Hito3 Mesh SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions ms_opts {};
	ms_opts.use_argument_buffers = true;
	ms_opts.flip_vert_y          = true;
	MetalAbiOptions fs_opts {};
	fs_opts.use_argument_buffers = true;

	const auto ms_abi = TranslateSpirvToMslWithAbi(ms_spv, ms_opts);
	const auto fs_abi = TranslateSpirvToMslWithAbi(fs_spv, fs_opts);
	REQUIRE(ms_abi.ok && fs_abi.ok);
	REQUIRE(ms_abi.stage == MetalShaderStage::Mesh);
	REQUIRE(ms_abi.workgroup_size[0] == 32u);
	REQUIRE(ms_abi.uses_argument_buffer && ms_abi.uses_push_constants);

	MetalRenderPipelineDesc pdesc {};
	pdesc.color_count          = 1;
	pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc.color_write_masks[0] = 0x0Fu;
	pdesc.sample_count         = 1;
	pdesc.max_mesh_threads_per_threadgroup = 32u;
	pdesc.label                = "Hito3MeshRenderPipeline";
	auto pso                   = MetalRenderPipeline::Compile(device, ms_abi, &fs_abi, pdesc, &error);
	if (!pso) {
		std::fprintf(stderr, "Hito3 Metal mesh pipeline compile failed: %s\n", error.c_str());
		return false;
	}
	REQUIRE(pso->IsMesh());

	auto ms_ssbo  = MetalBuffer::Create(device, 64, true, "Hito3MsSSBO", &error);
	auto rb_color = MetalBuffer::Create(device, 4 * 4 * 4, true, "Hito3MeshRBColor", &error);
	REQUIRE(ms_ssbo && rb_color);
	const float gain = 0.5f;
	std::memcpy(ms_ssbo->Mapped(), &gain, sizeof(gain));

	MetalTextureDesc col_tdesc;
	col_tdesc.pixel_format        = pdesc.color_formats[0];
	col_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	col_tdesc.width               = 4;
	col_tdesc.height              = 4;
	col_tdesc.usage_render_target = true;
	col_tdesc.shared_storage      = false;
	auto col_rt                   = MetalTexture::Create(device, col_tdesc, &error);
	REQUIRE(col_rt != nullptr);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));

	MetalRenderPassDesc rp {};
	rp.color_count           = 1;
	rp.colors[0].texture_view = col_rt->NativeHandle();
	rp.colors[0].clear        = true;
	rp.colors[0].clear_rgba[3] = 1.0;
	rp.width                  = 4;
	rp.height                 = 4;
	rp.layers                 = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*pso);
	cmd.SetCullMode(0);
	cmd.SetFrontFacing(1);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);

	const auto* ms_b_ssbo = FindBinding(ms_abi, 0, 0);
	REQUIRE(ms_b_ssbo != nullptr);
	const uint64_t arg_len = pso->ArgumentBufferLength(false, ms_abi.argument_buffer_slot);
	REQUIRE(arg_len > 0);
	void*    arg_mtl = nullptr;
	uint64_t arg_off = 0;
	REQUIRE(cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off));
	const MetalArgumentBufferItem ms_items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, ms_b_ssbo->msl_index, ms_ssbo->NativeHandle(), 0},
	};
	REQUIRE(pso->EncodeArgumentBuffer(false, ms_abi.argument_buffer_slot, ms_items, arg_mtl, arg_off,
	                                  nullptr, &error));
	const float push_pc[4] = {1.0f, 0.25f, 0.75f, 1.0f};
	cmd.SetMeshBuffer(arg_mtl, arg_off, ms_abi.argument_buffer_slot);
	cmd.SetMeshBytes(push_pc, sizeof(push_pc), ms_abi.push_constant_slot);
	void* res[] = {ms_ssbo->NativeHandle()};
	cmd.UseRenderResources(res, false, false, false, true /*mesh_stage*/);

	cmd.DrawMeshThreadgroups(1, 1, 1);
	cmd.EndRenderPass();

	cmd.ReadbackTexture2D(col_rt->NativeHandle(), 0, 0, 4, 4, rb_color->NativeHandle(), 0, 4 * 4);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* px = rb_color->Mapped();
	for (uint32_t i = 0; i < 16; ++i) {
		// R: 1.0 * 0.5 * 255 ~= 128, G: 0.25 * 255 ~= 64, B: 0.75 * 255 ~= 191, A: 255
		REQUIRE(px[i * 4 + 0] >= 126 && px[i * 4 + 0] <= 130);
		REQUIRE(px[i * 4 + 1] >= 62 && px[i * 4 + 1] <= 66);
		REQUIRE(px[i * 4 + 2] >= 189 && px[i * 4 + 2] <= 193);
		REQUIRE(px[i * 4 + 3] == 255);
	}

	std::printf("Metal Hito3 MeshEXT Pipeline+Tier2ArgBuf+Push+DrawMeshThreadgroups OK "
	            "(px=%u,%u,%u,%u)\n",
	            px[0], px[1], px[2], px[3]);
	return true;
}

bool TestMetalSplitPerVertexFlatAndBarycentricPipeline(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	static constexpr const char* kVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_VertexIndex %gl_Position %out_param_0
               OpName %main "main"
               OpDecorate %gl_VertexIndex BuiltIn VertexIndex
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %out_param_0 Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
     %v4f32 = OpTypeVector %float 4
   %ptr_in_u = OpTypePointer Input %uint
  %ptr_out_v = OpTypePointer Output %v4f32
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u5 = OpConstant %uint 5
        %u99 = OpConstant %uint 99
         %f0 = OpConstant %float 0.0
         %f1 = OpConstant %float 1.0
        %fm1 = OpConstant %float -1.0
         %f3 = OpConstant %float 3.0
        %f05 = OpConstant %float 0.5
       %f025 = OpConstant %float 0.25
%gl_VertexIndex = OpVariable %ptr_in_u Input
%gl_Position = OpVariable %ptr_out_v Output
%out_param_0 = OpVariable %ptr_out_v Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
        %vid = OpLoad %uint %gl_VertexIndex
      %is_v0 = OpIEqual %bool %vid %u0
      %is_v1 = OpIEqual %bool %vid %u1
     %not_v0 = OpLogicalNot %bool %is_v0
     %not_v1 = OpLogicalNot %bool %is_v1
      %is_v2 = OpLogicalAnd %bool %not_v0 %not_v1
        %px1 = OpSelect %float %is_v1 %f3 %fm1
      %pos_x = OpSelect %float %is_v0 %fm1 %px1
      %pos_y = OpSelect %float %is_v2 %f3 %fm1
        %pos = OpCompositeConstruct %v4f32 %pos_x %pos_y %f0 %f1
               OpStore %gl_Position %pos
      %flat_u = OpSelect %uint %is_v0 %u5 %u99
      %flat_f = OpBitcast %float %flat_u
      %param = OpCompositeConstruct %v4f32 %f05 %f025 %f0 %flat_f
               OpStore %out_param_0 %param
               OpReturn
               OpFunctionEnd
)";

	static constexpr const char* kFsAsm = R"(
               OpCapability Shader
               OpCapability FragmentBarycentricKHR
               OpExtension "SPV_KHR_fragment_shader_barycentric"
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_param_0 %in_param_0_flat %gl_BaryCoordKHR %out_color
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpDecorate %in_param_0 Location 0
               OpDecorate %in_param_0_flat Flat
               OpDecorate %in_param_0_flat Location 64
               OpDecorate %gl_BaryCoordKHR BuiltIn BaryCoordKHR
               OpDecorate %out_color Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
     %v3f32 = OpTypeVector %float 3
     %v4f32 = OpTypeVector %float 4
   %ptr_in_v4 = OpTypePointer Input %v4f32
   %ptr_in_v3 = OpTypePointer Input %v3f32
   %ptr_out_v4 = OpTypePointer Output %v4f32
         %u5 = OpConstant %uint 5
         %f0 = OpConstant %float 0.0
         %f1 = OpConstant %float 1.0
      %f099 = OpConstant %float 0.99
      %f101 = OpConstant %float 1.01
 %in_param_0 = OpVariable %ptr_in_v4 Input
 %in_param_0_flat = OpVariable %ptr_in_v4 Input
 %gl_BaryCoordKHR = OpVariable %ptr_in_v3 Input
  %out_color = OpVariable %ptr_out_v4 Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
     %smooth = OpLoad %v4f32 %in_param_0
       %flat = OpLoad %v4f32 %in_param_0_flat
       %bary = OpLoad %v3f32 %gl_BaryCoordKHR
          %x = OpCompositeExtract %float %smooth 0
          %y = OpCompositeExtract %float %smooth 1
         %wf = OpCompositeExtract %float %flat 3
         %wu = OpBitcast %uint %wf
      %ok_w  = OpIEqual %bool %wu %u5
         %b0 = OpCompositeExtract %float %bary 0
         %b1 = OpCompositeExtract %float %bary 1
         %b2 = OpCompositeExtract %float %bary 2
        %b01 = OpFAdd %float %b0 %b1
       %bsum = OpFAdd %float %b01 %b2
       %b_lo = OpFOrdGreaterThan %bool %bsum %f099
       %b_hi = OpFOrdLessThan %bool %bsum %f101
       %ok_b = OpLogicalAnd %bool %b_lo %b_hi
         %ok = OpLogicalAnd %bool %ok_w %ok_b
          %z = OpSelect %float %ok %f1 %f0
        %out = OpCompositeConstruct %v4f32 %x %y %z %f1
               OpStore %out_color %out
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos,
	                             const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> vs_spv, fs_spv, patched_vs, patched_fs;
	if (!tools.Assemble(kVsAsm, &vs_spv) || !tools.Assemble(kFsAsm, &fs_spv)) {
		std::fprintf(stderr, "SplitPerVertex SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	REQUIRE(CollectMetalFlatAliasLocationMask(fs_spv) == 1u);
	REQUIRE(PatchMetalFlatAliasStageIo(vs_spv, fs_spv, patched_vs, patched_fs));
	REQUIRE(CollectMetalFlatAliasLocationMask(patched_fs) == 0u);
	if (!tools.Validate(patched_vs) || !tools.Validate(patched_fs)) {
		std::fprintf(stderr, "SplitPerVertex SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto vs_abi         = TranslateSpirvToMslWithAbi(patched_vs, opts);
	const auto fs_abi         = TranslateSpirvToMslWithAbi(patched_fs, opts);
	REQUIRE(vs_abi.ok && fs_abi.ok);

	MetalRenderPipelineDesc pdesc {};
	pdesc.color_count          = 1;
	pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc.color_write_masks[0] = 0x0Fu;
	pdesc.sample_count         = 1;
	pdesc.label                = "Hito3SplitPerVertexFlatBary";
	auto pso                   = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
	if (!pso) {
		std::fprintf(stderr, "SplitPerVertex Metal pipeline compile failed: %s\n", error.c_str());
		return false;
	}

	MetalTextureDesc col_tdesc;
	col_tdesc.pixel_format        = pdesc.color_formats[0];
	col_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	col_tdesc.width               = 4;
	col_tdesc.height              = 4;
	col_tdesc.usage_render_target = true;
	col_tdesc.shared_storage      = false;
	auto col_rt                   = MetalTexture::Create(device, col_tdesc, &error);
	auto rb_color                 = MetalBuffer::Create(device, 4 * 4 * 4, true, "Hito3SplitRB", &error);
	REQUIRE(col_rt != nullptr && rb_color != nullptr);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	MetalRenderPassDesc rp {};
	rp.color_count            = 1;
	rp.colors[0].texture_view = col_rt->NativeHandle();
	rp.colors[0].clear        = true;
	rp.width                  = 4;
	rp.height                 = 4;
	rp.layers                 = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*pso);
	cmd.SetCullMode(0);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);
	cmd.DrawPrimitives(MetalPrimitiveTypeFromVk(vk::PrimitiveTopology::eTriangleList), 0, 3, 1, 0);
	cmd.EndRenderPass();
	cmd.ReadbackTexture2D(col_rt->NativeHandle(), 0, 0, 4, 4, rb_color->NativeHandle(), 0, 4 * 4);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* px = rb_color->Mapped();
	for (uint32_t i = 0; i < 16; ++i) {
		REQUIRE(px[i * 4 + 0] >= 126 && px[i * 4 + 0] <= 130);
		REQUIRE(px[i * 4 + 1] >= 62 && px[i * 4 + 1] <= 66);
		REQUIRE(px[i * 4 + 2] == 255);
		REQUIRE(px[i * 4 + 3] == 255);
	}

	std::printf("Metal SplitPerVertex Flat+Smooth+BaryCoordKHR OK (px=%u,%u,%u,%u)\n", px[0],
	            px[1], px[2], px[3]);
	return true;
}

bool TestMetal1DTextureQuerySizeWithDynamicLodPipeline(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	static constexpr const char* kCsAsm = R"(
               OpCapability Shader
               OpCapability Sampled1D
               OpCapability ImageQuery
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %ubo %image_1 %out_buf
               OpExecutionMode %main LocalSize 1 1 1
               OpName %main "main"
               OpName %image_1 "image_1"
               OpDecorate %ubo_t Block
               OpMemberDecorate %ubo_t 0 Offset 0
               OpDecorate %ubo DescriptorSet 0
               OpDecorate %ubo Binding 0
               OpDecorate %image_1 DescriptorSet 0
               OpDecorate %image_1 Binding 1
               OpDecorate %ssbo_t Block
               OpMemberDecorate %ssbo_t 0 Offset 0
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 2
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
      %v4u32 = OpTypeVector %uint 4
      %ubo_t = OpTypeStruct %uint
    %ptr_ubo = OpTypePointer Uniform %ubo_t
  %ptr_ubo_u = OpTypePointer Uniform %uint
     %ssbo_t = OpTypeStruct %v4u32
   %ptr_ssbo = OpTypePointer StorageBuffer %ssbo_t
 %ptr_ssbo_v = OpTypePointer StorageBuffer %v4u32
     %img_1d = OpTypeImage %float 1D 0 0 0 1 Unknown
    %ptr_img = OpTypePointer UniformConstant %img_1d
         %i0 = OpConstant %int 0
         %u0 = OpConstant %uint 0
        %ubo = OpVariable %ptr_ubo Uniform
    %image_1 = OpVariable %ptr_img UniformConstant
    %out_buf = OpVariable %ptr_ssbo StorageBuffer
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
      %p_lod = OpAccessChain %ptr_ubo_u %ubo %i0
        %lod = OpLoad %uint %p_lod
        %img = OpLoad %img_1d %image_1
      %width = OpImageQuerySizeLod %uint %img %lod
     %levels = OpImageQueryLevels %uint %img
        %res = OpCompositeConstruct %v4u32 %width %levels %u0 %u0
      %p_out = OpAccessChain %ptr_ssbo_v %out_buf %i0
               OpStore %p_out %res
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos,
	                             const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> spv;
	if (!tools.Assemble(kCsAsm, &spv)) {
		std::fprintf(stderr, "1DQuerySize SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(spv)) {
		std::fprintf(stderr, "1DQuerySize SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions abi_opts {};
	abi_opts.use_argument_buffers = true;
	const auto translated         = TranslateSpirvToMslWithAbi(spv, abi_opts);
	if (!translated.ok) {
		std::fprintf(stderr, "1DQuerySize ABI translate failed: %s\n", translated.error.c_str());
		return false;
	}
	REQUIRE(translated.msl_source.find("image_1.get_width()") != std::string::npos);

	const auto* b_ubo = FindBinding(translated, 0, 0);
	const auto* b_img = FindBinding(translated, 0, 1);
	const auto* b_out = FindBinding(translated, 0, 2);
	REQUIRE(b_ubo != nullptr && b_img != nullptr && b_out != nullptr);

	auto pso = MetalComputePipeline::Compile(device, translated, {}, &error);
	if (!pso) {
		std::fprintf(stderr, "1DQuerySize compute PSO failed: %s\n", error.c_str());
		return false;
	}

	auto ubo_buf = MetalBuffer::Create(device, 64u, true, "Tex1DLodUbo", &error);
	auto out_buf = MetalBuffer::Create(device, 64u, true, "Tex1DQueryOut", &error);
	REQUIRE(ubo_buf && out_buf);
	std::memset(ubo_buf->Mapped(), 0, 64u);
	std::memset(out_buf->Mapped(), 0, 64u);

	MetalTextureDesc tdesc;
	tdesc.pixel_format      = 70; // MTLPixelFormatRGBA8Unorm
	tdesc.texture_type      = MetalTextureTypeFromImageType(vk::ImageType::e1D, 1, 1);
	tdesc.width             = 37u;
	tdesc.height            = 1u;
	tdesc.mip_levels        = 1u;
	tdesc.usage_shader_read = true;
	auto tex1d              = MetalTexture::Create(device, tdesc, &error);
	REQUIRE(tex1d != nullptr);

	const uint32_t size_entries = std::max<uint32_t>(
	    {translated.buffer_size_count, b_ubo->msl_index + 1u, b_out->msl_index + 1u});
	std::vector<uint32_t> buffer_sizes(size_entries, 0u);
	buffer_sizes[b_ubo->msl_index] = 64u;
	buffer_sizes[b_out->msl_index] = 64u;

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	cmd.SetComputePipeline(*pso);

	void*    size_mtl = nullptr;
	uint64_t size_off = 0;
	void*    size_cpu = nullptr;
	REQUIRE(cmd.AllocateArgumentSlice(device, buffer_sizes.size() * sizeof(uint32_t), size_mtl,
	                                  size_off, &size_cpu));
	std::memcpy(size_cpu, buffer_sizes.data(), buffer_sizes.size() * sizeof(uint32_t));

	const uint64_t arg_len = pso->ArgumentBufferLength(translated.argument_buffer_slot);
	REQUIRE(arg_len > 0);
	void*    arg_mtl = nullptr;
	uint64_t arg_off = 0;
	REQUIRE(cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off));

	const MetalArgumentBufferItem items[] = {
	    {MetalArgumentBufferItem::Type::Buffer, b_ubo->msl_index, ubo_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Texture, b_img->msl_index, tex1d->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, b_out->msl_index, out_buf->NativeHandle(), 0},
	    {MetalArgumentBufferItem::Type::Buffer, translated.buffer_size_arg_id, size_mtl, size_off},
	};
	REQUIRE(pso->EncodeArgumentBuffer(translated.argument_buffer_slot, items, arg_mtl, arg_off,
	                                  nullptr, &error));
	cmd.SetComputeBuffer(arg_mtl, arg_off, translated.argument_buffer_slot);
	void* ro_res[] = {ubo_buf->NativeHandle(), tex1d->NativeHandle(), size_mtl};
	void* rw_res[] = {out_buf->NativeHandle()};
	cmd.UseComputeResources(ro_res, false);
	cmd.UseComputeResources(rw_res, true);
	cmd.DispatchThreadgroups(1, 1, 1);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* out_u32 = reinterpret_cast<const uint32_t*>(out_buf->Mapped());
	REQUIRE(out_u32[0] == 37u);
	REQUIRE(out_u32[1] == 1u);

	std::printf("Metal 1D Texture QuerySizeLod dynamic LOD OK (width=%u, mips=%u)\n", out_u32[0],
	            out_u32[1]);
	return true;
}

bool TestMetalPackedF16HalfInterpolationPipeline(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	// Vertex shader deliberately omits GLSL.std.450 and v2float to test full PatchMetalFlatAliasStageIo injection.
	static constexpr const char* kVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_Position %gl_VertexIndex %out_attr0
               OpName %main "main"
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %gl_VertexIndex BuiltIn VertexIndex
               OpDecorate %out_attr0 Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
     %v4uint = OpTypeVector %uint 4
    %v4float = OpTypeVector %float 4
     %u3_len = OpConstant %uint 3
  %arr_v4f32 = OpTypeArray %v4float %u3_len
  %arr_v4u32 = OpTypeArray %v4uint %u3_len
    %ptr_pos = OpTypePointer Output %v4float
  %ptr_attr0 = OpTypePointer Output %v4float
    %ptr_vid = OpTypePointer Input %int
  %ptr_f_pos = OpTypePointer Function %arr_v4f32
  %ptr_f_att = OpTypePointer Function %arr_v4u32
    %ptr_v4f = OpTypePointer Function %v4float
    %ptr_v4u = OpTypePointer Function %v4uint
         %fn1 = OpConstant %float -1
         %fp0 = OpConstant %float 0
         %fp1 = OpConstant %float 1
         %fp3 = OpConstant %float 3
         %u0  = OpConstant %uint 0
         %pos0 = OpConstantComposite %v4float %fn1 %fn1 %fp0 %fp1
         %pos1 = OpConstantComposite %v4float %fp3 %fn1 %fp0 %fp1
         %pos2 = OpConstantComposite %v4float %fn1 %fp3 %fp0 %fp1
    %pos_arr_c = OpConstantComposite %arr_v4f32 %pos0 %pos1 %pos2
     %u_hi0_lo1  = OpConstant %uint 15360
     %u_hi1_lo0  = OpConstant %uint 1006632960
     %u_hi05_lo0 = OpConstant %uint 939524096
     %u_hi05_lo1 = OpConstant %uint 939539456
     %attr0_u = OpConstantComposite %v4uint %u_hi0_lo1 %u_hi05_lo0 %u0 %u0
     %attr1_u = OpConstantComposite %v4uint %u_hi1_lo0 %u_hi05_lo0 %u0 %u0
     %attr2_u = OpConstantComposite %v4uint %u0 %u_hi05_lo1 %u0 %u0
   %attr_arr_c = OpConstantComposite %arr_v4u32 %attr0_u %attr1_u %attr2_u
 %gl_Position = OpVariable %ptr_pos Output
%gl_VertexIndex = OpVariable %ptr_vid Input
   %out_attr0 = OpVariable %ptr_attr0 Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
     %l_pos  = OpVariable %ptr_f_pos Function
     %l_att  = OpVariable %ptr_f_att Function
               OpStore %l_pos %pos_arr_c
               OpStore %l_att %attr_arr_c
        %vid = OpLoad %int %gl_VertexIndex
      %p_pos = OpAccessChain %ptr_v4f %l_pos %vid
      %v_pos = OpLoad %v4float %p_pos
               OpStore %gl_Position %v_pos
      %p_att = OpAccessChain %ptr_v4u %l_att %vid
      %v_att = OpLoad %v4uint %p_att
      %f_att = OpBitcast %v4float %v_att
               OpStore %out_attr0 %f_att
               OpReturn
               OpFunctionEnd
)";

	// Fragment shader reads smooth unpacked lo/hi sentinels (96 and 128) and flat raw loc 0.
	static constexpr const char* kFsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_raw %in_lo %in_hi %out_col
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpDecorate %in_raw Flat
               OpDecorate %in_raw Location 0
               OpDecorate %in_lo Location 96
               OpDecorate %in_hi Location 128
               OpDecorate %out_col Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
   %ptr_in   = OpTypePointer Input %v4float
   %ptr_out  = OpTypePointer Output %v4float
     %in_raw = OpVariable %ptr_in Input
      %in_lo = OpVariable %ptr_in Input
      %in_hi = OpVariable %ptr_in Input
    %out_col = OpVariable %ptr_out Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
      %v_raw = OpLoad %v4float %in_raw
       %v_lo = OpLoad %v4float %in_lo
       %v_hi = OpLoad %v4float %in_hi
       %lo_x = OpCompositeExtract %float %v_lo 0
       %hi_x = OpCompositeExtract %float %v_hi 0
       %lo_y = OpCompositeExtract %float %v_lo 1
       %hi_y = OpCompositeExtract %float %v_hi 1
      %out_c = OpCompositeConstruct %v4float %lo_x %hi_x %lo_y %hi_y
               OpStore %out_col %out_c
               OpReturn
               OpFunctionEnd
)";

	// Also verify Mesh shader array output patching validates cleanly through SPIR-V & MSL ABI.
	static constexpr const char* kMsAsm = R"(
               OpCapability Shader
               OpCapability MeshShadingEXT
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %main "main" %gl_LocalInvocationIndex %out_attr0 %out_tris
               OpExecutionMode %main LocalSize 1 1 1
               OpExecutionMode %main OutputVertices 3
               OpExecutionMode %main OutputPrimitivesEXT 1
               OpExecutionMode %main OutputTrianglesEXT
               OpDecorate %gl_LocalInvocationIndex BuiltIn LocalInvocationIndex
               OpDecorate %out_attr0 Location 0
               OpDecorate %out_tris BuiltIn PrimitiveTriangleIndicesEXT
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
     %v3uint = OpTypeVector %uint 3
    %v4float = OpTypeVector %float 4
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %u3 = OpConstant %uint 3
    %arr_out = OpTypeArray %v4float %u3
   %arr_tris = OpTypeArray %v3uint %u1
    %ptr_gid = OpTypePointer Input %uint
  %ptr_arr_o = OpTypePointer Output %arr_out
    %ptr_out = OpTypePointer Output %v4float
  %ptr_arr_t = OpTypePointer Output %arr_tris
   %ptr_tri  = OpTypePointer Output %v3uint
       %f_c  = OpConstantNull %v4float
      %tri0  = OpConstantComposite %v3uint %u0 %u1 %u2
%gl_LocalInvocationIndex = OpVariable %ptr_gid Input
  %out_attr0 = OpVariable %ptr_arr_o Output
   %out_tris = OpVariable %ptr_arr_t Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
        %idx = OpLoad %uint %gl_LocalInvocationIndex
        %p_o = OpAccessChain %ptr_out %out_attr0 %idx
               OpStore %p_o %f_c
        %p_t = OpAccessChain %ptr_tri %out_tris %u0
               OpStore %p_t %tri0
               OpSetMeshOutputsEXT %u3 %u1
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos,
	                             const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> vs_spv, fs_spv, ms_spv;
	if (!tools.Assemble(kVsAsm, &vs_spv) || !tools.Assemble(kFsAsm, &fs_spv) ||
	    !tools.Assemble(kMsAsm, &ms_spv)) {
		std::fprintf(stderr, "PackedF16 SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	REQUIRE(CollectMetalFlatAliasLocationMask(fs_spv) == 1u);

	std::vector<uint32_t> patched_vs, patched_fs, patched_ms, patched_ms_fs;
	REQUIRE(PatchMetalFlatAliasStageIo(vs_spv, fs_spv, patched_vs, patched_fs));
	REQUIRE(CollectMetalFlatAliasLocationMask(patched_fs) == 0u);
	REQUIRE(PatchMetalFlatAliasStageIo(ms_spv, fs_spv, patched_ms, patched_ms_fs));
	REQUIRE(CollectMetalFlatAliasLocationMask(patched_ms_fs) == 0u);
	if (!tools.Validate(patched_vs) || !tools.Validate(patched_fs) ||
	    !tools.Validate(patched_ms) || !tools.Validate(patched_ms_fs)) {
		std::fprintf(stderr, "PackedF16 SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto vs_abi         = TranslateSpirvToMslWithAbi(patched_vs, opts);
	const auto fs_abi         = TranslateSpirvToMslWithAbi(patched_fs, opts);
	const auto ms_abi         = TranslateSpirvToMslWithAbi(patched_ms, opts);
	const auto ms_fs_abi      = TranslateSpirvToMslWithAbi(patched_ms_fs, opts);
	REQUIRE(vs_abi.ok && fs_abi.ok && ms_abi.ok && ms_fs_abi.ok);

	MetalRenderPipelineDesc pdesc {};
	pdesc.color_count          = 1;
	pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc.color_write_masks[0] = 0x0Fu;
	pdesc.sample_count         = 1;
	pdesc.label                = "Hito3PackedF16Interp";
	auto pso                   = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
	if (!pso) {
		std::fprintf(stderr, "PackedF16 Metal pipeline compile failed: %s\n", error.c_str());
		return false;
	}

	MetalTextureDesc col_tdesc;
	col_tdesc.pixel_format        = pdesc.color_formats[0];
	col_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	col_tdesc.width               = 4;
	col_tdesc.height              = 4;
	col_tdesc.usage_render_target = true;
	col_tdesc.shared_storage      = false;
	auto col_rt                   = MetalTexture::Create(device, col_tdesc, &error);
	auto rb_color                 = MetalBuffer::Create(device, 4 * 4 * 4, true, "Hito3F16RB", &error);
	REQUIRE(col_rt != nullptr && rb_color != nullptr);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	MetalRenderPassDesc rp {};
	rp.color_count            = 1;
	rp.colors[0].texture_view = col_rt->NativeHandle();
	rp.colors[0].clear        = true;
	rp.width                  = 4;
	rp.height                 = 4;
	rp.layers                 = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*pso);
	cmd.SetCullMode(0);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);
	cmd.DrawPrimitives(MetalPrimitiveTypeFromVk(vk::PrimitiveTopology::eTriangleList), 0, 3, 1, 0);
	cmd.EndRenderPass();
	cmd.ReadbackTexture2D(col_rt->NativeHandle(), 0, 0, 4, 4, rb_color->NativeHandle(), 0, 4 * 4);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	// Packed (lo.x, hi.x, lo.y) = barycentrics (w0, w1, w2), hi.y = constant 0.5.
	const auto* px = rb_color->Mapped();
	for (uint32_t y = 0; y < 4u; ++y) {
		for (uint32_t x = 0; x < 4u; ++x) {
			const uint32_t idx   = (y * 4u + x) * 4u;
			const int      exp_g = 255 * static_cast<int>(2u * x + 1u) / 16;
			const int      sum   = static_cast<int>(px[idx + 0]) + static_cast<int>(px[idx + 1]) +
			                       static_cast<int>(px[idx + 2]);
			REQUIRE(std::abs(static_cast<int>(px[idx + 1]) - exp_g) <= 3);
			REQUIRE(std::abs(sum - 255) <= 4);
			REQUIRE(px[idx + 0] >= 25);
			REQUIRE(px[idx + 2] >= 12);
			REQUIRE(px[idx + 3] >= 126 && px[idx + 3] <= 130);
		}
		REQUIRE(px[(y * 4u + 3u) * 4u + 1u] > px[(y * 4u + 0u) * 4u + 1u] + 60);
	}
	REQUIRE(px[3u * 4u + 0u] + 100u < px[12u * 4u + 0u]);
	REQUIRE(px[0 * 4u + 2u] != px[12u * 4u + 2u]);

	std::printf("Metal PackedF16 Half Interpolation (VS+MS+PS) OK (px00=%u,%u,%u,%u px33=%u,%u,%u,%u)\n",
	            px[0], px[1], px[2], px[3], px[(15u) * 4u + 0u], px[(15u) * 4u + 1u],
	            px[(15u) * 4u + 2u], px[(15u) * 4u + 3u]);
	return true;
}

bool TestMetalRectListExpansionPipeline(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) {
		asm_msgs += m;
		asm_msgs += '\n';
	});

	// Case A: 0-attribute RectList (gl_VertexIndex corners 0..2 -> full quad corners + inferred 4th).
	static constexpr const char* kRectIdxVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_VertexIndex %gl_Position %out_col
               OpName %main "main"
               OpDecorate %gl_VertexIndex BuiltIn VertexIndex
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %out_col Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
       %bool = OpTypeBool
      %float = OpTypeFloat 32
     %v4f32  = OpTypeVector %float 4
   %ptr_in_u = OpTypePointer Input %uint
  %ptr_out_v = OpTypePointer Output %v4f32
         %u0 = OpConstant %uint 0
         %u1 = OpConstant %uint 1
         %f0 = OpConstant %float 0.0
         %f1 = OpConstant %float 1.0
        %fm1 = OpConstant %float -1.0
%gl_VertexIndex = OpVariable %ptr_in_u Input
%gl_Position = OpVariable %ptr_out_v Output
    %out_col = OpVariable %ptr_out_v Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
        %vid = OpLoad %uint %gl_VertexIndex
      %is_v0 = OpIEqual %bool %vid %u0
      %is_v1 = OpIEqual %bool %vid %u1
         %px = OpSelect %float %is_v1 %f1 %fm1
      %not01 = OpLogicalNot %bool %is_v0
      %not_1 = OpLogicalNot %bool %is_v1
      %is_v2 = OpLogicalAnd %bool %not01 %not_1
         %py = OpSelect %float %is_v2 %f1 %fm1
        %pos = OpCompositeConstruct %v4f32 %px %py %f0 %f1
               OpStore %gl_Position %pos
         %cr = OpSelect %float %is_v0 %f1 %f0
         %cg = OpSelect %float %is_v1 %f1 %f0
         %cb = OpSelect %float %is_v2 %f1 %f0
        %col = OpCompositeConstruct %v4f32 %cr %cg %cb %f1
               OpStore %out_col %col
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kRectFsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_col %out_col
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpDecorate %in_col Location 0
               OpDecorate %out_col Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
      %float = OpTypeFloat 32
     %v4f32  = OpTypeVector %float 4
   %ptr_in_v = OpTypePointer Input %v4f32
  %ptr_out_v = OpTypePointer Output %v4f32
     %in_col = OpVariable %ptr_in_v Input
    %out_col = OpVariable %ptr_out_v Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
          %c = OpLoad %v4f32 %in_col
               OpStore %out_col %c
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kRectAttrVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %in_pos %in_col %gl_Position %out_col
               OpName %main "main"
               OpDecorate %in_pos Location 0
               OpDecorate %in_col Location 1
               OpDecorate %gl_Position BuiltIn Position
               OpDecorate %out_col Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
      %float = OpTypeFloat 32
     %v2f32  = OpTypeVector %float 2
     %v4f32  = OpTypeVector %float 4
   %ptr_in_2 = OpTypePointer Input %v2f32
   %ptr_in_4 = OpTypePointer Input %v4f32
  %ptr_out_4 = OpTypePointer Output %v4f32
         %f0 = OpConstant %float 0.0
         %f1 = OpConstant %float 1.0
     %in_pos = OpVariable %ptr_in_2 Input
     %in_col = OpVariable %ptr_in_4 Input
%gl_Position = OpVariable %ptr_out_4 Output
    %out_col = OpVariable %ptr_out_4 Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
         %p2 = OpLoad %v2f32 %in_pos
         %px = OpCompositeExtract %float %p2 0
         %py = OpCompositeExtract %float %p2 1
        %pos = OpCompositeConstruct %v4f32 %px %py %f0 %f1
               OpStore %gl_Position %pos
          %c = OpLoad %v4f32 %in_col
               OpStore %out_col %c
               OpReturn
               OpFunctionEnd
)";

	std::vector<uint32_t> vs0_spv, vs1_spv, fs_spv;
	REQUIRE(tools.Assemble(kRectIdxVsAsm, &vs0_spv) && tools.Assemble(kRectAttrVsAsm, &vs1_spv) &&
	        tools.Assemble(kRectFsAsm, &fs_spv));
	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto vs0_abi = TranslateSpirvToMslWithAbi(vs0_spv, opts);
	const auto vs1_abi = TranslateSpirvToMslWithAbi(vs1_spv, opts);
	const auto fs_abi  = TranslateSpirvToMslWithAbi(fs_spv, opts);
	REQUIRE(vs0_abi.ok && vs1_abi.ok && fs_abi.ok);

	const MetalRectListParamMap param_map[] = {{0u, 0u, false}};
	const auto wrapped_vs0 = BuildMetalRectListVertexShader(vs0_abi, {}, {}, param_map, true);
	REQUIRE(!wrapped_vs0.msl_source.empty());

	MetalRenderPipelineDesc pdesc0 {};
	pdesc0.color_count          = 1;
	pdesc0.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc0.color_write_masks[0] = 0x0Fu;
	pdesc0.sample_count         = 1;
	pdesc0.is_rect_list         = true;
	pdesc0.label                = "Hito3RectList0Attr";
	auto pso0 = MetalRenderPipeline::Compile(device, wrapped_vs0, &fs_abi, pdesc0, &error);
	if (!pso0) {
		std::fprintf(stderr, "RectList 0-attr compile failed: %s\n", error.c_str());
		return false;
	}

	const MetalVertexAttributeDesc vattrs[] = {
	    {0u, vs1_abi.vertex_buffer_base_slot, MetalVertexFormatFromVk(vk::Format::eR32G32Sfloat), 0u},
	    {1u, vs1_abi.vertex_buffer_base_slot, MetalVertexFormatFromVk(vk::Format::eR8G8B8A8Unorm), 8u},
	};
	const MetalVertexBufferLayoutDesc vlayouts[] = {
	    {vs1_abi.vertex_buffer_base_slot, 12u, false},
	};
	const auto wrapped_vs1 =
	    BuildMetalRectListVertexShader(vs1_abi, vattrs, vlayouts, param_map, true);
	MetalRenderPipelineDesc pdesc1 = pdesc0;
	pdesc1.label                   = "Hito3RectListIndexedAttr";
	auto pso1 = MetalRenderPipeline::Compile(device, wrapped_vs1, &fs_abi, pdesc1, &error);
	if (!pso1) {
		std::fprintf(stderr, "RectList indexed attr compile failed: %s\n", error.c_str());
		return false;
	}

	MetalTextureDesc tdesc {};
	tdesc.pixel_format        = pdesc0.color_formats[0];
	tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	tdesc.width               = 4;
	tdesc.height              = 4;
	tdesc.usage_render_target = true;
	auto rt = MetalTexture::Create(device, tdesc, &error);
	auto rb = MetalBuffer::Create(device, 4 * 4 * 4, true, "RectListRB", &error);
	REQUIRE(rt != nullptr && rb != nullptr);

	struct alignas(16) RectParams {
		int32_t  base_vertex   = 0;
		uint32_t base_instance = 0;
		uint32_t indexed       = 0;
		uint32_t index_is_u32  = 0;
		uint32_t ib_sub_offset = 0;
		float    vp_width      = 0.0f;
		float    vp_height     = 0.0f;
		uint32_t pad           = 0;
	};
	static constexpr uint32_t kDummyIb = 0;
	RectParams                params0 {};

	{
		MetalCommandSession cmd;
		REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
		MetalRenderPassDesc rp {};
		rp.color_count            = 1;
		rp.colors[0].texture_view = rt->NativeHandle();
		rp.colors[0].clear        = true;
		rp.width                  = 4;
		rp.height                 = 4;
		rp.layers                 = 1;
		cmd.BeginRenderPass(rp);
		cmd.SetRenderPipeline(*pso0);
		cmd.SetCullMode(0);
		cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
		cmd.SetScissor(0, 0, 4, 4);
		cmd.SetVertexBytes(&kDummyIb, sizeof(kDummyIb), 21u);
		cmd.SetVertexBytes(&params0, sizeof(params0), 22u);
		cmd.DrawPrimitives(3u, 0u, 6u, 1u, 0u);
		cmd.EndRenderPass();
		cmd.ReadbackTexture2D(rt->NativeHandle(), 0, 0, 4, 4, rb->NativeHandle(), 0, 4 * 4);
		REQUIRE(cmd.Commit(nullptr, 0, true, &error));
	}
	const auto* px0 = rb->Mapped();
	for (uint32_t y = 0; y < 4u; ++y) {
		for (uint32_t x = 0; x < 4u; ++x) {
			const uint32_t idx = (y * 4u + x) * 4u;
			REQUIRE(px0[idx + 3u] >= 250u); // No diagonal half-screen cut: every pixel covered!
		}
	}
	// Top-right corner (x=3, y=0, NDC +1,+1 inferred 4th corner) has green+blue; bottom-right (x=3, y=3) has green.
	REQUIRE(px0[(0u * 4u + 3u) * 4u + 1u] >= 180u && px0[(0u * 4u + 3u) * 4u + 2u] >= 180u);
	REQUIRE(px0[(3u * 4u + 3u) * 4u + 1u] >= 180u);

	// Case B: Indexed stage_in with base_vertex=1 and constant color (200, 80, 40, 255).
	struct Vertex {
		float   x, y;
		uint8_t r, g, b, a;
	};
	const Vertex verts[4] = {
	    {0.0f, 0.0f, 0, 0, 0, 0}, // Skipped via base_vertex=1
	    {-1.0f, -1.0f, 200, 80, 40, 255},
	    {1.0f, -1.0f, 200, 80, 40, 255},
	    {-1.0f, 1.0f, 200, 80, 40, 255},
	};
	const uint16_t indices[3] = {0, 1, 2};
	auto vb = MetalBuffer::Create(device, sizeof(verts), true, "RectVB", &error);
	auto ib = MetalBuffer::Create(device, sizeof(indices), true, "RectIB", &error);
	REQUIRE(vb != nullptr && ib != nullptr);
	std::memcpy(vb->Mapped(), verts, sizeof(verts));
	std::memcpy(ib->Mapped(), indices, sizeof(indices));
	RectParams params1 {};
	params1.base_vertex = 1;
	params1.indexed     = 1;

	{
		MetalCommandSession cmd;
		REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
		MetalRenderPassDesc rp {};
		rp.color_count            = 1;
		rp.colors[0].texture_view = rt->NativeHandle();
		rp.colors[0].clear        = true;
		rp.width                  = 4;
		rp.height                 = 4;
		rp.layers                 = 1;
		cmd.BeginRenderPass(rp);
		cmd.SetRenderPipeline(*pso1);
		cmd.SetCullMode(0);
		cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
		cmd.SetScissor(0, 0, 4, 4);
		cmd.SetVertexBuffer(vb->NativeHandle(), 0, vs1_abi.vertex_buffer_base_slot);
		cmd.SetVertexBuffer(ib->NativeHandle(), 0, 21u);
		cmd.SetVertexBytes(&params1, sizeof(params1), 22u);
		cmd.DrawPrimitives(3u, 0u, 6u, 1u, 0u);
		cmd.EndRenderPass();
		cmd.ReadbackTexture2D(rt->NativeHandle(), 0, 0, 4, 4, rb->NativeHandle(), 0, 4 * 4);
		REQUIRE(cmd.Commit(nullptr, 0, true, &error));
	}
	const auto* px1 = rb->Mapped();
	for (uint32_t i = 0; i < 16u; ++i) {
		REQUIRE(px1[i * 4u + 0u] == 200u && px1[i * 4u + 1u] == 80u &&
		        px1[i * 4u + 2u] == 40u && px1[i * 4u + 3u] == 255u);
	}

	// Case C: Rotated 16:9 RectList quads with non-square viewport (replicates splash card tilt & 45 deg).
	tdesc.width  = 16;
	tdesc.height = 9;
	auto rt16    = MetalTexture::Create(device, tdesc, &error);
	auto rb16    = MetalBuffer::Create(device, 16 * 9 * 4, true, "RectListRB16x9", &error);
	REQUIRE(rt16 != nullptr && rb16 != nullptr);

	const auto run_rotated_rect = [&](float deg, float scale, uint32_t pivot_slot) -> bool {
		constexpr double kPi = 3.14159265358979323846;
		const double     rad = static_cast<double>(deg) * kPi / 180.0;
		const double     c   = std::cos(rad);
		const double     s   = std::sin(rad);
		const double     hx  = 8.0 * static_cast<double>(scale);
		const double     hy  = 4.5 * static_cast<double>(scale);
		// Corners rotated in isotropic 16x9 pixel space; right-angle at c1 (bottom-left).
		const std::array<std::pair<double, double>, 3> px_corners = {{
		    {-hx, -hy},
		    {-hx, +hy},
		    {+hx, +hy},
		}};
		std::array<Vertex, 3> rot_verts {};
		for (uint32_t i = 0; i < 3u; ++i) {
			const auto [px, py] = px_corners[(i + (3u - pivot_slot) + 1u) % 3u];
			const double rx     = px * c - py * s;
			const double ry     = px * s + py * c;
			rot_verts[i]        = Vertex {static_cast<float>(rx / 8.0), static_cast<float>(ry / 4.5),
			                              60, 180, 240, 255};
		}
		auto rot_vb = MetalBuffer::Create(device, sizeof(rot_verts), true, "RotRectVB", &error);
		REQUIRE(rot_vb != nullptr);
		std::memcpy(rot_vb->Mapped(), rot_verts.data(), sizeof(rot_verts));
		RectParams rot_params {};
		rot_params.vp_width  = 16.0f;
		rot_params.vp_height = 9.0f;

		MetalCommandSession cmd;
		REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
		MetalRenderPassDesc rp {};
		rp.color_count            = 1;
		rp.colors[0].texture_view = rt16->NativeHandle();
		rp.colors[0].clear        = true;
		rp.width                  = 16;
		rp.height                 = 9;
		rp.layers                 = 1;
		cmd.BeginRenderPass(rp);
		cmd.SetRenderPipeline(*pso1);
		cmd.SetCullMode(0);
		cmd.SetViewport(0.0, 0.0, 16.0, 9.0, 0.0, 1.0);
		cmd.SetScissor(0, 0, 16, 9);
		cmd.SetVertexBuffer(rot_vb->NativeHandle(), 0, vs1_abi.vertex_buffer_base_slot);
		cmd.SetVertexBytes(&kDummyIb, sizeof(kDummyIb), 21u);
		cmd.SetVertexBytes(&rot_params, sizeof(rot_params), 22u);
		cmd.DrawPrimitives(3u, 0u, 6u, 1u, 0u);
		cmd.EndRenderPass();
		cmd.ReadbackTexture2D(rt16->NativeHandle(), 0, 0, 16, 9, rb16->NativeHandle(), 0, 16 * 4);
		REQUIRE(cmd.Commit(nullptr, 0, true, &error));

		const auto* px16 = rb16->Mapped();
		for (uint32_t i = 0; i < 16u * 9u; ++i) {
			if (px16[i * 4u + 0u] != 60u || px16[i * 4u + 1u] != 180u ||
			    px16[i * 4u + 2u] != 240u || px16[i * 4u + 3u] != 255u) {
				std::fprintf(stderr,
				             "Rotated RectList failed (deg=%.1f pivot=%u pixel=%u: %u,%u,%u,%u)\n",
				             deg, pivot_slot, i, px16[i * 4u + 0u], px16[i * 4u + 1u],
				             px16[i * 4u + 2u], px16[i * 4u + 3u]);
				return false;
			}
		}
		return true;
	};
	REQUIRE(run_rotated_rect(0.0f, 1.0f, 1u));
	REQUIRE(run_rotated_rect(2.0f, 1.6f, 1u));
	REQUIRE(run_rotated_rect(45.0f, 2.5f, 1u));
	REQUIRE(run_rotated_rect(-33.0f, 3.0f, 2u));

	std::printf("Metal RectList 0-attr + indexed + rotated 16:9 stage_in expansion OK\n");
	return true;
}

bool TestMetalPipelineBinaryArchiveRoundtrip(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	std::string error;

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> cs_spv, vs_spv, fs_spv;
	static constexpr const char* kCsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 4 1 1
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kVsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_Position
               OpDecorate %gl_Position BuiltIn Position
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
      %float = OpTypeFloat 32
     %v4f32  = OpTypeVector %float 4
  %ptr_out_4 = OpTypePointer Output %v4f32
        %c0  = OpConstantNull %v4f32
%gl_Position = OpVariable %ptr_out_4 Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
               OpStore %gl_Position %c0
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kFsAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %out_col
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %out_col Location 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
      %float = OpTypeFloat 32
     %v4f32  = OpTypeVector %float 4
  %ptr_out_4 = OpTypePointer Output %v4f32
        %f1  = OpConstant %float 1.0
     %c_col  = OpConstantComposite %v4f32 %f1 %f1 %f1 %f1
    %out_col = OpVariable %ptr_out_4 Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
               OpStore %out_col %c_col
               OpReturn
               OpFunctionEnd
)";
	REQUIRE(tools.Assemble(kCsAsm, &cs_spv) && tools.Assemble(kVsAsm, &vs_spv) &&
	        tools.Assemble(kFsAsm, &fs_spv));
	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto cs_abi = TranslateSpirvToMslWithAbi(cs_spv, opts);
	const auto vs_abi = TranslateSpirvToMslWithAbi(vs_spv, opts);
	const auto fs_abi = TranslateSpirvToMslWithAbi(fs_spv, opts);
	REQUIRE(cs_abi.ok && vs_abi.ok && fs_abi.ok);

	const auto arch_path =
	    std::filesystem::temp_directory_path() /
	    ("kyty_metal_archive_roundtrip_" + std::to_string(static_cast<unsigned long>(getpid())) +
	     ".metal_archive");
	std::error_code ec;
	std::filesystem::remove(arch_path, ec);

	{
		auto arch = MetalPipelineBinaryArchive::OpenOrCreate(
		    device, arch_path.string().c_str(), &error);
		REQUIRE(arch != nullptr && arch->AddedCount() == 0);

		bool       cs_hit  = true;
		auto       cs_pso  = MetalComputePipeline::Compile(device, cs_abi, {}, &error, arch.get(),
		                                                   &cs_hit);
		REQUIRE(cs_pso != nullptr && !cs_hit && arch->AddedCount() == 1);

		bool                    gfx_hit = true;
		MetalRenderPipelineDesc pdesc {};
		pdesc.color_count          = 1;
		pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
		pdesc.color_write_masks[0] = 0x0Fu;
		pdesc.sample_count         = 1;
		pdesc.binary_archive       = arch.get();
		pdesc.out_cache_hit        = &gfx_hit;
		pdesc.label                = "RoundtripGfx";
		auto gfx_pso = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
		REQUIRE(gfx_pso != nullptr && !gfx_hit && arch->AddedCount() == 2);

		// Depth-only render PSO (fs == nullptr) must skip archive serialization safely without error.
		MetalRenderPipelineDesc depth_desc {};
		depth_desc.depth_format   = MetalPixelFormatFromVk(vk::Format::eD32Sfloat);
		depth_desc.sample_count   = 1;
		depth_desc.binary_archive = arch.get();
		auto depth_pso = MetalRenderPipeline::Compile(device, vs_abi, nullptr, depth_desc, &error);
		REQUIRE(depth_pso != nullptr && arch->AddedCount() == 2);

		REQUIRE(arch->SaveAtomic(arch_path.string().c_str(), &error));
		REQUIRE(std::filesystem::exists(arch_path) && std::filesystem::file_size(arch_path) > 0);
	}

	{
		auto arch2 = MetalPipelineBinaryArchive::OpenOrCreate(
		    device, arch_path.string().c_str(), &error);
		REQUIRE(arch2 != nullptr);

		bool cs_hit2 = false;
		auto cs_pso2 = MetalComputePipeline::Compile(device, cs_abi, {}, &error, arch2.get(),
		                                             &cs_hit2);
		REQUIRE(cs_pso2 != nullptr && cs_hit2);

		bool                    gfx_hit2 = false;
		MetalRenderPipelineDesc pdesc {};
		pdesc.color_count          = 1;
		pdesc.color_formats[0]     = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
		pdesc.color_write_masks[0] = 0x0Fu;
		pdesc.sample_count         = 1;
		pdesc.binary_archive       = arch2.get();
		pdesc.out_cache_hit        = &gfx_hit2;
		pdesc.label                = "RoundtripGfx2";
		auto gfx_pso2 = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
		REQUIRE(gfx_pso2 != nullptr && gfx_hit2);
	}

	std::filesystem::remove(arch_path, ec);
	std::printf("Metal MTLBinaryArchive roundtrip (CS+GFX hit + depth-only exclusion) OK\n");
	return true;
}

bool TestMetalAttachmentlessRenderPass(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	const uint32_t sample_mask = backend.Capabilities().supported_sample_counts_mask;
	REQUIRE((sample_mask & 1u) != 0u);

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) {
		asm_msgs += m;
		asm_msgs += '\n';
	});
	static constexpr const char* kVsValidAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %gl_VertexIndex %gl_Position
               OpName %main "main"
               OpDecorate %gl_VertexIndex BuiltIn VertexIndex
               OpDecorate %gl_Position BuiltIn Position
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
       %bool = OpTypeBool
      %float = OpTypeFloat 32
     %v4f32  = OpTypeVector %float 4
   %ptr_in_u = OpTypePointer Input %uint
  %ptr_out_v = OpTypePointer Output %v4f32
         %u1 = OpConstant %uint 1
         %u2 = OpConstant %uint 2
         %f0 = OpConstant %float 0.0
         %f1 = OpConstant %float 1.0
        %fm1 = OpConstant %float -1.0
         %f3 = OpConstant %float 3.0
%gl_VertexIndex = OpVariable %ptr_in_u Input
%gl_Position = OpVariable %ptr_out_v Output
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
        %vid = OpLoad %uint %gl_VertexIndex
      %is_v1 = OpIEqual %bool %vid %u1
      %is_v2 = OpIEqual %bool %vid %u2
         %px = OpSelect %float %is_v1 %f3 %fm1
         %py = OpSelect %float %is_v2 %f3 %fm1
        %pos = OpCompositeConstruct %v4f32 %px %py %f0 %f1
               OpStore %gl_Position %pos
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kFsBufAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %gl_FragCoord %out_buf
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %gl_FragCoord BuiltIn FragCoord
               OpDecorate %OutBuf Block
               OpMemberDecorate %OutBuf 0 Offset 0
               OpDecorate %u_arr ArrayStride 4
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
      %v4f32 = OpTypeVector %float 4
   %ptr_in_v = OpTypePointer Input %v4f32
        %u256 = OpConstant %uint 256
      %u_arr = OpTypeArray %uint %u256
     %OutBuf = OpTypeStruct %u_arr
%ptr_buf_str = OpTypePointer StorageBuffer %OutBuf
  %ptr_buf_u = OpTypePointer StorageBuffer %uint
         %u0 = OpConstant %uint 0
        %u16 = OpConstant %uint 16
   %u_marker = OpConstant %uint 0x600DF00D
%gl_FragCoord = OpVariable %ptr_in_v Input
    %out_buf = OpVariable %ptr_buf_str StorageBuffer
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
         %fc = OpLoad %v4f32 %gl_FragCoord
        %fx  = OpCompositeExtract %float %fc 0
        %fy  = OpCompositeExtract %float %fc 1
        %ix  = OpConvertFToU %uint %fx
        %iy  = OpConvertFToU %uint %fy
        %row = OpIMul %uint %iy %u16
        %idx = OpIAdd %uint %row %ix
        %ptr = OpAccessChain %ptr_buf_u %out_buf %u0 %idx
               OpStore %ptr %u_marker
               OpReturn
               OpFunctionEnd
)";

	std::vector<uint32_t> vs_spv, fs_spv;
	if (!tools.Assemble(kVsValidAsm, &vs_spv) || !tools.Assemble(kFsBufAsm, &fs_spv)) {
		std::fprintf(stderr, "Attachmentless SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(vs_spv) || !tools.Validate(fs_spv)) {
		std::fprintf(stderr, "Attachmentless SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto vs_abi         = TranslateSpirvToMslWithAbi(vs_spv, opts);
	const auto fs_abi         = TranslateSpirvToMslWithAbi(fs_spv, opts);
	REQUIRE(vs_abi.ok && fs_abi.ok);
	const auto* fs_b_out = FindBinding(fs_abi, 0, 0);
	REQUIRE(fs_b_out != nullptr && fs_b_out->kind == MetalBindingKind::StorageBuffer);

	auto out_buf = MetalBuffer::Create(device, 16u * 16u * 4u, true, "AttachlessOut", &error);
	REQUIRE(out_buf != nullptr);

	for (uint32_t samples : {1u, 2u, 4u, 8u}) {
		if ((sample_mask & samples) == 0u) {
			continue;
		}
		std::memset(out_buf->Mapped(), 0, out_buf->Size());

		MetalRenderPipelineDesc pdesc {};
		pdesc.color_count    = 0;
		pdesc.depth_format   = 0;
		pdesc.stencil_format = 0;
		pdesc.sample_count   = samples;
		pdesc.label          = "Hito3Attachmentless";
		auto pso = MetalRenderPipeline::Compile(device, vs_abi, &fs_abi, pdesc, &error);
		if (!pso) {
			std::fprintf(stderr, "Attachmentless pipeline compile (samples=%u) failed: %s\n",
			             samples, error.c_str());
			return false;
		}

		MetalCommandSession cmd;
		REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
		MetalRenderPassDesc rp {};
		rp.color_count          = 0;
		rp.width                = 16384u;
		rp.height               = 16384u;
		rp.layers               = 1u;
		rp.default_sample_count = samples;
		cmd.BeginRenderPass(rp);
		cmd.SetRenderPipeline(*pso);
		cmd.SetViewport(0.0, 0.0, 16.0, 16.0, 0.0, 1.0);
		cmd.SetScissor(0, 0, 16, 16);
		const uint64_t arg_len = pso->ArgumentBufferLength(true, fs_abi.argument_buffer_slot);
		REQUIRE(arg_len > 0);
		void*    arg_mtl = nullptr;
		uint64_t arg_off = 0;
		REQUIRE(cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off));
		const MetalArgumentBufferItem fs_items[] = {
		    {MetalArgumentBufferItem::Type::Buffer, fs_b_out->msl_index, out_buf->NativeHandle(), 0},
		};
		REQUIRE(pso->EncodeArgumentBuffer(true, fs_abi.argument_buffer_slot, fs_items, arg_mtl,
		                                  arg_off, nullptr, &error));
		void* used_res[] = {out_buf->NativeHandle()};
		cmd.UseRenderResources(used_res, true, false, true);
		cmd.SetFragmentBuffer(arg_mtl, arg_off, fs_abi.argument_buffer_slot);
		cmd.DrawPrimitives(3u, 0u, 3u, 1u, 0u);
		cmd.EndRenderPass();
		REQUIRE(cmd.Commit(nullptr, 0, true, &error));

		const auto* words = reinterpret_cast<const uint32_t*>(out_buf->Mapped());
		for (uint32_t i = 0; i < 16u * 16u; ++i) {
			REQUIRE(words[i] == 0x600DF00Du);
		}
	}

	std::printf("Metal attachmentless render pass (16384x16384, samples mask=0x%x) OK\n",
	            sample_mask);
	return true;
}

bool TestMetalMeshClipDistancePipeline(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	void*       queue  = backend.CommandQueueHandle();
	std::string error;

	REQUIRE(backend.Capabilities().supports_mesh_shaders);

	// Standalone BuiltIn ClipDistance output on MeshEXT (float[4][1]) + hardware plane clip.
	static constexpr const char* kMeshClip1Asm = R"(
               OpCapability Shader
               OpCapability ClipDistance
               OpCapability MeshShadingEXT
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %main "main" %lidx %positions %clips %indices
               OpExecutionMode %main LocalSize 32 1 1
               OpExecutionMode %main OutputVertices 4
               OpExecutionMode %main OutputPrimitivesEXT 2
               OpExecutionMode %main OutputTrianglesEXT
               OpDecorate %lidx BuiltIn LocalInvocationIndex
               OpDecorate %positions BuiltIn Position
               OpDecorate %clips BuiltIn ClipDistance
               OpDecorate %indices BuiltIn PrimitiveTriangleIndicesEXT
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
       %bool = OpTypeBool
      %v4f32 = OpTypeVector %f32 4
      %v3u32 = OpTypeVector %u32 3
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2
      %u32_3 = OpConstant %u32 3
      %u32_4 = OpConstant %u32 4
      %f32_0 = OpConstant %f32 0.0
      %f32_1 = OpConstant %f32 1.0
      %f32_m = OpConstant %f32 -1.0
     %tri0_c = OpConstantComposite %v3u32 %u32_0 %u32_1 %u32_2
     %tri1_c = OpConstantComposite %v3u32 %u32_2 %u32_1 %u32_3
     %arr1f  = OpTypeArray %f32 %u32_1
     %arr4v4 = OpTypeArray %v4f32 %u32_4
     %arr4c1 = OpTypeArray %arr1f %u32_4
     %arr2v3 = OpTypeArray %v3u32 %u32_2
    %ptr_in  = OpTypePointer Input %u32
   %ptr_pos  = OpTypePointer Output %arr4v4
   %ptr_clip = OpTypePointer Output %arr4c1
   %ptr_idx  = OpTypePointer Output %arr2v3
   %ptr_ov4  = OpTypePointer Output %v4f32
   %ptr_of32 = OpTypePointer Output %f32
   %ptr_ov3u = OpTypePointer Output %v3u32
       %lidx = OpVariable %ptr_in Input
  %positions = OpVariable %ptr_pos Output
      %clips = OpVariable %ptr_clip Output
    %indices = OpVariable %ptr_idx Output
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpSetMeshOutputsEXT %u32_4 %u32_2
        %tid = OpLoad %u32 %lidx
        %is0 = OpIEqual %bool %tid %u32_0
               OpSelectionMerge %merge None
               OpBranchConditional %is0 %if0 %merge
        %if0 = OpLabel
       %pos0 = OpCompositeConstruct %v4f32 %f32_m %f32_m %f32_0 %f32_1
       %pos1 = OpCompositeConstruct %v4f32 %f32_1 %f32_m %f32_0 %f32_1
       %pos2 = OpCompositeConstruct %v4f32 %f32_m %f32_1 %f32_0 %f32_1
       %pos3 = OpCompositeConstruct %v4f32 %f32_1 %f32_1 %f32_0 %f32_1
         %p0 = OpAccessChain %ptr_ov4 %positions %u32_0
         %p1 = OpAccessChain %ptr_ov4 %positions %u32_1
         %p2 = OpAccessChain %ptr_ov4 %positions %u32_2
         %p3 = OpAccessChain %ptr_ov4 %positions %u32_3
               OpStore %p0 %pos0
               OpStore %p1 %pos1
               OpStore %p2 %pos2
               OpStore %p3 %pos3
         %k0 = OpAccessChain %ptr_of32 %clips %u32_0 %u32_0
         %k1 = OpAccessChain %ptr_of32 %clips %u32_1 %u32_0
         %k2 = OpAccessChain %ptr_of32 %clips %u32_2 %u32_0
         %k3 = OpAccessChain %ptr_of32 %clips %u32_3 %u32_0
               OpStore %k0 %f32_1
               OpStore %k1 %f32_m
               OpStore %k2 %f32_1
               OpStore %k3 %f32_m
         %i0 = OpAccessChain %ptr_ov3u %indices %u32_0
         %i1 = OpAccessChain %ptr_ov3u %indices %u32_1
               OpStore %i0 %tri0_c
               OpStore %i1 %tri1_c
               OpBranch %merge
      %merge = OpLabel
               OpReturn
               OpFunctionEnd
)";

	static constexpr const char* kMeshClip2Asm = R"(
               OpCapability Shader
               OpCapability ClipDistance
               OpCapability MeshShadingEXT
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %main "main" %lidx %positions %clips %indices
               OpExecutionMode %main LocalSize 32 1 1
               OpExecutionMode %main OutputVertices 4
               OpExecutionMode %main OutputPrimitivesEXT 2
               OpExecutionMode %main OutputTrianglesEXT
               OpDecorate %lidx BuiltIn LocalInvocationIndex
               OpDecorate %positions BuiltIn Position
               OpDecorate %clips BuiltIn ClipDistance
               OpDecorate %indices BuiltIn PrimitiveTriangleIndicesEXT
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
       %bool = OpTypeBool
      %v4f32 = OpTypeVector %f32 4
      %v3u32 = OpTypeVector %u32 3
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2
      %u32_3 = OpConstant %u32 3
      %u32_4 = OpConstant %u32 4
      %f32_0 = OpConstant %f32 0.0
      %f32_1 = OpConstant %f32 1.0
      %f32_m = OpConstant %f32 -1.0
     %tri0_c = OpConstantComposite %v3u32 %u32_0 %u32_1 %u32_2
     %tri1_c = OpConstantComposite %v3u32 %u32_2 %u32_1 %u32_3
     %arr2f  = OpTypeArray %f32 %u32_2
     %arr4v4 = OpTypeArray %v4f32 %u32_4
     %arr4c2 = OpTypeArray %arr2f %u32_4
     %arr2v3 = OpTypeArray %v3u32 %u32_2
    %ptr_in  = OpTypePointer Input %u32
   %ptr_pos  = OpTypePointer Output %arr4v4
   %ptr_clip = OpTypePointer Output %arr4c2
   %ptr_idx  = OpTypePointer Output %arr2v3
   %ptr_ov4  = OpTypePointer Output %v4f32
   %ptr_of32 = OpTypePointer Output %f32
   %ptr_ov3u = OpTypePointer Output %v3u32
       %lidx = OpVariable %ptr_in Input
  %positions = OpVariable %ptr_pos Output
      %clips = OpVariable %ptr_clip Output
    %indices = OpVariable %ptr_idx Output
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpSetMeshOutputsEXT %u32_4 %u32_2
        %tid = OpLoad %u32 %lidx
        %is0 = OpIEqual %bool %tid %u32_0
               OpSelectionMerge %merge None
               OpBranchConditional %is0 %if0 %merge
        %if0 = OpLabel
       %pos0 = OpCompositeConstruct %v4f32 %f32_m %f32_m %f32_0 %f32_1
       %pos1 = OpCompositeConstruct %v4f32 %f32_1 %f32_m %f32_0 %f32_1
       %pos2 = OpCompositeConstruct %v4f32 %f32_m %f32_1 %f32_0 %f32_1
       %pos3 = OpCompositeConstruct %v4f32 %f32_1 %f32_1 %f32_0 %f32_1
         %p0 = OpAccessChain %ptr_ov4 %positions %u32_0
         %p1 = OpAccessChain %ptr_ov4 %positions %u32_1
         %p2 = OpAccessChain %ptr_ov4 %positions %u32_2
         %p3 = OpAccessChain %ptr_ov4 %positions %u32_3
               OpStore %p0 %pos0
               OpStore %p1 %pos1
               OpStore %p2 %pos2
               OpStore %p3 %pos3
         %k0 = OpAccessChain %ptr_of32 %clips %u32_0 %u32_0
         %k1 = OpAccessChain %ptr_of32 %clips %u32_1 %u32_0
         %k2 = OpAccessChain %ptr_of32 %clips %u32_2 %u32_1
               OpStore %k0 %f32_1
               OpStore %k1 %f32_1
               OpStore %k2 %f32_1
         %i0 = OpAccessChain %ptr_ov3u %indices %u32_0
         %i1 = OpAccessChain %ptr_ov3u %indices %u32_1
               OpStore %i0 %tri0_c
               OpStore %i1 %tri1_c
               OpBranch %merge
      %merge = OpLabel
               OpReturn
               OpFunctionEnd
)";

	static constexpr const char* kFsGreenAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %out_mrt0
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %out_mrt0 Location 0
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
      %v4f32 = OpTypeVector %f32 4
   %ptr_out4 = OpTypePointer Output %v4f32
        %f0  = OpConstant %f32 0.0
        %f1  = OpConstant %f32 1.0
      %green = OpConstantComposite %v4f32 %f0 %f1 %f0 %f1
   %out_mrt0 = OpVariable %ptr_out4 Output
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpStore %out_mrt0 %green
               OpReturn
               OpFunctionEnd
)";

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          asm_msgs;
	tools.SetMessageConsumer([&](spv_message_level_t, const char*,
	                             const spv_position_t& pos, const char* msg) {
		asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	});
	std::vector<uint32_t> ms1_spv, ms2_spv, fs_spv;
	if (!tools.Assemble(kMeshClip1Asm, &ms1_spv) || !tools.Assemble(kMeshClip2Asm, &ms2_spv) ||
	    !tools.Assemble(kFsGreenAsm, &fs_spv)) {
		std::fprintf(stderr, "Mesh ClipDistance SPIR-V assemble failed:\n%s\n", asm_msgs.c_str());
		return false;
	}
	if (!tools.Validate(ms1_spv) || !tools.Validate(ms2_spv) || !tools.Validate(fs_spv)) {
		std::fprintf(stderr, "Mesh ClipDistance SPIR-V validate failed:\n%s\n", asm_msgs.c_str());
		return false;
	}

	MetalAbiOptions ms_opts {};
	ms_opts.use_argument_buffers = true;
	MetalAbiOptions fs_opts {};
	fs_opts.use_argument_buffers = true;
	const auto ms1_abi = TranslateSpirvToMslWithAbi(ms1_spv, ms_opts);
	const auto ms2_abi = TranslateSpirvToMslWithAbi(ms2_spv, ms_opts);
	const auto fs_abi  = TranslateSpirvToMslWithAbi(fs_spv, fs_opts);
	REQUIRE(ms1_abi.ok && ms2_abi.ok && fs_abi.ok);
	if (ms1_abi.msl_source.find("[[clip_distance]] [4][") != std::string::npos ||
	    ms1_abi.msl_source.find("[[clip_distance]] [1]") == std::string::npos ||
	    ms1_abi.msl_source.find("[spvVI][0]") == std::string::npos) {
		std::fprintf(stderr, "Unexpected MSL1:\n%s\n", ms1_abi.msl_source.c_str());
		return false;
	}
	if (ms2_abi.msl_source.find("[[clip_distance]] [4][") != std::string::npos ||
	    ms2_abi.msl_source.find("[[clip_distance]] [2]") == std::string::npos ||
	    ms2_abi.msl_source.find("[spvVI][1]") == std::string::npos) {
		std::fprintf(stderr, "Unexpected MSL2:\n%s\n", ms2_abi.msl_source.c_str());
		return false;
	}

	MetalRenderPipelineDesc pdesc {};
	pdesc.color_count                      = 1;
	pdesc.color_formats[0]                 = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	pdesc.color_write_masks[0]             = 0x0Fu;
	pdesc.sample_count                     = 1;
	pdesc.max_mesh_threads_per_threadgroup = 32u;
	pdesc.label                            = "Hito3MeshClip1";
	auto pso1 = MetalRenderPipeline::Compile(device, ms1_abi, &fs_abi, pdesc, &error);
	if (!pso1) {
		std::fprintf(stderr, "Mesh ClipDistance[1] compile failed: %s\n", error.c_str());
		return false;
	}
	pdesc.label = "Hito3MeshClip2";
	auto pso2   = MetalRenderPipeline::Compile(device, ms2_abi, &fs_abi, pdesc, &error);
	if (!pso2) {
		std::fprintf(stderr, "Mesh ClipDistance[2] compile failed: %s\n", error.c_str());
		return false;
	}

	auto rb_color = MetalBuffer::Create(device, 4 * 4 * 4, true, "MeshClipRB", &error);
	REQUIRE(rb_color != nullptr);
	MetalTextureDesc col_tdesc;
	col_tdesc.pixel_format        = pdesc.color_formats[0];
	col_tdesc.texture_type        = MetalTextureTypeFromImageType(vk::ImageType::e2D, 1, 1);
	col_tdesc.width               = 4;
	col_tdesc.height              = 4;
	col_tdesc.usage_render_target = true;
	col_tdesc.shared_storage      = false;
	auto col_rt                   = MetalTexture::Create(device, col_tdesc, &error);
	REQUIRE(col_rt != nullptr);

	MetalCommandSession cmd;
	REQUIRE(cmd.Begin(queue, nullptr, 0, &error));
	MetalRenderPassDesc rp {};
	rp.color_count            = 1;
	rp.colors[0].texture_view = col_rt->NativeHandle();
	rp.colors[0].clear        = true;
	rp.colors[0].clear_rgba[3] = 1.0;
	rp.width                  = 4;
	rp.height                 = 4;
	rp.layers                 = 1;
	cmd.BeginRenderPass(rp);
	cmd.SetRenderPipeline(*pso1);
	cmd.SetCullMode(0);
	cmd.SetFrontFacing(1);
	cmd.SetViewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0);
	cmd.SetScissor(0, 0, 4, 4);
	cmd.DrawMeshThreadgroups(1, 1, 1);
	cmd.EndRenderPass();
	cmd.ReadbackTexture2D(col_rt->NativeHandle(), 0, 0, 4, 4, rb_color->NativeHandle(), 0, 4 * 4);
	REQUIRE(cmd.Commit(nullptr, 0, true, &error));

	const auto* px = rb_color->Mapped();
	for (uint32_t y = 0; y < 4; ++y) {
		for (uint32_t x = 0; x < 2; ++x) {
			const uint32_t idx = (y * 4u + x) * 4u;
			REQUIRE(px[idx + 0] == 0 && px[idx + 1] == 255 && px[idx + 2] == 0 && px[idx + 3] == 255);
		}
		for (uint32_t x = 2; x < 4; ++x) {
			const uint32_t idx = (y * 4u + x) * 4u;
			REQUIRE(px[idx + 0] == 0 && px[idx + 1] == 0 && px[idx + 2] == 0 && px[idx + 3] == 255);
		}
	}

	std::printf("Metal MeshEXT standalone ClipDistance[1]/[2] + hardware clip OK\n");
	return true;
}

bool TestMetalBinaryArchiveShardedAsyncAndMesh(MetalBackend& backend) {
	void*       device = backend.DeviceHandle();
	std::string error;

	std::error_code ec;
	const auto      temp_dir =
	    std::filesystem::temp_directory_path(ec) /
	    ("kyty_metal_shard_test_" + std::to_string(static_cast<unsigned long>(getpid())));
	std::filesystem::remove_all(temp_dir, ec);
	std::filesystem::create_directories(temp_dir, ec);
	struct Cleanup {
		std::filesystem::path dir;
		~Cleanup() {
			std::error_code cleanup_ec;
			std::filesystem::remove_all(dir, cleanup_ec);
		}
	} cleanup {temp_dir};
	const auto base_path = temp_dir / "PPSA_TEST.metal_archive";

	auto make_cs_asm = [](uint32_t magic_const) {
		return std::string(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %out_buf
               OpExecutionMode %main LocalSize 8 1 1
               OpDecorate %OutBuf Block
               OpMemberDecorate %OutBuf 0 Offset 0
               OpDecorate %u_arr ArrayStride 4
               OpDecorate %out_buf DescriptorSet 0
               OpDecorate %out_buf Binding 0
       %void = OpTypeVoid
       %fn_t = OpTypeFunction %void
       %uint = OpTypeInt 32 0
       %u16  = OpConstant %uint 16
       %u0   = OpConstant %uint 0
       %umag = OpConstant %uint )") +
		       std::to_string(magic_const) + R"(
      %u_arr = OpTypeArray %uint %u16
     %OutBuf = OpTypeStruct %u_arr
   %ptr_blk  = OpTypePointer StorageBuffer %OutBuf
   %ptr_u    = OpTypePointer StorageBuffer %uint
   %out_buf  = OpVariable %ptr_blk StorageBuffer
       %main = OpFunction %void None %fn_t
      %entry = OpLabel
        %ptr = OpAccessChain %ptr_u %out_buf %u0 %u0
               OpStore %ptr %umag
               OpReturn
               OpFunctionEnd
)";
	};

	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	tools.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t& pos,
	                            const char* msg) {
		std::fprintf(stderr, "SPIR-V[%zu:%zu]: %s\n", pos.line, pos.column, msg);
	});
	std::vector<uint32_t> cs1_spv, cs2_spv, cs3_spv, ms_spv, fs_spv;
	REQUIRE(tools.Assemble(make_cs_asm(0x11112222u), &cs1_spv) && tools.Validate(cs1_spv));
	REQUIRE(tools.Assemble(make_cs_asm(0x33334444u), &cs2_spv) && tools.Validate(cs2_spv));
	REQUIRE(tools.Assemble(make_cs_asm(0x55556666u), &cs3_spv) && tools.Validate(cs3_spv));

	static constexpr const char* kMeshShardAsm = R"(
               OpCapability Shader
               OpCapability MeshShadingEXT
               OpExtension "SPV_EXT_mesh_shader"
               OpMemoryModel Logical GLSL450
               OpEntryPoint MeshEXT %main "main" %lidx %positions %indices
               OpExecutionMode %main LocalSize 4 1 1
               OpExecutionMode %main OutputVertices 3
               OpExecutionMode %main OutputPrimitivesEXT 1
               OpExecutionMode %main OutputTrianglesEXT
               OpDecorate %lidx BuiltIn LocalInvocationIndex
               OpDecorate %positions BuiltIn Position
               OpDecorate %indices BuiltIn PrimitiveTriangleIndicesEXT
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
        %u32 = OpTypeInt 32 0
      %v4f32 = OpTypeVector %f32 4
      %v3u32 = OpTypeVector %u32 3
      %u32_0 = OpConstant %u32 0
      %u32_1 = OpConstant %u32 1
      %u32_2 = OpConstant %u32 2
      %u32_3 = OpConstant %u32 3
      %f32_0 = OpConstant %f32 0.0
      %f32_1 = OpConstant %f32 1.0
      %tri0  = OpConstantComposite %v3u32 %u32_0 %u32_1 %u32_2
     %arr3v4 = OpTypeArray %v4f32 %u32_3
     %arr1v3 = OpTypeArray %v3u32 %u32_1
    %ptr_in  = OpTypePointer Input %u32
    %ptr_pos = OpTypePointer Output %arr3v4
    %ptr_idx = OpTypePointer Output %arr1v3
    %ptr_ov4 = OpTypePointer Output %v4f32
   %ptr_ov3u = OpTypePointer Output %v3u32
       %lidx = OpVariable %ptr_in Input
  %positions = OpVariable %ptr_pos Output
    %indices = OpVariable %ptr_idx Output
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpSetMeshOutputsEXT %u32_3 %u32_1
        %pos = OpCompositeConstruct %v4f32 %f32_0 %f32_0 %f32_0 %f32_1
         %p0 = OpAccessChain %ptr_ov4 %positions %u32_0
         %p1 = OpAccessChain %ptr_ov4 %positions %u32_1
         %p2 = OpAccessChain %ptr_ov4 %positions %u32_2
               OpStore %p0 %pos
               OpStore %p1 %pos
               OpStore %p2 %pos
         %i0 = OpAccessChain %ptr_ov3u %indices %u32_0
               OpStore %i0 %tri0
               OpReturn
               OpFunctionEnd
)";
	static constexpr const char* kFsShardAsm = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %out_mrt0
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %out_mrt0 Location 0
       %void = OpTypeVoid
       %func = OpTypeFunction %void
        %f32 = OpTypeFloat 32
      %v4f32 = OpTypeVector %f32 4
   %ptr_out4 = OpTypePointer Output %v4f32
        %f1  = OpConstant %f32 1.0
        %f0  = OpConstant %f32 0.25
      %color = OpConstantComposite %v4f32 %f0 %f1 %f0 %f1
   %out_mrt0 = OpVariable %ptr_out4 Output
       %main = OpFunction %void None %func
      %entry = OpLabel
               OpStore %out_mrt0 %color
               OpReturn
               OpFunctionEnd
)";
	REQUIRE(tools.Assemble(kMeshShardAsm, &ms_spv) && tools.Validate(ms_spv));
	REQUIRE(tools.Assemble(kFsShardAsm, &fs_spv) && tools.Validate(fs_spv));
	MetalAbiOptions opts {};
	opts.use_argument_buffers = true;
	const auto cs1_abi = TranslateSpirvToMslWithAbi(cs1_spv, opts);
	const auto cs2_abi = TranslateSpirvToMslWithAbi(cs2_spv, opts);
	const auto cs3_abi = TranslateSpirvToMslWithAbi(cs3_spv, opts);
	const auto ms_abi  = TranslateSpirvToMslWithAbi(ms_spv, opts);
	const auto fs_abi  = TranslateSpirvToMslWithAbi(fs_spv, opts);
	REQUIRE(cs1_abi.ok && cs2_abi.ok && cs3_abi.ok && ms_abi.ok && fs_abi.ok);

	// 1. Seed initial immutable base archive with CS1.
	{
		auto arch1 = MetalPipelineBinaryArchive::OpenOrCreate(device, nullptr, &error);
		REQUIRE(arch1 != nullptr);
		bool hit1 = true;
		auto pso1 =
		    MetalComputePipeline::Compile(device, cs1_abi, {}, &error, arch1.get(), &hit1);
		if (pso1 == nullptr || hit1 || arch1->AddedCount() != 1) {
			std::fprintf(stderr, "Shard CS1 failed: pso=%p hit=%d adds=%llu err='%s'\nMSL:\n%s\n",
			             static_cast<void*>(pso1.get()), hit1 ? 1 : 0,
			             static_cast<unsigned long long>(arch1->AddedCount()), error.c_str(),
			             cs1_abi.msl_source.c_str());
			return false;
		}
		REQUIRE(arch1->SaveAtomic(base_path.string().c_str(), &error));
		REQUIRE(std::filesystem::exists(base_path) && std::filesystem::file_size(base_path) > 0);
	}
	const auto base_size  = std::filesystem::file_size(base_path);
	const auto base_mtime = std::filesystem::last_write_time(base_path);

	// 2. Open existing base, verify CS1 hit, add CS2 + Mesh+FS asynchronously, flush delta shards.
	MetalRenderPipelineDesc mesh_pdesc {};
	mesh_pdesc.color_count                      = 1;
	mesh_pdesc.color_formats[0]                 = MetalPixelFormatFromVk(vk::Format::eR8G8B8A8Unorm);
	mesh_pdesc.color_write_masks[0]             = 0x0Fu;
	mesh_pdesc.sample_count                     = 1;
	mesh_pdesc.max_mesh_threads_per_threadgroup = 4u;
	{
		auto arch2 =
		    MetalPipelineBinaryArchive::OpenOrCreate(device, base_path.string().c_str(), &error);
		REQUIRE(arch2 != nullptr && arch2->HasLoadedArchive());

		bool hit1 = false;
		auto pso1 =
		    MetalComputePipeline::Compile(device, cs1_abi, {}, &error, arch2.get(), &hit1);
		REQUIRE(pso1 != nullptr && hit1 && arch2->AddedCount() == 0);

		bool hit2 = true;
		auto pso2 =
		    MetalComputePipeline::Compile(device, cs2_abi, {}, &error, arch2.get(), &hit2);
		REQUIRE(pso2 != nullptr && !hit2);

		bool mesh_hit = true;
		if (backend.Capabilities().supports_mesh_shaders) {
			mesh_pdesc.binary_archive = arch2.get();
			mesh_pdesc.out_cache_hit  = &mesh_hit;
			mesh_pdesc.label          = "ShardMesh1";
			auto mpso =
			    MetalRenderPipeline::Compile(device, ms_abi, &fs_abi, mesh_pdesc, &error);
			REQUIRE(mpso != nullptr && !mesh_hit);
		}

		// Asynchronous checkpoint shard save + additional pipeline drained at shutdown save.
		arch2->RequestShardSaveAsync(base_path.string().c_str());

		bool hit3 = true;
		auto pso3 =
		    MetalComputePipeline::Compile(device, cs3_abi, {}, &error, arch2.get(), &hit3);
		REQUIRE(pso3 != nullptr && !hit3);

		uint64_t saved_adds = 0;
		REQUIRE(arch2->SavePendingDeltaAtomic(base_path.string().c_str(), &saved_adds, &error));
		REQUIRE(std::filesystem::file_size(base_path) == base_size);
		REQUIRE(std::filesystem::last_write_time(base_path) == base_mtime);
		REQUIRE(std::filesystem::exists(temp_dir / "PPSA_TEST.metal_archive.d0000"));
	}

	// 3. Third session loads immutable base + all .d* shards and hits CS1, CS2, CS3, and Mesh+FS.
	{
		auto arch3 =
		    MetalPipelineBinaryArchive::OpenOrCreate(device, base_path.string().c_str(), &error);
		REQUIRE(arch3 != nullptr && arch3->HasLoadedArchive());

		bool h1 = false, h2 = false, h3 = false;
		auto p1 = MetalComputePipeline::Compile(device, cs1_abi, {}, &error, arch3.get(), &h1);
		auto p2 = MetalComputePipeline::Compile(device, cs2_abi, {}, &error, arch3.get(), &h2);
		auto p3 = MetalComputePipeline::Compile(device, cs3_abi, {}, &error, arch3.get(), &h3);
		REQUIRE(p1 != nullptr && h1);
		REQUIRE(p2 != nullptr && h2);
		REQUIRE(p3 != nullptr && h3);

		if (backend.Capabilities().supports_mesh_shaders) {
			struct utsname uts {};
			int            darwin_major = 0;
			if (uname(&uts) == 0) {
				darwin_major = std::atoi(uts.release);
			}
			bool mesh_hit2            = false;
			mesh_pdesc.binary_archive = arch3.get();
			mesh_pdesc.out_cache_hit  = &mesh_hit2;
			mesh_pdesc.label          = "ShardMesh2";
			auto mpso2 =
			    MetalRenderPipeline::Compile(device, ms_abi, &fs_abi, mesh_pdesc, &error);
			REQUIRE(mpso2 != nullptr);
			if (darwin_major >= 24) {
				REQUIRE(mesh_hit2);
			}
		}
		REQUIRE(arch3->AddedCount() == 0);
	}

	REQUIRE(MetalPipelineBinaryArchive::HasOnDiskArchives(base_path.string().c_str()));
	MetalPipelineBinaryArchive::RemoveOnDiskArchives(base_path.string().c_str());
	REQUIRE(!MetalPipelineBinaryArchive::HasOnDiskArchives(base_path.string().c_str()));
	REQUIRE(!std::filesystem::exists(base_path));
	REQUIRE(!std::filesystem::exists(temp_dir / "PPSA_TEST.metal_archive.d0000"));

	std::printf("Metal sharded async binary archive + MeshEXT cache roundtrip OK\n");
	return true;
}

} // namespace

int main() {
	std::string error;
	auto        backend = MetalBackend::Create(&error);
	if (!backend) {
		std::fprintf(stderr, "MetalBackend::Create failed: %s\n", error.c_str());
		return 1;
	}
	std::printf("Metal Hito2a device: %s (UMA=%d metal3=%d metal4=%d)\n",
	            backend->Capabilities().name.c_str(),
	            backend->Capabilities().has_unified_memory ? 1 : 0,
	            backend->Capabilities().supports_metal3 ? 1 : 0,
	            backend->Capabilities().supports_metal4 ? 1 : 0);

	if (!TestTimelineEventAndFillAndCopy(*backend)) return 1;
	if (!TestFaultBufferProcessDispatch(*backend)) return 1;
	if (!TestTilerStandard64Roundtrip(*backend)) return 1;
	if (!TestPs5BdaAndAliasedArraysAndTextures(*backend)) return 1;
	if (!TestHito2bImageClearSwizzleResolveAndRender(*backend)) return 1;
	if (!TestHito2cGraphicsPipelineDynamicStateAndDraw(*backend)) return 1;
	if (!TestPs5BufferSizeConstantsOpArrayLength(*backend)) return 1;
	if (!TestMetalBlockTexelViewAndCrossBlockCopy(*backend)) return 1;
	if (!TestHito3MeshPipelineAndDraw(*backend)) return 1;
	if (!TestMetalSplitPerVertexFlatAndBarycentricPipeline(*backend)) return 1;
	if (!TestMetal1DTextureQuerySizeWithDynamicLodPipeline(*backend)) return 1;
	if (!TestMetalPackedF16HalfInterpolationPipeline(*backend)) return 1;
	if (!TestMetalRectListExpansionPipeline(*backend)) return 1;
	if (!TestMetalPipelineBinaryArchiveRoundtrip(*backend)) return 1;
	if (!TestMetalAttachmentlessRenderPass(*backend)) return 1;
	if (!TestMetalMeshClipDistancePipeline(*backend)) return 1;
	if (!TestMetalBinaryArchiveShardedAsyncAndMesh(*backend)) return 1;

	std::printf("ALL MACOS METAL HITO2/HITO3 TESTS PASSED\n");
	return 0;
}
