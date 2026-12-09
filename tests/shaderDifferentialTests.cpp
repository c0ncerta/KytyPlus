#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/metal/metalContext.h"
#include "graphics/metal/metalRuntime.h"
#include "graphics/metal/metalShaderAbi.h"
#include "graphics/shader/diag/computeCapture.h"
#include "graphics/shader/diag/rdna2ComputeInterpreter.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::ShaderDiag;
using namespace Libs::Graphics::ShaderRecompiler;

// -----------------------------------------------------------------------------
// Minimal RDNA2 Instruction Encoders (for synthetic self-tests)
// -----------------------------------------------------------------------------

namespace Enc {

constexpr uint32_t Sgpr(uint32_t r) { return r; }
constexpr uint32_t Vgpr(uint32_t r) { return 256u + r; }
constexpr uint32_t InlineInt(int32_t v) {
	return v >= 0 ? static_cast<uint32_t>(128 + v) : static_cast<uint32_t>(192 - v);
}
constexpr uint32_t VccLo   = 106u;
constexpr uint32_t M0      = 124u;
constexpr uint32_t ExecLo  = 126u;
constexpr uint32_t Literal = 255u;

inline uint32_t Sop1(uint32_t op, uint32_t sdst, uint32_t ssrc0) {
	return 0xbe800000u | ((sdst & 0x7fu) << 16u) | ((op & 0xffu) << 8u) | (ssrc0 & 0xffu);
}

inline uint32_t Sop2(uint32_t op, uint32_t sdst, uint32_t ssrc0, uint32_t ssrc1) {
	return (2u << 30u) | ((op & 0x7fu) << 23u) | ((sdst & 0x7fu) << 16u) |
	       ((ssrc1 & 0xffu) << 8u) | (ssrc0 & 0xffu);
}

inline uint32_t Sopc(uint32_t op, uint32_t ssrc0, uint32_t ssrc1) {
	return 0xbf000000u | ((op & 0x7fu) << 16u) | ((ssrc1 & 0xffu) << 8u) | (ssrc0 & 0xffu);
}

inline uint32_t Sopp(uint32_t op, int16_t simm16 = 0) {
	return 0xbf800000u | ((op & 0x7fu) << 16u) |
	       (static_cast<uint32_t>(static_cast<uint16_t>(simm16)));
}

inline uint32_t Vop1(uint32_t op, uint32_t vdst, uint32_t src0) {
	return 0x7e000000u | ((vdst & 0xffu) << 17u) | ((op & 0xffu) << 9u) | (src0 & 0x1ffu);
}

inline uint32_t Vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1) {
	return ((op & 0x3fu) << 25u) | ((vdst & 0xffu) << 17u) | ((vsrc1 & 0xffu) << 9u) |
	       (src0 & 0x1ffu);
}

inline uint32_t Vopc(uint32_t op, uint32_t src0, uint32_t vsrc1) {
	return 0x7c000000u | ((op & 0xffu) << 17u) | ((vsrc1 & 0xffu) << 9u) | (src0 & 0x1ffu);
}

inline void EmitMubuf(std::vector<uint32_t>& code, uint32_t op, uint32_t vdata, uint32_t vaddr,
                      uint32_t srsrc_base, uint32_t soffset, uint32_t offset = 0, bool idxen = false,
                      bool offen = false, bool glc = false) {
	const uint32_t w0 = 0xe0000000u | ((op & 0x7fu) << 18u) | (((op >> 7u) & 1u) << 25u) |
	                    ((glc ? 1u : 0u) << 14u) | ((idxen ? 1u : 0u) << 13u) |
	                    ((offen ? 1u : 0u) << 12u) | (offset & 0xfffu);
	const uint32_t w1 = ((soffset & 0xffu) << 24u) | (((srsrc_base / 4u) & 0x1fu) << 16u) |
	                    ((vdata & 0xffu) << 8u) | (vaddr & 0xffu);
	code.push_back(w0);
	code.push_back(w1);
}

inline void EmitDs(std::vector<uint32_t>& code, uint32_t op, uint32_t vdst, uint32_t addr,
                   uint32_t data0, uint32_t data1 = 0, uint16_t offset = 0) {
	const uint32_t w0 = 0xd8000000u | ((op & 0xffu) << 18u) | (offset & 0xffffu);
	const uint32_t w1 = ((vdst & 0xffu) << 24u) | ((data1 & 0xffu) << 16u) |
	                    ((data0 & 0xffu) << 8u) | (addr & 0xffu);
	code.push_back(w0);
	code.push_back(w1);
}

void EmitVop1Sdwa(std::vector<uint32_t>& code, uint32_t op, uint32_t vdst, uint32_t src0_raw,
                  uint32_t dst_sel, uint32_t dst_u, uint32_t src0_sel, bool src0_sext,
                  uint32_t s0 = 0) {
	code.push_back(0x7e000000u | ((vdst & 0xffu) << 17u) | ((op & 0xffu) << 9u) | 0xf9u);
	const uint32_t mod = (src0_raw & 0xffu) | ((dst_sel & 7u) << 8u) | ((dst_u & 3u) << 11u) |
	                     ((src0_sel & 7u) << 16u) | ((src0_sext ? 1u : 0u) << 19u) |
	                     ((s0 & 1u) << 23u);
	code.push_back(mod);
}

void EmitVop2Sdwa(std::vector<uint32_t>& code, uint32_t op, uint32_t vdst, uint32_t src0_raw,
                  uint32_t vsrc1_raw, uint32_t dst_sel, uint32_t dst_u, uint32_t src0_sel,
                  bool src0_sext, uint32_t src1_sel, bool src1_sext, uint32_t s0 = 0,
                  uint32_t s1 = 0) {
	code.push_back(((op & 0x3fu) << 25u) | ((vdst & 0xffu) << 17u) | ((vsrc1_raw & 0xffu) << 9u) |
	               0xf9u);
	const uint32_t mod = (src0_raw & 0xffu) | ((dst_sel & 7u) << 8u) | ((dst_u & 3u) << 11u) |
	                     ((src0_sel & 7u) << 16u) | ((src0_sext ? 1u : 0u) << 19u) |
	                     ((s0 & 1u) << 23u) | ((src1_sel & 7u) << 24u) |
	                     ((src1_sext ? 1u : 0u) << 27u) | ((s1 & 1u) << 31u);
	code.push_back(mod);
}

void EmitVopcSdwa(std::vector<uint32_t>& code, uint32_t op, uint32_t src0_raw, uint32_t vsrc1_raw,
                  uint32_t src0_sel, bool src0_sext, bool src0_neg, bool src0_abs, uint32_t s0,
                  uint32_t src1_sel, bool src1_sext, bool src1_neg, bool src1_abs, uint32_t s1,
                  uint32_t sd = 0u, uint32_t sdst = 0u) {
	code.push_back(0x7c000000u | ((op & 0xffu) << 17u) | ((vsrc1_raw & 0xffu) << 9u) | 0xf9u);
	const uint32_t mod = (src0_raw & 0xffu) | ((sdst & 0x7fu) << 8u) | ((sd & 1u) << 15u) |
	                     ((src0_sel & 7u) << 16u) | ((src0_sext ? 1u : 0u) << 19u) |
	                     ((src0_neg ? 1u : 0u) << 20u) | ((src0_abs ? 1u : 0u) << 21u) |
	                     ((s0 & 1u) << 23u) | ((src1_sel & 7u) << 24u) |
	                     ((src1_sext ? 1u : 0u) << 27u) | ((src1_neg ? 1u : 0u) << 28u) |
	                     ((src1_abs ? 1u : 0u) << 29u) | ((s1 & 1u) << 31u);
	code.push_back(mod);
}

std::array<uint32_t, 4> MakeRawBufferVSharp(uint64_t base48, uint32_t num_records,
                                            uint32_t stride = 0) {
	ShaderBufferResource r {};
	r.UpdateAddress48(base48);
	r.fields[1] |= (stride & 0x3fffu) << 16u;
	r.fields[2] = num_records;
	// DataFormat k32UInt = 20 (bits 18:12), OOB_SELECT = 3 (raw byte bounds when stride==0, or 0)
	const uint32_t oob = (stride == 0u) ? 3u : 0u;
	r.fields[3] = (20u << 12u) | (oob << 28u) | (4u << 0u) | (5u << 3u) | (6u << 6u) | (7u << 9u);
	return {r.fields[0], r.fields[1], r.fields[2], r.fields[3]};
}

} // namespace Enc

// -----------------------------------------------------------------------------
// Metal Offline Replay Helpers
// -----------------------------------------------------------------------------

struct ReplayBufferInput {
	uint32_t                 descriptor_index = 0;
	uint64_t                 guest_address    = 0;
	uint32_t                 align_adj        = 0;
	uint32_t                 metal_size       = 0;
	bool                     written          = false;
	std::span<const uint8_t> initial_mtl_bytes;
};

struct MetalReplayResult {
	bool                                              ok = false;
	std::string                                       error;
	std::unordered_map<uint32_t, std::vector<uint8_t>> post_buffers;
};

bool ValidateSpirvModule(std::span<const uint32_t> spirv, std::string& out_error) {
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          msgs;
	tools.SetMessageConsumer(
	    [&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
		    msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	    });
	if (!tools.Validate(spirv.data(), spirv.size())) {
		out_error = msgs;
		return false;
	}
	return true;
}

MetalReplayResult ExecuteSpirvOnMetal(
    MetalBackend& backend, std::span<const uint32_t> spirv, const uint32_t group_count[3],
    const uint32_t lds_size_dwords, std::span<const ReplayBufferInput> input_buffers,
    std::span<const uint32_t> flattened_srt, std::span<const uint32_t> push_data,
    std::span<const uint32_t> shader_data_buffer_words,
    std::span<const uint32_t> captured_buffer_sizes,
    const std::vector<CapturedGuestPage>& extra_bda_pages = {},
    std::span<const uint8_t> blob = {}, bool safe_math = false) {
	MetalReplayResult res {};
	void*             device = backend.DeviceHandle();
	void*             queue  = backend.CommandQueueHandle();
	std::string       err;

	MetalAbiOptions abi_opts {};
	abi_opts.msl_major            = 3;
	abi_opts.msl_minor            = 2;
	abi_opts.use_argument_buffers = true;
	const auto translated         = TranslateSpirvToMslWithAbi(spirv, abi_opts);
	if (!translated.ok) {
		res.error = "TranslateSpirvToMslWithAbi failed: " + translated.error;
		return res;
	}

	auto pso = MetalComputePipeline::Compile(device, translated, {}, &err, nullptr, nullptr, safe_math);
	if (!pso) {
		res.error = "MetalComputePipeline::Compile failed: " + err;
		return res;
	}

	std::unordered_map<uint32_t, std::unique_ptr<MetalBuffer>> mtl_buffers;
	std::unordered_map<uint32_t, const ReplayBufferInput*>     buf_meta;
	for (const auto& b: input_buffers) {
		buf_meta[b.descriptor_index] = &b;
		const uint64_t alloc_sz = std::max<uint64_t>(
		    {64ull, b.metal_size, static_cast<uint64_t>(b.initial_mtl_bytes.size())});
		auto mb = MetalBuffer::Create(device, alloc_sz, true, "DiffTestBuf", &err);
		if (!mb) {
			res.error = "MetalBuffer::Create failed: " + err;
			return res;
		}
		std::memset(mb->Mapped(), 0, static_cast<size_t>(alloc_sz));
		if (!b.initial_mtl_bytes.empty()) {
			std::memcpy(mb->Mapped(), b.initial_mtl_bytes.data(), b.initial_mtl_bytes.size());
		}
		mtl_buffers[b.descriptor_index] = std::move(mb);
	}

	std::vector<std::unique_ptr<MetalBuffer>> extra_buffers;
	const auto make_buf = [&](std::span<const uint8_t> init_bytes, uint64_t min_size,
	                          const char* name) -> MetalBuffer* {
		const uint64_t alloc_sz =
		    std::max<uint64_t>({64ull, min_size, static_cast<uint64_t>(init_bytes.size())});
		auto mb = MetalBuffer::Create(device, alloc_sz, true, name, &err);
		if (!mb) {
			return nullptr;
		}
		std::memset(mb->Mapped(), 0, static_cast<size_t>(alloc_sz));
		if (!init_bytes.empty()) {
			std::memcpy(mb->Mapped(), init_bytes.data(), init_bytes.size());
		}
		extra_buffers.push_back(std::move(mb));
		return extra_buffers.back().get();
	};

	std::vector<MetalArgumentBufferItem> items;
	std::vector<void*>                   ro_resources;
	std::vector<void*>                   rw_resources;
	std::vector<uint32_t> buffer_sizes(translated.buffer_size_count, 0u);

	const auto record_size = [&](uint32_t msl_idx, uint64_t fallback_sz) {
		if (!translated.uses_buffer_size_buffer || msl_idx >= buffer_sizes.size()) {
			return;
		}
		if (msl_idx < captured_buffer_sizes.size() && captured_buffer_sizes[msl_idx] != 0u) {
			buffer_sizes[msl_idx] = captured_buffer_sizes[msl_idx];
		} else {
			buffer_sizes[msl_idx] = static_cast<uint32_t>(std::min<uint64_t>(fallback_sz, UINT32_MAX));
		}
	};

	const auto push_res = [&](void* h, bool writable) {
		if (writable) {
			rw_resources.push_back(h);
		} else {
			ro_resources.push_back(h);
		}
	};

	// Optional BDA pagetable + page buffers
	MetalBuffer* bda_table_buf = nullptr;
	if (translated.uses_physical_storage_buffer) {
		bda_table_buf = make_buf({}, BufferCache::BDA_PAGETABLE_SIZE, "DiffTestBdaTable");
		if (!bda_table_buf) {
			res.error = "failed to create BDA pagetable buffer";
			return res;
		}
		std::unordered_map<uint64_t, std::array<uint8_t, BufferCache::CACHING_PAGESIZE>>
		           page_contents;
		const auto overlay_range = [&](uint64_t guest_addr, std::span<const uint8_t> bytes,
		                               uint64_t range_size) {
			if (guest_addr == 0 || range_size == 0) return;
			if (guest_addr > UINT64_MAX - range_size) return;
			uint64_t pos = 0;
			while (pos < range_size) {
				const uint64_t cur_addr  = guest_addr + pos;
				const uint64_t page_base = cur_addr & ~(BufferCache::CACHING_PAGESIZE - 1ull);
				const uint64_t page_off  = cur_addr - page_base;
				const uint64_t chunk =
				    std::min(range_size - pos, BufferCache::CACHING_PAGESIZE - page_off);
				auto [it, inserted] = page_contents.try_emplace(page_base);
				if (inserted) {
					it->second.fill(0);
				}
				if (pos < bytes.size()) {
					const uint64_t copy_len =
					    std::min<uint64_t>(chunk, bytes.size() - pos);
					std::memcpy(it->second.data() + page_off, bytes.data() + pos,
					            static_cast<size_t>(copy_len));
				}
				pos += chunk;
			}
		};
		for (const auto& page: extra_bda_pages) {
			if (page.guest_address == 0 || page.size == 0) continue;
			std::span<const uint8_t> slice;
			if (page.blob_offset != UINT64_MAX && page.blob_offset <= blob.size() &&
			    page.size <= blob.size() - page.blob_offset) {
				slice = blob.subspan(static_cast<size_t>(page.blob_offset),
				                     static_cast<size_t>(page.size));
			}
			overlay_range(page.guest_address, slice, page.size);
		}
		for (const auto& [desc_idx, mb]: mtl_buffers) {
			const auto* meta = buf_meta[desc_idx];
			if (meta->guest_address != 0 && mb->Size() > meta->align_adj) {
				const uint64_t payload_sz = mb->Size() - meta->align_adj;
				const auto*    payload_ptr =
				    static_cast<const uint8_t*>(mb->Mapped()) + meta->align_adj;
				overlay_range(
				    meta->guest_address,
				    std::span<const uint8_t>(payload_ptr, static_cast<size_t>(payload_sz)),
				    payload_sz);
			}
		}
		for (const auto& [page_base, page_bytes]: page_contents) {
			const uint64_t table_off = BufferCache::PageIndex(page_base) * sizeof(uint64_t);
			if (table_off + sizeof(uint64_t) > bda_table_buf->Size()) {
				continue;
			}
			auto* pb = make_buf(page_bytes, BufferCache::CACHING_PAGESIZE, "DiffTestBdaPage");
			if (!pb) {
				res.error = "failed to create BDA page buffer";
				return res;
			}
			const uint64_t gpu_addr = pb->GpuAddress();
			std::memcpy(bda_table_buf->Mapped() + table_off, &gpu_addr, sizeof(gpu_addr));
			push_res(pb->NativeHandle(), true);
		}
	}

	for (const auto& b: translated.bindings) {
		if (!b.is_used) {
			continue;
		}
		const uint32_t local_u32 = b.binding % static_cast<uint32_t>(IR::DescriptorBindingKind::Count);
		const auto     kind      = static_cast<IR::DescriptorBindingKind>(local_u32);
		if (kind == IR::DescriptorBindingKind::Buffers) {
			for (uint32_t j = 0; j < b.count; ++j) {
				MetalBuffer* mb = nullptr;
				auto         it = mtl_buffers.find(j);
				if (it != mtl_buffers.end()) {
					mb = it->second.get();
				} else {
					mb = make_buf({}, 64ull, "DiffTestDummyBuf");
					if (!mb) {
						res.error = "failed to create dummy buffer";
						return res;
					}
				}
				items.push_back({MetalArgumentBufferItem::Type::Buffer, b.msl_index + j,
				                 mb->NativeHandle(), 0});
				const auto meta_it = buf_meta.find(j);
				const uint64_t sz  = (meta_it != buf_meta.end() && meta_it->second->metal_size != 0)
				                         ? meta_it->second->metal_size
				                         : mb->Size();
				record_size(b.msl_index + j, sz);
				push_res(mb->NativeHandle(), b.is_writable);
			}
		} else if (kind == IR::DescriptorBindingKind::FlattenedSrt) {
			std::span<const uint8_t> s(
			    reinterpret_cast<const uint8_t*>(flattened_srt.data()),
			    flattened_srt.size_bytes());
			auto* mb = make_buf(s, 64ull, "DiffTestSrt");
			if (!mb) {
				res.error = "failed to create FlattenedSrt buffer";
				return res;
			}
			items.push_back(
			    {MetalArgumentBufferItem::Type::Buffer, b.msl_index, mb->NativeHandle(), 0});
			record_size(b.msl_index, std::max<uint64_t>(s.size(), 64ull));
			push_res(mb->NativeHandle(), b.is_writable);
		} else if (kind == IR::DescriptorBindingKind::ShaderData) {
			std::span<const uint8_t> s(
			    reinterpret_cast<const uint8_t*>(shader_data_buffer_words.data()),
			    shader_data_buffer_words.size_bytes());
			auto* mb = make_buf(s, 64ull, "DiffTestShaderData");
			if (!mb) {
				res.error = "failed to create ShaderData buffer";
				return res;
			}
			items.push_back(
			    {MetalArgumentBufferItem::Type::Buffer, b.msl_index, mb->NativeHandle(), 0});
			record_size(b.msl_index, std::max<uint64_t>(s.size(), 64ull));
			push_res(mb->NativeHandle(), b.is_writable);
		} else if (kind == IR::DescriptorBindingKind::SharedMemory) {
			const uint64_t total_groups = static_cast<uint64_t>(std::max(group_count[0], 1u)) *
			                              std::max(group_count[1], 1u) *
			                              std::max(group_count[2], 1u);
			const uint64_t lds_bytes =
			    std::max<uint64_t>(static_cast<uint64_t>(lds_size_dwords) * 4ull, 65536ull) *
			    total_groups;
			auto* mb = make_buf({}, lds_bytes, "DiffTestSharedMem");
			if (!mb) {
				res.error = "failed to create SharedMemory buffer";
				return res;
			}
			items.push_back(
			    {MetalArgumentBufferItem::Type::Buffer, b.msl_index, mb->NativeHandle(), 0});
			record_size(b.msl_index, lds_bytes);
			push_res(mb->NativeHandle(), true);
		} else if (kind == IR::DescriptorBindingKind::BdaPagetable) {
			if (!bda_table_buf) {
				bda_table_buf = make_buf({}, BufferCache::BDA_PAGETABLE_SIZE, "DiffTestBdaTable");
			}
			items.push_back({MetalArgumentBufferItem::Type::Buffer, b.msl_index,
			                 bda_table_buf->NativeHandle(), 0});
			record_size(b.msl_index, bda_table_buf->Size());
			push_res(bda_table_buf->NativeHandle(), false);
		} else if (kind == IR::DescriptorBindingKind::FaultBuffer ||
		           kind == IR::DescriptorBindingKind::Gds) {
			auto* mb = make_buf({}, 4096ull, "DiffTestAux");
			if (!mb) {
				res.error = "failed to create aux buffer";
				return res;
			}
			items.push_back(
			    {MetalArgumentBufferItem::Type::Buffer, b.msl_index, mb->NativeHandle(), 0});
			record_size(b.msl_index, mb->Size());
			push_res(mb->NativeHandle(), true);
		} else {
			res.error = "unsupported binding kind in replay (" + std::to_string(local_u32) + ")";
			return res;
		}
	}

	MetalCommandSession cmd;
	if (!cmd.Begin(queue, nullptr, 0, &err)) {
		res.error = "MetalCommandSession::Begin failed: " + err;
		return res;
	}
	cmd.SetComputePipeline(*pso);

	void* size_mtl = nullptr;
	if (translated.uses_buffer_size_buffer && !buffer_sizes.empty()) {
		uint64_t size_off = 0;
		void*    size_cpu = nullptr;
		if (!cmd.AllocateArgumentSlice(device, buffer_sizes.size() * sizeof(uint32_t), size_mtl,
		                               size_off, &size_cpu)) {
			res.error = "AllocateArgumentSlice for buffer_sizes failed";
			return res;
		}
		std::memcpy(size_cpu, buffer_sizes.data(), buffer_sizes.size() * sizeof(uint32_t));
		items.push_back({MetalArgumentBufferItem::Type::Buffer, translated.buffer_size_arg_id,
		                 size_mtl, size_off});
		ro_resources.push_back(size_mtl);
	}

	if (translated.uses_argument_buffer) {
		const uint64_t arg_len = pso->ArgumentBufferLength(translated.argument_buffer_slot);
		if (arg_len > 0) {
			void*    arg_mtl = nullptr;
			uint64_t arg_off = 0;
			if (!cmd.AllocateArgumentSlice(device, arg_len, arg_mtl, arg_off)) {
				res.error = "AllocateArgumentSlice for argbuf failed";
				return res;
			}
			if (!pso->EncodeArgumentBuffer(translated.argument_buffer_slot, items, arg_mtl, arg_off,
			                               nullptr, &err)) {
				res.error = "EncodeArgumentBuffer failed: " + err;
				return res;
			}
			cmd.SetComputeBuffer(arg_mtl, arg_off, translated.argument_buffer_slot);
		}
	}

	if (translated.uses_push_constants) {
		IR::PushData pd {};
		const size_t n = std::min<size_t>(push_data.size(), pd.dwords.size());
		std::copy_n(push_data.data(), n, pd.dwords.data());
		cmd.SetComputeBytes(pd.dwords.data(), sizeof(pd), translated.push_constant_slot);
	}

	if (!ro_resources.empty()) {
		cmd.UseComputeResources(ro_resources, false);
	}
	if (!rw_resources.empty()) {
		cmd.UseComputeResources(rw_resources, true);
	}

	std::fflush(stdout);
	cmd.DispatchThreadgroups(std::max(group_count[0], 1u), std::max(group_count[1], 1u),
	                         std::max(group_count[2], 1u));
	if (!cmd.Commit(nullptr, 0, true, &err)) {
		res.error = "MetalCommandSession::Commit failed: " + err;
		return res;
	}

	for (const auto& [desc_idx, mb]: mtl_buffers) {
		std::vector<uint8_t> out(static_cast<size_t>(mb->Size()));
		std::memcpy(out.data(), mb->Mapped(), out.size());
		res.post_buffers[desc_idx] = std::move(out);
	}
	res.ok = true;
	return res;
}

// Compile RDNA2 code via ShaderRecompiler + MaterializeResources + ExecuteSpirvOnMetal
struct RecompiledMetalRun {
	bool                                               ok = false;
	std::string                                        error;
	std::vector<uint32_t>                              spirv;
	std::unordered_map<uint32_t, std::vector<uint8_t>> post_buffers;
};

RecompiledMetalRun RecompileAndRunOnMetal(
    MetalBackend& backend, std::span<const uint32_t> code, const CompileOptions& options,
    const GuestMemoryView& initial_mem, std::span<const ReplayBufferInput> input_buffers,
    const uint32_t group_count[3], const std::vector<CapturedGuestPage>& extra_bda_pages = {},
    std::span<const uint8_t> blob = {}, bool safe_math = false) {
	RecompiledMetalRun out {};
	auto               translated = TranslateProgram(code, options);
	auto               plan       = IR::ExtractResourcePlan(translated.program);

	struct ReaderCtx {
		const GuestMemoryView* mem = nullptr;
	} reader_ctx {&initial_mem};

	const auto read_mem = [](void* userdata, uint64_t address, std::span<uint32_t> values) -> bool {
		auto* ctx = static_cast<ReaderCtx*>(userdata);
		if (ctx == nullptr || ctx->mem == nullptr || values.empty()) {
			return false;
		}
		std::string dummy;
		return ctx->mem->ReadBytes(address, values.data(), values.size_bytes(), &dummy);
	};

	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	const IR::SrtRuntime       runtime {
	          .user_data                  = options.user_data,
	          .shader_base                = 0x0000000100000000ull,
	          .read_memory                = read_mem,
	          .userdata                   = &reader_ctx,
	          .read_specialization_memory = read_mem,
    };
	if (!IR::MaterializeResources(plan, runtime, snapshot, specialization)) {
		out.error = "MaterializeResources failed";
		return out;
	}

	auto compiled = CompileProgram(std::move(translated), options, specialization, 0u);
	out.spirv     = compiled.spirv;

	std::string val_err;
	if (!ValidateSpirvModule(out.spirv, val_err)) {
		out.error = "SPIR-V validation failed: " + val_err;
		return out;
	}

	const auto&            bindings = compiled.program.bindings;
	std::vector<uint32_t>  shader_data(bindings.ShaderDataDwords(), 0u);
	for (size_t i = 0; i < compiled.program.info.user_data_registers.size(); ++i) {
		const uint32_t reg = compiled.program.info.user_data_registers[i];
		const uint32_t idx = reg - compiled.program.user_data_base;
		if (idx < snapshot.user_data.size() && i < shader_data.size()) {
			shader_data[i] = snapshot.user_data[idx];
		}
	}
	for (const auto& b: input_buffers) {
		const uint32_t dw = bindings.memory_offset_dword + b.descriptor_index / 4u;
		const uint32_t sh = (b.descriptor_index % 4u) * 8u;
		if (dw < shader_data.size()) {
			shader_data[dw] |= (b.align_adj & 0xffu) << sh;
		}
	}

	std::vector<uint32_t> push_dwords(IR::PushData::DwordCount, 0u);
	if (bindings.UsesPushData()) {
		for (size_t i = 0; i < shader_data.size() &&
		                   bindings.push_data_start_dword + i < push_dwords.size();
		     ++i) {
			push_dwords[bindings.push_data_start_dword + i] = shader_data[i];
		}
		if (bindings.dispatch_thread_dword != IR::PushData::NoStart &&
		    options.input_info.compute != nullptr) {
			for (uint32_t ax = 0; ax < 3u; ++ax) {
				if (bindings.dispatch_thread_dword + ax < push_dwords.size()) {
					push_dwords[bindings.dispatch_thread_dword + ax] =
					    options.input_info.compute->dispatch_threads_num[ax];
				}
			}
		}
	}

	const uint32_t lds_dwords =
	    options.input_info.compute != nullptr ? options.input_info.compute->lds_size_dwords : 0u;

	const auto mtl_res = ExecuteSpirvOnMetal(
	    backend, out.spirv, group_count, lds_dwords, input_buffers, snapshot.flattened_srt,
	    push_dwords, shader_data, {}, extra_bda_pages, blob, safe_math);
	if (!mtl_res.ok) {
		out.error = mtl_res.error;
		return out;
	}
	out.post_buffers = mtl_res.post_buffers;
	out.ok           = true;
	return out;
}

enum class BufferDiffKind {
	ExactMatch,
	CanonicalQuietNaNSignOnly,
	SemanticDivergence,
};

struct BufferDiffSummary {
	BufferDiffKind kind              = BufferDiffKind::ExactMatch;
	size_t         first_byte_offset = 0;
	uint32_t       first_exp_dw      = 0;
	uint32_t       first_act_dw      = 0;
	size_t         diff_dword_count  = 0;
};

// Two float32 values match up to quiet-NaN sign bit iff they have all bits identical except bit 31
// and both represent an IEEE-754 float32 quiet NaN (exponent == 0xff, quiet bit 22 == 1).
bool DiffIsQuietNaNSignOnlyF32(uint32_t exp_dw, uint32_t act_dw) noexcept {
	return ((exp_dw ^ act_dw) == 0x80000000u) && ((exp_dw & 0x7fc00000u) == 0x7fc00000u);
}

BufferDiffSummary ClassifyBufferDiff(std::span<const uint8_t> expected,
                                       std::span<const uint8_t> actual) noexcept {
	BufferDiffSummary summary {};
	const size_t      common_bytes = std::min(expected.size(), actual.size());
	const size_t      common_dw    = common_bytes / 4u;
	bool              saw_any      = false;
	bool              all_qnan_sgn = true;

	for (size_t d = 0; d < common_dw; ++d) {
		uint32_t exp_dw = 0;
		uint32_t act_dw = 0;
		std::memcpy(&exp_dw, expected.data() + d * 4u, 4u);
		std::memcpy(&act_dw, actual.data() + d * 4u, 4u);
		if (exp_dw != act_dw) {
			if (!saw_any) {
				saw_any                   = true;
				summary.first_byte_offset = d * 4u;
				summary.first_exp_dw      = exp_dw;
				summary.first_act_dw      = act_dw;
			}
			++summary.diff_dword_count;
			if (!DiffIsQuietNaNSignOnlyF32(exp_dw, act_dw)) {
				all_qnan_sgn = false;
			}
		}
	}

	for (size_t i = common_dw * 4u; i < common_bytes; ++i) {
		if (expected[i] != actual[i]) {
			if (!saw_any) {
				saw_any                   = true;
				summary.first_byte_offset = i;
				summary.first_exp_dw      = expected[i];
				summary.first_act_dw      = actual[i];
			}
			++summary.diff_dword_count;
			all_qnan_sgn = false;
		}
	}

	if (expected.size() != actual.size()) {
		if (!saw_any) {
			saw_any                   = true;
			summary.first_byte_offset = common_bytes;
			summary.first_exp_dw      = static_cast<uint32_t>(expected.size());
			summary.first_act_dw      = static_cast<uint32_t>(actual.size());
		}
		all_qnan_sgn = false;
	}

	if (!saw_any) {
		summary.kind = BufferDiffKind::ExactMatch;
	} else if (all_qnan_sgn) {
		summary.kind = BufferDiffKind::CanonicalQuietNaNSignOnly;
	} else {
		summary.kind = BufferDiffKind::SemanticDivergence;
	}
	return summary;
}

size_t CountDownstreamCaptureReaders(std::span<const CapturedComputeDispatch> downstream,
                                     uint64_t range_addr, uint64_t range_size) {
	if (range_addr == 0 || range_size == 0 || downstream.empty()) {
		return 0;
	}
	const uint64_t range_end =
	    range_addr <= UINT64_MAX - range_size ? range_addr + range_size : UINT64_MAX;
	const auto overlaps = [&](uint64_t addr, uint64_t sz) -> bool {
		if (addr == 0 || sz == 0) {
			return false;
		}
		const uint64_t end = addr <= UINT64_MAX - sz ? addr + sz : UINT64_MAX;
		return addr < range_end && end > range_addr;
	};
	const auto contains_bda_ptr_bytes = [&](std::span<const uint8_t> bytes) -> bool {
		for (size_t off = 0; off + 8u <= bytes.size(); off += 4u) {
			uint64_t raw = 0;
			std::memcpy(&raw, bytes.data() + off, sizeof(raw));
			const uint64_t addr48 = raw & 0x0000ffffffffffffull;
			if (addr48 >= range_addr && addr48 < range_end) {
				return true;
			}
		}
		return false;
	};
	const auto contains_bda_ptr_words = [&](std::span<const uint32_t> words) -> bool {
		return contains_bda_ptr_bytes(std::span<const uint8_t>(
		    reinterpret_cast<const uint8_t*>(words.data()), words.size_bytes()));
	};

	size_t reader_dispatches = 0;
	for (const auto& d: downstream) {
		bool reads = false;
		for (const auto& db: d.buffers) {
			if (overlaps(db.guest_address, db.guest_size)) {
				reads = true;
				break;
			}
			const auto pre_mtl = d.Slice(db.pre_mtl_offset, db.pre_mtl_size);
			if (pre_mtl.size() > db.align_adj &&
			    contains_bda_ptr_bytes(pre_mtl.subspan(db.align_adj))) {
				reads = true;
				break;
			}
			const auto pre_guest = d.Slice(db.pre_guest_offset, db.pre_guest_size);
			if (contains_bda_ptr_bytes(pre_guest)) {
				reads = true;
				break;
			}
		}
		if (!reads && (contains_bda_ptr_words(d.user_data) || contains_bda_ptr_words(d.flattened_srt))) {
			reads = true;
		}
		if (!reads) {
			for (const auto& p: d.srt_pages) {
				if (overlaps(p.guest_address, p.size)) {
					reads = true;
					break;
				}
				if (p.blob_offset != UINT64_MAX && p.blob_offset <= d.blob.size() &&
				    p.size <= d.blob.size() - p.blob_offset &&
				    contains_bda_ptr_bytes(
				        std::span<const uint8_t>(d.blob).subspan(p.blob_offset, p.size))) {
					reads = true;
					break;
				}
			}
		}
		if (reads) {
			++reader_dispatches;
		}
	}
	return reader_dispatches;
}

bool CompareByteSpans(std::span<const uint8_t> expected, std::span<const uint8_t> actual,
                      size_t& out_byte_offset, uint32_t& out_exp_dw, uint32_t& out_act_dw) {
	const size_t common = std::min(expected.size(), actual.size());
	for (size_t i = 0; i < common; ++i) {
		if (expected[i] != actual[i]) {
			const size_t dw_off = i & ~size_t {3};
			out_byte_offset     = dw_off;
			out_exp_dw          = 0;
			out_act_dw          = 0;
			const size_t n_exp  = std::min<size_t>(4u, expected.size() - dw_off);
			const size_t n_act  = std::min<size_t>(4u, actual.size() - dw_off);
			std::memcpy(&out_exp_dw, expected.data() + dw_off, n_exp);
			std::memcpy(&out_act_dw, actual.data() + dw_off, n_act);
			return false;
		}
	}
	if (expected.size() != actual.size()) {
		out_byte_offset = common;
		out_exp_dw      = static_cast<uint32_t>(expected.size());
		out_act_dw      = static_cast<uint32_t>(actual.size());
		return false;
	}
	return true;
}

// -----------------------------------------------------------------------------
// Synthetic Self-Tests (4 tests)
// -----------------------------------------------------------------------------

bool RunDifferentialSynthetic(MetalBackend& backend, const char* name,
                              const CapturedComputeDispatch& cap,
                              const CompileOptions&          compile_opts,
                              const std::vector<ReplayBufferInput>& mtl_inputs) {
	GuestMemoryView mem;
	std::string     err;
	if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, mem, {}, &err)) {
		std::fprintf(stderr, "[FAIL] %s: PopulateMemoryFromCapture: %s\n", name, err.c_str());
		return false;
	}

	const auto interp_res = Rdna2ComputeInterpreter::Run(cap, mem);
	if (!interp_res.ok) {
		std::fprintf(stderr, "[FAIL] %s: RDNA2 interpreter failed: %s\n", name,
		             interp_res.error.c_str());
		return false;
	}

	// Build initial GuestMemoryView again for MaterializeResources SRT readback
	GuestMemoryView init_mem;
	if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, init_mem, {}, &err)) {
		std::fprintf(stderr, "[FAIL] %s: init PopulateMemoryFromCapture: %s\n", name, err.c_str());
		return false;
	}

	const auto mtl_res =
	    RecompileAndRunOnMetal(backend, cap.code, compile_opts, init_mem, mtl_inputs, cap.group_count);
	if (!mtl_res.ok) {
		std::fprintf(stderr, "[FAIL] %s: Metal execution failed: %s\n", name,
		             mtl_res.error.c_str());
		return false;
	}

	for (const auto& buf: cap.buffers) {
		std::vector<uint8_t> oracle_bytes;
		if (!mem.ExtractRange(buf.guest_address, buf.guest_size, oracle_bytes, &err)) {
			std::fprintf(stderr, "[FAIL] %s: ExtractRange buf[%u]: %s\n", name,
			             buf.descriptor_index, err.c_str());
			return false;
		}
		auto it = mtl_res.post_buffers.find(buf.descriptor_index);
		if (it == mtl_res.post_buffers.end()) {
			std::fprintf(stderr, "[FAIL] %s: missing Metal output buf[%u]\n", name,
			             buf.descriptor_index);
			return false;
		}
		if (it->second.size() < buf.align_adj + buf.guest_size) {
			std::fprintf(stderr, "[FAIL] %s: Metal output buf[%u] too small (%zu < %u + %llu)\n",
			             name, buf.descriptor_index, it->second.size(), buf.align_adj,
			             static_cast<unsigned long long>(buf.guest_size));
			return false;
		}
		const std::span<const uint8_t> mtl_slice(it->second.data() + buf.align_adj,
		                                         static_cast<size_t>(buf.guest_size));
		size_t   diff_off = 0;
		uint32_t exp_dw   = 0;
		uint32_t act_dw   = 0;
		if (!CompareByteSpans(oracle_bytes, mtl_slice, diff_off, exp_dw, act_dw)) {
			std::fprintf(stderr,
			             "[FAIL] %s: DIVERGENCE buf[%u] byte_off=0x%zx rdna2=0x%08x metal=0x%08x\n",
			             name, buf.descriptor_index, diff_off, exp_dw, act_dw);
			const size_t n_dw = std::min<size_t>(16u, std::min(oracle_bytes.size(), mtl_slice.size()) / 4u);
			std::fprintf(stderr, "  rdna2 dwords:");
			for (size_t d = 0; d < n_dw; ++d) {
				uint32_t v = 0;
				std::memcpy(&v, oracle_bytes.data() + d * 4u, 4u);
				std::fprintf(stderr, " %08x", v);
			}
			std::fprintf(stderr, "\n  metal dwords:");
			for (size_t d = 0; d < n_dw; ++d) {
				uint32_t v = 0;
				std::memcpy(&v, mtl_slice.data() + d * 4u, 4u);
				std::fprintf(stderr, " %08x", v);
			}
			std::fprintf(stderr, "\n");
			return false;
		}
	}

	std::printf("[PASS] %-46s (steps=%llu, barriers=%llu)\n", name,
	            static_cast<unsigned long long>(interp_res.total_steps),
	            static_cast<unsigned long long>(interp_res.total_barriers));
	return true;
}

bool TestWave64BallotCSelectReadfirstlane(MetalBackend& backend) {
	// Shader:
	//   v1 = v0 & 1
	//   vcc = (v1 == 0)                   [V_CMP_EQ_U32]
	//   s_cmp_eq_u32 s4, 0                [WorkgroupId.x == 0]
	//   s6:7 = s_cselect_b64 vcc, 0
	//   s8:9 = s_and_saveexec_b64 vcc
	//   s10 = v_readfirstlane_b32 v0      [should be 0 for wg 0]
	//   exec = s8:9
	//   v1 = v0 << 4                      [byte offset = lane * 16]
	//   v2 = s6, v3 = s7, v4 = s10, v5 = v0
	//   buffer_store_dwordx4 v2..v5, v1, s0..s3, 0  (offen=1)
	//   s_endpgm
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop2(0x1bu, 1, Enc::InlineInt(1), 0));          // V_AND_B32 v1, 1, v0
	code.push_back(Enc::Vopc(0xc2u, Enc::InlineInt(0), 1));             // V_CMP_EQ_U32 vcc_lo, 0, v1
	code.push_back(Enc::Sopc(0x06u, Enc::Sgpr(4), Enc::InlineInt(0)));  // S_CMP_EQ_U32 s4, 0
	code.push_back(Enc::Sop2(0x0bu, Enc::Sgpr(6), Enc::VccLo, Enc::InlineInt(0))); // S_CSELECT_B64 s6, vcc_lo, 0
	code.push_back(Enc::Sop1(0x24u, Enc::Sgpr(8), Enc::VccLo));         // S_AND_SAVEEXEC_B64 s8, vcc_lo
	code.push_back(Enc::Vop1(0x02u, 10, Enc::Vgpr(0)));                 // V_READFIRSTLANE_B32 s10, v0 (note vdst=sdst for V_READFIRSTLANE!)
	code.push_back(Enc::Sop1(0x04u, Enc::ExecLo, Enc::Sgpr(8)));        // S_MOV_B64 exec_lo, s8
	code.push_back(Enc::Vop2(0x1au, 1, Enc::InlineInt(4), 0));          // V_LSHLREV_B32 v1, 4, v0
	code.push_back(Enc::Vop1(0x01u, 2, Enc::Sgpr(6)));                  // V_MOV_B32 v2, s6
	code.push_back(Enc::Vop1(0x01u, 3, Enc::Sgpr(7)));                  // V_MOV_B32 v3, s7
	code.push_back(Enc::Vop1(0x01u, 4, Enc::Sgpr(10)));                 // V_MOV_B32 v4, s10
	code.push_back(Enc::Vop1(0x01u, 5, Enc::Vgpr(0)));                  // V_MOV_B32 v5, v0
	Enc::EmitMubuf(code, 0x1eu, 2, 1, 0, Enc::InlineInt(0), 0, false, true); // BUFFER_STORE_DWORDX4 v2, v1, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                // S_ENDPGM

	const uint64_t out_addr = 0x0000100000000000ull;
	const uint32_t out_size = 64u * 16u;
	const auto     vsharp   = Enc::MakeRawBufferVSharp(out_addr, out_size, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = 64u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 64u;
	cap.code                = code;
	cap.user_data           = {vsharp[0], vsharp[1], vsharp[2], vsharp[3]};

	CapturedBufferDesc buf {};
	buf.source_index      = 0;
	buf.descriptor_index  = 0;
	buf.written           = true;
	buf.raw_vsharp        = vsharp;
	buf.guest_address     = out_addr;
	buf.guest_size        = out_size;
	buf.metal_buffer_size = out_size;
	cap.buffers.push_back(buf);

	ShaderComputeInputInfo cs {};
	cs.wave_size          = 64u;
	cs.host_subgroup_size = 32u;
	cs.threads_num[0]     = 64u;
	cs.threads_num[1]     = 1u;
	cs.threads_num[2]     = 1u;
	cs.workgroup_register = 4;
	cs.thread_ids_num     = 1;
	cs.group_id[0]        = true;

	CompileOptions opts {};
	opts.stage              = ShaderType::Compute;
	opts.wave_size          = 64u;
	opts.user_data          = cap.user_data;
	opts.input_info.compute = &cs;

	std::vector<uint8_t> zero_init(out_size, 0u);
	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, out_addr, 0, out_size, true, zero_init},
	};
	return RunDifferentialSynthetic(backend, "Synthetic_Wave64_Ballot_CSelect_Readfirstlane", cap,
	                                opts, mtl_inputs);
}

bool TestLdsAddRtnBarrierCompaction(MetalBackend& backend, uint32_t wave_size) {
	// 256 threads in 1 workgroup:
	//   1) lane 0 writes lds[0] = 0
	//   2) S_BARRIER
	//   3) threads with (v0 & 3) == 0 do pos = DS_ADD_RTN_U32(lds[0], 1),
	//      and store 0xA000u at out[pos * 4]
	//   4) S_BARRIER
	//   5) all 256 threads read total = DS_READ_B32(lds[0]) and store total at out[(64 + v0) * 4]
	std::vector<uint32_t> code;
	code.push_back(Enc::Vopc(0xc2u, Enc::InlineInt(0), 0));               // V_CMP_EQ_U32 vcc_lo, 0, v0
	code.push_back(Enc::Sop1(0x04u, Enc::Sgpr(6), Enc::ExecLo));          // S_MOV_B64 s6, exec_lo
	code.push_back(Enc::Sop1(0x24u, Enc::Sgpr(6), Enc::VccLo));           // S_AND_SAVEEXEC_B64 s6, vcc_lo
	code.push_back(Enc::Vop1(0x01u, 1, Enc::InlineInt(0)));               // V_MOV_B32 v1, 0
	Enc::EmitDs(code, 0x0du, 0, 1, 1);                                    // DS_WRITE_B32 v0, v1, v1 (addr=v1=0, data=v1=0)
	code.push_back(Enc::Sop1(0x04u, Enc::ExecLo, Enc::Sgpr(6)));          // S_MOV_B64 exec_lo, s6
	code.push_back(Enc::Sopp(0x0au, 0));                                  // S_BARRIER

	code.push_back(Enc::Vop2(0x1bu, 2, Enc::InlineInt(3), 0));            // V_AND_B32 v2, 3, v0
	code.push_back(Enc::Vopc(0xc2u, Enc::InlineInt(0), 2));               // V_CMP_EQ_U32 vcc_lo, 0, v2
	code.push_back(Enc::Sop1(0x24u, Enc::Sgpr(6), Enc::VccLo));           // S_AND_SAVEEXEC_B64 s6, vcc_lo
	code.push_back(Enc::Vop1(0x01u, 1, Enc::InlineInt(0)));               // V_MOV_B32 v1, 0
	code.push_back(Enc::Vop1(0x01u, 3, Enc::InlineInt(1)));               // V_MOV_B32 v3, 1
	Enc::EmitDs(code, 0x20u, 4, 1, 3);                                    // DS_ADD_RTN_U32 v4, v1, v3
	code.push_back(Enc::Vop2(0x1au, 4, Enc::InlineInt(2), 4));            // V_LSHLREV_B32 v4, 2, v4 (pos * 4)
	code.push_back(Enc::Vop1(0x01u, 5, Enc::Literal));                    // V_MOV_B32 v5, 0xA000
	code.push_back(0x0000A000u);
	Enc::EmitMubuf(code, 0x1cu, 5, 4, 0, Enc::InlineInt(0), 0, false, true); // BUFFER_STORE_DWORD v5, v4, s0, 0 offen=1
	code.push_back(Enc::Sop1(0x04u, Enc::ExecLo, Enc::Sgpr(6)));          // S_MOV_B64 exec_lo, s6
	code.push_back(Enc::Sopp(0x0au, 0));                                  // S_BARRIER

	code.push_back(Enc::Vop1(0x01u, 1, Enc::InlineInt(0)));               // V_MOV_B32 v1, 0
	Enc::EmitDs(code, 0x36u, 6, 1, 0);                                    // DS_READ_B32 v6, v1
	code.push_back(Enc::Vop2(0x25u, 7, Enc::InlineInt(64), 0));           // V_ADD_NC_U32 v7, 64, v0
	code.push_back(Enc::Vop2(0x1au, 7, Enc::InlineInt(2), 7));            // V_LSHLREV_B32 v7, 2, v7
	Enc::EmitMubuf(code, 0x1cu, 6, 7, 0, Enc::InlineInt(0), 0, false, true); // BUFFER_STORE_DWORD v6, v7, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                  // S_ENDPGM

	const uint64_t out_addr = 0x0000100000010000ull;
	const uint32_t out_size = (64u + 256u) * 4u;
	const auto     vsharp   = Enc::MakeRawBufferVSharp(out_addr, out_size, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = wave_size;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 256u;
	cap.lds_size_dwords     = 64u;
	cap.code                = code;
	cap.user_data           = {vsharp[0], vsharp[1], vsharp[2], vsharp[3]};

	CapturedBufferDesc buf {};
	buf.source_index      = 0;
	buf.descriptor_index  = 0;
	buf.written           = true;
	buf.raw_vsharp        = vsharp;
	buf.guest_address     = out_addr;
	buf.guest_size        = out_size;
	buf.metal_buffer_size = out_size;
	cap.buffers.push_back(buf);

	ShaderComputeInputInfo cs {};
	cs.wave_size          = wave_size;
	cs.host_subgroup_size = 32u;
	cs.threads_num[0]     = 256u;
	cs.threads_num[1]     = 1u;
	cs.threads_num[2]     = 1u;
	cs.lds_size_dwords    = 64u;
	cs.workgroup_register = 4;
	cs.thread_ids_num     = 1;
	cs.group_id[0]        = true;

	CompileOptions opts {};
	opts.stage              = ShaderType::Compute;
	opts.wave_size          = wave_size;
	opts.user_data          = cap.user_data;
	opts.input_info.compute = &cs;

	std::vector<uint8_t> zero_init(out_size, 0u);
	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, out_addr, 0, out_size, true, zero_init},
	};
	const std::string label =
	    "Synthetic_LDS_AddRtn_Barrier_w" + std::to_string(wave_size);
	return RunDifferentialSynthetic(backend, label.c_str(), cap, opts, mtl_inputs);
}

bool TestSub16ByteAdjOffset(MetalBackend& backend) {
	// Input buffer at guest_address = base_in + 12 (align_adj = 12)
	// Output buffer at guest_address = base_out + 12 (align_adj = 12)
	// Shader:
	//   v1 = v0 << 2
	//   v2 = BUFFER_LOAD_DWORD(s0..s3, v1)
	//   v2 = v2 ^ 0x55AA1234
	//   BUFFER_STORE_DWORD(v2, v1, s4..s7)
	//   S_ENDPGM
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop2(0x1au, 1, Enc::InlineInt(2), 0));            // V_LSHLREV_B32 v1, 2, v0
	Enc::EmitMubuf(code, 0x0cu, 2, 1, 0, Enc::InlineInt(0), 0, false, true); // BUFFER_LOAD_DWORD v2, v1, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x0cu, 0));                                  // S_WAITCNT 0
	code.push_back(Enc::Vop2(0x1du, 2, Enc::Literal, 2));                 // V_XOR_B32 v2, 0x55AA1234, v2
	code.push_back(0x55AA1234u);
	Enc::EmitMubuf(code, 0x1cu, 2, 1, 4, Enc::InlineInt(0), 0, false, true); // BUFFER_STORE_DWORD v2, v1, s4, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                  // S_ENDPGM

	const uint32_t adj         = 12u;
	const uint64_t in_addr     = 0x0000100000020000ull + adj;
	const uint64_t out_addr    = 0x0000100000030000ull + adj;
	const uint32_t payload_sz  = 32u * 4u;
	const auto     in_vsharp   = Enc::MakeRawBufferVSharp(in_addr, payload_sz, 0u);
	const auto     out_vsharp  = Enc::MakeRawBufferVSharp(out_addr, payload_sz, 0u);

	std::vector<uint8_t> in_mtl(adj + payload_sz, 0u);
	std::vector<uint8_t> out_mtl(adj + payload_sz, 0u);
	for (uint32_t i = 0; i < 3u; ++i) {
		const uint32_t sentinel = 0xDEADBEEFu;
		std::memcpy(in_mtl.data() + i * 4u, &sentinel, 4u);
		std::memcpy(out_mtl.data() + i * 4u, &sentinel, 4u);
	}
	for (uint32_t i = 0; i < 32u; ++i) {
		const uint32_t v = 0x10000000u + i * 0x010101u;
		std::memcpy(in_mtl.data() + adj + i * 4u, &v, 4u);
	}

	CapturedComputeDispatch cap {};
	cap.wave_size           = 32u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 32u;
	cap.code                = code;
	cap.user_data           = {in_vsharp[0],  in_vsharp[1],  in_vsharp[2],  in_vsharp[3],
	                           out_vsharp[0], out_vsharp[1], out_vsharp[2], out_vsharp[3]};

	CapturedBufferDesc b_in {};
	b_in.source_index      = 0;
	b_in.descriptor_index  = 0;
	b_in.written           = false;
	b_in.raw_vsharp        = in_vsharp;
	b_in.guest_address     = in_addr;
	b_in.guest_size        = payload_sz;
	b_in.align_adj         = adj;
	b_in.metal_buffer_size = static_cast<uint32_t>(in_mtl.size());
	b_in.pre_mtl_offset    = 0;
	b_in.pre_mtl_size      = in_mtl.size();

	CapturedBufferDesc b_out {};
	b_out.source_index      = 1;
	b_out.descriptor_index  = 1;
	b_out.written           = true;
	b_out.raw_vsharp        = out_vsharp;
	b_out.guest_address     = out_addr;
	b_out.guest_size        = payload_sz;
	b_out.align_adj         = adj;
	b_out.metal_buffer_size = static_cast<uint32_t>(out_mtl.size());
	b_out.pre_mtl_offset    = in_mtl.size();
	b_out.pre_mtl_size      = out_mtl.size();

	cap.blob.insert(cap.blob.end(), in_mtl.begin(), in_mtl.end());
	cap.blob.insert(cap.blob.end(), out_mtl.begin(), out_mtl.end());
	cap.buffers = {b_in, b_out};

	ShaderComputeInputInfo cs {};
	cs.wave_size          = 32u;
	cs.host_subgroup_size = 32u;
	cs.threads_num[0]     = 32u;
	cs.threads_num[1]     = 1u;
	cs.threads_num[2]     = 1u;
	cs.workgroup_register = 8;
	cs.thread_ids_num     = 1;
	cs.group_id[0]        = true;

	CompileOptions opts {};
	opts.stage              = ShaderType::Compute;
	opts.wave_size          = 32u;
	opts.user_data          = cap.user_data;
	opts.input_info.compute = &cs;

	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, in_addr, adj, static_cast<uint32_t>(in_mtl.size()), false, in_mtl},
	    {1, out_addr, adj, static_cast<uint32_t>(out_mtl.size()), true, out_mtl},
	};
	return RunDifferentialSynthetic(backend, "Synthetic_BufferResource_Adj12", cap, opts,
	                                mtl_inputs);
}

bool TestPromoteVectorBankAcrossLoopBranch(MetalBackend& backend) {
	// Uses V_MOVRELD_B32 & V_MOVRELS_B32 on v8..v11 across a scalar loop:
	//   s6 = 0 (loop counter)
	//   loop:
	//     m0 = s6
	//     v1 = v0 + s6 * 100
	//     V_MOVRELD_B32 v8, v1   (writes v[8 + m0] = v1)
	//     s6 = s6 + 1
	//     s_cmp_lt_u32 s6, 4
	//     s_cbranch_scc1 loop
	//   v2 = v0 & 3
	//   m0 = s4 (WorkgroupId.x, 0..3 -> 0) -> wait: use m0 = (s6 - 2) = 2 across branch!
	//   s_cmp_eq_u32 s4, 0
	//   s_cbranch_scc0 else_blk
	//   m0 = 2
	//   s_branch join_blk
	// else_blk:
	//   m0 = 1
	// join_blk:
	//   V_MOVRELS_B32 v3, v8
	//   v4 = v0 << 2
	//   BUFFER_STORE_DWORD v3, v4, s0..s3, 0 (offen=1)
	//   S_ENDPGM
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop1(0x01u, 24, Enc::InlineInt(0)));             // 0: V_MOV_B32 v24, 0 (raise vector_limit to 25 -> use_vector_bank=true)
	code.push_back(Enc::Sop1(0x03u, Enc::Sgpr(6), Enc::InlineInt(0)));   // 1: s6 = 0
	// loop (word idx 2):
	code.push_back(Enc::Sop1(0x03u, Enc::M0, Enc::Sgpr(6)));             // 2: m0 = s6
	code.push_back(Enc::Vop2(0x25u, 1, Enc::Sgpr(6), 0));               // 2: v1 = s6 + v0
	code.push_back(Enc::Vop1(0x42u, 8, Enc::Vgpr(1)));                  // 3: V_MOVRELD_B32 v8, v1
	code.push_back(Enc::Sop2(0x00u, Enc::Sgpr(6), Enc::Sgpr(6), Enc::InlineInt(1))); // 4: s6 += 1
	code.push_back(Enc::Sopc(0x0au, Enc::Sgpr(6), Enc::InlineInt(4)));  // 5: s_cmp_lt_u32 s6, 4
	code.push_back(Enc::Sopp(0x05u, -6));                               // 6: s_cbranch_scc1 -> idx 1 (pc=4, target=(6+1-6)*4=4)
	code.push_back(Enc::Sopc(0x06u, Enc::Sgpr(4), Enc::InlineInt(0)));  // 7: s_cmp_eq_u32 s4, 0
	code.push_back(Enc::Sopp(0x04u, 2));                                // 8: s_cbranch_scc0 -> idx 11
	code.push_back(Enc::Sop1(0x03u, Enc::M0, Enc::InlineInt(2)));       // 9: m0 = 2
	code.push_back(Enc::Sopp(0x02u, 1));                                // 10: s_branch -> idx 12
	code.push_back(Enc::Sop1(0x03u, Enc::M0, Enc::InlineInt(1)));       // 11: m0 = 1
	// join_blk (idx 12):
	code.push_back(Enc::Vop1(0x43u, 3, Enc::Vgpr(8)));                  // 12: V_MOVRELS_B32 v3, v8
	code.push_back(Enc::Vop2(0x1au, 4, Enc::InlineInt(2), 0));          // 13: v4 = v0 << 2
	Enc::EmitMubuf(code, 0x1cu, 3, 4, 0, Enc::InlineInt(0), 0, false, true); // 14-15: BUFFER_STORE_DWORD v3, v4, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                // 16: S_ENDPGM

	const uint64_t out_addr = 0x0000100000040000ull;
	const uint32_t out_size = 32u * 4u;
	const auto     vsharp   = Enc::MakeRawBufferVSharp(out_addr, out_size, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = 32u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 32u;
	cap.code                = code;
	cap.user_data           = {vsharp[0], vsharp[1], vsharp[2], vsharp[3]};

	CapturedBufferDesc buf {};
	buf.source_index      = 0;
	buf.descriptor_index  = 0;
	buf.written           = true;
	buf.raw_vsharp        = vsharp;
	buf.guest_address     = out_addr;
	buf.guest_size        = out_size;
	buf.metal_buffer_size = out_size;
	cap.buffers.push_back(buf);

	ShaderComputeInputInfo cs {};
	cs.wave_size          = 32u;
	cs.host_subgroup_size = 32u;
	cs.threads_num[0]     = 32u;
	cs.threads_num[1]     = 1u;
	cs.threads_num[2]     = 1u;
	cs.workgroup_register = 4;
	cs.thread_ids_num     = 1;
	cs.group_id[0]        = true;

	std::vector<uint8_t> zero_init(out_size, 0u);
	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, out_addr, 0, out_size, true, zero_init},
	};

	for (bool disable_vb: {false, true}) {
		CompileOptions opts {};
		opts.stage                       = ShaderType::Compute;
		opts.wave_size                   = 32u;
		opts.user_data                   = cap.user_data;
		opts.input_info.compute          = &cs;
		opts.disable_promote_vector_bank = disable_vb;
		const char* label = disable_vb ? "Synthetic_VectorBank_LoopBranch_NoPromote"
		                               : "Synthetic_VectorBank_LoopBranch_Promote";
		if (!RunDifferentialSynthetic(backend, label, cap, opts, mtl_inputs)) {
			return false;
		}
	}
	return true;
}

bool TestUnusedArgumentBindingsDoNotClobberActiveSlots(MetalBackend& backend) {
	// Declares buffers[2] (Binding 0, used) plus unused BdaPagetable (Binding 51) and
	// FaultBuffer (Binding 52). SPIRV-Cross dead-code-eliminates ids 2 and 3; if the
	// Metal host encoder emits unused bindings via MTLArgumentEncoder::setBuffer, Metal
	// silently overwrites [[id(0)]] (buffers[0]) with FaultBuffer.
	static constexpr const char* kSpvAsmOrdered = R"(
OpCapability Shader
OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %buffers %bda %fault
OpExecutionMode %main LocalSize 32 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %u32_arr ArrayStride 4
OpMemberDecorate %buf_struct 0 Offset 0
OpDecorate %buf_struct Block
OpDecorate %buffers DescriptorSet 0
OpDecorate %buffers Binding 0
OpDecorate %u64_arr ArrayStride 8
OpMemberDecorate %bda_struct 0 Offset 0
OpDecorate %bda_struct Block
OpDecorate %bda DescriptorSet 0
OpDecorate %bda Binding 51
OpMemberDecorate %fault_struct 0 Offset 0
OpDecorate %fault_struct Block
OpDecorate %fault DescriptorSet 0
OpDecorate %fault Binding 52
%void = OpTypeVoid
%fn_t = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%u64 = OpTypeInt 64 0
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%mask = OpConstant %u32 2779096485
%u32x3 = OpTypeVector %u32 3
%gid_ptr = OpTypePointer Input %u32x3
%gid = OpVariable %gid_ptr Input
%u32_arr = OpTypeRuntimeArray %u32
%buf_struct = OpTypeStruct %u32_arr
%buf_arr = OpTypeArray %buf_struct %c2
%buf_arr_ptr = OpTypePointer StorageBuffer %buf_arr
%buffers = OpVariable %buf_arr_ptr StorageBuffer
%u64_arr = OpTypeRuntimeArray %u64
%bda_struct = OpTypeStruct %u64_arr
%bda_ptr = OpTypePointer StorageBuffer %bda_struct
%bda = OpVariable %bda_ptr StorageBuffer
%fault_struct = OpTypeStruct %u32_arr
%fault_ptr = OpTypePointer StorageBuffer %fault_struct
%fault = OpVariable %fault_ptr StorageBuffer
%elem_ptr = OpTypePointer StorageBuffer %u32
%main = OpFunction %void None %fn_t
%entry = OpLabel
%g_val = OpLoad %u32x3 %gid
%idx = OpCompositeExtract %u32 %g_val 0
%src_ptr = OpAccessChain %elem_ptr %buffers %c0 %c0 %idx
%src_val = OpLoad %u32 %src_ptr
%out_val = OpBitwiseXor %u32 %src_val %mask
%dst_ptr = OpAccessChain %elem_ptr %buffers %c1 %c0 %idx
OpStore %dst_ptr %out_val
OpReturn
OpFunctionEnd
)";

	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::string           asm_msgs;
	tools.SetMessageConsumer(
	    [&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
		    asm_msgs += std::to_string(pos.line) + ":" + std::to_string(pos.column) + ": " + msg + "\n";
	    });
	std::vector<uint32_t> spirv;
	if (!tools.Assemble(kSpvAsmOrdered, &spirv) || !tools.Validate(spirv)) {
		std::fprintf(stderr, "[FAIL] UnusedArgumentBindings: SPIR-V assemble/validate: %s\n",
		             asm_msgs.c_str());
		return false;
	}

	constexpr uint32_t   n_elems = 32u;
	std::vector<uint8_t> in_bytes(n_elems * 4u, 0u);
	std::vector<uint8_t> out_bytes(n_elems * 4u, 0u);
	for (uint32_t i = 0; i < n_elems; ++i) {
		const uint32_t v = 0x11223300u + i;
		std::memcpy(in_bytes.data() + i * 4u, &v, 4u);
	}
	const std::vector<ReplayBufferInput> inputs {
	    {0u, 0x100000000ull, 0u, n_elems * 4u, false, in_bytes},
	    {1u, 0x100010000ull, 0u, n_elems * 4u, true, out_bytes},
	};
	const uint32_t gc[3] = {1u, 1u, 1u};
	const auto     res   = ExecuteSpirvOnMetal(backend, spirv, gc, 0u, inputs, {}, {}, {}, {});
	if (!res.ok) {
		std::fprintf(stderr, "[FAIL] UnusedArgumentBindings: ExecuteSpirvOnMetal: %s\n",
		             res.error.c_str());
		return false;
	}
	const auto it = res.post_buffers.find(1u);
	if (it == res.post_buffers.end() || it->second.size() < n_elems * 4u) {
		std::fprintf(stderr, "[FAIL] UnusedArgumentBindings: missing output buf[1]\n");
		return false;
	}
	for (uint32_t i = 0; i < n_elems; ++i) {
		uint32_t got = 0;
		std::memcpy(&got, it->second.data() + i * 4u, 4u);
		const uint32_t expected = (0x11223300u + i) ^ 0xa5a5a5a5u;
		if (got != expected) {
			std::fprintf(stderr,
			             "[FAIL] UnusedArgumentBindings: lane %u got=0x%08x expected=0x%08x "
			             "(arg buffer slot 0 likely clobbered)\n",
			             i, got, expected);
			return false;
		}
	}
	std::printf("[PASS] Synthetic_UnusedArgumentBindings_NoSlot0Clobber\n");
	return true;
}

bool TestSdwaSourceAndDestinationModifiers(MetalBackend& backend) {
	// Validates RDNA2 SDWA source selectors (WORD_0/1, BYTE_0..3, sext=0/1, sgpr s0=1)
	// and destination selectors (PAD=0, SEXT=1, PRESERVE=2) directly against Metal.
	//
	// Input buf[0][lane] packed value v1: 0x82AB90CD + lane
	//   1) V_LSHLREV_B32 v2, 4, v1.sdwa(sel=4 WORD_0, sext=0) -> dst=WORD_0, u=0 (PAD)
	//   2) V_LSHLREV_B32 v3, 4, v1.sdwa(sel=5 WORD_1, sext=0) -> dst=DWORD
	//   3) V_ADD_NC_U32  v4, v1.sdwa(sel=1 BYTE_1, sext=1), v1.sdwa(sel=2 BYTE_2, sext=0)
	//   4) V_MOV_B32     v5 = 0x11223344
	//      V_MOV_B32     v5.sdwa(dst=BYTE_1, u=2 PRESERVE), v1.sdwa(sel=0 BYTE_0, sext=0)
	//   5) V_MOV_B32     v6.sdwa(dst=BYTE_1, u=1 SEXT), v1.sdwa(sel=1 BYTE_1, sext=0)
	//   6) Output packed/mixed XOR to buf[1][lane]: (v2 ^ v3) ^ (v4 ^ v5) ^ v6
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop2(0x1au, 10, Enc::InlineInt(2), 0)); // V_LSHLREV_B32 v10, 2, v0
	Enc::EmitMubuf(code, 0x0cu, 1, 10, 0, Enc::InlineInt(0), 0, false, true); // BUFFER_LOAD_DWORD v1, v10, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x0cu, 0));                                      // S_WAITCNT 0
	// 1) V_LSHLREV_B32 v2, 4, v1.sdwa(sel=4, sext=0) [dst_sel=4 WORD_0, dst_u=0 PAD]
	Enc::EmitVop2Sdwa(code, 0x1au, 2, Enc::InlineInt(4), 1, 4u, 0u, 6u, false, 4u, false, 1u, 0u);
	// 2) V_LSHLREV_B32 v3, 4, v1.sdwa(sel=5, sext=0) [dst_sel=6 DWORD, dst_u=0 PAD]
	Enc::EmitVop2Sdwa(code, 0x1au, 3, Enc::InlineInt(4), 1, 6u, 0u, 6u, false, 5u, false, 1u, 0u);
	// 3) V_ADD_NC_U32 v4, v1.sdwa(sel=1 BYTE_1, sext=1), v1.sdwa(sel=2 BYTE_2, sext=0)
	Enc::EmitVop2Sdwa(code, 0x25u, 4, 1, 1, 6u, 0u, 1u, true, 2u, false, 0u, 0u);
	// 4) V_MOV_B32 v5 = 0x11223344; V_MOV_B32 v5.sdwa(dst=BYTE_1, u=2 PRESERVE), v1.sdwa(BYTE_0)
	code.push_back(Enc::Vop1(0x01u, 5, Enc::Literal));
	code.push_back(0x11223344u);
	Enc::EmitVop1Sdwa(code, 0x01u, 5, 1, 1u, 2u, 0u, false, 0u);
	// 5) V_MOV_B32 v6.sdwa(dst=BYTE_1, u=1 SEXT), v1.sdwa(sel=1 BYTE_1, sext=0)
	Enc::EmitVop1Sdwa(code, 0x01u, 6, 1, 1u, 1u, 1u, false, 0u);
	// Combine into v7 and store
	code.push_back(Enc::Vop2(0x1du, 7, Enc::Vgpr(2), 3)); // v7 = v2 ^ v3
	code.push_back(Enc::Vop2(0x1du, 8, Enc::Vgpr(4), 5)); // v8 = v4 ^ v5
	code.push_back(Enc::Vop2(0x1du, 7, Enc::Vgpr(7), 8)); // v7 ^= v8
	code.push_back(Enc::Vop2(0x1du, 7, Enc::Vgpr(7), 6)); // v7 ^= v6
	Enc::EmitMubuf(code, 0x1cu, 7, 10, 4, Enc::InlineInt(0), 0, false, true); // BUFFER_STORE_DWORD v7, v10, s4..s7, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                      // S_ENDPGM

	const uint64_t in_addr  = 0x0000100000050000ull;
	const uint64_t out_addr = 0x0000100000060000ull;
	const uint32_t n_bytes  = 64u * 4u;
	const auto     in_vs    = Enc::MakeRawBufferVSharp(in_addr, n_bytes, 0u);
	const auto     out_vs   = Enc::MakeRawBufferVSharp(out_addr, n_bytes, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = 64u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 64u;
	cap.code                = code;
	cap.user_data           = {in_vs[0], in_vs[1], in_vs[2], in_vs[3],
	                           out_vs[0], out_vs[1], out_vs[2], out_vs[3]};
	CapturedBufferDesc b0 {};
	b0.source_index = 0; b0.descriptor_index = 0; b0.written = false;
	b0.raw_vsharp = in_vs; b0.guest_address = in_addr; b0.guest_size = n_bytes; b0.metal_buffer_size = n_bytes;
	CapturedBufferDesc b1 {};
	b1.source_index = 1; b1.descriptor_index = 1; b1.written = true;
	b1.raw_vsharp = out_vs; b1.guest_address = out_addr; b1.guest_size = n_bytes; b1.metal_buffer_size = n_bytes;
	cap.buffers = {b0, b1};

	ShaderComputeInputInfo cs {};
	cs.wave_size = 64u; cs.host_subgroup_size = 32u; cs.threads_num[0] = 64u;
	cs.threads_num[1] = 1u; cs.threads_num[2] = 1u; cs.workgroup_register = 8;
	cs.thread_ids_num = 1; cs.group_id[0] = true;

	CompileOptions opts {};
	opts.stage = ShaderType::Compute; opts.wave_size = 64u;
	opts.user_data = cap.user_data; opts.input_info.compute = &cs;

	std::vector<uint8_t> in_init(n_bytes, 0u);
	for (uint32_t lane = 0; lane < 64u; ++lane) {
		// Alternate sign bits in BYTE_1 (0x90 vs 0x70) and BYTE_0/WORD_1 patterns
		const uint32_t val = ((0x82AB00CDu ^ (lane * 0x01010101u)) & ~0xff00u) |
		                     (((lane & 1u) ? 0x90u : 0x70u) << 8u);
		std::memcpy(in_init.data() + lane * 4u, &val, 4u);
	}
	std::vector<uint8_t> zero_out(n_bytes, 0u);

	cap.blob.insert(cap.blob.end(), in_init.begin(), in_init.end());
	cap.buffers[0].pre_mtl_offset = 0;
	cap.buffers[0].pre_mtl_size   = in_init.size();
	cap.blob.insert(cap.blob.end(), zero_out.begin(), zero_out.end());
	cap.buffers[1].pre_mtl_offset = in_init.size();
	cap.buffers[1].pre_mtl_size   = zero_out.size();

	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, in_addr, 0, n_bytes, false, in_init},
	    {1, out_addr, 0, n_bytes, true, zero_out},
	};
	return RunDifferentialSynthetic(backend, "Synthetic_SDWA_SrcDstModifiers", cap, opts, mtl_inputs);
}

bool TestSafeMathReciprocalAndQNaNSign(MetalBackend& backend) {
	// Validates two floating-point semantics against RDNA2 under MTLMathModeSafe:
	//  1) V_RCP_F32(0x49c000cd = 1572889.625f) matches IEEE 0x352aa9f4 bit-for-bit (whereas fast math
	//     returns 0x352aa9f5, causing 1-ULP BVH SAH tie flips in 2dcc/10d7/3aa8).
	//  2) V_MUL_F32(V_RCP_F32(+0.0f), +0.0f) produces (+inf)*(+0.0f) = quiet NaN where x86-64 SSE
	//     produces Real Indefinite (0xffc00000) and Apple GPU produces canonical +qNaN (0x7fc00000),
	//     which ClassifyBufferDiff classifies as CanonicalQuietNaNSignOnly.
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop2(0x1au, 10, Enc::InlineInt(3), 0)); // V_LSHLREV_B32 v10, 3, v0 (lane * 8)
	Enc::EmitMubuf(code, 0x0cu, 1, 10, 0, Enc::InlineInt(0), 0u, false, true); // BUFFER_LOAD_DWORD v1, v10, s0, offset=0 offen=1
	Enc::EmitMubuf(code, 0x0cu, 2, 10, 0, Enc::InlineInt(0), 4u, false, true); // BUFFER_LOAD_DWORD v2, v10, s0, offset=4 offen=1
	code.push_back(Enc::Sopp(0x0cu, 0));                                       // S_WAITCNT 0
	code.push_back(Enc::Vop1(0x2au, 3, Enc::Vgpr(1)));                         // V_RCP_F32 v3, v1
	code.push_back(Enc::Vop2(0x08u, 3, Enc::Vgpr(3), 2));                      // V_MUL_F32 v3, v3, v2
	code.push_back(Enc::Vop2(0x1au, 11, Enc::InlineInt(2), 0));                // V_LSHLREV_B32 v11, 2, v0 (lane * 4)
	Enc::EmitMubuf(code, 0x1cu, 3, 11, 4, Enc::InlineInt(0), 0u, false, true); // BUFFER_STORE_DWORD v3, v11, s4, offset=0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                       // S_ENDPGM

	const uint64_t in_addr   = 0x0000100000070000ull;
	const uint64_t out_addr  = 0x0000100000080000ull;
	const uint32_t in_bytes  = 64u * 8u;
	const uint32_t out_bytes = 64u * 4u;
	const auto     in_vs     = Enc::MakeRawBufferVSharp(in_addr, in_bytes, 0u);
	const auto     out_vs    = Enc::MakeRawBufferVSharp(out_addr, out_bytes, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = 64u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 64u;
	cap.code                = code;
	cap.user_data           = {in_vs[0], in_vs[1], in_vs[2], in_vs[3],
	                           out_vs[0], out_vs[1], out_vs[2], out_vs[3]};
	CapturedBufferDesc b0 {};
	b0.source_index = 0; b0.descriptor_index = 0; b0.written = false;
	b0.raw_vsharp = in_vs; b0.guest_address = in_addr; b0.guest_size = in_bytes; b0.metal_buffer_size = in_bytes;
	CapturedBufferDesc b1 {};
	b1.source_index = 1; b1.descriptor_index = 1; b1.written = true;
	b1.raw_vsharp = out_vs; b1.guest_address = out_addr; b1.guest_size = out_bytes; b1.metal_buffer_size = out_bytes;
	cap.buffers = {b0, b1};

	ShaderComputeInputInfo cs {};
	cs.wave_size = 64u; cs.host_subgroup_size = 32u; cs.threads_num[0] = 64u;
	cs.threads_num[1] = 1u; cs.threads_num[2] = 1u; cs.workgroup_register = 8;
	cs.thread_ids_num = 1; cs.group_id[0] = true;

	CompileOptions opts {};
	opts.stage = ShaderType::Compute; opts.wave_size = 64u;
	opts.user_data = cap.user_data; opts.input_info.compute = &cs;

	std::vector<uint8_t> in_init(in_bytes, 0u);
	for (uint32_t lane = 0; lane < 64u; ++lane) {
		const uint32_t a = (lane < 32u) ? 0x49c000cdu : 0x00000000u;
		const uint32_t b = (lane < 32u) ? 0x3f800000u : 0x00000000u;
		std::memcpy(in_init.data() + lane * 8u + 0u, &a, 4u);
		std::memcpy(in_init.data() + lane * 8u + 4u, &b, 4u);
	}
	std::vector<uint8_t> zero_out(out_bytes, 0u);

	cap.blob.insert(cap.blob.end(), in_init.begin(), in_init.end());
	cap.buffers[0].pre_mtl_offset = 0;
	cap.buffers[0].pre_mtl_size   = in_init.size();
	cap.blob.insert(cap.blob.end(), zero_out.begin(), zero_out.end());
	cap.buffers[1].pre_mtl_offset = in_init.size();
	cap.buffers[1].pre_mtl_size   = zero_out.size();

	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, in_addr, 0, in_bytes, false, in_init},
	    {1, out_addr, 0, out_bytes, true, zero_out},
	};

	GuestMemoryView mem;
	std::string     err;
	if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, mem, {}, &err)) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: PopulateMemory: %s\n", err.c_str());
		return false;
	}
	const auto interp_res = Rdna2ComputeInterpreter::Run(cap, mem);
	if (!interp_res.ok) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: Interpreter: %s\n",
		             interp_res.error.c_str());
		return false;
	}
	std::vector<uint8_t> oracle_bytes;
	if (!mem.ExtractRange(out_addr, out_bytes, oracle_bytes, &err)) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: ExtractRange: %s\n", err.c_str());
		return false;
	}

	GuestMemoryView init_mem;
	if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, init_mem, {}, &err)) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: init_mem: %s\n", err.c_str());
		return false;
	}
	const auto safe_res = RecompileAndRunOnMetal(backend, cap.code, opts, init_mem, mtl_inputs,
	                                             cap.group_count, {}, {}, /*safe_math=*/true);
	if (!safe_res.ok) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: Metal safe_math failed: %s\n",
		             safe_res.error.c_str());
		return false;
	}
	const auto it = safe_res.post_buffers.find(1u);
	if (it == safe_res.post_buffers.end() || it->second.size() < out_bytes) {
		std::fprintf(stderr, "[FAIL] SafeMathReciprocalAndQNaNSign: missing Metal output\n");
		return false;
	}
	const std::span<const uint8_t> mtl_slice(it->second.data(), out_bytes);
	for (uint32_t lane = 0; lane < 32u; ++lane) {
		uint32_t exp_dw = 0;
		uint32_t act_dw = 0;
		std::memcpy(&exp_dw, oracle_bytes.data() + lane * 4u, 4u);
		std::memcpy(&act_dw, mtl_slice.data() + lane * 4u, 4u);
		if (exp_dw != 0x352aa9f4u || act_dw != 0x352aa9f4u) {
			std::fprintf(stderr,
			             "[FAIL] SafeMathReciprocalAndQNaNSign: lane %u rdna2=0x%08x "
			             "safe_mtl=0x%08x (expected 0x352aa9f4)\n",
			             lane, exp_dw, act_dw);
			return false;
		}
	}

	const auto summary = ClassifyBufferDiff(oracle_bytes, mtl_slice);
	if (summary.kind != BufferDiffKind::CanonicalQuietNaNSignOnly ||
	    summary.diff_dword_count != 32u || summary.first_byte_offset != 32u * 4u) {
		std::fprintf(stderr,
		             "[FAIL] SafeMathReciprocalAndQNaNSign: unexpected diff kind=%d count=%zu "
		             "off=0x%zx rdna2=0x%08x safe_mtl=0x%08x\n",
		             static_cast<int>(summary.kind), summary.diff_dword_count,
		             summary.first_byte_offset, summary.first_exp_dw, summary.first_act_dw);
		return false;
	}

	std::printf("[PASS] %-46s (safe_rcp=0x352aa9f4, qnan_sign_only=%zu dwords)\n",
	            "Synthetic_SafeMath_Reciprocal_And_QNaNSign", summary.diff_dword_count);
	return true;
}

bool TestVopcF16And16BitSdwaCompares(MetalBackend& backend) {
	// Validates VOPC 16-bit comparisons with SDWA selectors, SGPR/inline-float sources,
	// float abs/neg modifiers, NaN ordered/unordered predicates, and V_CMPX EXEC predicates:
	//   bit 0: V_CMP_NLE_F16  v1.WORD_0, 0           (opcode=0xec, SDWA s1=1 inline 0)
	//   bit 1: V_CMP_NLE_F16  -v1.WORD_1, |s10.WORD_0|
	//   bit 2: V_CMP_O_F16    v1.WORD_0, v1.WORD_1   (opcode=0xcf)
	//   bit 3: V_CMP_U_F16    v1.WORD_0, v1.WORD_1   (opcode=0xe8)
	//   bit 4: V_CMP_NLG_F16  v1.WORD_0, s10.WORD_0  (opcode=0xea)
	//   bit 5: V_CMPX_LE_U16  v1.WORD_0, s11.WORD_0  (opcode=0xbb, sets EXEC)
	//   bit 6: V_CMPX_GE_U16  v1.WORD_0, s11.WORD_0  (opcode=0xbe, sets EXEC)
	std::vector<uint32_t> code;
	code.push_back(Enc::Vop2(0x1au, 10, Enc::InlineInt(2), 0)); // V_LSHLREV_B32 v10, 2, v0
	Enc::EmitMubuf(code, 0x0cu, 1, 10, 0, Enc::InlineInt(0), 0u, false, true); // BUFFER_LOAD_DWORD v1, v10, s0, 0 offen=1
	code.push_back(Enc::Sopp(0x0cu, 0));                                       // S_WAITCNT 0
	code.push_back(Enc::Vop1(0x01u, 7, Enc::InlineInt(0)));                    // V_MOV_B32 v7, 0
	code.push_back(Enc::Sop1(0x03u, 10, Enc::Literal));                        // S_MOV_B32 s10, 0x3c00bc00 (-1.0h hi, +1.0h lo)
	code.push_back(0x3c00bc00u);
	code.push_back(Enc::Sop1(0x03u, 11, Enc::Literal));                        // S_MOV_B32 s11, 0x00103c00
	code.push_back(0x00103c00u);

	const auto accum_vcc_bit = [&](uint32_t bit) {
		code.push_back(Enc::Vop1(0x01u, 20, Enc::InlineInt(1 << bit)));    // V_MOV_B32 v20, (1<<bit)
		code.push_back(Enc::Vop2(0x01u, 21, Enc::InlineInt(0), 20));       // V_CNDMASK_B32 v21, 0, v20
		code.push_back(Enc::Vop2(0x1cu, 7, Enc::Vgpr(21), 7));             // V_OR_B32 v7, v21, v7
	};

	// bit 0: V_CMP_NLE_F16 vcc, v1.WORD_0, inline 0 (s1=1, vsrc1=128)
	Enc::EmitVopcSdwa(code, 0xecu, 1u, Enc::InlineInt(0), 4u, false, false, false, 0u, 6u, false,
	                  false, false, 1u);
	accum_vcc_bit(0u);
	// bit 1: V_CMP_NLE_F16 vcc, -v1.WORD_1, |s10.WORD_0| (s1=1, src1=s10=10)
	Enc::EmitVopcSdwa(code, 0xecu, 1u, 10u, 5u, false, true, false, 0u, 4u, false, false, true, 1u);
	accum_vcc_bit(1u);
	// bit 2: V_CMP_O_F16 vcc, v1.WORD_0, v1.WORD_1
	Enc::EmitVopcSdwa(code, 0xcfu, 1u, 1u, 4u, false, false, false, 0u, 5u, false, false, false, 0u);
	accum_vcc_bit(2u);
	// bit 3: V_CMP_U_F16 vcc, v1.WORD_0, v1.WORD_1
	Enc::EmitVopcSdwa(code, 0xe8u, 1u, 1u, 4u, false, false, false, 0u, 5u, false, false, false, 0u);
	accum_vcc_bit(3u);
	// bit 4: V_CMP_NLG_F16 vcc, v1.WORD_0, s10.WORD_0
	Enc::EmitVopcSdwa(code, 0xeau, 1u, 10u, 4u, false, false, false, 0u, 4u, false, false, false, 1u);
	accum_vcc_bit(4u);

	// Save EXEC into s[8:9]
	code.push_back(Enc::Sop1(0x04u, 8u, Enc::ExecLo)); // S_MOV_B64 s[8:9], exec
	// bit 5: V_CMPX_LE_U16 exec, v1.WORD_0, s11.WORD_0
	Enc::EmitVopcSdwa(code, 0xbbu, 1u, 11u, 4u, false, false, false, 0u, 4u, false, false, false, 1u);
	code.push_back(Enc::Vop2(0x1cu, 7, Enc::InlineInt(32), 7)); // V_OR_B32 v7, 32, v7
	code.push_back(Enc::Sop1(0x04u, Enc::ExecLo, 8u));          // S_MOV_B64 exec, s[8:9]
	// bit 6: V_CMPX_GE_U16 exec, v1.WORD_0, s11.WORD_0
	Enc::EmitVopcSdwa(code, 0xbeu, 1u, 11u, 4u, false, false, false, 0u, 4u, false, false, false, 1u);
	code.push_back(Enc::Vop2(0x1cu, 7, Enc::InlineInt(64), 7)); // V_OR_B32 v7, 64, v7
	code.push_back(Enc::Sop1(0x04u, Enc::ExecLo, 8u));          // S_MOV_B64 exec, s[8:9]

	Enc::EmitMubuf(code, 0x1cu, 7, 10, 4, Enc::InlineInt(0), 0u, false, true); // BUFFER_STORE_DWORD v7, v10, s4, 0 offen=1
	code.push_back(Enc::Sopp(0x01u, 0));                                       // S_ENDPGM

	const uint64_t in_addr  = 0x0000100000090000ull;
	const uint64_t out_addr = 0x00001000000a0000ull;
	const uint32_t n_bytes  = 64u * 4u;
	const auto     in_vs    = Enc::MakeRawBufferVSharp(in_addr, n_bytes, 0u);
	const auto     out_vs   = Enc::MakeRawBufferVSharp(out_addr, n_bytes, 0u);

	CapturedComputeDispatch cap {};
	cap.wave_size           = 64u;
	cap.host_subgroup_size  = 32u;
	cap.group_count[0]      = 1u;
	cap.local_size[0]       = 64u;
	cap.code                = code;
	cap.user_data           = {in_vs[0], in_vs[1], in_vs[2], in_vs[3],
	                           out_vs[0], out_vs[1], out_vs[2], out_vs[3]};
	CapturedBufferDesc b0 {};
	b0.source_index = 0; b0.descriptor_index = 0; b0.written = false;
	b0.raw_vsharp = in_vs; b0.guest_address = in_addr; b0.guest_size = n_bytes; b0.metal_buffer_size = n_bytes;
	CapturedBufferDesc b1 {};
	b1.source_index = 1; b1.descriptor_index = 1; b1.written = true;
	b1.raw_vsharp = out_vs; b1.guest_address = out_addr; b1.guest_size = n_bytes; b1.metal_buffer_size = n_bytes;
	cap.buffers = {b0, b1};

	ShaderComputeInputInfo cs {};
	cs.wave_size = 64u; cs.host_subgroup_size = 32u; cs.threads_num[0] = 64u;
	cs.threads_num[1] = 1u; cs.threads_num[2] = 1u; cs.workgroup_register = 8;
	cs.thread_ids_num = 1; cs.group_id[0] = true;

	CompileOptions opts {};
	opts.stage = ShaderType::Compute; opts.wave_size = 64u;
	opts.user_data = cap.user_data; opts.input_info.compute = &cs;

	// Binary16 patterns: +0, -0, +subnorm, -1.0, +1.0, +2.0, -2.0, +inf, qNaN (0x7e00), 0xffff
	constexpr std::array<uint16_t, 10> kF16Vals {
	    0x0000u, 0x8000u, 0x0001u, 0xbc00u, 0x3c00u,
	    0x4000u, 0xc000u, 0x7c00u, 0x7e00u, 0x0400u,
	};
	std::vector<uint8_t> in_init(n_bytes, 0u);
	for (uint32_t lane = 0; lane < 64u; ++lane) {
		const uint16_t lo = kF16Vals[lane % kF16Vals.size()];
		const uint16_t hi = kF16Vals[(lane * 3u + 1u) % kF16Vals.size()];
		const uint32_t v  = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
		std::memcpy(in_init.data() + lane * 4u, &v, 4u);
	}
	std::vector<uint8_t> zero_out(n_bytes, 0u);

	cap.blob.insert(cap.blob.end(), in_init.begin(), in_init.end());
	cap.buffers[0].pre_mtl_offset = 0;
	cap.buffers[0].pre_mtl_size   = in_init.size();
	cap.blob.insert(cap.blob.end(), zero_out.begin(), zero_out.end());
	cap.buffers[1].pre_mtl_offset = in_init.size();
	cap.buffers[1].pre_mtl_size   = zero_out.size();

	std::vector<ReplayBufferInput> mtl_inputs {
	    {0, in_addr, 0, n_bytes, false, in_init},
	    {1, out_addr, 0, n_bytes, true, zero_out},
	};
	return RunDifferentialSynthetic(backend, "Synthetic_VOPC_F16_U16_SDWA", cap, opts, mtl_inputs);
}

// -----------------------------------------------------------------------------
// Offline Capture Differential Harness (Levels 0, 1, 2, 3)
// -----------------------------------------------------------------------------

void InspectBvhInvariants(const CapturedComputeDispatch& cap, const char* tag,
                          uint32_t descriptor_index, uint32_t align_adj,
                          std::span<const uint8_t> buf_bytes) {
	if (buf_bytes.size() <= align_adj) {
		return;
	}
	const auto payload = buf_bytes.subspan(align_adj);
	const size_t n_u32 = payload.size() / sizeof(uint32_t);
	if (n_u32 < 4u) {
		return;
	}

	// Heuristic structural checks for BVH parent-pointer buffers & 30-bit Morton buffers
	const auto read_u32 = [&](size_t idx) {
		uint32_t v = 0;
		std::memcpy(&v, payload.data() + idx * 4u, 4u);
		return v;
	};

	uint32_t cycles    = 0;
	uint32_t self_loop = 0;
	uint32_t max_steps = 0;
	const size_t walk_limit = std::min<size_t>(n_u32, 4096u);
	for (size_t lane = 1; lane < walk_limit; ++lane) {
		uint32_t cur  = static_cast<uint32_t>(lane);
		uint32_t step = 0;
		while (cur != 0u && step < 2048u) {
			if (cur >= n_u32) {
				break;
			}
			const uint32_t w   = read_u32(cur);
			const uint32_t nxt = (w >> 3u) & 0x7ffffffu;
			if (nxt == cur) {
				++self_loop;
				break;
			}
			cur = nxt;
			++step;
		}
		max_steps = std::max(max_steps, step);
		if (step >= 2048u) {
			++cycles;
		}
	}

	uint32_t residual_morton_hi2 = 0;
	for (size_t i = 0; i < walk_limit; ++i) {
		if ((read_u32(i) >> 30u) != 0u) {
			++residual_morton_hi2;
		}
	}

	if (cycles > 0u || self_loop > 0u) {
		std::printf("  [L3 %s] seq=%llu hash=0x%016llx buf[%u]: parent_cycles=%u self_loops=%u "
		            "max_steps=%u hi2_nonzero=%u/%zu\n",
		            tag, static_cast<unsigned long long>(cap.seq),
		            static_cast<unsigned long long>(cap.shader_hash), descriptor_index, cycles,
		            self_loop, max_steps, residual_morton_hi2, walk_limit);
	}
}

std::vector<ReplayBufferInput> BuildReplayInputs(const CapturedComputeDispatch& cap,
                                                 const GuestMemoryView* chained_mem,
                                                 std::vector<std::vector<uint8_t>>& storage) {
	storage.clear();
	std::unordered_map<uint32_t, const CapturedBufferDesc*> by_desc;
	for (const auto& b: cap.buffers) {
		auto it = by_desc.find(b.descriptor_index);
		if (it == by_desc.end() || b.metal_buffer_size > it->second->metal_buffer_size ||
		    b.pre_mtl_size > it->second->pre_mtl_size) {
			by_desc[b.descriptor_index] = &b;
		}
	}

	std::vector<uint32_t> indices;
	indices.reserve(by_desc.size());
	for (const auto& [idx, _]: by_desc) {
		indices.push_back(idx);
	}
	std::sort(indices.begin(), indices.end());

	storage.reserve(indices.size());
	std::vector<ReplayBufferInput> inputs;
	inputs.reserve(indices.size());
	for (uint32_t idx: indices) {
		const auto& b       = *by_desc[idx];
		auto        pre_mtl = cap.Slice(b.pre_mtl_offset, b.pre_mtl_size);
		std::vector<uint8_t> mtl_bytes;
		if (!pre_mtl.empty()) {
			mtl_bytes.assign(pre_mtl.begin(), pre_mtl.end());
		} else {
			auto pre_guest = cap.Slice(b.pre_guest_offset, b.pre_guest_size);
			if (!pre_guest.empty()) {
				mtl_bytes.resize(b.align_adj + pre_guest.size(), 0u);
				std::memcpy(mtl_bytes.data() + b.align_adj, pre_guest.data(), pre_guest.size());
			}
		}
		if (chained_mem != nullptr && b.guest_address != 0 && b.guest_size > 0) {
			std::vector<uint8_t> chained_bytes;
			std::string          dummy;
			if (chained_mem->ExtractRange(b.guest_address, b.guest_size, chained_bytes, &dummy)) {
				if (mtl_bytes.size() < b.align_adj + chained_bytes.size()) {
					mtl_bytes.resize(b.align_adj + chained_bytes.size(), 0u);
				}
				std::memcpy(mtl_bytes.data() + b.align_adj, chained_bytes.data(),
				            chained_bytes.size());
			}
		}
		storage.push_back(std::move(mtl_bytes));
		inputs.push_back({
		    idx,
		    b.guest_address,
		    b.align_adj,
		    b.metal_buffer_size,
		    b.written,
		    storage.back(),
		});
	}
	return inputs;
}

void RunLevel2Ablation(MetalBackend& backend, const CapturedComputeDispatch& cap,
                       const GuestMemoryView& oracle_post_mem) {
	std::string val_err;
	if (!cap.spirv.empty()) {
		const bool spv_ok = ValidateSpirvModule(cap.spirv, val_err);
		std::printf("  [L2] cap.spirv spirv-val: %s%s\n", spv_ok ? "PASS" : "FAIL",
		            spv_ok ? "" : ("\n" + val_err).c_str());
	}

	if (cap.code.empty()) {
		return;
	}

	GuestMemoryView init_mem;
	std::string     err;
	if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, init_mem, {}, &err)) {
		std::printf("  [L2] PopulateMemoryFromCapture failed: %s\n", err.c_str());
		return;
	}

	std::vector<std::vector<uint8_t>> storage;
	const auto mtl_inputs = BuildReplayInputs(cap, nullptr, storage);

	ShaderComputeInputInfo cs {};
	cs.wave_size                  = cap.wave_size;
	cs.host_subgroup_size         = cap.host_subgroup_size;
	cs.threads_num[0]             = std::max(cap.local_size[0], 1u);
	cs.threads_num[1]             = std::max(cap.local_size[1], 1u);
	cs.threads_num[2]             = std::max(cap.local_size[2], 1u);
	cs.lds_size_dwords            = cap.lds_size_dwords;
	cs.scratch_size_dwords        = cap.scratch_size_dwords;
	cs.dispatch_thread_dimensions = cap.use_thread_dimensions;
	std::copy(std::begin(cap.dispatch_threads_num), std::end(cap.dispatch_threads_num),
	          std::begin(cs.dispatch_threads_num));
	std::copy(std::begin(cap.group_count), std::end(cap.group_count), std::begin(cs.workgroup_counts));
	cs.workgroup_register =
	    static_cast<int>(cap.user_data_base + static_cast<uint32_t>(cap.user_data.size()));
	cs.thread_ids_num =
	    cap.local_size[2] > 1u ? 3 : (cap.local_size[1] > 1u ? 2 : 1);
	cs.group_id[0] = true;
	cs.group_id[1] = true;
	cs.group_id[2] = true;

	struct AblationCase {
		const char* label;
		bool        disable_vb;
		bool        disable_rl;
		bool        disable_cp;
		bool        safe_math;
	};
	constexpr std::array cases {
	    AblationCase {"safe_math (MTLMathModeSafe)", false, false, false, true},
	    AblationCase {"default (MTLMathModeFast)", false, false, false, false},
	    AblationCase {"disable_promote_vector_bank", true, false, false, true},
	    AblationCase {"disable_readlane_elim", false, true, false, true},
	    AblationCase {"disable_const_prop", false, false, true, true},
	};

	for (const auto& c: cases) {
		CompileOptions opts {};
		opts.stage                       = ShaderType::Compute;
		opts.wave_size                   = cap.wave_size;
		opts.user_data_base              = cap.user_data_base;
		opts.shader_hash                 = cap.shader_hash;
		opts.user_data                   = cap.user_data;
		opts.back_code                   = cap.back_code;
		opts.emulate_int64_atomics       = cap.emulate_int64_atomics;
		opts.scalar_graphics_subgroups   = cap.scalar_graphics_subgroups;
		opts.disable_promote_vector_bank = c.disable_vb;
		opts.disable_readlane_elim       = c.disable_rl;
		opts.disable_const_prop          = c.disable_cp;
		opts.input_info.compute          = &cs;

		const auto run = RecompileAndRunOnMetal(backend, cap.code, opts, init_mem, mtl_inputs,
		                                        cap.group_count, cap.srt_pages, cap.blob,
		                                        c.safe_math);
		if (!run.ok) {
			std::printf("  [L2 %s] compile/run failed: %s\n", c.label, run.error.c_str());
			continue;
		}
		bool              all_match = true;
		bool              only_qnan = true;
		BufferDiffSummary bad_diff {};
		uint32_t          bad_buf = 0;
		for (const auto& buf: cap.buffers) {
			if (!buf.written || buf.guest_address == 0 || buf.guest_size == 0) continue;
			std::vector<uint8_t> oracle_bytes;
			std::string          dummy;
			if (!oracle_post_mem.ExtractRange(buf.guest_address, buf.guest_size, oracle_bytes,
			                                  &dummy))
				continue;
			auto it = run.post_buffers.find(buf.descriptor_index);
			if (it == run.post_buffers.end() ||
			    it->second.size() < buf.align_adj + buf.guest_size) {
				all_match = false;
				only_qnan = false;
				bad_buf   = buf.descriptor_index;
				break;
			}
			const std::span<const uint8_t> mtl_slice(it->second.data() + buf.align_adj,
			                                         static_cast<size_t>(buf.guest_size));
			const auto diff = ClassifyBufferDiff(oracle_bytes, mtl_slice);
			if (diff.kind != BufferDiffKind::ExactMatch) {
				if (all_match) {
					bad_buf  = buf.descriptor_index;
					bad_diff = diff;
				}
				all_match = false;
				if (diff.kind != BufferDiffKind::CanonicalQuietNaNSignOnly) {
					only_qnan = false;
				}
			}
		}
		if (all_match) {
			std::printf("  [L2 %-28s] MATCHES RDNA2 ORACLE!\n", c.label);
		} else if (only_qnan) {
			std::printf("  [L2 %-28s] IEEE QNAN SIGN ONLY (buf[%u] dwords=%zu off=0x%zx "
			            "rdna2=0x%08x metal=0x%08x)\n",
			            c.label, bad_buf, bad_diff.diff_dword_count, bad_diff.first_byte_offset,
			            bad_diff.first_exp_dw, bad_diff.first_act_dw);
		} else {
			std::printf("  [L2 %-28s] DIVERGES buf[%u] off=0x%zx rdna2=0x%08x metal=0x%08x\n",
			            c.label, bad_buf, bad_diff.first_byte_offset, bad_diff.first_exp_dw,
			            bad_diff.first_act_dw);
		}
	}
}

int RunCaptureDifferential(MetalBackend& backend, const std::string& dir_path, bool chain_mode,
                           bool stop_on_first_diff, bool replay_hung) {
	std::vector<CapturedComputeDispatch> captures;
	std::string                          err;
	if (!LoadCapturedDispatchDirectory(dir_path, captures, &err)) {
		std::fprintf(stderr, "Failed to load captures from '%s': %s\n", dir_path.c_str(),
		             err.c_str());
		return 1;
	}
	std::printf("Loaded %zu captured dispatches from %s (chain=%d)\n", captures.size(),
	            dir_path.c_str(), chain_mode ? 1 : 0);

	GuestMemoryView chained_oracle_mem;
	GuestMemoryView chained_mtl_mem;
	bool            any_divergence       = false;
	bool            chain_valid          = true;
	std::string     chain_broken_reason;
	size_t          iso_interp_failures   = 0;
	size_t          iso_replay_failures   = 0;
	size_t          iso_divergences       = 0;
	size_t          iso_fast_math_diffs   = 0;
	size_t          iso_qnan_sign_diffs   = 0;
	size_t          chain_divergences     = 0;
	size_t          chain_qnan_sign_diffs = 0;

	for (size_t idx = 0; idx < captures.size(); ++idx) {
		const auto& cap = captures[idx];
		std::printf("\n=== Dispatch [%zu/%zu] seq=%llu tick=%llu hash=0x%016llx groups=%ux%ux%u "
		            "local=%ux%ux%u wave=%u ===\n",
		            idx + 1, captures.size(), static_cast<unsigned long long>(cap.seq),
		            static_cast<unsigned long long>(cap.tick),
		            static_cast<unsigned long long>(cap.shader_hash), cap.group_count[0],
		            cap.group_count[1], cap.group_count[2], cap.local_size[0], cap.local_size[1],
		            cap.local_size[2], cap.wave_size);

		// Level 0A: PRE_MTLBuffer vs PRE_GuestRAM
		for (const auto& b: cap.buffers) {
			const auto pre_mtl   = cap.Slice(b.pre_mtl_offset, b.pre_mtl_size);
			const auto pre_guest = cap.Slice(b.pre_guest_offset, b.pre_guest_size);
			if (!pre_mtl.empty() && !pre_guest.empty() && pre_mtl.size() > b.align_adj) {
				const auto   mtl_payload = pre_mtl.subspan(b.align_adj);
				const size_t cmp_len     = std::min(mtl_payload.size(), pre_guest.size());
				size_t       off         = 0;
				uint32_t     exp_dw = 0, act_dw = 0;
				if (!CompareByteSpans(pre_guest.first(cmp_len), mtl_payload.first(cmp_len), off,
				                      exp_dw, act_dw)) {
					std::printf("  [ISO L0 PRE_MTL vs PRE_Guest] MISMATCH buf[%u] off=0x%zx "
					            "guest=0x%08x mtl=0x%08x\n",
					            b.descriptor_index, off, exp_dw, act_dw);
					any_divergence = true;
				}
			}
		}

		bool has_written     = false;
		bool any_live_post   = false;
		for (const auto& b: cap.buffers) {
			if (b.written && b.guest_size > 0) {
				has_written = true;
				if (b.post_mtl_size > 0) any_live_post = true;
			}
		}
		const bool live_post_empty = has_written && !any_live_post;

		// Level 0B: Offline_Metal_Replay (default fast math) vs Live_POST_MTLBuffer, plus
		// MTLMathModeSafe reference replay used by Level 1 correctness checks.
		std::vector<std::vector<uint8_t>> storage;
		const auto mtl_inputs = BuildReplayInputs(cap, nullptr, storage);
		MetalReplayResult offline_mtl;
		MetalReplayResult safe_mtl;
		if (!cap.spirv.empty() && (!live_post_empty || replay_hung)) {
			std::fflush(stdout);
			offline_mtl = ExecuteSpirvOnMetal(
			    backend, cap.spirv, cap.group_count, cap.lds_size_dwords, mtl_inputs,
			    cap.flattened_srt, cap.push_data, cap.push_data, cap.buffer_size_constants,
			    cap.srt_pages, cap.blob, /*safe_math=*/false);
			safe_mtl = ExecuteSpirvOnMetal(
			    backend, cap.spirv, cap.group_count, cap.lds_size_dwords, mtl_inputs,
			    cap.flattened_srt, cap.push_data, cap.push_data, cap.buffer_size_constants,
			    cap.srt_pages, cap.blob, /*safe_math=*/true);
			if (!offline_mtl.ok) {
				std::printf("  [ISO L0 Offline_Metal_Replay] FAILED: %s\n",
				            offline_mtl.error.c_str());
				++iso_replay_failures;
				any_divergence = true;
			} else if (!safe_mtl.ok) {
				std::printf("  [ISO L1 SafeMath_Metal_Replay] FAILED: %s\n",
				            safe_mtl.error.c_str());
				++iso_replay_failures;
				any_divergence = true;
			} else {
				for (const auto& b: cap.buffers) {
					const auto post_live = cap.Slice(b.post_mtl_offset, b.post_mtl_size);
					auto       it        = offline_mtl.post_buffers.find(b.descriptor_index);
					if (!post_live.empty() && it != offline_mtl.post_buffers.end() &&
					    post_live.size() > b.align_adj &&
					    it->second.size() > b.align_adj) {
						const auto   live_p = post_live.subspan(b.align_adj);
						const auto   off_p  = std::span<const uint8_t>(it->second).subspan(b.align_adj);
						const size_t n      = std::min(live_p.size(), off_p.size());
						size_t       off    = 0;
						uint32_t     exp_dw = 0, act_dw = 0;
						if (!CompareByteSpans(live_p.first(n), off_p.first(n), off, exp_dw,
						                      act_dw)) {
							std::printf("  [ISO L0 Offline_Metal vs Live_POST] MISMATCH buf[%u] "
							            "off=0x%zx live=0x%08x offline=0x%08x\n",
							            b.descriptor_index, off, exp_dw, act_dw);
							any_divergence = true;
						}
					}
				}
			}
		} else if (live_post_empty) {
			std::printf("  [ISO L0 Offline_Metal_Replay] SKIPPED (live dispatch hung; use --replay-hung)\n");
		}

		// Level 1: RDNA2 Interpreter on PRE_MTLBuffer vs MTLMathModeSafe reference
		GuestMemoryView iso_mem;
		bool            iso_ran_ok        = false;
		bool            dispatch_diverged = false;
		if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, iso_mem, {}, &err)) {
			std::printf("  [ISO L1 RDNA2] PopulateMemoryFromCapture FAILED: %s\n", err.c_str());
			++iso_interp_failures;
			any_divergence = true;
		} else {
			const auto iso_res = Rdna2ComputeInterpreter::Run(cap, iso_mem);
			if (!iso_res.ok) {
				std::printf("  [ISO L1 RDNA2] Interpreter FAILED: %s\n", iso_res.error.c_str());
				++iso_interp_failures;
				any_divergence = true;
			} else {
				iso_ran_ok = true;
				std::printf("  [ISO L1 RDNA2] OK (steps=%llu, waves=%llu, barriers=%llu)\n",
				            static_cast<unsigned long long>(iso_res.total_steps),
				            static_cast<unsigned long long>(iso_res.total_waves),
				            static_cast<unsigned long long>(iso_res.total_barriers));

				for (const auto& b: cap.buffers) {
					if (!b.written || b.guest_address == 0 || b.guest_size == 0) continue;
					std::vector<uint8_t> oracle_bytes;
					std::string          ex_err;
					if (!iso_mem.ExtractRange(b.guest_address, b.guest_size, oracle_bytes,
					                          &ex_err)) {
						continue;
					}
					const auto post_live = cap.Slice(b.post_mtl_offset, b.post_mtl_size);
					bool       safe_checked = false;
					bool       safe_exact   = false;
					if (safe_mtl.ok) {
						auto it = safe_mtl.post_buffers.find(b.descriptor_index);
						if (it != safe_mtl.post_buffers.end() &&
						    it->second.size() > b.align_adj) {
							safe_checked        = true;
							const auto   safe_p = std::span<const uint8_t>(it->second).subspan(b.align_adj);
							const size_t n      = std::min(oracle_bytes.size(), safe_p.size());
							const auto   diff   = ClassifyBufferDiff(
                                std::span<const uint8_t>(oracle_bytes).first(n), safe_p.first(n));
							if (diff.kind == BufferDiffKind::ExactMatch) {
								safe_exact = true;
							} else if (diff.kind == BufferDiffKind::CanonicalQuietNaNSignOnly) {
								const auto downstream =
								    std::span<const CapturedComputeDispatch>(captures).subspan(idx + 1u);
								const size_t readers = CountDownstreamCaptureReaders(
								    downstream, b.guest_address + diff.first_byte_offset,
								    b.guest_size - diff.first_byte_offset);
								const uint32_t dfmt = (b.raw_vsharp[3] >> 12u) & 0x7fu;
								const uint32_t stride = (b.raw_vsharp[1] >> 16u) & 0x3fffu;
								std::printf("  [ISO L1 IEEE_QNAN_SIGN_ONLY] seq=%llu buf[%u] "
								            "dwords=%zu off=0x%zx rdna2=0x%08x safe_mtl=0x%08x "
								            "vsharp_fmt=%u stride=%u downstream_readers=%zu\n",
								            static_cast<unsigned long long>(cap.seq),
								            b.descriptor_index, diff.diff_dword_count,
								            diff.first_byte_offset, diff.first_exp_dw,
								            diff.first_act_dw, dfmt, stride, readers);
								++iso_qnan_sign_diffs;
								if (readers > 0u) {
									std::printf("  [ISO L1 QNAN_READERS_NONZERO] seq=%llu buf[%u] "
									            "readers=%zu\n",
									            static_cast<unsigned long long>(cap.seq),
									            b.descriptor_index, readers);
								}
							} else {
								std::printf("  [ISO L1 DIVERGENCE] seq=%llu buf[%u] off=0x%zx "
								            "rdna2=0x%08x safe_mtl=0x%08x\n",
								            static_cast<unsigned long long>(cap.seq),
								            b.descriptor_index, diff.first_byte_offset,
								            diff.first_exp_dw, diff.first_act_dw);
								dispatch_diverged = true;
								any_divergence    = true;
							}
						}
					}

					const auto report_fast_vs_safe = [&](const char* kind_label,
					                                     std::span<const uint8_t> fast_p) {
						const size_t n      = std::min(oracle_bytes.size(), fast_p.size());
						size_t       off    = 0;
						uint32_t     exp_dw = 0, act_dw = 0;
						if (!CompareByteSpans(std::span<const uint8_t>(oracle_bytes).first(n),
						                      fast_p.first(n), off, exp_dw, act_dw)) {
							if (safe_checked && safe_exact) {
								std::printf("  [ISO L1 FAST_MATH_ULP_ONLY] seq=%llu buf[%u] "
								            "off=0x%zx rdna2=0x%08x %s=0x%08x "
								            "(MTLMathModeSafe MATCHES 100%%)\n",
								            static_cast<unsigned long long>(cap.seq),
								            b.descriptor_index, off, exp_dw, kind_label, act_dw);
								++iso_fast_math_diffs;
							} else if (!safe_checked) {
								std::printf("  [ISO L1 DIVERGENCE] seq=%llu buf[%u] off=0x%zx "
								            "rdna2=0x%08x %s=0x%08x\n",
								            static_cast<unsigned long long>(cap.seq),
								            b.descriptor_index, off, exp_dw, kind_label, act_dw);
								dispatch_diverged = true;
								any_divergence    = true;
							}
						}
					};

					if (!post_live.empty() && post_live.size() > b.align_adj) {
						report_fast_vs_safe("live_mtl", post_live.subspan(b.align_adj));
					}
					if (offline_mtl.ok) {
						auto it = offline_mtl.post_buffers.find(b.descriptor_index);
						if (it != offline_mtl.post_buffers.end() &&
						    it->second.size() > b.align_adj) {
							report_fast_vs_safe("offline_mtl",
							                    std::span<const uint8_t>(it->second).subspan(b.align_adj));
						}
					}
					// Level 3 invariants (only on stride==4 single-dword node arrays)
					const uint32_t vsharp_stride = b.raw_vsharp[1] & 0x3fffu;
					if (vsharp_stride == 4u) {
						InspectBvhInvariants(cap, "RDNA2", b.descriptor_index, 0u, oracle_bytes);
						if (!post_live.empty()) {
							InspectBvhInvariants(cap, "LiveMTL", b.descriptor_index, b.align_adj,
							                     post_live);
						}
					}
				}
				if (dispatch_diverged) {
					++iso_divergences;
				}
			}
		}

		// Level 1 Chained mode under MTLMathModeSafe reference (carries outputs forward)
		if (chain_mode) {
			if (!chain_valid) {
				std::printf("  [CHAIN INVALIDATED] %s\n", chain_broken_reason.c_str());
			} else {
				InterpreterOptions chain_opts {};
				chain_opts.preserve_written_on_chain = (idx > 0);
				if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(cap, chained_oracle_mem,
				                                                        chain_opts, &err)) {
					chain_valid         = false;
					chain_broken_reason = "upstream seq=" + std::to_string(cap.seq) +
					                      " RDNA2 populate failed: " + err;
					std::printf("  [CHAIN L1 RDNA2] BROKEN (%s)\n", chain_broken_reason.c_str());
					any_divergence = true;
				} else {
					const auto chain_res = Rdna2ComputeInterpreter::Run(cap, chained_oracle_mem);
					if (!chain_res.ok) {
						chain_valid         = false;
						chain_broken_reason = "upstream seq=" + std::to_string(cap.seq) +
						                      " RDNA2 run failed: " + chain_res.error;
						std::printf("  [CHAIN L1 RDNA2] BROKEN (%s)\n",
						            chain_broken_reason.c_str());
						any_divergence = true;
					} else if (!cap.spirv.empty()) {
						if (live_post_empty && !replay_hung && idx > 0) {
							// Live dispatch hung; check Metal using clean chained RDNA2 oracle inputs.
							std::vector<std::vector<uint8_t>> clean_storage;
							const auto                        clean_inputs =
							    BuildReplayInputs(cap, &chained_oracle_mem, clean_storage);
							std::fflush(stdout);
							const auto clean_mtl = ExecuteSpirvOnMetal(
							    backend, cap.spirv, cap.group_count, cap.lds_size_dwords,
							    clean_inputs, cap.flattened_srt, cap.push_data, cap.push_data,
							    cap.buffer_size_constants, cap.srt_pages, cap.blob,
							    /*safe_math=*/true);
							if (!clean_mtl.ok) {
								chain_valid = false;
								chain_broken_reason = "upstream seq=" + std::to_string(cap.seq) +
								                      " Clean-Fed Metal failed: " + clean_mtl.error;
								std::printf("  [CHAIN Clean-Fed Metal] BROKEN (%s)\n",
								            chain_broken_reason.c_str());
								any_divergence = true;
							} else {
								bool clean_ok = true;
								for (const auto& b: cap.buffers) {
									if (!b.written || b.guest_address == 0 || b.guest_size == 0)
										continue;
									auto                 it = clean_mtl.post_buffers.find(b.descriptor_index);
									std::vector<uint8_t> co;
									std::string          dum;
									if (it == clean_mtl.post_buffers.end() ||
									    it->second.size() <= b.align_adj ||
									    !chained_oracle_mem.ExtractRange(b.guest_address,
									                                     b.guest_size, co, &dum)) {
										continue;
									}
									const auto   p    = std::span<const uint8_t>(it->second).subspan(b.align_adj);
									const size_t n    = std::min(co.size(), p.size());
									const auto   diff = ClassifyBufferDiff(
									    std::span<const uint8_t>(co).first(n), p.first(n));
									if (diff.kind == BufferDiffKind::CanonicalQuietNaNSignOnly) {
										std::printf("  [CHAIN Clean-Fed Metal IEEE_QNAN_SIGN_ONLY] "
										            "seq=%llu buf[%u] dwords=%zu off=0x%zx "
										            "rdna2=0x%08x safe_mtl=0x%08x\n",
										            static_cast<unsigned long long>(cap.seq),
										            b.descriptor_index, diff.diff_dword_count,
										            diff.first_byte_offset, diff.first_exp_dw,
										            diff.first_act_dw);
										++chain_qnan_sign_diffs;
									} else if (diff.kind == BufferDiffKind::SemanticDivergence) {
										std::printf("  [CHAIN Clean-Fed Metal] DIVERGENCE seq=%llu "
										            "buf[%u] off=0x%zx rdna2=0x%08x safe_mtl=0x%08x\n",
										            static_cast<unsigned long long>(cap.seq),
										            b.descriptor_index, diff.first_byte_offset,
										            diff.first_exp_dw, diff.first_act_dw);
										clean_ok       = false;
										any_divergence = true;
									}
								}
								if (clean_ok) {
									std::printf("  [CHAIN Clean-Fed Metal] OK (MTLMathModeSafe matches RDNA2 oracle)\n");
								} else {
									++chain_divergences;
								}
							}
						} else if (!Rdna2ComputeInterpreter::PopulateMemoryFromCapture(
						               cap, chained_mtl_mem, chain_opts, &err)) {
							chain_valid         = false;
							chain_broken_reason = "upstream seq=" + std::to_string(cap.seq) +
							                      " MTL populate failed: " + err;
							std::printf("  [CHAIN L1 MTL] BROKEN (%s)\n",
							            chain_broken_reason.c_str());
							any_divergence = true;
						} else {
							std::vector<std::vector<uint8_t>> chain_storage;
							const auto                        chain_inputs =
							    BuildReplayInputs(cap, idx > 0 ? &chained_mtl_mem : nullptr, chain_storage);
							const auto chain_mtl = ExecuteSpirvOnMetal(
							    backend, cap.spirv, cap.group_count, cap.lds_size_dwords,
							    chain_inputs, cap.flattened_srt, cap.push_data, cap.push_data,
							    cap.buffer_size_constants, cap.srt_pages, cap.blob,
							    /*safe_math=*/true);
							if (!chain_mtl.ok) {
								chain_valid         = false;
								chain_broken_reason = "upstream seq=" + std::to_string(cap.seq) +
								                      " Metal replay failed: " + chain_mtl.error;
								std::printf("  [CHAIN L1 MTL] BROKEN (%s)\n",
								            chain_broken_reason.c_str());
								any_divergence = true;
							} else {
								bool seq_chain_div = false;
								for (const auto& b: cap.buffers) {
									if (!b.written || b.guest_address == 0 || b.guest_size == 0)
										continue;
									auto it = chain_mtl.post_buffers.find(b.descriptor_index);
									if (it != chain_mtl.post_buffers.end() &&
									    it->second.size() > b.align_adj) {
										const auto   p = std::span<const uint8_t>(it->second).subspan(b.align_adj);
										const size_t copy_n = std::min<size_t>(p.size(), b.guest_size);
										std::string  werr;
										(void)chained_mtl_mem.WriteBytes(b.guest_address, p.data(),
										                                 copy_n, &werr);
									}
									std::vector<uint8_t> co, cm;
									std::string          dum;
									if (chained_oracle_mem.ExtractRange(b.guest_address,
									                                    b.guest_size, co, &dum) &&
									    chained_mtl_mem.ExtractRange(b.guest_address,
									                                 b.guest_size, cm, &dum)) {
										const auto diff = ClassifyBufferDiff(co, cm);
										if (diff.kind == BufferDiffKind::CanonicalQuietNaNSignOnly) {
											std::printf("  [CHAIN L1 IEEE_QNAN_SIGN_ONLY] seq=%llu "
											            "buf[%u] dwords=%zu off=0x%zx rdna2=0x%08x "
											            "safe_mtl=0x%08x\n",
											            static_cast<unsigned long long>(cap.seq),
											            b.descriptor_index, diff.diff_dword_count,
											            diff.first_byte_offset, diff.first_exp_dw,
											            diff.first_act_dw);
											++chain_qnan_sign_diffs;
										} else if (diff.kind == BufferDiffKind::SemanticDivergence) {
											std::printf("  [CHAIN L1 DIVERGENCE] seq=%llu buf[%u] "
											            "off=0x%zx rdna2=0x%08x safe_mtl=0x%08x\n",
											            static_cast<unsigned long long>(cap.seq),
											            b.descriptor_index, diff.first_byte_offset,
											            diff.first_exp_dw, diff.first_act_dw);
											seq_chain_div  = true;
											any_divergence = true;
										}
									}
								}
								if (seq_chain_div) {
									++chain_divergences;
								}
							}
						}
					}
				}
			}
		}

		// Level 2 ablation only when isolated RDNA2 succeeded and Metal diverged on isolated run
		if (iso_ran_ok && dispatch_diverged) {
			RunLevel2Ablation(backend, cap, iso_mem);
			if (stop_on_first_diff) {
				return 1;
			}
		} else if (!iso_ran_ok && stop_on_first_diff) {
			return 1;
		}
	}

	std::printf("\n=== Differential Summary (MTLMathModeSafe Reference) ===\n");
	std::printf("  [ISOLATED] dispatches=%zu interp_failed=%zu replay_failed=%zu diverged=%zu "
	            "fast_math_ulp=%zu qnan_sign_only=%zu\n",
	            captures.size(), iso_interp_failures, iso_replay_failures, iso_divergences,
	            iso_fast_math_diffs, iso_qnan_sign_diffs);
	if (chain_mode) {
		std::printf("  [CHAIN]    valid=%s diverged=%zu qnan_sign_only=%zu%s%s\n",
		            chain_valid ? "yes" : "NO", chain_divergences, chain_qnan_sign_diffs,
		            chain_valid ? "" : " reason=",
		            chain_valid ? "" : chain_broken_reason.c_str());
	}

	return any_divergence ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
	std::string capture_dir;
	bool        chain_mode         = false;
	bool        stop_on_first_diff = false;
	bool        replay_hung        = false;

	for (int i = 1; i < argc; ++i) {
		const std::string_view arg(argv[i]);
		if (arg == "--capture-dir" && i + 1 < argc) {
			capture_dir = argv[++i];
		} else if (arg == "--chain") {
			chain_mode = true;
		} else if (arg == "--stop-on-first-diff") {
			stop_on_first_diff = true;
		} else if (arg == "--replay-hung") {
			replay_hung = true;
		} else {
			std::fprintf(stderr,
			             "Usage: %s [--capture-dir <path> [--chain] [--stop-on-first-diff] "
			             "[--replay-hung]]\n",
			             argv[0]);
			return 2;
		}
	}

	std::string err;
	auto        backend = MetalBackend::Create(&err);
	if (!backend) {
		std::fprintf(stderr, "MetalBackend::Create failed: %s\n", err.c_str());
		return 1;
	}

	if (!capture_dir.empty()) {
		return RunCaptureDifferential(*backend, capture_dir, chain_mode, stop_on_first_diff,
		                              replay_hung);
	}

	bool ok = true;
	ok &= TestWave64BallotCSelectReadfirstlane(*backend);
	ok &= TestLdsAddRtnBarrierCompaction(*backend, 32u);
	ok &= TestLdsAddRtnBarrierCompaction(*backend, 64u);
	ok &= TestSub16ByteAdjOffset(*backend);
	ok &= TestPromoteVectorBankAcrossLoopBranch(*backend);
	ok &= TestUnusedArgumentBindingsDoNotClobberActiveSlots(*backend);
	ok &= TestSdwaSourceAndDestinationModifiers(*backend);
	ok &= TestSafeMathReciprocalAndQNaNSign(*backend);
	ok &= TestVopcF16And16BitSdwaCompares(*backend);

	if (!ok) {
		std::fprintf(stderr, "shader_differential_tests FAILED\n");
		return 1;
	}
	std::printf("All synthetic shader differential tests PASSED!\n");
	return 0;
}
