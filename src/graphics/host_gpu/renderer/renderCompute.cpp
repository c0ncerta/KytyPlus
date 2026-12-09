#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/diag/computeCapture.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#if defined(__APPLE__)
#include "graphics/metal/metalHandles.h"
#include "graphics/metal/metalRuntime.h"
#endif
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {
#if defined(__APPLE__)
namespace {

struct ActiveComputeCapture {
	bool                                active = false;
	std::string                         dir;
	ShaderDiag::CapturedComputeDispatch dispatch;
};

std::atomic<uint64_t> g_compute_capture_seq {0};

void PopulateComputeCapturePreState(
    ActiveComputeCapture& state, const BufferCache& buffer_cache,
    const ShaderProgram& compute_program, const ShaderComputeInputInfo& input_info,
    const PreparedBindings& bindings, const std::array<uint32_t, 3>& group_count,
    uint32_t mode, bool use_thread_dimensions, uint64_t capture_tick,
    const std::vector<uint32_t>& buffer_sizes) {
	const auto& program   = *input_info.stage.program;
	const auto& resources = *input_info.stage.resources;
	auto&       cap       = state.dispatch;

	cap.seq                     = g_compute_capture_seq.fetch_add(1, std::memory_order_relaxed);
	cap.tick                    = capture_tick;
	cap.shader_id               = compute_program.id;
	cap.shader_hash             = program.shader_hash;
	cap.group_count[0]          = group_count[0];
	cap.group_count[1]          = group_count[1];
	cap.group_count[2]          = group_count[2];
	cap.local_size[0]           = input_info.threads_num[0];
	cap.local_size[1]           = input_info.threads_num[1];
	cap.local_size[2]           = input_info.threads_num[2];
	cap.dispatch_threads_num[0] = input_info.dispatch_threads_num[0];
	cap.dispatch_threads_num[1] = input_info.dispatch_threads_num[1];
	cap.dispatch_threads_num[2] = input_info.dispatch_threads_num[2];
	cap.mode                    = mode;
	cap.use_thread_dimensions   = use_thread_dimensions;

	ShaderDiag::CompiledShaderCaptureArtifact artifact;
	if (ShaderDiag::LookupCompiledComputeArtifact(compute_program.id, artifact)) {
		cap.wave_size                 = artifact.wave_size;
		cap.host_subgroup_size        = artifact.host_subgroup_size;
		cap.lds_size_dwords           = artifact.lds_size_dwords;
		cap.scratch_size_dwords       = artifact.scratch_size_dwords;
		cap.user_data_base            = artifact.user_data_base;
		cap.emulate_int64_atomics     = artifact.emulate_int64_atomics;
		cap.scalar_graphics_subgroups = artifact.scalar_graphics_subgroups;
		cap.code                      = std::move(artifact.code);
		cap.back_code                 = std::move(artifact.back_code);
		cap.spirv                     = std::move(artifact.spirv);
		cap.msl_source                = std::move(artifact.msl_source);
		cap.msl_entry_point           = std::move(artifact.msl_entry_point);
		cap.argument_buffer_slot      = artifact.argument_buffer_slot;
		cap.push_constant_slot        = artifact.push_constant_slot;
		cap.buffer_size_arg_id        = artifact.buffer_size_arg_id;
		cap.buffer_size_count         = artifact.buffer_size_count;
	} else {
		cap.wave_size           = input_info.wave_size;
		cap.host_subgroup_size  = input_info.host_subgroup_size;
		cap.lds_size_dwords     = input_info.lds_size_dwords;
		cap.scratch_size_dwords = input_info.scratch_size_dwords;
		cap.user_data_base      = program.user_data_base;
	}

	cap.user_data             = resources.user_data;
	cap.flattened_srt         = resources.flattened_srt;
	cap.push_data             = bindings.shader_data;
	cap.buffer_size_constants = buffer_sizes;

	constexpr size_t kInvalidPageIndex = std::numeric_limits<size_t>::max();
	const auto       append_srt_page   = [&](uint64_t addr, uint64_t size) -> size_t {
		if (addr == 0 || size == 0) {
			return kInvalidPageIndex;
		}
		const uint64_t clamped = LibKernel::Memory::TryClampRangeSize(addr, size);
		if (clamped == 0) {
			return kInvalidPageIndex;
		}
		for (size_t i = 0; i < cap.srt_pages.size(); ++i) {
			const auto& existing = cap.srt_pages[i];
			if (existing.guest_address <= addr &&
			    existing.guest_address + existing.size >= addr + clamped) {
				return i;
			}
		}
		const size_t offset = cap.blob.size();
		cap.blob.resize(offset + static_cast<size_t>(clamped));
		if (buffer_cache.TryReadLiveCachedBytes(addr, clamped, cap.blob.data() + offset)) {
			cap.srt_pages.push_back({addr, clamped, offset});
			return cap.srt_pages.size() - 1;
		}
		cap.blob.resize(offset);
		return kInvalidPageIndex;
	};

	const auto try_capture_ptr_page = [&](uint32_t lo, uint32_t hi, uint64_t& out_cand) -> size_t {
		const uint32_t hi16     = hi & 0xffffu;
		const uint64_t cand     = (static_cast<uint64_t>(hi16) << 32u) | (lo & ~3u);
		const uint64_t raw_cand = (static_cast<uint64_t>(hi16) << 32u) | lo;
		if (hi16 == 0 || cand < 0x1000000ull) {
			return kInvalidPageIndex;
		}
		if (LibKernel::Memory::TryClampRangeSize(cand, 4u) < 4u &&
		    LibKernel::Memory::TryClampRangeSize(raw_cand, 4u) < 4u) {
			return kInvalidPageIndex;
		}
		out_cand = cand;
		return append_srt_page(cand & ~0xfffull, 4096u);
	};

	struct UserDataSrtCandidate {
		size_t   page_index = 0;
		uint64_t cand_addr  = 0;
	};
	std::vector<UserDataSrtCandidate> user_data_srt_pages;
	if (resources.user_data.size() >= 2u) {
		for (size_t k = 0; k + 1 < resources.user_data.size(); ++k) {
			uint64_t     cand = 0;
			const size_t idx =
			    try_capture_ptr_page(resources.user_data[k], resources.user_data[k + 1], cand);
			if (idx != kInvalidPageIndex) {
				user_data_srt_pages.push_back({idx, cand});
			}
		}
	}

	const auto scan_dword_window = [&](const uint32_t* dwords, size_t total_dwords,
	                                     size_t start_dw, size_t max_dwords) {
		if (start_dw >= total_dwords) {
			return;
		}
		const size_t end_dw = std::min(total_dwords, start_dw + max_dwords);
		for (size_t j = start_dw; j + 1 < end_dw; ++j) {
			uint64_t sub_cand = 0;
			(void)try_capture_ptr_page(dwords[j], dwords[j + 1], sub_cand);
		}
	};

	std::vector<uint8_t> scanned_page_head(cap.srt_pages.size(), 0);
	for (const auto& item: user_data_srt_pages) {
		const auto&  page         = cap.srt_pages[item.page_index];
		const size_t total_dwords = static_cast<size_t>(page.size / sizeof(uint32_t));
		if (total_dwords < 2 ||
		    page.blob_offset + total_dwords * sizeof(uint32_t) > cap.blob.size()) {
			continue;
		}
		std::vector<uint32_t> page_dwords(total_dwords);
		std::memcpy(page_dwords.data(), cap.blob.data() + page.blob_offset,
		            total_dwords * sizeof(uint32_t));
		if (!scanned_page_head[item.page_index]) {
			scanned_page_head[item.page_index] = 1;
			scan_dword_window(page_dwords.data(), total_dwords, 0, 64);
		}
		if (item.cand_addr >= page.guest_address) {
			const size_t start_dw = static_cast<size_t>((item.cand_addr - page.guest_address) >> 2u);
			if (start_dw > 0) {
				scan_dword_window(page_dwords.data(), total_dwords, start_dw, 64);
			}
		}
	}

	for (const auto& [read_addr, read_size]: resources.specialization_reads) {
		(void)append_srt_page(read_addr, read_size);
	}

	const uint32_t mem_off_dw = program.bindings.memory_offset_dword;
	cap.buffers.resize(bindings.buffers.size());
	for (size_t j = 0; j < bindings.buffers.size(); ++j) {
		auto& desc            = cap.buffers[j];
		desc.descriptor_index = static_cast<uint32_t>(j);
		bool found_meta       = false;
		for (size_t ri = 0; ri < program.info.buffers.size(); ++ri) {
			const auto& br = program.info.buffers[ri];
			if (br.descriptor_index != j) {
				continue;
			}
			if (!found_meta) {
				desc.source_index = br.source;
				if (ri < resources.buffers.size()) {
					const auto& dw  = resources.buffers[ri].dwords;
					desc.raw_vsharp = {dw[0], dw[1], dw[2], dw[3]};
				}
				found_meta = true;
			}
			desc.written |= br.written;
		}

		const auto& src = j < bindings.buffer_sources.size()
		                      ? bindings.buffer_sources[j]
		                      : PreparedBindings::BufferSource {};
		const auto& view = bindings.buffers[j];
		auto*       mbuf = view.buffer != nullptr ? ToMetalBuffer(view.buffer) : nullptr;
		const uint32_t adj =
		    (mem_off_dw + j / 4u < bindings.shader_data.size())
		        ? ((bindings.shader_data[mem_off_dw + j / 4u] >> ((j % 4u) * 8u)) & 0xffu)
		        : 0u;

		desc.guest_address = src.address;
		desc.guest_size    = src.size;
		desc.view_offset   = view.offset;
		desc.view_range    = view.range;
		desc.align_adj     = adj;
		desc.metal_buffer_size =
		    mbuf != nullptr ? static_cast<uint32_t>(std::min<uint64_t>(mbuf->Size(), UINT32_MAX))
		                    : 0u;

		if (mbuf != nullptr && src.size > 0 && view.offset < mbuf->Size()) {
			if (mbuf->Mapped() != nullptr) {
				const uint64_t avail  = mbuf->Size() - view.offset;
				const uint64_t wanted = static_cast<uint64_t>(adj) <= UINT64_MAX - src.size
				                            ? static_cast<uint64_t>(adj) + src.size
				                            : avail;
				const uint64_t copy_len = std::min(wanted, avail);
				if (copy_len > 0) {
					desc.pre_mtl_offset = cap.blob.size();
					desc.pre_mtl_size   = copy_len;
					const uint8_t* ptr  = mbuf->Mapped() + view.offset;
					cap.blob.insert(cap.blob.end(), ptr, ptr + copy_len);
				}
			} else {
				LOGF("ComputeCapture: buffer[%zu] MetalBuffer Mapped() is null "
				     "(addr=0x%016" PRIx64 " size=0x%" PRIx64 ")\n",
				     j, src.address, src.size);
			}
		}

		if (src.address != 0 && src.size > 0) {
			const uint64_t guest_clamped =
			    LibKernel::Memory::TryClampRangeSize(src.address, src.size);
			if (guest_clamped > 0) {
				const size_t offset = cap.blob.size();
				cap.blob.resize(offset + static_cast<size_t>(guest_clamped));
				if (LibKernel::Memory::TryReadBacking(src.address, cap.blob.data() + offset,
				                                      guest_clamped)) {
					desc.pre_guest_offset = offset;
					desc.pre_guest_size   = guest_clamped;
				} else {
					cap.blob.resize(offset);
				}
			}
		}
	}

	const bool uses_bda = program.info.uses_dma ||
	                      cap.msl_source.find("bda_pagetable") != std::string::npos ||
	                      cap.msl_source.find("spvDescriptorSet0.bda") != std::string::npos;
	if (uses_bda) {
		constexpr size_t   kMaxBufferScanDwords = 65536u; // First 256 KiB per bound buffer.
		constexpr size_t   kMaxIndirectPages    = 512u;
		constexpr uint64_t kIndirectPageSize    = BufferCache::CACHING_PAGESIZE;

		std::unordered_set<uint64_t> checked_cands;
		std::vector<size_t>          pending_pages;
		size_t                       added_indirect_pages = 0;

		const auto is_addr_covered = [&](uint64_t addr) -> bool {
			for (const auto& buf: cap.buffers) {
				if (buf.guest_address != 0 && buf.guest_size > 0 && addr >= buf.guest_address &&
				    addr - buf.guest_address < buf.guest_size) {
					return true;
				}
			}
			for (const auto& page: cap.srt_pages) {
				if (page.guest_address != 0 && page.size > 0 && addr >= page.guest_address &&
				    addr - page.guest_address < page.size) {
					return true;
				}
			}
			return false;
		};

		const auto try_capture_indirect_ptr = [&](uint32_t lo, uint32_t hi,
		                                          std::vector<size_t>& next_pages) {
			if (added_indirect_pages >= kMaxIndirectPages || (hi >> 16u) != 0u) {
				return;
			}
			const uint32_t hi16 = hi & 0xffffu;
			if (hi16 == 0u) {
				return;
			}
			const uint64_t cand = (static_cast<uint64_t>(hi16) << 32u) | lo;
			if (cand < 0x1000000ull || !checked_cands.insert(cand).second) {
				return;
			}
			if (is_addr_covered(cand) || LibKernel::Memory::TryClampRangeSize(cand, 4u) < 4u) {
				return;
			}

			const size_t   prev_count       = cap.srt_pages.size();
			const uint64_t page_base        = cand & ~(kIndirectPageSize - 1ull);
			size_t         idx              = append_srt_page(page_base, kIndirectPageSize);
			const auto     page_covers_cand = [&](size_t page_idx) -> bool {
				if (page_idx == kInvalidPageIndex) {
					return false;
				}
				const auto& p = cap.srt_pages[page_idx];
				return cand >= p.guest_address && cand - p.guest_address < p.size;
			};
			if (!page_covers_cand(idx)) {
				idx = append_srt_page(cand & ~0xfffull, 4096u);
			}
			if (idx != kInvalidPageIndex && cap.srt_pages.size() > prev_count) {
				++added_indirect_pages;
				next_pages.push_back(idx);
			}
		};

		const auto scan_blob_dwords = [&](uint64_t blob_offset, uint64_t byte_len,
		                                  size_t max_dwords, std::vector<size_t>& next_pages) {
			if (blob_offset == UINT64_MAX || byte_len < 2 * sizeof(uint32_t) ||
			    blob_offset > cap.blob.size() || byte_len > cap.blob.size() - blob_offset) {
				return;
			}
			const size_t total_dwords = static_cast<size_t>(byte_len / sizeof(uint32_t));
			const size_t scan_dwords  = std::min(total_dwords, max_dwords);
			for (size_t i = 0; i + 1 < scan_dwords && added_indirect_pages < kMaxIndirectPages;
			     ++i) {
				const uint8_t* base = cap.blob.data() + blob_offset;
				uint32_t       lo   = 0;
				uint32_t       hi   = 0;
				std::memcpy(&lo, base + i * sizeof(uint32_t), sizeof(uint32_t));
				std::memcpy(&hi, base + (i + 1) * sizeof(uint32_t), sizeof(uint32_t));
				try_capture_indirect_ptr(lo, hi, next_pages);
			}
		};

		for (const auto& desc: cap.buffers) {
			if (added_indirect_pages >= kMaxIndirectPages) {
				break;
			}
			if (desc.pre_mtl_offset != UINT64_MAX && desc.pre_mtl_size > desc.align_adj) {
				scan_blob_dwords(desc.pre_mtl_offset + desc.align_adj,
				                 desc.pre_mtl_size - desc.align_adj, kMaxBufferScanDwords,
				                 pending_pages);
			} else if (desc.pre_guest_offset != UINT64_MAX && desc.pre_guest_size > 0) {
				scan_blob_dwords(desc.pre_guest_offset, desc.pre_guest_size,
				                 kMaxBufferScanDwords, pending_pages);
			}
		}

		// Scan newly added indirect pages up to 2 hops for nested BDA tables.
		for (uint32_t hop = 0;
		     hop < 2u && !pending_pages.empty() && added_indirect_pages < kMaxIndirectPages;
		     ++hop) {
			std::vector<size_t> next_pages;
			for (const size_t page_idx: pending_pages) {
				if (added_indirect_pages >= kMaxIndirectPages) {
					break;
				}
				const auto page = cap.srt_pages[page_idx];
				scan_blob_dwords(page.blob_offset, page.size,
				                 static_cast<size_t>(kIndirectPageSize / sizeof(uint32_t)),
				                 next_pages);
			}
			pending_pages = std::move(next_pages);
		}
	}

	std::string pre_err;
	if (!ShaderDiag::SaveCapturedDispatch(state.dir, cap, &pre_err)) {
		LOGF("ComputeCapture: pre-save failed seq=%" PRIu64 " hash=0x%016" PRIx64 ": %s\n",
		     cap.seq, cap.shader_hash, pre_err.c_str());
	}
}

void FinalizeAndSaveComputeCapture(ActiveComputeCapture& state, const PreparedBindings& bindings) {
	auto& cap = state.dispatch;
	for (size_t j = 0; j < cap.buffers.size(); ++j) {
		auto& desc = cap.buffers[j];
		if (desc.pre_mtl_size == 0) {
			continue;
		}
		const auto& view = bindings.buffers[j];
		auto*       mbuf = view.buffer != nullptr ? ToMetalBuffer(view.buffer) : nullptr;
		if (mbuf != nullptr && mbuf->Mapped() != nullptr && view.offset < mbuf->Size()) {
			const uint64_t copy_len = std::min(desc.pre_mtl_size, mbuf->Size() - view.offset);
			if (copy_len > 0) {
				desc.post_mtl_offset = cap.blob.size();
				desc.post_mtl_size   = copy_len;
				const uint8_t* ptr   = mbuf->Mapped() + view.offset;
				cap.blob.insert(cap.blob.end(), ptr, ptr + copy_len);
			}
		}
	}
	std::string err;
	if (!ShaderDiag::SaveCapturedDispatch(state.dir, cap, &err)) {
		LOGF("ComputeCapture: failed to save seq=%" PRIu64 " hash=0x%016" PRIx64 ": %s\n",
		     cap.seq, cap.shader_hash, err.c_str());
	}
}

} // namespace
#endif

static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

void RenderExecutor::UpdateComputeMetaClears(const ShaderComputeInputInfo& input,
                                            const CommandBuffer&          buffer) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		// Reads and transforms of metadata do not establish a clear state.
		if ((!resource.written || resource.read) && cache.IsMeta(descriptor.Base48())) {
			return;
		}
	}

	if (!program.info.has_bitwise_xor) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& resource = program.info.buffers[i];
			if (resource.written) {
				const auto descriptor =
				    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				(void)cache.ClearMeta(descriptor.Base48());
			}
		}
	}
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	// Offset-or-swizzle bounds do not describe the element range proved by the shader.
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

bool RenderExecutor::TryConsumeComputeImageClear(const ShaderComputeInputInfo& input,
                                                CommandBuffer& command, uint32_t group_x,
                                                uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	if (!cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear)) {
		// The same proof covers ordinary buffers and compression metadata, even before
		// an image is cached. Avoid dispatching a shader just to repeat one dword.
		// FillBuffer preserves cache ownership and orders any required GPU transfer.
		if ((descriptor.Base48() & 3u) != 0) {
			return false;
		}
		KYTY_PROFILER_BLOCK("ComputeBufferFill");
		command.GetContext().GetBufferCache().FillBuffer(descriptor.Base48(), size,
		                                               packed_clear, false);
		return true;
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute image clear shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     input.stage.program->shader_hash, descriptor.Base48(), size, packed_clear);
	}
	return true;
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.program->bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand));
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

void RenderExecutor::DispatchDirect(uint64_t submit_id, CommandBuffer& buffer,
                                    uint32_t thread_group_x, uint32_t thread_group_y,
                                    uint32_t thread_group_z, uint32_t mode, bool async_compute) {
	EXIT_IF(buffer.IsInvalid());
	m_context.GetCommandScheduler().PopPendingOperations();
	auto& ctx    = buffer.GetRegisters();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchDirect), submit_id,
	                    thread_group_x, thread_group_y, thread_group_z, mode,
	                    sh_ctx.GetCs().cs_regs.data_addr);

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS = 1u << 5u;
	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS             = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS         = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();
	const auto& sh_regs = ctx.GetShaderRegisters();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions = (mode & DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0] = thread_group_x;
	input_info.workgroup_counts[1] = thread_group_y;
	input_info.workgroup_counts[2] = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	const auto compute_program =
	    m_context.GetPipelineCache().GetComputeProgram(cs_regs, sh_regs, input_info);
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	const auto& program   = *input_info.stage.program;
	const auto& resources = *input_info.stage.resources;
	if (resources.specialization_reads.empty()) {
		// Cached metadata addresses can be reused as ordinary buffers; preserve their guest writes.
		UpdateComputeMetaClears(input_info, buffer);
		if (TryConsumeComputeImageClear(input_info, buffer, thread_group_x, thread_group_y,
		                               thread_group_z, mode)) {
			ResetBindings();
			return;
		}
	}

	if (use_thread_dimensions) {
		const uint32_t old_x = thread_group_x;
		const uint32_t old_y = thread_group_y;
		const uint32_t old_z = thread_group_z;
		thread_group_x       = input_info.workgroup_counts[0];
		thread_group_y       = input_info.workgroup_counts[1];
		thread_group_z       = input_info.workgroup_counts[2];

		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: use-thread-dimensions %ux%ux%u / %ux%ux%u -> "
			     "groups %ux%ux%u\n",
			     old_x, old_y, old_z, std::max(cs_regs.cs_regs.num_thread_x, 1u),
			     std::max(cs_regs.cs_regs.num_thread_y, 1u),
			     std::max(cs_regs.cs_regs.num_thread_z, 1u), thread_group_x, thread_group_y,
			     thread_group_z);
		}
	}

	buffer.EndRendering();
	auto& pipeline =
	    m_context.GetPipelineCache().GetComputePipeline(input_info, compute_program);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	RebindImages(bindings);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);

#if defined(__APPLE__)
	ActiveComputeCapture capture_state;
	const uint64_t       capture_tick = m_context.GetCommandScheduler().CurrentTick();
	if (m_context.GetGraphics().use_metal &&
	    ShaderDiag::ShouldCaptureComputeDispatch(program.shader_hash, capture_tick)) {
		if (const char* dir_env = std::getenv("KYTY_CS_CAPTURE_DIR");
		    dir_env != nullptr && dir_env[0] != '\0') {
			capture_state.active = true;
			capture_state.dir    = dir_env;
			m_context.GetCommandScheduler().FlushAndWait();
		}
	}
#endif

	auto              vk_buffer        = buffer.Handle();
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
#if defined(__APPLE__)
	if (capture_state.active) {
		const std::vector<uint32_t> empty_sizes;
		const auto&                 buffer_sizes = !m_metal_pending_stages.empty()
		                                               ? m_metal_pending_stages[0].buffer_sizes
		                                               : empty_sizes;
		PopulateComputeCapturePreState(
		    capture_state, m_context.GetBufferCache(), compute_program, input_info, bindings,
		    {thread_group_x, thread_group_y, thread_group_z}, mode, use_thread_dimensions,
		    capture_tick, buffer_sizes);
	}
#endif
	bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage);
	has_storage_writes =
	    std::any_of(program.info.images.begin(), program.info.images.end(),
	                [](const auto& image) {
		                return image.written &&
		                       image.resource_class ==
		                           ShaderRecompiler::IR::ImageResourceClass::Storage;
	                }) ||
	    has_storage_writes;
	if (has_storage_writes) {
		// A host fence used to serialize every dispatch. Preserve its read-before-write ordering
		// while allowing the queue to execute asynchronously.
#if defined(__APPLE__)
		if (!m_context.GetGraphics().use_metal) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
#else
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
#endif
	}
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(image.r128 ? r.LastLevel() : r.MaxMip()) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

#if defined(__APPLE__)
	if (m_context.GetGraphics().use_metal) {
		auto* session = buffer.MetalSession();
		EXIT_IF(session == nullptr);
		session->DispatchThreadgroups(thread_group_x, thread_group_y, thread_group_z);
		session->ComputeMemoryBarrier(true, true);
		if (capture_state.active) {
			m_context.GetCommandScheduler().FlushAndWait();
			FinalizeAndSaveComputeCapture(capture_state, bindings);
		}
		ResetBindings();
		return;
	}
#endif
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);

	// The removed host fence also ordered read-only dispatches before later writers.
	ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	ResetBindings();
}

void RenderExecutor::DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer,
                                      uint64_t args_addr, uint32_t mode, bool async_compute) {
	EXIT_IF(buffer.IsInvalid() || args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchIndirect), submit_id,
	                    static_cast<uint32_t>(args_addr), static_cast<uint32_t>(args_addr >> 32u),
	                    0, mode, buffer.GetShaders().GetCs().cs_regs.data_addr);
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	if (!m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args)) &&
	    (args.x == 0 || args.y == 0 || args.z == 0)) {
		return;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	input_info.indirect_args_address = args_addr;
	const auto compute_program = m_context.GetPipelineCache().GetComputeProgram(
	    cs_regs, buffer.GetRegisters().GetShaderRegisters(), input_info);
	buffer.EndRendering();
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info, compute_program);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	const auto& program = *input_info.stage.program;
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	BindSharedMemory(m_context, input_info, bindings, args_addr);
	RebindImages(bindings);
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
	RebindBuffers(bindings);
#if defined(__APPLE__)
	ActiveComputeCapture capture_state;
	const uint64_t       capture_tick = m_context.GetCommandScheduler().CurrentTick();
	if (m_context.GetGraphics().use_metal &&
	    ShaderDiag::ShouldCaptureComputeDispatch(program.shader_hash, capture_tick)) {
		if (const char* dir_env = std::getenv("KYTY_CS_CAPTURE_DIR");
		    dir_env != nullptr && dir_env[0] != '\0') {
			capture_state.active = true;
			capture_state.dir    = dir_env;
			m_context.GetCommandScheduler().FlushAndWait();
		}
	}
#endif
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
#if defined(__APPLE__)
	if (capture_state.active) {
		std::array<uint32_t, 3> indirect_groups {1, 1, 1};
		if (auto* args_mtl = ToMetalBuffer(args_buffer->Handle());
		    args_mtl != nullptr && args_mtl->Mapped() != nullptr &&
		    args_offset + sizeof(vk::DispatchIndirectCommand) <= args_mtl->Size()) {
			vk::DispatchIndirectCommand resolved {};
			std::memcpy(&resolved, args_mtl->Mapped() + args_offset, sizeof(resolved));
			indirect_groups = {resolved.x, resolved.y, resolved.z};
		}
		const std::vector<uint32_t> empty_sizes;
		const auto&                 buffer_sizes = !m_metal_pending_stages.empty()
		                                               ? m_metal_pending_stages[0].buffer_sizes
		                                               : empty_sizes;
		PopulateComputeCapturePreState(capture_state, m_context.GetBufferCache(), compute_program,
		                               input_info, bindings, indirect_groups, mode, false,
		                               capture_tick, buffer_sizes);
	}
#endif
	const auto vk_buffer = buffer.Handle();
	const bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage) ||
	    std::any_of(program.info.images.begin(), program.info.images.end(), [](const auto& image) {
		    return image.written && image.resource_class ==
		                                ShaderRecompiler::IR::ImageResourceClass::Storage;
	    });
	if (has_storage_writes) {
#if defined(__APPLE__)
		if (!m_context.GetGraphics().use_metal) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		}
#else
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
#endif
	}
#if defined(__APPLE__)
	if (m_context.GetGraphics().use_metal) {
		auto* session = buffer.MetalSession();
		auto* args_mtl = ToMetalBuffer(args_buffer->Handle());
		EXIT_IF(session == nullptr || args_mtl == nullptr);
		session->ComputeMemoryBarrier(true, true);
		session->DispatchThreadgroupsIndirect(args_mtl->NativeHandle(), args_offset);
		session->ComputeMemoryBarrier(true, true);
		if (capture_state.active) {
			m_context.GetCommandScheduler().FlushAndWait();
			FinalizeAndSaveComputeCapture(capture_state, bindings);
		}
		ResetBindings();
		return;
	}
#endif
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
	vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
	                              vk::PipelineStageFlagBits::eComputeShader |
	                              vk::PipelineStageFlagBits::eTransfer,
	                          vk::PipelineStageFlagBits::eDrawIndirect, {},
	                          1, &barrier, 0, nullptr, 0, nullptr);
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	vk_buffer.dispatchIndirect(args_buffer->Handle(), args_offset);
	ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	ResetBindings();
}

} // namespace Libs::Graphics
