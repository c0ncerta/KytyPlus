#include "graphics/metal/metalShaderTranslator.h"

#include "spirv_msl.hpp"

#include <cctype>
#include <string_view>
#include <unordered_set>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics {

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;

MetalShaderStage StageFromExecutionModel(spv::ExecutionModel model) noexcept {
	switch (model) {
		case spv::ExecutionModelVertex: return MetalShaderStage::Vertex;
		case spv::ExecutionModelFragment: return MetalShaderStage::Fragment;
		case spv::ExecutionModelGLCompute: return MetalShaderStage::Compute;
		case spv::ExecutionModelMeshEXT: return MetalShaderStage::Mesh;
		case spv::ExecutionModelTaskEXT: return MetalShaderStage::Task;
		default: return MetalShaderStage::Unknown;
	}
}

void AppendBindings(const spirv_cross::CompilerMSL&               compiler,
                    const spirv_cross::SmallVector<spirv_cross::Resource>& resources,
                    MetalBindingKind kind, std::vector<MetalResourceBinding>& out) {
	for (const auto& res: resources) {
		MetalResourceBinding info {};
		info.kind           = kind;
		info.descriptor_set = compiler.get_decoration(res.id, spv::DecorationDescriptorSet);
		info.binding        = compiler.get_decoration(res.id, spv::DecorationBinding);
		info.msl_index      = compiler.get_automatic_msl_resource_binding(res.id);
		if (kind == MetalBindingKind::SampledImage) {
			info.msl_sampler_index = compiler.get_automatic_msl_resource_binding_secondary(res.id);
		}
		info.name = !res.name.empty() ? res.name : compiler.get_name(res.id);
		out.push_back(std::move(info));
	}
}

} // namespace

MetalTranslatedShader TranslateSpirvToMsl(std::span<const uint32_t>          spirv,
                                            const MetalShaderTranslateOptions& options) {
	MetalTranslatedShader result {};
	result.msl_major = options.msl_major;
	result.msl_minor = EffectiveMetalMslMinor(options.msl_major, options.msl_minor);

	if (spirv.size() < 5 || spirv[0] != kSpirvMagic) {
		result.error = "invalid SPIR-V header or buffer too small";
		return result;
	}

	std::vector<uint32_t> patched_spirv;
	const bool use_msl32 =
	    result.msl_major > 3 || (result.msl_major == 3 && result.msl_minor >= 2);
	const std::span<const uint32_t> effective_spirv =
	    (use_msl32 && PatchMetalSubgroupMemoryBarriers(spirv, patched_spirv))
	        ? std::span<const uint32_t>(patched_spirv)
	        : spirv;

	spirv_cross::CompilerMSL compiler(effective_spirv.data(), effective_spirv.size());

	const auto entry_points = compiler.get_entry_points_and_stages();
	if (entry_points.empty()) {
		result.error = "SPIR-V module has no entry points";
		return result;
	}

	const auto& entry = entry_points.front();
	result.stage      = StageFromExecutionModel(entry.execution_model);
	compiler.set_entry_point(entry.name, entry.execution_model);

	auto common_opts                 = compiler.get_common_options();
	common_opts.vertex.flip_vert_y   = options.flip_vert_y;
	common_opts.vertex.fixup_clipspace = options.fixup_clipspace;
	compiler.set_common_options(common_opts);

	spirv_cross::CompilerMSL::Options msl_opts {};
	msl_opts.platform         = spirv_cross::CompilerMSL::Options::macOS;
	msl_opts.argument_buffers = options.argument_buffers;
	if (options.argument_buffers) {
		msl_opts.argument_buffers_tier =
		    spirv_cross::CompilerMSL::Options::ArgumentBuffersTier::Tier2;
	}
	msl_opts.set_msl_version(result.msl_major, result.msl_minor);
	compiler.set_msl_options(msl_opts);

	result.msl_source  = compiler.compile();
	StripNonMipmappedMslTextureWidthLodArgs(compiler, result.msl_source);
	result.entry_point = compiler.get_cleansed_entry_point_name(entry.name, entry.execution_model);
	if (result.msl_source.empty() || result.entry_point.empty()) {
		result.error = "SPIRV-Cross emitted empty MSL source";
		return result;
	}

	const auto& ep           = compiler.get_entry_point(entry.name, entry.execution_model);
	result.workgroup_size[0] = std::max(ep.workgroup_size.x, 1u);
	result.workgroup_size[1] = std::max(ep.workgroup_size.y, 1u);
	result.workgroup_size[2] = std::max(ep.workgroup_size.z, 1u);

	for (const auto& sc: compiler.get_specialization_constants()) {
		const auto& c = compiler.get_constant(sc.id);
		const auto& t = compiler.get_type(c.constant_type);
		MetalSpecConstant spec {};
		spec.constant_id = sc.constant_id;
		spec.is_bool     = (t.basetype == spirv_cross::SPIRType::Boolean);
		spec.default_u32 = c.scalar(0, 0);
		result.spec_constants.push_back(spec);
	}

	const auto resources = compiler.get_shader_resources();
	AppendBindings(compiler, resources.uniform_buffers, MetalBindingKind::UniformBuffer,
	               result.bindings);
	AppendBindings(compiler, resources.storage_buffers, MetalBindingKind::StorageBuffer,
	               result.bindings);
	AppendBindings(compiler, resources.storage_images, MetalBindingKind::StorageImage,
	               result.bindings);
	AppendBindings(compiler, resources.sampled_images, MetalBindingKind::SampledImage,
	               result.bindings);
	AppendBindings(compiler, resources.separate_images, MetalBindingKind::SeparateImage,
	               result.bindings);
	AppendBindings(compiler, resources.separate_samplers, MetalBindingKind::SeparateSampler,
	               result.bindings);
	AppendBindings(compiler, resources.push_constant_buffers, MetalBindingKind::PushConstant,
	               result.bindings);

	result.ok = true;
	return result;
}

namespace {

constexpr uint32_t kFlatAliasLocationBase  = 64u;
constexpr uint32_t kF16LoAliasLocationBase = 96u;
constexpr uint32_t kF16HiAliasLocationBase = 128u;
constexpr uint32_t kSentinelEnd            = 160u;

enum class StageIoCopyKind : uint8_t { Flat, F16Lo, F16Hi };

struct StageIoCopyRef {
	uint32_t        var_id = 0;
	StageIoCopyKind kind   = StageIoCopyKind::Flat;
};

struct StageIoCopyPlan {
	uint32_t        orig_loc   = 0;
	StageIoCopyKind kind       = StageIoCopyKind::Flat;
	uint32_t        mapped_loc = 0;
	uint32_t        out_var_id = 0;
	uint32_t        ptr_type   = 0;
};

bool IsAnnotationOpcode(uint16_t op) noexcept {
	return op == spv::OpDecorate || op == spv::OpMemberDecorate || op == spv::OpGroupDecorate ||
	       op == spv::OpGroupMemberDecorate || op == spv::OpDecorationGroup ||
	       op == spv::OpDecorateId || op == spv::OpDecorateString ||
	       op == spv::OpMemberDecorateString;
}

bool IsTypeConstOrVarOpcode(uint16_t op) noexcept {
	return (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer) ||
	       (op >= spv::OpConstantTrue && op <= spv::OpSpecConstantOp) ||
	       op == spv::OpVariable || op == spv::OpUndef;
}

struct SpirvStageIoScan {
	bool                                    valid                  = false;
	bool                                    is_mesh                = false;
	uint32_t                                main_func_id           = 0;
	uint32_t                                mesh_max_vertices      = 0;
	size_t                                  memory_model_offset    = 0;
	size_t                                  entry_point_offset     = 0;
	size_t                                  entry_point_wc         = 0;
	size_t                                  annotation_insert_off  = 0;
	size_t                                  first_function_offset  = 0;
	uint32_t                                glsl_ext_id            = 0;
	uint32_t                                u32_type_id            = 0;
	uint32_t                                u32v4_type_id          = 0;
	uint32_t                                f32_type_id            = 0;
	uint32_t                                f32v2_type_id          = 0;
	uint32_t                                f32v4_type_id          = 0;
	uint32_t                                ptr_out_f32v4_id       = 0;
	uint32_t                                null_f32v4_id          = 0;
	std::unordered_set<uint32_t>            input_vars;
	std::unordered_map<uint32_t, uint32_t>  output_var_ptr_type;
	std::unordered_map<uint32_t, uint32_t>  var_location;
	std::unordered_map<uint32_t, uint32_t>  ptr_types; // type_id -> pointee (StorageClassOutput only)
};

SpirvStageIoScan ScanSpirvStageIo(std::span<const uint32_t> spirv) {
	SpirvStageIoScan scan {};
	if (spirv.size() < 5 || spirv[0] != kSpirvMagic) {
		return scan;
	}
	size_t first_decl_offset   = spirv.size();
	size_t last_annot_end      = 0;
	size_t first_func_offset   = spirv.size();
	bool   in_functions        = false;

	std::unordered_map<uint32_t, uint32_t> temp_loc;
	for (size_t idx = 5; idx < spirv.size();) {
		const uint32_t w0 = spirv[idx];
		const uint32_t wc = w0 >> spv::WordCountShift;
		const uint16_t op = static_cast<uint16_t>(w0 & spv::OpCodeMask);
		if (wc == 0 || idx + wc > spirv.size()) {
			return {};
		}
		if (op == spv::OpFunction) {
			in_functions = true;
			if (first_func_offset == spirv.size()) {
				first_func_offset = idx;
			}
		} else if (!in_functions) {
			if (IsAnnotationOpcode(op)) {
				last_annot_end = idx + wc;
			} else if (IsTypeConstOrVarOpcode(op) && first_decl_offset == spirv.size()) {
				first_decl_offset = idx;
			}

			if (op == spv::OpExtInstImport && wc >= 3 &&
			    std::strcmp(reinterpret_cast<const char*>(&spirv[idx + 2]), "GLSL.std.450") == 0) {
				scan.glsl_ext_id = spirv[idx + 1];
			} else if (op == spv::OpMemoryModel && scan.memory_model_offset == 0) {
				scan.memory_model_offset = idx;
			} else if (op == spv::OpEntryPoint && wc >= 3) {
				scan.entry_point_offset = idx;
				scan.entry_point_wc     = wc;
				scan.is_mesh            = (spirv[idx + 1] == spv::ExecutionModelMeshEXT);
				scan.main_func_id       = spirv[idx + 2];
			} else if (op == spv::OpExecutionMode && wc >= 4 &&
			           spirv[idx + 2] == spv::ExecutionModeOutputVertices) {
				scan.mesh_max_vertices = spirv[idx + 3];
			} else if (op == spv::OpDecorate && wc >= 4 &&
			           spirv[idx + 2] == spv::DecorationLocation) {
				temp_loc[spirv[idx + 1]] = spirv[idx + 3];
			} else if (op == spv::OpTypeInt && wc >= 4 && spirv[idx + 2] == 32u &&
			           spirv[idx + 3] == 0u) {
				scan.u32_type_id = spirv[idx + 1];
			} else if (op == spv::OpTypeFloat && wc >= 3 && spirv[idx + 2] == 32u) {
				scan.f32_type_id = spirv[idx + 1];
			} else if (op == spv::OpTypeVector && wc >= 4 && scan.u32_type_id != 0 &&
			           spirv[idx + 2] == scan.u32_type_id && spirv[idx + 3] == 4u) {
				scan.u32v4_type_id = spirv[idx + 1];
			} else if (op == spv::OpTypeVector && wc >= 4 && scan.f32_type_id != 0 &&
			           spirv[idx + 2] == scan.f32_type_id && spirv[idx + 3] == 2u) {
				scan.f32v2_type_id = spirv[idx + 1];
			} else if (op == spv::OpTypeVector && wc >= 4 && scan.f32_type_id != 0 &&
			           spirv[idx + 2] == scan.f32_type_id && spirv[idx + 3] == 4u) {
				scan.f32v4_type_id = spirv[idx + 1];
			} else if (op == spv::OpTypePointer && wc >= 4 &&
			           spirv[idx + 2] == spv::StorageClassOutput) {
				scan.ptr_types[spirv[idx + 1]] = spirv[idx + 3];
				if (scan.f32v4_type_id != 0 && spirv[idx + 3] == scan.f32v4_type_id) {
					scan.ptr_out_f32v4_id = spirv[idx + 1];
				}
			} else if (op == spv::OpConstantNull && wc >= 3 &&
			           scan.f32v4_type_id != 0 && spirv[idx + 1] == scan.f32v4_type_id) {
				scan.null_f32v4_id = spirv[idx + 2];
			} else if (op == spv::OpVariable && wc >= 4) {
				const uint32_t ptr_type = spirv[idx + 1];
				const uint32_t var_id   = spirv[idx + 2];
				const uint32_t storage  = spirv[idx + 3];
				if (storage == spv::StorageClassInput) {
					scan.input_vars.insert(var_id);
				} else if (storage == spv::StorageClassOutput) {
					scan.output_var_ptr_type[var_id] = ptr_type;
				}
			}
		}
		idx += wc;
	}

	scan.var_location          = std::move(temp_loc);
	scan.first_function_offset = first_func_offset;
	scan.annotation_insert_off =
	    last_annot_end != 0 ? last_annot_end : std::min(first_decl_offset, first_func_offset);
	scan.valid = (scan.entry_point_offset != 0 && scan.first_function_offset < spirv.size());
	return scan;
}

void AppendWordInstr(std::vector<uint32_t>& out, uint16_t op,
                     std::initializer_list<uint32_t> ops) {
	const auto wc = static_cast<uint32_t>(1u + ops.size());
	out.push_back((wc << spv::WordCountShift) | op);
	out.insert(out.end(), ops.begin(), ops.end());
}

void AppendGlslStd450Import(std::vector<uint32_t>& out, uint32_t ext_id) {
	std::array<uint32_t, 4> words {};
	std::memcpy(words.data(), "GLSL.std.450", 13u);
	AppendWordInstr(out, spv::OpExtInstImport,
	                {ext_id, words[0], words[1], words[2], words[3]});
}

struct SentinelLocationMasks {
	uint32_t flat_mask   = 0;
	uint32_t f16_lo_mask = 0;
	uint32_t f16_hi_mask = 0;

	[[nodiscard]] uint32_t AnyMask() const noexcept {
		return flat_mask | f16_lo_mask | f16_hi_mask;
	}
};

SentinelLocationMasks CollectSentinelMasks(const SpirvStageIoScan& scan) {
	SentinelLocationMasks masks {};
	for (const uint32_t var_id: scan.input_vars) {
		const auto it = scan.var_location.find(var_id);
		if (it == scan.var_location.end()) {
			continue;
		}
		const uint32_t loc = it->second;
		if (loc >= kFlatAliasLocationBase && loc < kF16LoAliasLocationBase) {
			masks.flat_mask |= 1u << (loc - kFlatAliasLocationBase);
		} else if (loc >= kF16LoAliasLocationBase && loc < kF16HiAliasLocationBase) {
			masks.f16_lo_mask |= 1u << (loc - kF16LoAliasLocationBase);
		} else if (loc >= kF16HiAliasLocationBase && loc < kSentinelEnd) {
			masks.f16_hi_mask |= 1u << (loc - kF16HiAliasLocationBase);
		}
	}
	return masks;
}

} // namespace

uint32_t EffectiveMetalMslMinor(uint32_t major, uint32_t minor) noexcept {
#if defined(__APPLE__) && defined(__clang__)
	if (major == 3 && minor >= 2) {
		if (__builtin_available(macOS 15.0, *)) {
			return minor;
		}
		return 1;
	}
#else
	static_cast<void>(major);
#endif
	return minor;
}

bool PatchMetalSubgroupMemoryBarriers(std::span<const uint32_t> spirv,
                                      std::vector<uint32_t>&    out_spirv) {
	if (spirv.size() < 5 || spirv[0] != kSpirvMagic) {
		return false;
	}
	uint32_t                               u32_type_id            = 0;
	uint32_t                               zero_const_id          = 0;
	size_t                                 first_const_insert_off = 0;
	size_t                                 first_func_offset      = spirv.size();
	std::unordered_map<uint32_t, uint32_t> u32_consts;
	bool                                   needs_rewrite = false;

	for (size_t idx = 5; idx < spirv.size();) {
		const uint32_t word0 = spirv[idx];
		const uint16_t op    = static_cast<uint16_t>(word0 & spv::OpCodeMask);
		const uint16_t wc    = static_cast<uint16_t>(word0 >> spv::WordCountShift);
		if (wc == 0 || idx + wc > spirv.size()) {
			return false;
		}
		if (first_func_offset == spirv.size()) {
			if (op == spv::OpFunction) {
				first_func_offset = idx;
			} else if (op == spv::OpTypeInt && wc >= 4 && spirv[idx + 2] == 32u &&
			           spirv[idx + 3] == 0u) {
				u32_type_id            = spirv[idx + 1];
				first_const_insert_off = idx + wc;
			} else if (u32_type_id != 0) {
				if (op == spv::OpConstant && wc >= 4 && spirv[idx + 1] == u32_type_id) {
					const uint32_t cid = spirv[idx + 2];
					const uint32_t val = spirv[idx + 3];
					u32_consts[cid]    = val;
					if (val == 0u && zero_const_id == 0u) {
						zero_const_id = cid;
					}
				} else if (op == spv::OpConstantNull && wc >= 3 && spirv[idx + 1] == u32_type_id) {
					const uint32_t cid = spirv[idx + 2];
					u32_consts[cid]    = 0u;
					if (zero_const_id == 0u) {
						zero_const_id = cid;
					}
				}
			}
		} else if (op == spv::OpControlBarrier && wc == 4) {
			const auto it_exe = u32_consts.find(spirv[idx + 1]);
			const auto it_mem = u32_consts.find(spirv[idx + 2]);
			const auto it_sem = u32_consts.find(spirv[idx + 3]);
			if (it_exe != u32_consts.end() && it_mem != u32_consts.end() &&
			    it_sem != u32_consts.end() && it_exe->second >= spv::ScopeSubgroup &&
			    it_mem->second < spv::ScopeSubgroup && it_sem->second != 0u) {
				needs_rewrite = true;
				break;
			}
		}
		idx += wc;
	}
	if (!needs_rewrite || u32_type_id == 0 || first_const_insert_off == 0 ||
	    first_const_insert_off > first_func_offset) {
		return false;
	}

	uint32_t bound       = spirv[3];
	bool     insert_zero = false;
	if (zero_const_id == 0u) {
		zero_const_id = bound++;
		insert_zero   = true;
	}

	out_spirv.clear();
	out_spirv.reserve(spirv.size() + 32u);
	out_spirv.insert(out_spirv.end(), spirv.begin(), spirv.begin() + first_const_insert_off);
	out_spirv[3] = bound;
	if (insert_zero) {
		AppendWordInstr(out_spirv, spv::OpConstant, {u32_type_id, zero_const_id, 0u});
	}
	out_spirv.insert(out_spirv.end(), spirv.begin() + first_const_insert_off,
	                 spirv.begin() + first_func_offset);

	for (size_t idx = first_func_offset; idx < spirv.size();) {
		const uint32_t word0 = spirv[idx];
		const uint16_t op    = static_cast<uint16_t>(word0 & spv::OpCodeMask);
		const uint16_t wc    = static_cast<uint16_t>(word0 >> spv::WordCountShift);
		if (op == spv::OpControlBarrier && wc == 4) {
			const auto it_exe = u32_consts.find(spirv[idx + 1]);
			const auto it_mem = u32_consts.find(spirv[idx + 2]);
			const auto it_sem = u32_consts.find(spirv[idx + 3]);
			if (it_exe != u32_consts.end() && it_mem != u32_consts.end() &&
			    it_sem != u32_consts.end() && it_exe->second >= spv::ScopeSubgroup &&
			    it_mem->second < spv::ScopeSubgroup && it_sem->second != 0u) {
				AppendWordInstr(out_spirv, spv::OpMemoryBarrier,
				                {spirv[idx + 2], spirv[idx + 3]});
				AppendWordInstr(out_spirv, spv::OpControlBarrier,
				                {spirv[idx + 1], spirv[idx + 1], zero_const_id});
				idx += wc;
				continue;
			}
		}
		out_spirv.insert(out_spirv.end(), spirv.begin() + idx, spirv.begin() + idx + wc);
		idx += wc;
	}
	return true;
}

uint32_t CollectMetalFlatAliasLocationMask(std::span<const uint32_t> spirv) {
	const auto scan = ScanSpirvStageIo(spirv);
	return scan.valid ? CollectSentinelMasks(scan).AnyMask() : 0u;
}

bool PatchMetalFlatAliasStageIo(std::span<const uint32_t> producer_spirv,
                                std::span<const uint32_t> pixel_spirv,
                                std::vector<uint32_t>&    out_producer_spirv,
                                std::vector<uint32_t>&    out_pixel_spirv) {
	const auto ps_scan = ScanSpirvStageIo(pixel_spirv);
	if (!ps_scan.valid) {
		return false;
	}
	const auto masks = CollectSentinelMasks(ps_scan);
	if (masks.AnyMask() == 0u) {
		return false;
	}
	const auto prod_scan = ScanSpirvStageIo(producer_spirv);
	if (!prod_scan.valid) {
		return false;
	}

	uint32_t max_stage_loc = 0;
	bool     any_stage_loc = false;
	const auto consider_loc = [&](uint32_t loc) {
		if (loc < kFlatAliasLocationBase) {
			max_stage_loc = any_stage_loc ? std::max(max_stage_loc, loc) : loc;
			any_stage_loc = true;
		}
	};
	for (const uint32_t var_id: ps_scan.input_vars) {
		if (const auto it = ps_scan.var_location.find(var_id); it != ps_scan.var_location.end()) {
			consider_loc(it->second);
		}
	}
	for (const auto& [var_id, ptr_type]: prod_scan.output_var_ptr_type) {
		(void)ptr_type;
		if (const auto it = prod_scan.var_location.find(var_id);
		    it != prod_scan.var_location.end()) {
			consider_loc(it->second);
		}
	}

	std::array<uint32_t, 32> mapped_flat_loc {};
	std::array<uint32_t, 32> mapped_f16_lo_loc {};
	std::array<uint32_t, 32> mapped_f16_hi_loc {};
	mapped_flat_loc.fill(UINT32_MAX);
	mapped_f16_lo_loc.fill(UINT32_MAX);
	mapped_f16_hi_loc.fill(UINT32_MAX);

	uint32_t                     next_loc = any_stage_loc ? (max_stage_loc + 1u) : 0u;
	std::vector<StageIoCopyPlan> copy_plans;
	for (uint32_t bit = 0; bit < 32u; ++bit) {
		if ((masks.flat_mask & (1u << bit)) != 0u) {
			mapped_flat_loc[bit] = next_loc++;
			copy_plans.push_back({bit, StageIoCopyKind::Flat, mapped_flat_loc[bit]});
		}
		if ((masks.f16_lo_mask & (1u << bit)) != 0u) {
			mapped_f16_lo_loc[bit] = next_loc++;
			copy_plans.push_back({bit, StageIoCopyKind::F16Lo, mapped_f16_lo_loc[bit]});
		}
		if ((masks.f16_hi_mask & (1u << bit)) != 0u) {
			mapped_f16_hi_loc[bit] = next_loc++;
			copy_plans.push_back({bit, StageIoCopyKind::F16Hi, mapped_f16_hi_loc[bit]});
		}
	}

	// Patch fragment sentinel locations [64..159] -> concrete stage locations.
	out_pixel_spirv.assign(pixel_spirv.begin(), pixel_spirv.end());
	for (size_t idx = 5; idx < ps_scan.first_function_offset;) {
		const uint32_t wc = out_pixel_spirv[idx] >> spv::WordCountShift;
		const uint16_t op = static_cast<uint16_t>(out_pixel_spirv[idx] & spv::OpCodeMask);
		if (op == spv::OpDecorate && wc >= 4 &&
		    out_pixel_spirv[idx + 2] == spv::DecorationLocation &&
		    ps_scan.input_vars.contains(out_pixel_spirv[idx + 1])) {
			const uint32_t loc = out_pixel_spirv[idx + 3];
			if (loc >= kFlatAliasLocationBase && loc < kF16LoAliasLocationBase) {
				out_pixel_spirv[idx + 3] = mapped_flat_loc[loc - kFlatAliasLocationBase];
			} else if (loc >= kF16LoAliasLocationBase && loc < kF16HiAliasLocationBase) {
				out_pixel_spirv[idx + 3] = mapped_f16_lo_loc[loc - kF16LoAliasLocationBase];
			} else if (loc >= kF16HiAliasLocationBase && loc < kSentinelEnd) {
				out_pixel_spirv[idx + 3] = mapped_f16_hi_loc[loc - kF16HiAliasLocationBase];
			}
		}
		idx += wc;
	}

	// Map producer outputs for each requested guest location.
	const uint32_t           any_mask = masks.AnyMask();
	std::array<uint32_t, 32> orig_out_var {};
	uint32_t                 fallback_mesh_ptr_type = 0;
	for (const auto& [var_id, ptr_type]: prod_scan.output_var_ptr_type) {
		const auto loc_it = prod_scan.var_location.find(var_id);
		if (loc_it == prod_scan.var_location.end() || loc_it->second >= 32u) {
			continue;
		}
		if (prod_scan.is_mesh && fallback_mesh_ptr_type == 0) {
			fallback_mesh_ptr_type = ptr_type;
		}
		if ((any_mask & (1u << loc_it->second)) != 0u) {
			orig_out_var[loc_it->second] = var_id;
		}
	}

	uint32_t                                             next_id = producer_spirv[3];
	uint32_t                                             glsl_ext_id = prod_scan.glsl_ext_id;
	uint32_t                                             u32_id      = prod_scan.u32_type_id;
	uint32_t                                             u32v4_id    = prod_scan.u32v4_type_id;
	uint32_t                                             f32_id      = prod_scan.f32_type_id;
	uint32_t                                             f32v2_id    = prod_scan.f32v2_type_id;
	uint32_t                                             vec4_id     = prod_scan.f32v4_type_id;
	uint32_t                                             ptr_out_vec4_id = prod_scan.ptr_out_f32v4_id;
	uint32_t                                             null_vec4_id    = prod_scan.null_f32v4_id;
	std::vector<uint32_t>                                extra_decls;
	std::vector<StageIoCopyPlan>                         added_plans;
	std::vector<uint32_t>                                unexported_vs_vars;
	std::unordered_map<uint32_t, std::vector<StageIoCopyRef>> orig_to_copies;

	const auto ensure_f32v4_storage_types = [&]() {
		if (f32_id == 0) {
			f32_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeFloat, {f32_id, 32u});
		}
		if (vec4_id == 0) {
			vec4_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeVector, {vec4_id, f32_id, 4u});
		}
		if (ptr_out_vec4_id == 0) {
			ptr_out_vec4_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypePointer,
			                {ptr_out_vec4_id, spv::StorageClassOutput, vec4_id});
		}
		if (null_vec4_id == 0) {
			null_vec4_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpConstantNull, {vec4_id, null_vec4_id});
		}
	};

	bool need_unpack_types = false;
	for (auto& plan: copy_plans) {
		if (orig_out_var[plan.orig_loc] != 0) {
			plan.out_var_id = next_id++;
			plan.ptr_type   = prod_scan.output_var_ptr_type.at(orig_out_var[plan.orig_loc]);
			orig_to_copies[orig_out_var[plan.orig_loc]].push_back({plan.out_var_id, plan.kind});
			added_plans.push_back(plan);
			if (plan.kind != StageIoCopyKind::Flat) {
				need_unpack_types = true;
			}
		} else if (!prod_scan.is_mesh) {
			ensure_f32v4_storage_types();
			plan.out_var_id = next_id++;
			plan.ptr_type   = ptr_out_vec4_id;
			added_plans.push_back(plan);
			unexported_vs_vars.push_back(plan.out_var_id);
		} else if (fallback_mesh_ptr_type != 0) {
			plan.out_var_id = next_id++;
			plan.ptr_type   = fallback_mesh_ptr_type;
			added_plans.push_back(plan);
		}
	}

	bool need_glsl_import = false;
	if (need_unpack_types) {
		if (glsl_ext_id == 0) {
			glsl_ext_id      = next_id++;
			need_glsl_import = true;
		}
		if (u32_id == 0) {
			u32_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeInt, {u32_id, 32u, 0u});
		}
		if (u32v4_id == 0) {
			u32v4_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeVector, {u32v4_id, u32_id, 4u});
		}
		if (f32_id == 0) {
			f32_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeFloat, {f32_id, 32u});
		}
		if (f32v2_id == 0) {
			f32v2_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeVector, {f32v2_id, f32_id, 2u});
		}
		if (vec4_id == 0) {
			vec4_id = next_id++;
			AppendWordInstr(extra_decls, spv::OpTypeVector, {vec4_id, f32_id, 4u});
		}
	}

	out_producer_spirv.clear();
	out_producer_spirv.reserve(producer_spirv.size() + added_plans.size() * 16u + 96u);
	out_producer_spirv.insert(out_producer_spirv.end(), producer_spirv.begin(),
	                          producer_spirv.begin() + 5);

	std::unordered_map<uint32_t, std::vector<StageIoCopyRef>> alias_ptr;
	bool inserted_ext_import  = !need_glsl_import;
	bool inserted_annotations = false;
	bool inserted_decls       = false;
	bool in_main_func         = false;
	bool in_main_entry_block  = false;
	bool emitted_vs_inits     = false;

	const auto maybe_insert_globals = [&](size_t idx) {
		if (!inserted_ext_import && idx == prod_scan.memory_model_offset) {
			AppendGlslStd450Import(out_producer_spirv, glsl_ext_id);
			inserted_ext_import = true;
		}
		if (!inserted_annotations && idx == prod_scan.annotation_insert_off) {
			for (const auto& plan: added_plans) {
				AppendWordInstr(out_producer_spirv, spv::OpDecorate,
				                {plan.out_var_id, spv::DecorationLocation, plan.mapped_loc});
			}
			inserted_annotations = true;
		}
		if (!inserted_decls && idx == prod_scan.first_function_offset) {
			out_producer_spirv.insert(out_producer_spirv.end(), extra_decls.begin(),
			                          extra_decls.end());
			for (const auto& plan: added_plans) {
				AppendWordInstr(out_producer_spirv, spv::OpVariable,
				                {plan.ptr_type, plan.out_var_id, spv::StorageClassOutput});
			}
			inserted_decls = true;
		}
	};

	for (size_t idx = 5; idx < producer_spirv.size();) {
		maybe_insert_globals(idx);

		const uint32_t w0 = producer_spirv[idx];
		const uint32_t wc = w0 >> spv::WordCountShift;
		const uint16_t op = static_cast<uint16_t>(w0 & spv::OpCodeMask);

		if (in_main_entry_block && !emitted_vs_inits && op != spv::OpVariable &&
		    op != spv::OpLine && op != spv::OpNoLine) {
			for (const uint32_t flat_id: unexported_vs_vars) {
				AppendWordInstr(out_producer_spirv, spv::OpStore, {flat_id, null_vec4_id});
			}
			emitted_vs_inits = true;
		}

		if (idx == prod_scan.entry_point_offset) {
			const uint32_t new_wc = wc + static_cast<uint32_t>(added_plans.size());
			out_producer_spirv.push_back((new_wc << spv::WordCountShift) | op);
			out_producer_spirv.insert(out_producer_spirv.end(),
			                          producer_spirv.begin() + idx + 1,
			                          producer_spirv.begin() + idx + wc);
			for (const auto& plan: added_plans) {
				out_producer_spirv.push_back(plan.out_var_id);
			}
			idx += wc;
			continue;
		}

		out_producer_spirv.insert(out_producer_spirv.end(), producer_spirv.begin() + idx,
		                          producer_spirv.begin() + idx + wc);

		if (op == spv::OpFunction && wc >= 3) {
			in_main_func        = (producer_spirv[idx + 2] == prod_scan.main_func_id);
			in_main_entry_block = false;
		} else if (op == spv::OpFunctionEnd) {
			in_main_func        = false;
			in_main_entry_block = false;
		} else if (op == spv::OpLabel) {
			in_main_entry_block = in_main_func && !emitted_vs_inits;
		} else if (idx >= prod_scan.first_function_offset) {
			if (op == spv::OpAccessChain && wc >= 4) {
				const uint32_t res_ptr_type = producer_spirv[idx + 1];
				const uint32_t res_id       = producer_spirv[idx + 2];
				const uint32_t base_ptr     = producer_spirv[idx + 3];
				const auto*    copies =
				    orig_to_copies.contains(base_ptr)
				        ? &orig_to_copies[base_ptr]
				        : (alias_ptr.contains(base_ptr) ? &alias_ptr[base_ptr] : nullptr);
				if (copies != nullptr) {
					auto& derived = alias_ptr[res_id];
					derived.reserve(copies->size());
					for (const auto& copy: *copies) {
						const uint32_t derived_res = next_id++;
						derived.push_back({derived_res, copy.kind});
						out_producer_spirv.push_back(w0);
						out_producer_spirv.push_back(res_ptr_type);
						out_producer_spirv.push_back(derived_res);
						out_producer_spirv.push_back(copy.var_id);
						out_producer_spirv.insert(out_producer_spirv.end(),
						                          producer_spirv.begin() + idx + 4,
						                          producer_spirv.begin() + idx + wc);
					}
				}
			} else if (op == spv::OpStore && wc >= 3) {
				const uint32_t ptr_id = producer_spirv[idx + 1];
				const uint32_t val_id = producer_spirv[idx + 2];
				const auto*    copies =
				    orig_to_copies.contains(ptr_id)
				        ? &orig_to_copies[ptr_id]
				        : (alias_ptr.contains(ptr_id) ? &alias_ptr[ptr_id] : nullptr);
				if (copies != nullptr) {
					bool has_f16_lo = false;
					bool has_f16_hi = false;
					for (const auto& copy: *copies) {
						has_f16_lo |= (copy.kind == StageIoCopyKind::F16Lo);
						has_f16_hi |= (copy.kind == StageIoCopyKind::F16Hi);
					}
					uint32_t lo_vec_id = 0;
					uint32_t hi_vec_id = 0;
					if (has_f16_lo || has_f16_hi) {
						const uint32_t u32v4 = next_id++;
						AppendWordInstr(out_producer_spirv, spv::OpBitcast,
						                {u32v4_id, u32v4, val_id});
						std::array<uint32_t, 4> lo_lanes {};
						std::array<uint32_t, 4> hi_lanes {};
						for (uint32_t c = 0; c < 4u; ++c) {
							const uint32_t uc = next_id++;
							AppendWordInstr(out_producer_spirv, spv::OpCompositeExtract,
							                {u32_id, uc, u32v4, c});
							const uint32_t pair = next_id++;
							AppendWordInstr(out_producer_spirv, spv::OpExtInst,
							                {f32v2_id, pair, glsl_ext_id,
							                 GLSLstd450UnpackHalf2x16, uc});
							if (has_f16_lo) {
								lo_lanes[c] = next_id++;
								AppendWordInstr(out_producer_spirv, spv::OpCompositeExtract,
								                {f32_id, lo_lanes[c], pair, 0u});
							}
							if (has_f16_hi) {
								hi_lanes[c] = next_id++;
								AppendWordInstr(out_producer_spirv, spv::OpCompositeExtract,
								                {f32_id, hi_lanes[c], pair, 1u});
							}
						}
						if (has_f16_lo) {
							lo_vec_id = next_id++;
							AppendWordInstr(out_producer_spirv, spv::OpCompositeConstruct,
							                {vec4_id, lo_vec_id, lo_lanes[0], lo_lanes[1],
							                 lo_lanes[2], lo_lanes[3]});
						}
						if (has_f16_hi) {
							hi_vec_id = next_id++;
							AppendWordInstr(out_producer_spirv, spv::OpCompositeConstruct,
							                {vec4_id, hi_vec_id, hi_lanes[0], hi_lanes[1],
							                 hi_lanes[2], hi_lanes[3]});
						}
					}
					for (const auto& copy: *copies) {
						const uint32_t store_val =
						    copy.kind == StageIoCopyKind::F16Lo
						        ? lo_vec_id
						        : (copy.kind == StageIoCopyKind::F16Hi ? hi_vec_id : val_id);
						out_producer_spirv.push_back(w0);
						out_producer_spirv.push_back(copy.var_id);
						out_producer_spirv.push_back(store_val);
						out_producer_spirv.insert(out_producer_spirv.end(),
						                          producer_spirv.begin() + idx + 3,
						                          producer_spirv.begin() + idx + wc);
					}
				}
			}
		}
		idx += wc;
	}
	maybe_insert_globals(producer_spirv.size());
	out_producer_spirv[3] = next_id;
	return true;
}

void StripNonMipmappedMslTextureWidthLodArgs(const spirv_cross::CompilerMSL& compiler,
                                             std::string&                    msl_source) {
	if (msl_source.find(".get_width(") == std::string::npos) {
		return;
	}
	const auto is_ident_start = [](char c) noexcept {
		const unsigned char uc = static_cast<unsigned char>(c);
		return std::isalpha(uc) != 0 || uc == '_';
	};
	const auto is_ident_char = [](char c) noexcept {
		const unsigned char uc = static_cast<unsigned char>(c);
		return std::isalnum(uc) != 0 || uc == '_';
	};

	std::unordered_set<std::string> non_mip_names;
	const auto                      resources = compiler.get_shader_resources();
	const auto collect_group = [&](const spirv_cross::SmallVector<spirv_cross::Resource>& group) {
		for (const auto& res: group) {
			const auto& type = compiler.get_type(res.base_type_id);
			if (type.image.dim == spv::Dim1D || type.image.dim == spv::DimBuffer) {
				if (!res.name.empty()) {
					non_mip_names.insert(res.name);
				}
				const auto name = compiler.get_name(res.id);
				if (!name.empty()) {
					non_mip_names.insert(name);
				}
			}
		}
	};
	collect_group(resources.separate_images);
	collect_group(resources.sampled_images);
	collect_group(resources.storage_images);

	// Also inspect MSL declarations (struct members & helper params) so aliases are caught cleanly.
	for (const std::string_view prefix: {"texture1d<", "texture1d_array<", "texture_buffer<"}) {
		size_t pos = 0;
		while ((pos = msl_source.find(prefix, pos)) != std::string::npos) {
			if (pos > 0 && is_ident_char(msl_source[pos - 1])) {
				pos += prefix.size();
				continue;
			}
			size_t i     = pos + prefix.size();
			int    angle = 1;
			while (i < msl_source.size() && angle > 0) {
				if (msl_source[i] == '<') {
					++angle;
				} else if (msl_source[i] == '>') {
					--angle;
				}
				++i;
			}
			if (angle != 0) {
				pos += prefix.size();
				continue;
			}
			while (i < msl_source.size() &&
			       std::isspace(static_cast<unsigned char>(msl_source[i])) != 0) {
				++i;
			}
			// Handle array<texture1d<...>, N>[&] name wrappers.
			if (i < msl_source.size() && msl_source[i] == ',') {
				while (i < msl_source.size() && msl_source[i] != '>') {
					++i;
				}
				if (i < msl_source.size() && msl_source[i] == '>') {
					++i;
				}
			}
			while (i < msl_source.size() &&
			       (std::isspace(static_cast<unsigned char>(msl_source[i])) != 0 ||
			        msl_source[i] == '&' || msl_source[i] == '*')) {
				++i;
			}
			if (i < msl_source.size() && is_ident_start(msl_source[i])) {
				const size_t start = i;
				while (i < msl_source.size() && is_ident_char(msl_source[i])) {
					++i;
				}
				non_mip_names.emplace(msl_source.substr(start, i - start));
			}
			pos = i;
		}
	}
	if (non_mip_names.empty()) {
		return;
	}

	constexpr std::string_view kMethod = ".get_width(";
	size_t                     search  = 0;
	while ((search = msl_source.find(kMethod, search)) != std::string::npos) {
		size_t base_end = search;
		while (base_end > 0) {
			size_t p = base_end;
			while (p > 0 && std::isspace(static_cast<unsigned char>(msl_source[p - 1])) != 0) {
				--p;
			}
			if (p > 0 && msl_source[p - 1] == ']') {
				int bracket = 1;
				--p;
				while (p > 0 && bracket > 0) {
					--p;
					if (msl_source[p] == ']') {
						++bracket;
					} else if (msl_source[p] == '[') {
						--bracket;
					}
				}
				if (bracket != 0) {
					break;
				}
				base_end = p;
				continue;
			}
			base_end = p;
			break;
		}
		size_t ident_start = base_end;
		while (ident_start > 0 && is_ident_char(msl_source[ident_start - 1])) {
			--ident_start;
		}
		bool matches = false;
		if (ident_start < base_end && is_ident_start(msl_source[ident_start])) {
			matches = non_mip_names.contains(msl_source.substr(ident_start, base_end - ident_start));
		}
		if (!matches) {
			search += kMethod.size();
			continue;
		}
		const size_t arg_start = search + kMethod.size();
		size_t       i         = arg_start;
		int          paren     = 1;
		while (i < msl_source.size() && paren > 0) {
			if (msl_source[i] == '(') {
				++paren;
			} else if (msl_source[i] == ')') {
				--paren;
			}
			if (paren > 0) {
				++i;
			}
		}
		if (paren == 0 && i > arg_start) {
			bool has_non_ws = false;
			for (size_t k = arg_start; k < i; ++k) {
				if (std::isspace(static_cast<unsigned char>(msl_source[k])) == 0) {
					has_non_ws = true;
					break;
				}
			}
			if (has_non_ws) {
				msl_source.erase(arg_start, i - arg_start);
			}
		}
		search = arg_start + 1;
	}
}

} // namespace Libs::Graphics
