#include "graphics/metal/metalShaderAbi.h"
#include "graphics/metal/metalShaderTranslator.h"

#include <spirv_msl.hpp>

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

namespace Libs::Graphics {

namespace {

[[nodiscard]] MetalShaderStage ToMetalStage(spv::ExecutionModel model) {
	switch (model) {
		case spv::ExecutionModelVertex: return MetalShaderStage::Vertex;
		case spv::ExecutionModelFragment: return MetalShaderStage::Fragment;
		case spv::ExecutionModelGLCompute: return MetalShaderStage::Compute;
		case spv::ExecutionModelMeshEXT:
		case spv::ExecutionModelMeshNV: return MetalShaderStage::Mesh;
		case spv::ExecutionModelTaskEXT:
		case spv::ExecutionModelTaskNV: return MetalShaderStage::Task;
		default: return MetalShaderStage::Unknown;
	}
}

[[nodiscard]] uint32_t ComputeArrayElementCount(const spirv_cross::CompilerMSL& compiler,
                                                const spirv_cross::SPIRType&    type) {
	uint32_t count = 1;
	for (uint32_t i = 0; i < static_cast<uint32_t>(type.array.size()); ++i) {
		if (type.array_size_literal[i]) {
			const uint32_t dim = type.array[i];
			if (dim == 0) {
				// Runtime-sized array: leave minimum 1 unless explicitly sized.
				continue;
			}
			count *= dim;
		} else {
			const uint32_t dim = compiler.get_constant(type.array[i]).scalar();
			if (dim > 0) {
				count *= dim;
			}
		}
	}
	return std::max(1u, count);
}

struct CollectedBindingInfo {
	MetalBindingKind kind        = MetalBindingKind::StorageBuffer;
	uint32_t         desc_set    = 0;
	uint32_t         binding     = 0;
	uint32_t         count       = 1;
	bool             is_writable = false;
	std::string      name;
	std::vector<uint32_t> var_ids;
};

} // namespace

MetalAbiTranslatedShader TranslateSpirvToMslWithAbi(std::span<const uint32_t> spirv,
                                                    const MetalAbiOptions&    options) {
	MetalAbiTranslatedShader out;
	out.vertex_buffer_base_slot = options.vertex_buffer_base_slot;
	out.msl_major               = options.msl_major;
	out.msl_minor               = EffectiveMetalMslMinor(options.msl_major, options.msl_minor);
	if (spirv.empty()) {
		out.error = "empty SPIR-V input";
		return out;
	}

	std::vector<uint32_t> patched_spirv;
	const bool use_msl32 =
	    out.msl_major > 3 || (out.msl_major == 3 && out.msl_minor >= 2);
	const std::span<const uint32_t> effective_spirv =
	    (use_msl32 && PatchMetalSubgroupMemoryBarriers(spirv, patched_spirv))
	        ? std::span<const uint32_t>(patched_spirv)
	        : spirv;

	spirv_cross::CompilerMSL compiler(effective_spirv.data(), effective_spirv.size());
	const auto entries = compiler.get_entry_points_and_stages();
	if (entries.empty()) {
		out.error = "SPIR-V module has no entry points";
		return out;
	}

	const auto& entry = entries.front();
	compiler.set_entry_point(entry.name, entry.execution_model);
	out.entry_point = entry.name;
	out.stage       = ToMetalStage(entry.execution_model);

	spirv_cross::CompilerMSL::Options msl_opts;
	msl_opts.platform = spirv_cross::CompilerMSL::Options::macOS;
	msl_opts.set_msl_version(out.msl_major, out.msl_minor);
	msl_opts.enable_point_size_builtin            = true;
	msl_opts.disable_rasterization                = false;
	msl_opts.texture_buffer_native                = true;
	msl_opts.argument_buffers                     = options.use_argument_buffers;
	msl_opts.argument_buffers_tier =
	    spirv_cross::CompilerMSL::Options::ArgumentBuffersTier::Tier2;
	msl_opts.force_active_argument_buffer_resources =
	    options.force_active_argument_buffer_resources;
	msl_opts.pad_argument_buffer_resources        = false;
	// Keep internal helper slots out of vertex buffer & ABI slots 0..19.
	msl_opts.dynamic_offsets_buffer_index     = 23;
	msl_opts.view_mask_buffer_index           = 24;
	msl_opts.buffer_size_buffer_index         = 25;
	msl_opts.shader_tess_factor_buffer_index  = 26;
	msl_opts.shader_patch_output_buffer_index = 27;
	msl_opts.shader_output_buffer_index       = 28;
	msl_opts.indirect_params_buffer_index     = 29;
	msl_opts.swizzle_buffer_index             = 30;
	compiler.set_msl_options(msl_opts);

	if (options.fixup_clipspace || options.flip_vert_y) {
		spirv_cross::CompilerGLSL::Options common_opts = compiler.get_common_options();
		common_opts.vertex.fixup_clipspace             = options.fixup_clipspace;
		common_opts.vertex.flip_vert_y                 = options.flip_vert_y;
		compiler.set_common_options(common_opts);
	}

	const auto& ir_entry = compiler.get_entry_point(entry.name, entry.execution_model);
	out.workgroup_size[0] = std::max(1u, ir_entry.workgroup_size.x);
	out.workgroup_size[1] = std::max(1u, ir_entry.workgroup_size.y);
	out.workgroup_size[2] = std::max(1u, ir_entry.workgroup_size.z);

	const auto spec_constants = compiler.get_specialization_constants();
	out.spec_constants.reserve(spec_constants.size());
	for (const auto& sc: spec_constants) {
		const auto& constant = compiler.get_constant(sc.id);
		const auto& type     = compiler.get_type(constant.constant_type);
		out.spec_constants.push_back(MetalSpecConstant {
		    .constant_id = sc.constant_id,
		    .default_u32 = constant.scalar(),
		    .is_bool     = (type.basetype == spirv_cross::SPIRType::Boolean),
		});
	}

	const auto resources = compiler.get_shader_resources();
	out.uses_push_constants = !resources.push_constant_buffers.empty();

	// Collect unique (desc_set, binding) pairs across all resource categories so aliased variables
	// (e.g., buffers_u8/u16/u32/u64 or download_buffer/download_buffer32) map deterministically
	// to a single shared MSL slot/ID.
	std::map<std::pair<uint32_t, uint32_t>, CollectedBindingInfo> collected;
	std::set<uint32_t>                                            used_sets;

	const auto add_group = [&](const spirv_cross::SmallVector<spirv_cross::Resource>& group,
	                           MetalBindingKind kind, bool writable_default) {
		for (const auto& res: group) {
			const uint32_t set = compiler.get_decoration(res.id, spv::DecorationDescriptorSet);
			const uint32_t bnd = compiler.get_decoration(res.id, spv::DecorationBinding);
			used_sets.insert(set);
			const auto&    type  = compiler.get_type(res.type_id);
			const uint32_t count = ComputeArrayElementCount(compiler, type);
			const bool     non_writable =
			    compiler.has_decoration(res.id, spv::DecorationNonWritable);

			auto [it, inserted] = collected.try_emplace({set, bnd});
			if (inserted) {
				it->second.kind        = kind;
				it->second.desc_set    = set;
				it->second.binding     = bnd;
				it->second.count       = count;
				it->second.is_writable = writable_default && !non_writable;
				it->second.name        = !res.name.empty() ? res.name : compiler.get_name(res.id);
			} else {
				it->second.count = std::max(it->second.count, count);
				it->second.is_writable =
				    it->second.is_writable || (writable_default && !non_writable);
			}
			it->second.var_ids.push_back(res.id);
		}
	};

	add_group(resources.uniform_buffers, MetalBindingKind::UniformBuffer, false);
	add_group(resources.storage_buffers, MetalBindingKind::StorageBuffer, true);
	add_group(resources.storage_images, MetalBindingKind::StorageImage, true);
	add_group(resources.sampled_images, MetalBindingKind::SampledImage, false);
	add_group(resources.separate_images, MetalBindingKind::SeparateImage, false);
	add_group(resources.separate_samplers, MetalBindingKind::SeparateSampler, false);

	if (out.uses_push_constants) {
		spirv_cross::MSLResourceBinding push_rb;
		push_rb.stage      = entry.execution_model;
		push_rb.desc_set   = spirv_cross::kPushConstDescSet;
		push_rb.binding    = spirv_cross::kPushConstBinding;
		push_rb.count      = 1;
		push_rb.msl_buffer = options.push_constant_slot;
		compiler.add_msl_resource_binding(push_rb);
		out.push_constant_slot = options.push_constant_slot;
	}

	std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>> assigned_slots;
	std::map<uint32_t, uint32_t>                                           size_arg_id_by_set;

	if (options.use_argument_buffers && !collected.empty()) {
		out.uses_argument_buffer = true;
		out.argument_buffer_slot = options.argument_buffer_slot;

		for (uint32_t set: used_sets) {
			compiler.set_argument_buffer_device_address_space(set, true);
			spirv_cross::MSLResourceBinding arg_rb;
			arg_rb.stage      = entry.execution_model;
			arg_rb.desc_set   = set;
			arg_rb.binding    = spirv_cross::kArgumentBufferBinding;
			arg_rb.count      = 1;
			arg_rb.msl_buffer = options.argument_buffer_slot + set;
			compiler.add_msl_resource_binding(arg_rb);
		}

		std::map<uint32_t, uint32_t> next_arg_id_by_set;
		for (const auto& [key, info]: collected) {
			uint32_t&                        next_id = next_arg_id_by_set[info.desc_set];
			const uint32_t                   base_id = next_id;
			spirv_cross::MSLResourceBinding rb;
			rb.stage       = entry.execution_model;
			rb.desc_set    = info.desc_set;
			rb.binding     = info.binding;
			rb.count       = info.count;
			rb.msl_buffer  = base_id;
			rb.msl_texture = base_id;
			rb.msl_sampler = (info.kind == MetalBindingKind::SampledImage) ? (base_id + info.count)
			                                                              : base_id;
			next_id += (info.kind == MetalBindingKind::SampledImage) ? (info.count * 2u)
			                                                         : info.count;
			compiler.add_msl_resource_binding(rb);
			assigned_slots[key] = {rb.msl_texture, rb.msl_sampler};
		}
		for (uint32_t set: used_sets) {
			const uint32_t size_id = next_arg_id_by_set[set]++;
			spirv_cross::MSLResourceBinding size_rb;
			size_rb.stage      = entry.execution_model;
			size_rb.desc_set   = set;
			size_rb.binding    = spirv_cross::kBufferSizeBufferBinding;
			size_rb.count      = 1;
			size_rb.msl_buffer = size_id;
			compiler.add_msl_resource_binding(size_rb);
			size_arg_id_by_set[set] = size_id;
		}
	} else {
		uint32_t disc_buffer  = out.uses_push_constants ? (options.push_constant_slot + 1u) : 0u;
		uint32_t disc_texture = 0u;
		uint32_t disc_sampler = 0u;
		// Reserve 0..(push_constant_slot) cleanly if push constants exist, or allocate above vertex buffers if VS.
		if (out.stage == MetalShaderStage::Vertex) {
			disc_buffer = std::max(disc_buffer, options.vertex_buffer_base_slot + 16u);
		}
		for (const auto& [key, info]: collected) {
			spirv_cross::MSLResourceBinding rb;
			rb.stage    = entry.execution_model;
			rb.desc_set = info.desc_set;
			rb.binding  = info.binding;
			rb.count    = info.count;
			switch (info.kind) {
				case MetalBindingKind::UniformBuffer:
				case MetalBindingKind::StorageBuffer:
					rb.msl_buffer = disc_buffer;
					disc_buffer += info.count;
					assigned_slots[key] = {rb.msl_buffer, 0};
					break;
				case MetalBindingKind::StorageImage:
				case MetalBindingKind::SeparateImage:
					rb.msl_texture = disc_texture;
					disc_texture += info.count;
					assigned_slots[key] = {rb.msl_texture, 0};
					break;
				case MetalBindingKind::SeparateSampler:
					rb.msl_sampler = disc_sampler;
					disc_sampler += info.count;
					assigned_slots[key] = {rb.msl_sampler, rb.msl_sampler};
					break;
				case MetalBindingKind::SampledImage:
					rb.msl_texture = disc_texture;
					rb.msl_sampler = disc_sampler;
					disc_texture += info.count;
					disc_sampler += info.count;
					assigned_slots[key] = {rb.msl_texture, rb.msl_sampler};
					break;
				case MetalBindingKind::PushConstant: break;
			}
			compiler.add_msl_resource_binding(rb);
		}
	}

	out.msl_source = compiler.compile();
	StripNonMipmappedMslTextureWidthLodArgs(compiler, out.msl_source);
	if (out.msl_source.empty()) {
		out.error = "SPIRV-Cross produced empty MSL output";
		return out;
	}
	out.entry_point = compiler.get_cleansed_entry_point_name(entry.name, entry.execution_model);

	// Detect PhysicalStorageBuffer addressing from SPIR-V capabilities / compiled source.
	const auto& caps = compiler.get_declared_capabilities();
	out.uses_physical_storage_buffer =
	    std::find(caps.begin(), caps.end(), spv::CapabilityPhysicalStorageBufferAddresses) !=
	    caps.end();
	if (const auto it = size_arg_id_by_set.find(0); it != size_arg_id_by_set.end()) {
		if (compiler.is_msl_resource_binding_used(entry.execution_model, 0,
		                                         spirv_cross::kBufferSizeBufferBinding)) {
			out.uses_buffer_size_buffer = true;
			out.buffer_size_arg_id      = it->second;
			out.buffer_size_count       = it->second;
		}
	}

	out.bindings.reserve(collected.size());
	for (const auto& [key, info]: collected) {
		const auto slots = assigned_slots[key];
		bool       used  = compiler.is_msl_resource_binding_used(entry.execution_model,
		                                                         info.desc_set, info.binding);
		MetalAbiBinding entry_out;
		entry_out.kind              = info.kind;
		entry_out.descriptor_set    = info.desc_set;
		entry_out.binding           = info.binding;
		entry_out.msl_index         = slots.first;
		entry_out.msl_sampler_index = slots.second;
		entry_out.count             = info.count;
		entry_out.is_writable       = info.is_writable;
		entry_out.is_used           = used;
		entry_out.name              = info.name;
		out.bindings.push_back(std::move(entry_out));
	}

	out.ok = true;
	return out;
}

} // namespace Libs::Graphics
