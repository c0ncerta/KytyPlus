#include "graphics/metal/metalRuntime.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <libkern/OSByteOrder.h>
#include <mach-o/fat.h>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics {

namespace {

bool TraceCommandErrors() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_METAL_TRACE_ERRORS");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

struct PendingCommitEntry {
	uint64_t                                seq            = 0;
	void*                                   cmd            = nullptr;
	void*                                   signal_event   = nullptr;
	uint64_t                                signal_tick    = 0;
	std::vector<std::pair<void*, uint64_t>> waits;
	uint32_t                                debug_op_total = 0;
	std::array<MetalDebugCommandOp, 64>     debug_ops {};
};

struct PendingCommitRegistry {
	std::mutex                      mutex;
	uint64_t                        next_seq = 1;
	std::vector<PendingCommitEntry> entries;
};

PendingCommitRegistry& PendingCommits() {
	static PendingCommitRegistry reg;
	return reg;
}

void SetError(std::string* out_error, const std::string& msg) {
	if (out_error != nullptr) {
		*out_error = msg;
	}
}

void ReleaseRetained(void*& handle) noexcept {
	if (handle != nullptr) {
		CFBridgingRelease(handle);
		handle = nullptr;
	}
}

MTLSamplerAddressMode ToAddressMode(uint32_t v) {
	switch (v) {
		case 0: return MTLSamplerAddressModeClampToEdge;
		case 2: return MTLSamplerAddressModeRepeat;
		case 3: return MTLSamplerAddressModeMirrorRepeat;
		case 4: return MTLSamplerAddressModeClampToZero;
		case 5: return MTLSamplerAddressModeClampToBorderColor;
		default: return MTLSamplerAddressModeClampToEdge;
	}
}

MTLCompareFunction ToCompareFunc(uint32_t v) {
	switch (v) {
		case 0: return MTLCompareFunctionNever;
		case 1: return MTLCompareFunctionLess;
		case 2: return MTLCompareFunctionEqual;
		case 3: return MTLCompareFunctionLessEqual;
		case 4: return MTLCompareFunctionGreater;
		case 5: return MTLCompareFunctionNotEqual;
		case 6: return MTLCompareFunctionGreaterEqual;
		case 7: return MTLCompareFunctionAlways;
		default: return MTLCompareFunctionNever;
	}
}

struct FillKernelCache {
	std::mutex                              mutex;
	std::unordered_map<void*, id<MTLComputePipelineState>> pipelines;

	id<MTLComputePipelineState> Get(id<MTLDevice> device, std::string* out_error) {
		std::lock_guard lock(mutex);
		auto            key = (__bridge void*)device;
		if (auto it = pipelines.find(key); it != pipelines.end()) {
			return it->second;
		}
		static NSString* const kFillSource =
		    @"#include <metal_stdlib>\n"
		     "using namespace metal;\n"
		     "struct FillArgs {\n"
		     "    uint32_t count;\n"
		     "    uint32_t value;\n"
		     "};\n"
		     "kernel void kyty_fill_u32(device uint32_t* dst [[buffer(0)]],\n"
		     "                          constant FillArgs& args [[buffer(1)]],\n"
		     "                          uint tid [[thread_position_in_grid]]) {\n"
		     "    if (tid < args.count) {\n"
		     "        dst[tid] = args.value;\n"
		     "    }\n"
		     "}\n";
		@autoreleasepool {
			NSError*        err = nil;
			MTLCompileOptions* opts = [MTLCompileOptions new];
			opts.languageVersion    = MTLLanguageVersion3_1;
			id<MTLLibrary> lib = [device newLibraryWithSource:kFillSource options:opts error:&err];
			if (lib == nil) {
				SetError(out_error, err ? err.localizedDescription.UTF8String : "fill library failed");
				return nil;
			}
			id<MTLFunction> fn = [lib newFunctionWithName:@"kyty_fill_u32"];
			if (fn == nil) {
				SetError(out_error, "missing kyty_fill_u32 function");
				return nil;
			}
			id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
			                                                                        error:&err];
			if (pso == nil) {
				SetError(out_error, err ? err.localizedDescription.UTF8String : "fill PSO failed");
				return nil;
			}
			pipelines[key] = pso;
			return pso;
		}
	}
};

FillKernelCache& GetFillKernelCache() {
	static FillKernelCache cache;
	return cache;
}

struct ShaderAirKey {
	uint64_t h1   = 0;
	uint64_t h2   = 0;
	uint64_t size = 0;

	[[nodiscard]] std::string Filename() const {
		char buf[96];
		std::snprintf(buf, sizeof(buf), "%016llx_%016llx_%llu.mtlb",
		              static_cast<unsigned long long>(h1),
		              static_cast<unsigned long long>(h2),
		              static_cast<unsigned long long>(size));
		return std::string(buf);
	}
};

void HashMixBytes(uint64_t& h1, uint64_t& h2, const void* data, size_t len) noexcept {
	const auto* p = static_cast<const unsigned char*>(data);
	for (size_t i = 0; i < len; ++i) {
		const uint64_t b = p[i];
		h1 ^= b;
		h1 *= 1099511628211ull;
		h2 += b + 0x9e3779b97f4a7c15ull;
		h2 ^= (h2 >> 30);
		h2 *= 0xbf58476d1ce4e5b9ull;
	}
	h1 ^= static_cast<uint64_t>(len);
	h1 *= 1099511628211ull;
	h2 ^= static_cast<uint64_t>(len) * 0x94d049bb133111ebull;
}

template <typename T>
void HashMixPod(uint64_t& h1, uint64_t& h2, const T& v) noexcept {
	HashMixBytes(h1, h2, &v, sizeof(v));
}

MTLLanguageVersion ResolveMtlLanguageVersion(const MetalAbiTranslatedShader& shader) noexcept {
	MTLLanguageVersion lang_ver = MTLLanguageVersion3_1;
	if (shader.msl_major > 3 || (shader.msl_major == 3 && shader.msl_minor >= 2)) {
		if (@available(macOS 15.0, *)) {
			lang_ver = MTLLanguageVersion3_2;
		}
	}
	return lang_ver;
}

ShaderAirKey ComputeShaderAirKey(const MetalAbiTranslatedShader& shader,
                                 std::span<const MetalSpecConstantValue> spec_values) {
	ShaderAirKey key {};
	uint64_t     h1 = 14695981039346656037ull;
	uint64_t     h2 = 0x243f6a8885a308d3ull;
	HashMixBytes(h1, h2, shader.msl_source.data(), shader.msl_source.size());
	HashMixBytes(h1, h2, shader.entry_point.data(), shader.entry_point.size());
	const uint64_t lang = static_cast<uint64_t>(ResolveMtlLanguageVersion(shader));
	HashMixPod(h1, h2, lang);

	struct ResolvedSpec {
		uint32_t constant_id = 0;
		uint32_t value_u32   = 0;
		uint8_t  is_bool     = 0;
	};
	std::vector<ResolvedSpec> specs;
	specs.reserve(shader.spec_constants.size() + spec_values.size());
	for (const auto& def: shader.spec_constants) {
		uint32_t val = def.default_u32;
		for (const auto& ov: spec_values) {
			if (ov.constant_id == def.constant_id) {
				val = ov.value_u32;
				break;
			}
		}
		specs.push_back({def.constant_id, val, static_cast<uint8_t>(def.is_bool ? 1 : 0)});
	}
	for (const auto& ov: spec_values) {
		specs.push_back(
		    {ov.constant_id, ov.value_u32, static_cast<uint8_t>(ov.is_bool ? 1 : 0)});
	}
	const uint64_t spec_cnt = specs.size();
	HashMixPod(h1, h2, spec_cnt);
	for (const auto& s: specs) {
		HashMixPod(h1, h2, s.constant_id);
		HashMixPod(h1, h2, s.value_u32);
		HashMixPod(h1, h2, s.is_bool);
	}
	key.h1   = h1;
	key.h2   = h2;
	key.size = shader.msl_source.size();
	return key;
}

std::span<const uint8_t> ExtractMtlbSlice(std::span<const uint8_t> archive_bytes) noexcept {
	if (archive_bytes.size() >= 4 && std::memcmp(archive_bytes.data(), "MTLB", 4) == 0) {
		return archive_bytes;
	}
	if (archive_bytes.size() < sizeof(fat_header)) {
		return {};
	}
	fat_header fh {};
	std::memcpy(&fh, archive_bytes.data(), sizeof(fh));
	const uint32_t magic = OSSwapBigToHostInt32(fh.magic);
	const uint32_t nfat  = OSSwapBigToHostInt32(fh.nfat_arch);
	if (nfat == 0 || nfat > 32u) {
		return {};
	}
	constexpr uint32_t kFatMagicMetal = 0xcbfebabeu;
	if (magic == FAT_MAGIC || magic == kFatMagicMetal) {
		const size_t needed = sizeof(fat_header) + static_cast<size_t>(nfat) * sizeof(fat_arch);
		if (archive_bytes.size() < needed) {
			return {};
		}
		for (uint32_t i = 0; i < nfat; ++i) {
			fat_arch fa {};
			std::memcpy(&fa, archive_bytes.data() + sizeof(fat_header) + i * sizeof(fat_arch),
			            sizeof(fa));
			const uint64_t offset = OSSwapBigToHostInt32(fa.offset);
			const uint64_t size   = OSSwapBigToHostInt32(fa.size);
			if (size >= 4 && offset <= archive_bytes.size() && size <= archive_bytes.size() - offset &&
			    std::memcmp(archive_bytes.data() + offset, "MTLB", 4) == 0) {
				return archive_bytes.subspan(static_cast<size_t>(offset),
				                             static_cast<size_t>(size));
			}
		}
	} else if (magic == FAT_MAGIC_64) {
		const size_t needed = sizeof(fat_header) + static_cast<size_t>(nfat) * sizeof(fat_arch_64);
		if (archive_bytes.size() < needed) {
			return {};
		}
		for (uint32_t i = 0; i < nfat; ++i) {
			fat_arch_64 fa {};
			std::memcpy(&fa, archive_bytes.data() + sizeof(fat_header) + i * sizeof(fat_arch_64),
			            sizeof(fa));
			const uint64_t offset = OSSwapBigToHostInt64(fa.offset);
			const uint64_t size   = OSSwapBigToHostInt64(fa.size);
			if (size >= 4 && offset <= archive_bytes.size() && size <= archive_bytes.size() - offset &&
			    std::memcmp(archive_bytes.data() + offset, "MTLB", 4) == 0) {
				return archive_bytes.subspan(static_cast<size_t>(offset),
				                             static_cast<size_t>(size));
			}
		}
	}
	return {};
}

id<MTLFunction> TryLoadCachedMtlFunction(id<MTLDevice> device, const std::filesystem::path& air_path,
                                         const MetalAbiTranslatedShader& shader) {
	if (device == nil || air_path.empty()) {
		return nil;
	}
	std::error_code ec;
	const auto      fsize = std::filesystem::file_size(air_path, ec);
	if (ec || fsize < 16u || fsize > 128ull * 1024ull * 1024ull) {
		return nil;
	}
	std::ifstream file(air_path, std::ios::binary);
	if (!file.is_open()) {
		return nil;
	}
	std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
	if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize))) {
		return nil;
	}
	dispatch_data_t dd = dispatch_data_create(bytes.data(), bytes.size(),
	                                          DISPATCH_TARGET_QUEUE_DEFAULT,
	                                          DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	if (dd == nullptr) {
		return nil;
	}
	NSError*       err = nil;
	id<MTLLibrary> lib = [device newLibraryWithData:dd error:&err];
	if (lib == nil) {
		std::filesystem::remove(air_path, ec);
		return nil;
	}
	NSString* entry = [[NSString alloc] initWithBytes:shader.entry_point.data()
	                                           length:shader.entry_point.size()
	                                         encoding:NSUTF8StringEncoding];
	id<MTLFunction> fn = [lib newFunctionWithName:entry];
	if (fn != nil && fn.functionConstantsDictionary.count > 0) {
		fn = [lib newFunctionWithName:entry constantValues:[MTLFunctionConstantValues new] error:&err];
	}
	if (fn == nil) {
		std::filesystem::remove(air_path, ec);
		return nil;
	}
	return fn;
}

id<MTLFunction> CompileMtlFunction(id<MTLDevice> device, const MetalAbiTranslatedShader& shader,
                                   std::span<const MetalSpecConstantValue> spec_values,
                                   std::string* out_error,
                                   const std::filesystem::path* air_cache_path = nullptr,
                                   bool* out_air_hit = nullptr,
                                   bool safe_math = false) {
	if (out_air_hit != nullptr) {
		*out_air_hit = false;
	}
	if (device == nil || !shader.ok || shader.msl_source.empty()) {
		SetError(out_error, shader.error.empty() ? "invalid translated Metal shader" : shader.error);
		return nil;
	}
	if (!safe_math && air_cache_path != nullptr && !air_cache_path->empty()) {
		if (id<MTLFunction> cached_fn = TryLoadCachedMtlFunction(device, *air_cache_path, shader)) {
			if (out_air_hit != nullptr) {
				*out_air_hit = true;
			}
			return cached_fn;
		}
	}
	NSString* src = [[NSString alloc] initWithBytes:shader.msl_source.data()
	                                         length:shader.msl_source.size()
	                                       encoding:NSUTF8StringEncoding];
	MTLCompileOptions* opts     = [MTLCompileOptions new];
	opts.languageVersion        = ResolveMtlLanguageVersion(shader);
	if (safe_math) {
		if (@available(macOS 15.0, *)) {
			opts.mathMode                   = MTLMathModeSafe;
			opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
		} else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
		}
	}
	NSError*       err      = nil;
	id<MTLLibrary> lib      = [device newLibraryWithSource:src options:opts error:&err];
	if (lib == nil) {
		SetError(out_error,
		         std::string("Metal shader compile error: ") +
		             (err ? err.localizedDescription.UTF8String : "unknown") +
		             "\n--- MSL ---\n" + shader.msl_source);
		return nil;
	}
	NSString* entry = [[NSString alloc] initWithBytes:shader.entry_point.data()
	                                           length:shader.entry_point.size()
	                                         encoding:NSUTF8StringEncoding];
	id<MTLFunction> fn = nil;
	if (!shader.spec_constants.empty() || !spec_values.empty()) {
		MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
		for (const auto& def: shader.spec_constants) {
			uint32_t val = def.default_u32;
			for (const auto& ov: spec_values) {
				if (ov.constant_id == def.constant_id) {
					val = ov.value_u32;
					break;
				}
			}
			if (def.is_bool) {
				bool b = (val != 0);
				[fcv setConstantValue:&b type:MTLDataTypeBool atIndex:def.constant_id];
			} else {
				[fcv setConstantValue:&val type:MTLDataTypeUInt atIndex:def.constant_id];
			}
		}
		for (const auto& ov: spec_values) {
			if (ov.is_bool) {
				bool b = (ov.value_u32 != 0);
				[fcv setConstantValue:&b type:MTLDataTypeBool atIndex:ov.constant_id];
			} else {
				[fcv setConstantValue:&ov.value_u32 type:MTLDataTypeUInt atIndex:ov.constant_id];
			}
		}
		fn = [lib newFunctionWithName:entry constantValues:fcv error:&err];
	} else {
		fn = [lib newFunctionWithName:entry];
		if (fn != nil && fn.functionConstantsDictionary.count > 0) {
			fn = [lib newFunctionWithName:entry
			               constantValues:[MTLFunctionConstantValues new]
			                        error:&err];
		}
	}
	if (fn == nil) {
		SetError(out_error,
		         err ? err.localizedDescription.UTF8String : "newFunctionWithName failed");
		return nil;
	}
	return fn;
}

bool EncodeArgumentBufferWithFunction(id<MTLFunction> fn, uint32_t arg_buffer_slot,
                                      std::span<const MetalArgumentBufferItem> items,
                                      void* dst_mtl_buffer, uint64_t dst_offset,
                                      uint64_t* out_encoded_length, std::string* out_error) {
	if (fn == nil || dst_mtl_buffer == nullptr) {
		SetError(out_error, "null function or destination buffer");
		return false;
	}
	id<MTLArgumentEncoder> enc = [fn newArgumentEncoderWithBufferIndex:arg_buffer_slot];
	if (enc == nil) {
		SetError(out_error, "newArgumentEncoderWithBufferIndex returned nil");
		return false;
	}
	id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_mtl_buffer;
	if (dst_offset + enc.encodedLength > dst.length) {
		SetError(out_error, "destination argument buffer too small");
		return false;
	}
	[enc setArgumentBuffer:dst offset:static_cast<NSUInteger>(dst_offset)];
	if (dst.contents != nullptr) {
		std::memset(static_cast<uint8_t*>(dst.contents) + dst_offset, 0, enc.encodedLength);
	}
	for (const auto& item: items) {
		if (item.resource == nullptr) {
			continue;
		}
		switch (item.type) {
			case MetalArgumentBufferItem::Type::Buffer:
				[enc setBuffer:(__bridge id<MTLBuffer>)item.resource
				        offset:static_cast<NSUInteger>(item.offset)
				       atIndex:item.arg_id];
				break;
			case MetalArgumentBufferItem::Type::Texture:
				[enc setTexture:(__bridge id<MTLTexture>)item.resource atIndex:item.arg_id];
				break;
			case MetalArgumentBufferItem::Type::Sampler:
				[enc setSamplerState:(__bridge id<MTLSamplerState>)item.resource
				             atIndex:item.arg_id];
				break;
		}
	}
	if (out_encoded_length != nullptr) {
		*out_encoded_length = enc.encodedLength;
	}
	return true;
}

struct DepthStencilKey {
	bool     depth_test_enable  = false;
	bool     depth_write_enable = false;
	uint32_t depth_compare      = 7;
	bool     stencil_enable     = false;
	uint32_t f_fail             = 0;
	uint32_t f_pass             = 0;
	uint32_t f_dfail            = 0;
	uint32_t f_cmp              = 7;
	uint32_t f_rmask            = 0xffu;
	uint32_t f_wmask            = 0xffu;
	uint32_t b_fail             = 0;
	uint32_t b_pass             = 0;
	uint32_t b_dfail            = 0;
	uint32_t b_cmp              = 7;
	uint32_t b_rmask            = 0xffu;
	uint32_t b_wmask            = 0xffu;

	bool operator==(const DepthStencilKey&) const = default;
};

struct DepthStencilKeyHash {
	size_t operator()(const DepthStencilKey& k) const noexcept {
		size_t h = std::hash<uint32_t> {}(k.depth_compare ^ (uint32_t {k.depth_test_enable} << 8u) ^
		                                    (uint32_t {k.depth_write_enable} << 9u) ^
		                                    (uint32_t {k.stencil_enable} << 10u));
		auto mix = [&](uint32_t v) {
			h ^= std::hash<uint32_t> {}(v) + 0x9e3779b9u + (h << 6u) + (h >> 2u);
		};
		if (k.stencil_enable) {
			mix(k.f_fail);
			mix(k.f_pass);
			mix(k.f_dfail);
			mix(k.f_cmp);
			mix(k.f_rmask);
			mix(k.f_wmask);
			mix(k.b_fail);
			mix(k.b_pass);
			mix(k.b_dfail);
			mix(k.b_cmp);
			mix(k.b_rmask);
			mix(k.b_wmask);
		}
		return h;
	}
};

struct DepthStencilCache {
	std::mutex mutex;
	std::unordered_map<void*, std::unordered_map<DepthStencilKey, id<MTLDepthStencilState>,
	                                             DepthStencilKeyHash>>
	    by_device;

	id<MTLDepthStencilState> Get(id<MTLDevice> device, const MetalDepthStencilDesc& desc) {
		DepthStencilKey key {
		    .depth_test_enable  = desc.depth_test_enable,
		    .depth_write_enable = desc.depth_write_enable,
		    .depth_compare      = desc.depth_compare,
		    .stencil_enable     = desc.stencil_enable,
		    .f_fail             = desc.front.fail_op,
		    .f_pass             = desc.front.pass_op,
		    .f_dfail            = desc.front.depth_fail_op,
		    .f_cmp              = desc.front.compare_func,
		    .f_rmask            = desc.front.read_mask,
		    .f_wmask            = desc.front.write_mask,
		    .b_fail             = desc.back.fail_op,
		    .b_pass             = desc.back.pass_op,
		    .b_dfail            = desc.back.depth_fail_op,
		    .b_cmp              = desc.back.compare_func,
		    .b_rmask            = desc.back.read_mask,
		    .b_wmask            = desc.back.write_mask,
		};
		std::lock_guard lock(mutex);
		auto&           table = by_device[(__bridge void*)device];
		if (auto it = table.find(key); it != table.end()) {
			return it->second;
		}
		MTLDepthStencilDescriptor* ds = [MTLDepthStencilDescriptor new];
		ds.depthCompareFunction       = desc.depth_test_enable
		                                    ? static_cast<MTLCompareFunction>(desc.depth_compare)
		                                    : MTLCompareFunctionAlways;
		ds.depthWriteEnabled          = desc.depth_write_enable ? YES : NO;
		if (desc.stencil_enable) {
			auto make_face = [](const MetalDepthStencilDesc::StencilFace& f) {
				MTLStencilDescriptor* s    = [MTLStencilDescriptor new];
				s.stencilFailureOperation  = static_cast<MTLStencilOperation>(f.fail_op);
				s.depthFailureOperation    = static_cast<MTLStencilOperation>(f.depth_fail_op);
				s.depthStencilPassOperation = static_cast<MTLStencilOperation>(f.pass_op);
				s.stencilCompareFunction   = static_cast<MTLCompareFunction>(f.compare_func);
				s.readMask                 = f.read_mask;
				s.writeMask                = f.write_mask;
				return s;
			};
			ds.frontFaceStencil = make_face(desc.front);
			ds.backFaceStencil  = make_face(desc.back);
		}
		id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:ds];
		table[key]                     = state;
		return state;
	}
};

DepthStencilCache& GetDepthStencilCache() {
	static DepthStencilCache cache;
	return cache;
}

} // namespace

// ============================================================================
// MetalTimelineEvent
// ============================================================================

std::unique_ptr<MetalTimelineEvent> MetalTimelineEvent::Create(void* mtl_device,
                                                                 uint64_t initial_value,
                                                                 std::string* out_error) {
	if (mtl_device == nullptr) {
		SetError(out_error, "null Metal device");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLDevice>      device = (__bridge id<MTLDevice>)mtl_device;
		id<MTLSharedEvent> event  = [device newSharedEvent];
		if (event == nil) {
			SetError(out_error, "newSharedEvent returned nil");
			return nullptr;
		}
		event.signaledValue = initial_value;
		return std::unique_ptr<MetalTimelineEvent>(
		    new MetalTimelineEvent((__bridge_retained void*)event));
	}
}

MetalTimelineEvent::~MetalTimelineEvent() {
	ReleaseRetained(m_handle);
}

uint64_t MetalTimelineEvent::SignaledValue() const noexcept {
	if (m_handle == nullptr) {
		return 0;
	}
	id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)m_handle;
	return event.signaledValue;
}

bool MetalTimelineEvent::WaitUntilSignaled(uint64_t value, uint64_t timeout_ms) const noexcept {
	if (m_handle == nullptr) {
		return false;
	}
	id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)m_handle;
	if (event.signaledValue >= value) {
		return true;
	}
	if (@available(macOS 12.0, *)) {
		return [event waitUntilSignaledValue:value timeoutMS:timeout_ms] != NO;
	}
	while (event.signaledValue < value) {
		[NSThread sleepForTimeInterval:0.0005];
	}
	return true;
}

// ============================================================================
// MetalBuffer
// ============================================================================

std::unique_ptr<MetalBuffer> MetalBuffer::Create(void* mtl_device, uint64_t size, bool shared,
                                                 const char* label, std::string* out_error) {
	if (mtl_device == nullptr || size == 0) {
		SetError(out_error, "invalid buffer creation parameters");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLDevice>       device = (__bridge id<MTLDevice>)mtl_device;
		MTLResourceOptions  opts   = shared ? (MTLResourceStorageModeShared |
                                         MTLResourceHazardTrackingModeTracked)
		                                  : (MTLResourceStorageModePrivate |
                                         MTLResourceHazardTrackingModeTracked);
		id<MTLBuffer> buf = [device newBufferWithLength:static_cast<NSUInteger>(size) options:opts];
		if (buf == nil) {
			SetError(out_error, "newBufferWithLength failed");
			return nullptr;
		}
		if (label != nullptr && label[0] != '\0') {
			buf.label = [NSString stringWithUTF8String:label];
		}
		uint8_t* mapped      = shared ? static_cast<uint8_t*>(buf.contents) : nullptr;
		uint64_t gpu_address = 0;
		if (@available(macOS 13.0, *)) {
			gpu_address = buf.gpuAddress;
		}
		return std::unique_ptr<MetalBuffer>(
		    new MetalBuffer((__bridge_retained void*)buf, size, mapped, gpu_address));
	}
}

MetalBuffer::~MetalBuffer() {
	ReleaseRetained(m_handle);
}

// ============================================================================
// MetalSampler
// ============================================================================

std::unique_ptr<MetalSampler> MetalSampler::Create(void* mtl_device, const MetalSamplerDesc& desc,
                                                   std::string* out_error) {
	if (mtl_device == nullptr) {
		SetError(out_error, "null Metal device");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLDevice>         device = (__bridge id<MTLDevice>)mtl_device;
		MTLSamplerDescriptor* sdesc  = [MTLSamplerDescriptor new];
		sdesc.supportArgumentBuffers = YES;
		sdesc.minFilter = desc.min_filter == 0 ? MTLSamplerMinMagFilterNearest
		                                       : MTLSamplerMinMagFilterLinear;
		sdesc.magFilter = desc.mag_filter == 0 ? MTLSamplerMinMagFilterNearest
		                                       : MTLSamplerMinMagFilterLinear;
		switch (desc.mip_filter) {
			case 0: sdesc.mipFilter = MTLSamplerMipFilterNotMipmapped; break;
			case 1: sdesc.mipFilter = MTLSamplerMipFilterNearest; break;
			default: sdesc.mipFilter = MTLSamplerMipFilterLinear; break;
		}
		sdesc.sAddressMode  = ToAddressMode(desc.address_u);
		sdesc.tAddressMode  = ToAddressMode(desc.address_v);
		sdesc.rAddressMode  = ToAddressMode(desc.address_w);
		sdesc.maxAnisotropy = std::max<NSUInteger>(1u, desc.max_anisotropy);
		sdesc.compareFunction =
		    desc.compare_enable ? ToCompareFunc(desc.compare_func) : MTLCompareFunctionNever;
		switch (desc.border_color) {
			case 1: sdesc.borderColor = MTLSamplerBorderColorOpaqueBlack; break;
			case 2: sdesc.borderColor = MTLSamplerBorderColorOpaqueWhite; break;
			default: sdesc.borderColor = MTLSamplerBorderColorTransparentBlack; break;
		}
		if (desc.lod_clamp) {
			sdesc.lodMinClamp = desc.min_lod;
			sdesc.lodMaxClamp = desc.max_lod;
		}
		id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sdesc];
		if (sampler == nil) {
			SetError(out_error, "newSamplerStateWithDescriptor failed");
			return nullptr;
		}
		uint64_t res_id = 0;
		if (@available(macOS 13.0, *)) {
			res_id = sampler.gpuResourceID._impl;
		}
		return std::unique_ptr<MetalSampler>(
		    new MetalSampler((__bridge_retained void*)sampler, res_id));
	}
}

MetalSampler::~MetalSampler() {
	ReleaseRetained(m_handle);
}

// ============================================================================
// MetalTexture
// ============================================================================

std::unique_ptr<MetalTexture> MetalTexture::Create(void* mtl_device, const MetalTextureDesc& desc,
                                                   std::string* out_error) {
	if (mtl_device == nullptr || desc.width == 0 || desc.height == 0 || desc.depth == 0) {
		SetError(out_error, "invalid MetalTextureDesc");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLDevice>         device = (__bridge id<MTLDevice>)mtl_device;
		MTLTextureDescriptor* tdesc  = [MTLTextureDescriptor new];
		tdesc.textureType            = static_cast<MTLTextureType>(desc.texture_type);
		tdesc.pixelFormat            = static_cast<MTLPixelFormat>(desc.pixel_format);
		tdesc.width                  = desc.width;
		tdesc.height                 = desc.height;
		tdesc.depth                  = desc.depth;
		tdesc.mipmapLevelCount       = std::max(1u, desc.mip_levels);
		tdesc.arrayLength            = std::max(1u, desc.array_layers);
		tdesc.sampleCount            = std::max(1u, desc.sample_count);
		tdesc.storageMode =
		    (desc.shared_storage && desc.sample_count <= 1) ? MTLStorageModeShared
		                                                    : MTLStorageModePrivate;
		MTLTextureUsage usage = MTLTextureUsageUnknown;
		if (desc.usage_shader_read) usage |= MTLTextureUsageShaderRead;
		if (desc.usage_shader_write) usage |= MTLTextureUsageShaderWrite;
		if (desc.usage_render_target) usage |= MTLTextureUsageRenderTarget;
		if (desc.usage_pixel_format_view) usage |= MTLTextureUsagePixelFormatView;
		tdesc.usage = usage;

		id<MTLTexture> tex = [device newTextureWithDescriptor:tdesc];
		if (tex == nil) {
			SetError(out_error, "newTextureWithDescriptor failed");
			return nullptr;
		}
		if (desc.label != nullptr && desc.label[0] != '\0') {
			tex.label = [NSString stringWithUTF8String:desc.label];
		}
		uint64_t res_id = 0;
		if (@available(macOS 13.0, *)) {
			res_id = tex.gpuResourceID._impl;
		}
		return std::unique_ptr<MetalTexture>(new MetalTexture(
		    (__bridge_retained void*)tex, res_id, desc.width, desc.height,
		    std::max(1u, desc.mip_levels), std::max(1u, desc.array_layers), desc.pixel_format));
	}
}

std::unique_ptr<MetalTexture> MetalTexture::CreateView(void* base_mtl_texture,
                                                       uint32_t pixel_format,
                                                       uint32_t texture_type, uint32_t base_mip,
                                                       uint32_t mip_levels, uint32_t base_layer,
                                                       uint32_t layer_count,
                                                       std::string* out_error) {
	static constexpr uint8_t kDefaultSwizzle[4] = {
	    MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha};
	return CreateViewWithSwizzle(base_mtl_texture, pixel_format, texture_type, base_mip,
	                             mip_levels, base_layer, layer_count, kDefaultSwizzle, out_error);
}

std::unique_ptr<MetalTexture> MetalTexture::CreateViewWithSwizzle(
    void* base_mtl_texture, uint32_t pixel_format, uint32_t texture_type, uint32_t base_mip,
    uint32_t mip_levels, uint32_t base_layer, uint32_t layer_count, const uint8_t swizzle[4],
    std::string* out_error) {
	if (base_mtl_texture == nullptr || mip_levels == 0 || layer_count == 0) {
		SetError(out_error, "invalid CreateView arguments");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLTexture> base = (__bridge id<MTLTexture>)base_mtl_texture;
		id<MTLTexture> view = nil;
		const bool identity = (swizzle[0] == MTLTextureSwizzleRed &&
		                       swizzle[1] == MTLTextureSwizzleGreen &&
		                       swizzle[2] == MTLTextureSwizzleBlue &&
		                       swizzle[3] == MTLTextureSwizzleAlpha);
		if (!identity) {
			if (@available(macOS 10.15, *)) {
				const MTLTextureSwizzleChannels channels = MTLTextureSwizzleChannelsMake(
				    static_cast<MTLTextureSwizzle>(swizzle[0]),
				    static_cast<MTLTextureSwizzle>(swizzle[1]),
				    static_cast<MTLTextureSwizzle>(swizzle[2]),
				    static_cast<MTLTextureSwizzle>(swizzle[3]));
				view = [base newTextureViewWithPixelFormat:static_cast<MTLPixelFormat>(pixel_format)
				                               textureType:static_cast<MTLTextureType>(texture_type)
				                                    levels:NSMakeRange(base_mip, mip_levels)
				                                    slices:NSMakeRange(base_layer, layer_count)
				                                   swizzle:channels];
			} else {
				view = [base newTextureViewWithPixelFormat:static_cast<MTLPixelFormat>(pixel_format)
				                               textureType:static_cast<MTLTextureType>(texture_type)
				                                    levels:NSMakeRange(base_mip, mip_levels)
				                                    slices:NSMakeRange(base_layer, layer_count)];
			}
		} else {
			view = [base newTextureViewWithPixelFormat:static_cast<MTLPixelFormat>(pixel_format)
			                               textureType:static_cast<MTLTextureType>(texture_type)
			                                    levels:NSMakeRange(base_mip, mip_levels)
			                                    slices:NSMakeRange(base_layer, layer_count)];
		}
		if (view == nil) {
			SetError(out_error, "newTextureViewWithPixelFormat failed");
			return nullptr;
		}
		uint64_t res_id = 0;
		if (@available(macOS 13.0, *)) {
			res_id = view.gpuResourceID._impl;
		}
		return std::unique_ptr<MetalTexture>(new MetalTexture(
		    (__bridge_retained void*)view, res_id, static_cast<uint32_t>(view.width),
		    static_cast<uint32_t>(view.height), mip_levels, layer_count, pixel_format));
	}
}

MetalTexture::~MetalTexture() {
	ReleaseRetained(m_handle);
}

// ============================================================================
// MetalPipelineBinaryArchive Internals & Shared Lookup Helpers
// ============================================================================

namespace {

bool TryParseShardSuffix(std::string_view file_name, std::string_view base_name,
                         uint64_t& out_index) noexcept {
	if (file_name.size() <= base_name.size() + 2 ||
	    file_name.substr(0, base_name.size()) != base_name ||
	    file_name[base_name.size()] != '.' || file_name[base_name.size() + 1] != 'd') {
		return false;
	}
	const auto digits = file_name.substr(base_name.size() + 2);
	uint64_t   idx    = 0;
	for (const char ch: digits) {
		if (ch < '0' || ch > '9') {
			return false;
		}
		idx = idx * 10u + static_cast<uint64_t>(ch - '0');
	}
	out_index = idx;
	return true;
}

std::vector<std::pair<uint64_t, std::filesystem::path>> CollectShardFiles(
    const std::filesystem::path& base_path) {
	std::vector<std::pair<uint64_t, std::filesystem::path>> shards;
	if (base_path.empty()) {
		return shards;
	}
	const std::filesystem::path parent =
	    base_path.parent_path().empty() ? std::filesystem::path(".") : base_path.parent_path();
	const auto      base_name = base_path.filename().string();
	std::error_code ec;
	if (!std::filesystem::exists(parent, ec) || !std::filesystem::is_directory(parent, ec)) {
		return shards;
	}
	for (const auto& entry: std::filesystem::directory_iterator(parent, ec)) {
		if (ec) {
			break;
		}
		std::error_code item_ec;
		if (!entry.is_regular_file(item_ec)) {
			continue;
		}
		uint64_t shard_idx = 0;
		if (!TryParseShardSuffix(entry.path().filename().string(), base_name, shard_idx)) {
			continue;
		}
		if (entry.file_size(item_ec) == 0 || item_ec) {
			continue;
		}
		shards.emplace_back(shard_idx, entry.path());
	}
	std::sort(shards.begin(), shards.end(), [](const auto& a, const auto& b) {
		if (a.first != b.first) {
			return a.first < b.first;
		}
		return a.second < b.second;
	});
	return shards;
}

std::filesystem::path MakeShardPath(const std::filesystem::path& base_path, uint64_t shard_idx) {
	char suffix[32];
	std::snprintf(suffix, sizeof(suffix), ".d%04llu", static_cast<unsigned long long>(shard_idx));
	std::filesystem::path out = base_path;
	out += suffix;
	return out;
}

bool WriteBinaryArchiveFileAtomic(id<MTLBinaryArchive> arch, const std::filesystem::path& target,
                                  std::string* out_error) API_AVAILABLE(macos(11.0)) {
	if (arch == nil || target.empty()) {
		SetError(out_error, "invalid binary archive save arguments");
		return false;
	}
	std::error_code ec;
	if (!target.parent_path().empty()) {
		std::filesystem::create_directories(target.parent_path(), ec);
		if (ec) {
			SetError(out_error, "failed to create binary archive parent directory");
			return false;
		}
	}
	std::filesystem::path temp = target;
	temp += ".tmp";
	std::filesystem::remove(temp, ec);

	NSURL*   url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:temp.string().c_str()]];
	NSError* err = nil;
	if (![arch serializeToURL:url error:&err]) {
		SetError(out_error, err ? err.localizedDescription.UTF8String
		                        : "MTLBinaryArchive serializeToURL failed");
		std::filesystem::remove(temp, ec);
		return false;
	}
	std::filesystem::rename(temp, target, ec);
	if (ec) {
		SetError(out_error, "failed to rename serialized binary archive");
		std::filesystem::remove(temp, ec);
		return false;
	}
	return true;
}

} // namespace

struct MetalPipelineBinaryArchive::Impl {
	enum class TaskKind : uint8_t { Compute, Render, Mesh };
	struct AddTask {
		TaskKind kind = TaskKind::Compute;
		id       desc = nil;
		uint64_t seq  = 0;
	};
	struct SaveAirTask {
		id<MTLFunction>       compute_fn = nil;
		std::filesystem::path target_path;
		uint64_t              wait_add_seq = 0;
		uint64_t              seq          = 0;
	};

	id<MTLDevice>                          device = nil;
	bool                                   had_loaded_file = false;
	mutable std::mutex                     state_mutex;
	std::vector<id<MTLBinaryArchive>>      read_archives;
	id<MTLBinaryArchive>                   write_archive      = nil;
	uint64_t                               write_archive_adds = 0;
	uint64_t                               next_shard_index   = 0;

	mutable std::mutex                     air_mutex;
	std::filesystem::path                  air_cache_dir;
	std::unordered_set<std::string>        air_seen_keys;

	mutable std::mutex                     queue_mutex;
	std::condition_variable                queue_cv;
	std::condition_variable                drain_cv;
	std::deque<AddTask>                    tasks;
	std::deque<SaveAirTask>                air_tasks;
	uint64_t                               next_add_seq          = 0;
	uint64_t                               completed_add_seq     = 0;
	uint64_t                               next_air_seq          = 0;
	uint64_t                               async_save_target_seq = 0;
	bool                                   async_save_requested  = false;
	std::filesystem::path                  async_save_base_path;
	bool                                   worker_busy = false;
	bool                                   stopping    = false;
	std::thread                            worker;

	Impl() = default;
	~Impl() { Shutdown(); }

	void ConfigureAirDirectory(const std::filesystem::path& dir) {
		std::lock_guard<std::mutex> lock(air_mutex);
		air_cache_dir = dir;
		if (!dir.empty()) {
			std::error_code ec;
			std::filesystem::create_directories(dir, ec);
			for (const auto& entry: std::filesystem::directory_iterator(dir, ec)) {
				if (ec) {
					break;
				}
				std::error_code item_ec;
				if (entry.is_regular_file(item_ec) && entry.path().extension() == ".tmp") {
					std::filesystem::remove(entry.path(), item_ec);
				}
			}
		}
	}

	std::filesystem::path ResolveAirFilePath(const std::string& filename) const {
		std::lock_guard<std::mutex> lock(air_mutex);
		if (air_cache_dir.empty() || filename.empty()) {
			return {};
		}
		return air_cache_dir / filename;
	}

	bool HasAirDirectory() const {
		std::lock_guard<std::mutex> lock(air_mutex);
		return !air_cache_dir.empty();
	}

	void StartWorker() {
		worker = std::thread([this] { WorkerLoop(); });
	}

	void Shutdown() {
		{
			std::lock_guard<std::mutex> lock(queue_mutex);
			if (stopping) {
				return;
			}
			stopping = true;
		}
		queue_cv.notify_all();
		if (worker.joinable()) {
			worker.join();
		}
	}

	void DrainQueue() const {
		std::unique_lock<std::mutex> lock(const_cast<std::mutex&>(queue_mutex));
		const_cast<std::condition_variable&>(drain_cv).wait(lock, [&] {
			return tasks.empty() && air_tasks.empty() && !async_save_requested && !worker_busy;
		});
	}

	uint64_t EnqueueAdd(TaskKind kind, id desc_copy) {
		if (desc_copy == nil) {
			return 0;
		}
		uint64_t assigned_seq = 0;
		{
			std::lock_guard<std::mutex> lock(queue_mutex);
			if (stopping) {
				return 0;
			}
			AddTask task {};
			task.kind    = kind;
			task.desc    = desc_copy;
			assigned_seq = ++next_add_seq;
			task.seq     = assigned_seq;
			tasks.push_back(std::move(task));
		}
		queue_cv.notify_one();
		return assigned_seq;
	}

	void EnqueueSaveAirCompute(id<MTLFunction> compute_fn, const std::string& filename,
	                           uint64_t wait_add_seq) {
		if (compute_fn == nil || filename.empty()) {
			return;
		}
		std::filesystem::path target_path;
		{
			std::lock_guard<std::mutex> lock(air_mutex);
			if (air_cache_dir.empty()) {
				return;
			}
			target_path = air_cache_dir / filename;
			std::error_code ec;
			if (std::filesystem::exists(target_path, ec) &&
			    std::filesystem::file_size(target_path, ec) >= 16u && !ec) {
				air_seen_keys.insert(filename);
				return;
			}
			if (!air_seen_keys.insert(filename).second) {
				return;
			}
		}
		{
			std::lock_guard<std::mutex> lock(queue_mutex);
			if (stopping) {
				return;
			}
			SaveAirTask task {};
			task.compute_fn   = compute_fn;
			task.target_path  = std::move(target_path);
			task.wait_add_seq = wait_add_seq;
			task.seq          = ++next_air_seq;
			air_tasks.push_back(std::move(task));
		}
		queue_cv.notify_one();
	}

	void RequestAsyncShardSave(const std::filesystem::path& base_path) {
		if (base_path.empty()) {
			return;
		}
		{
			std::lock_guard<std::mutex> lock(queue_mutex);
			if (stopping) {
				return;
			}
			async_save_base_path  = base_path;
			async_save_requested  = true;
			async_save_target_seq = std::max(async_save_target_seq, next_add_seq);
		}
		queue_cv.notify_one();
	}

	bool FlushDeltaShard(const std::filesystem::path& base_path, uint64_t* out_saved_adds,
	                     std::string* out_error) API_AVAILABLE(macos(11.0)) {
		if (out_saved_adds != nullptr) {
			*out_saved_adds = 0;
		}
		id<MTLBinaryArchive> sealed        = nil;
		uint64_t             shard_idx     = 0;
		uint64_t             adds_in_shard = 0;
		{
			std::lock_guard<std::mutex> lock(state_mutex);
			if (write_archive == nil || write_archive_adds == 0) {
				return true;
			}
			MTLBinaryArchiveDescriptor* empty_desc = [MTLBinaryArchiveDescriptor new];
			NSError*                    err        = nil;
			id<MTLBinaryArchive>        fresh =
			    [device newBinaryArchiveWithDescriptor:empty_desc error:&err];
			if (fresh == nil) {
				SetError(out_error, err ? err.localizedDescription.UTF8String
				                        : "newBinaryArchiveWithDescriptor failed");
				return false;
			}
			sealed             = write_archive;
			write_archive      = fresh;
			adds_in_shard      = write_archive_adds;
			write_archive_adds = 0;
			shard_idx          = next_shard_index++;
		}
		const auto shard_path = MakeShardPath(base_path, shard_idx);
		const bool ok         = WriteBinaryArchiveFileAtomic(sealed, shard_path, out_error);
		{
			std::lock_guard<std::mutex> lock(state_mutex);
			read_archives.push_back(sealed);
		}
		if (ok && out_saved_adds != nullptr) {
			*out_saved_adds = adds_in_shard;
		}
		return ok;
	}

	template <typename DescriptorType, typename CreateFn>
	static id CompilePipeline(MetalPipelineBinaryArchive* binary_archive, Impl* impl,
	                          DescriptorType* desc, TaskKind task_kind, CreateFn&& create_fn,
	                          bool* out_cache_hit, NSError** out_err,
	                          uint64_t* out_enqueued_add_seq = nullptr) API_AVAILABLE(macos(11.0)) {
		if (out_cache_hit != nullptr) {
			*out_cache_hit = false;
		}
		if (out_enqueued_add_seq != nullptr) {
			*out_enqueued_add_seq = 0;
		}
		id   pso = nil;
		bool hit = false;
		if (binary_archive != nullptr && impl != nullptr &&
		    (binary_archive->HasLoadedArchive() || binary_archive->AddedCount() > 0)) {
			// Snapshot immutable read archives outside state_mutex so parallel callers do not
			// stall behind ExecuteAddTask compiling into write_archive.
			NSMutableArray<id<MTLBinaryArchive>>* read_arr = nil;
			{
				std::lock_guard<std::mutex> lock(impl->state_mutex);
				if (!impl->read_archives.empty()) {
					read_arr = [NSMutableArray arrayWithCapacity:impl->read_archives.size()];
					for (id<MTLBinaryArchive> a: impl->read_archives) {
						[read_arr addObject:a];
					}
				}
			}
			std::string miss_reason = "no_archives";
			NSUInteger  arch_count  = 0;
			if (read_arr != nil && read_arr.count > 0) {
				arch_count          = read_arr.count;
				desc.binaryArchives = read_arr;
				NSError* miss_err   = nil;
				pso                 = create_fn(MTLPipelineOptionFailOnBinaryArchiveMiss, &miss_err);
				hit                 = (pso != nil);
				if (!hit) {
					miss_reason = miss_err ? miss_err.localizedDescription.UTF8String : "nil_err";
				}
			}
			if (pso == nil) {
				std::lock_guard<std::mutex> lock(impl->state_mutex);
				if (impl->write_archive != nil && impl->write_archive_adds > 0) {
					NSMutableArray<id<MTLBinaryArchive>>* write_arr =
					    [NSMutableArray arrayWithObject:impl->write_archive];
					arch_count          = read_arr != nil ? read_arr.count + 1u : 1u;
					desc.binaryArchives = write_arr;
					NSError* miss_err   = nil;
					pso = create_fn(MTLPipelineOptionFailOnBinaryArchiveMiss, &miss_err);
					hit = (pso != nil);
					if (!hit) {
						miss_reason =
						    miss_err ? miss_err.localizedDescription.UTF8String : "nil_err";
					}
				}
			}
			static std::atomic<uint64_t> g_hit_count {0};
			static std::atomic<uint64_t> g_miss_count {0};
			const auto hcnt = hit ? (g_hit_count.fetch_add(1, std::memory_order_relaxed) + 1)
			                      : g_hit_count.load(std::memory_order_relaxed);
			const auto mcnt = hit ? g_miss_count.load(std::memory_order_relaxed)
			                      : (g_miss_count.fetch_add(1, std::memory_order_relaxed) + 1);
			if (!hit && task_kind == TaskKind::Compute) {
				std::fprintf(stderr, "[binarch-cs-miss] hits=%llu misses=%llu arr=%lu reason=%s\n",
				             static_cast<unsigned long long>(hcnt),
				             static_cast<unsigned long long>(mcnt),
				             static_cast<unsigned long>(arch_count), miss_reason.c_str());
				std::fflush(stderr);
			}
		}
		if (pso == nil) {
			const auto t_miss0  = std::chrono::steady_clock::now();
			desc.binaryArchives = nil;
			pso                 = create_fn(MTLPipelineOptionNone, out_err);
			const auto miss_ms  = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t_miss0)
                                     .count();
			if (pso != nil && binary_archive != nullptr && impl != nullptr) {
				DescriptorType* copy = [desc copy];
				copy.binaryArchives  = nil;
				binary_archive->MarkAdded(miss_ms >= 250);
				const uint64_t seq = impl->EnqueueAdd(task_kind, copy);
				if (out_enqueued_add_seq != nullptr) {
					*out_enqueued_add_seq = seq;
				}
			}
		}
		if (out_cache_hit != nullptr) {
			*out_cache_hit = hit;
		}
		return pso;
	}

private:
	void ExecuteAddTask(const AddTask& task) API_AVAILABLE(macos(11.0)) {
		std::lock_guard<std::mutex> lock(state_mutex);
		if (write_archive == nil || task.desc == nil) {
			return;
		}
		NSError* err   = nil;
		BOOL     added = NO;
		switch (task.kind) {
			case TaskKind::Compute:
				added = [write_archive
				    addComputePipelineFunctionsWithDescriptor:
				        static_cast<MTLComputePipelineDescriptor*>(task.desc)
				                                        error:&err];
				break;
			case TaskKind::Render:
				added = [write_archive
				    addRenderPipelineFunctionsWithDescriptor:
				        static_cast<MTLRenderPipelineDescriptor*>(task.desc)
				                                       error:&err];
				break;
			case TaskKind::Mesh:
				if (@available(macOS 15.0, *)) {
					added = [write_archive
					    addMeshRenderPipelineFunctionsWithDescriptor:
					        static_cast<MTLMeshRenderPipelineDescriptor*>(task.desc)
					                                           error:&err];
				}
				break;
		}
		if (added) {
			++write_archive_adds;
		} else {
			std::fprintf(stderr, "[binarch-add-fail] kind=%u err=%s\n",
			             static_cast<unsigned>(task.kind),
			             err ? err.localizedDescription.UTF8String : "none");
			std::fflush(stderr);
		}
	}

	void ExecuteSaveAirTask(const SaveAirTask& task) API_AVAILABLE(macos(11.0)) {
		if (device == nil || task.compute_fn == nil || task.target_path.empty()) {
			return;
		}
		std::error_code ec;
		if (std::filesystem::exists(task.target_path, ec) &&
		    std::filesystem::file_size(task.target_path, ec) >= 16u && !ec) {
			return;
		}
		std::filesystem::create_directories(task.target_path.parent_path(), ec);

		NSMutableArray<id<MTLBinaryArchive>>* lookup_arr = nil;
		{
			std::lock_guard<std::mutex> lock(state_mutex);
			lookup_arr = [NSMutableArray arrayWithCapacity:read_archives.size() + 1];
			for (id<MTLBinaryArchive> a: read_archives) {
				[lookup_arr addObject:a];
			}
			if (write_archive != nil && write_archive_adds > 0) {
				[lookup_arr addObject:write_archive];
			}
		}

		MTLComputePipelineDescriptor* cdesc = [MTLComputePipelineDescriptor new];
		cdesc.computeFunction               = task.compute_fn;
		if (lookup_arr != nil && lookup_arr.count > 0) {
			cdesc.binaryArchives = lookup_arr;
		}

		MTLBinaryArchiveDescriptor* empty_desc = [MTLBinaryArchiveDescriptor new];
		NSError*                    err        = nil;
		id<MTLBinaryArchive>        scratch =
		    [device newBinaryArchiveWithDescriptor:empty_desc error:&err];
		if (scratch == nil) {
			return;
		}
		if (![scratch addComputePipelineFunctionsWithDescriptor:cdesc error:&err]) {
			return;
		}

		std::filesystem::path ser_tmp = task.target_path;
		ser_tmp += ".ser.tmp";
		std::filesystem::remove(ser_tmp, ec);
		NSURL* ser_url =
		    [NSURL fileURLWithPath:[NSString stringWithUTF8String:ser_tmp.string().c_str()]];
		if (![scratch serializeToURL:ser_url error:&err]) {
			std::filesystem::remove(ser_tmp, ec);
			return;
		}

		const auto fsize = std::filesystem::file_size(ser_tmp, ec);
		if (ec || fsize < 16u || fsize > 256ull * 1024ull * 1024ull) {
			std::filesystem::remove(ser_tmp, ec);
			return;
		}
		std::vector<uint8_t> ser_bytes(static_cast<size_t>(fsize));
		{
			std::ifstream in(ser_tmp, std::ios::binary);
			if (!in.is_open() || !in.read(reinterpret_cast<char*>(ser_bytes.data()),
			                              static_cast<std::streamsize>(fsize))) {
				std::filesystem::remove(ser_tmp, ec);
				return;
			}
		}
		std::filesystem::remove(ser_tmp, ec);

		const auto mtlb = ExtractMtlbSlice(ser_bytes);
		if (mtlb.empty()) {
			return;
		}
		std::filesystem::path air_tmp = task.target_path;
		air_tmp += ".tmp";
		std::filesystem::remove(air_tmp, ec);
		bool wrote = false;
		{
			std::ofstream out(air_tmp, std::ios::binary | std::ios::trunc);
			if (out.is_open()) {
				out.write(reinterpret_cast<const char*>(mtlb.data()),
				          static_cast<std::streamsize>(mtlb.size()));
				out.flush();
				wrote = out.good();
			}
		}
		if (wrote) {
			std::filesystem::rename(air_tmp, task.target_path, ec);
			if (ec) {
				std::filesystem::remove(air_tmp, ec);
			}
		} else {
			std::filesystem::remove(air_tmp, ec);
		}
	}

	void WorkerLoop() {
		for (;;) {
			@autoreleasepool {
				AddTask               task {};
				SaveAirTask           air_task {};
				bool                  has_task      = false;
				bool                  has_air_task  = false;
				bool                  do_async_save = false;
				std::filesystem::path save_path;
				{
					std::unique_lock<std::mutex> lock(queue_mutex);
					auto ready_air_it = [&]() {
						for (auto it = air_tasks.begin(); it != air_tasks.end(); ++it) {
							if (it->wait_add_seq <= completed_add_seq) {
								return it;
							}
						}
						return air_tasks.end();
					};
					queue_cv.wait(lock, [&] {
						return stopping || !tasks.empty() || ready_air_it() != air_tasks.end() ||
						       async_save_requested;
					});
					const auto air_it = ready_air_it();
					const bool air_ready_first = (air_it != air_tasks.end() && air_it->wait_add_seq == 0);
					const bool task_due_for_save =
					    !tasks.empty() &&
					    (!async_save_requested || tasks.front().seq <= async_save_target_seq);
					if (air_ready_first) {
						air_task = std::move(*air_it);
						air_tasks.erase(air_it);
						has_air_task = true;
						worker_busy  = true;
					} else if (task_due_for_save) {
						task = std::move(tasks.front());
						tasks.pop_front();
						has_task    = true;
						worker_busy = true;
					} else if (air_it != air_tasks.end()) {
						air_task = std::move(*air_it);
						air_tasks.erase(air_it);
						has_air_task = true;
						worker_busy  = true;
					} else if (async_save_requested) {
						do_async_save        = true;
						save_path            = async_save_base_path;
						async_save_requested = false;
						worker_busy          = true;
					} else if (stopping) {
						break;
					}
				}
				if (@available(macOS 11.0, *)) {
					if (has_task) {
						ExecuteAddTask(task);
					} else if (has_air_task) {
						ExecuteSaveAirTask(air_task);
					} else if (do_async_save) {
						std::string ignored_err;
						static_cast<void>(FlushDeltaShard(save_path, nullptr, &ignored_err));
					}
				}
				{
					std::lock_guard<std::mutex> lock(queue_mutex);
					if (has_task && task.seq > completed_add_seq) {
						completed_add_seq = task.seq;
					}
					worker_busy = false;
					if (tasks.empty() && air_tasks.empty() && !async_save_requested) {
						drain_cv.notify_all();
					}
				}
			}
		}
	}
};

// ============================================================================
// MetalComputePipeline
// ============================================================================

std::unique_ptr<MetalComputePipeline> MetalComputePipeline::Compile(
    void* mtl_device, const MetalAbiTranslatedShader& shader,
    std::span<const MetalSpecConstantValue> spec_values, std::string* out_error,
    MetalPipelineBinaryArchive* binary_archive, bool* out_cache_hit, bool safe_math) {
	if (out_cache_hit != nullptr) {
		*out_cache_hit = false;
	}
	if (mtl_device == nullptr) {
		SetError(out_error, "null Metal device");
		return nullptr;
	}
	@autoreleasepool {
		const auto            t0           = std::chrono::steady_clock::now();
		id<MTLDevice>         device       = (__bridge id<MTLDevice>)mtl_device;
		std::string           air_filename;
		std::filesystem::path air_path;
		if (!safe_math && binary_archive != nullptr && binary_archive->m_impl != nullptr &&
		    binary_archive->m_impl->HasAirDirectory()) {
			air_filename = ComputeShaderAirKey(shader, spec_values).Filename();
			air_path     = binary_archive->m_impl->ResolveAirFilePath(air_filename);
		}
		bool            air_hit = false;
		id<MTLFunction> fn      = CompileMtlFunction(
            device, shader, spec_values, out_error,
            (safe_math || air_path.empty()) ? nullptr : &air_path, &air_hit, safe_math);
		const double lib_ms =
		    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		if (fn == nil) {
			return nullptr;
		}
		const auto                  t1        = std::chrono::steady_clock::now();
		NSError*                    err       = nil;
		id<MTLComputePipelineState> pso       = nil;
		bool                        cache_hit = false;
		uint64_t                    add_seq   = 0;
		if (safe_math) {
			if (@available(macOS 11.0, *)) {
				MTLComputePipelineDescriptor* cdesc = [MTLComputePipelineDescriptor new];
				cdesc.computeFunction               = fn;
				pso = [device newComputePipelineStateWithDescriptor:cdesc
				                                            options:MTLPipelineOptionNone
				                                         reflection:nil
				                                              error:&err];
			} else {
				pso = [device newComputePipelineStateWithFunction:fn error:&err];
			}
		} else if (@available(macOS 11.0, *)) {
			MTLComputePipelineDescriptor* cdesc = [MTLComputePipelineDescriptor new];
			cdesc.computeFunction               = fn;
			pso                                 = MetalPipelineBinaryArchive::Impl::CompilePipeline(
                binary_archive, binary_archive != nullptr ? binary_archive->m_impl.get() : nullptr,
                cdesc, MetalPipelineBinaryArchive::Impl::TaskKind::Compute,
                [&](MTLPipelineOption opts, NSError** fn_err) -> id {
                    return [device newComputePipelineStateWithDescriptor:cdesc
                                                                 options:opts
                                                              reflection:nil
                                                                   error:fn_err];
                },
                &cache_hit, &err, &add_seq);
		} else {
			pso = [device newComputePipelineStateWithFunction:fn error:&err];
		}
		if (out_cache_hit != nullptr) {
			*out_cache_hit = cache_hit;
		}
		const double pso_ms =
		    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
		if (!safe_math && pso != nil && !air_hit && !air_filename.empty() &&
		    binary_archive != nullptr && binary_archive->m_impl != nullptr) {
			binary_archive->m_impl->EnqueueSaveAirCompute(fn, air_filename, cache_hit ? 0 : add_seq);
		}
		if (!safe_math && !cache_hit && pso != nil && binary_archive != nullptr &&
		    lib_ms + pso_ms >= 250.0) {
			binary_archive->RequestFlushSoon();
		}
		if (lib_ms + pso_ms >= 250.0) {
			uint64_t fnv = 14695981039346656037ull;
			for (const unsigned char ch: shader.msl_source) {
				fnv ^= ch;
				fnv *= 1099511628211ull;
			}
			std::fprintf(stderr,
			             "MetalComputeSlow: msl_kb=%zu fnv=0x%016llx lib_ms=%.0f pso_ms=%.0f hit=%d air=%d ok=%d specs=%zu entry=%.*s\n",
			             shader.msl_source.size() / 1024u, static_cast<unsigned long long>(fnv),
			             lib_ms, pso_ms, cache_hit ? 1 : 0, air_hit ? 1 : 0, pso != nil ? 1 : 0,
			             shader.spec_constants.size() + spec_values.size(),
			             static_cast<int>(shader.entry_point.size()), shader.entry_point.data());
			std::fflush(stderr);
		}
		if (pso == nil) {
			SetError(out_error, err ? err.localizedDescription.UTF8String
			                        : "newComputePipelineStateWithFunction failed");
			return nullptr;
		}
		return std::unique_ptr<MetalComputePipeline>(new MetalComputePipeline(
		    (__bridge_retained void*)pso, (__bridge_retained void*)fn,
		    shader.workgroup_size[0], shader.workgroup_size[1], shader.workgroup_size[2]));
	}
}

MetalComputePipeline::~MetalComputePipeline() {
	ReleaseRetained(m_pso);
	ReleaseRetained(m_function);
}

uint64_t MetalComputePipeline::ArgumentBufferLength(uint32_t arg_buffer_slot) const {
	if (m_function == nullptr) {
		return 0;
	}
	@autoreleasepool {
		id<MTLFunction>        fn  = (__bridge id<MTLFunction>)m_function;
		id<MTLArgumentEncoder> enc = [fn newArgumentEncoderWithBufferIndex:arg_buffer_slot];
		return enc != nil ? static_cast<uint64_t>(enc.encodedLength) : 0;
	}
}

bool MetalComputePipeline::EncodeArgumentBuffer(
    uint32_t arg_buffer_slot, std::span<const MetalArgumentBufferItem> items, void* dst_mtl_buffer,
    uint64_t dst_offset, uint64_t* out_encoded_length, std::string* out_error) const {
	@autoreleasepool {
		id<MTLFunction> fn = (__bridge id<MTLFunction>)m_function;
		return EncodeArgumentBufferWithFunction(fn, arg_buffer_slot, items, dst_mtl_buffer,
		                                        dst_offset, out_encoded_length, out_error);
	}
}

// ============================================================================
// MetalRenderPipeline
// ============================================================================

static void ConfigureColorAttachments(MTLRenderPipelineColorAttachmentDescriptorArray* attachments,
                                      const MetalRenderPipelineDesc&               desc) {
	for (uint32_t i = 0; i < desc.color_count && i < 8u; ++i) {
		const auto fmt = static_cast<MTLPixelFormat>(desc.color_formats[i]);
		if (fmt == MTLPixelFormatInvalid) {
			continue;
		}
		MTLRenderPipelineColorAttachmentDescriptor* cad = attachments[i];
		cad.pixelFormat                                 = fmt;
		cad.writeMask = static_cast<MTLColorWriteMask>(desc.color_write_masks[i]);
		if (desc.blend_enable[i]) {
			cad.blendingEnabled             = YES;
			cad.sourceRGBBlendFactor        = static_cast<MTLBlendFactor>(desc.src_color_blend[i]);
			cad.destinationRGBBlendFactor   = static_cast<MTLBlendFactor>(desc.dst_color_blend[i]);
			cad.rgbBlendOperation           = static_cast<MTLBlendOperation>(desc.color_blend_op[i]);
			cad.sourceAlphaBlendFactor      = static_cast<MTLBlendFactor>(desc.src_alpha_blend[i]);
			cad.destinationAlphaBlendFactor = static_cast<MTLBlendFactor>(desc.dst_alpha_blend[i]);
			cad.alphaBlendOperation         = static_cast<MTLBlendOperation>(desc.alpha_blend_op[i]);
		}
	}
}

std::unique_ptr<MetalRenderPipeline> MetalRenderPipeline::Compile(
    void* mtl_device, const MetalAbiTranslatedShader& vertex_or_mesh,
    const MetalAbiTranslatedShader* fragment, const MetalRenderPipelineDesc& desc,
    std::string* out_error) {
	if (desc.out_cache_hit != nullptr) {
		*desc.out_cache_hit = false;
	}
	if (mtl_device == nullptr) {
		SetError(out_error, "null Metal device");
		return nullptr;
	}
	@autoreleasepool {
		id<MTLDevice>   device  = (__bridge id<MTLDevice>)mtl_device;
		const bool      is_mesh = (vertex_or_mesh.stage == MetalShaderStage::Mesh);
		id<MTLFunction> vs_fn = nil;
		id<MTLFunction> fs_fn = nil;
		if (fragment != nullptr && fragment->ok) {
			__block id<MTLFunction> async_fs_fn = nil;
			__block std::string     async_fs_err;
			dispatch_group_t group = dispatch_group_create();
			dispatch_queue_t q     = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
			const auto*      frag_ptr  = fragment;
			const auto       frag_spec = desc.fragment_spec;
			dispatch_group_async(group, q, ^{
				@autoreleasepool {
					async_fs_fn = CompileMtlFunction(device, *frag_ptr, frag_spec, &async_fs_err);
				}
			});
			vs_fn = CompileMtlFunction(device, vertex_or_mesh, desc.vertex_spec, out_error);
			dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
			if (vs_fn == nil) {
				return nullptr;
			}
			fs_fn = async_fs_fn;
			if (fs_fn == nil) {
				if (out_error != nullptr && !async_fs_err.empty()) {
					*out_error = async_fs_err;
				}
				return nullptr;
			}
		} else {
			vs_fn = CompileMtlFunction(device, vertex_or_mesh, desc.vertex_spec, out_error);
			if (vs_fn == nil) {
				return nullptr;
			}
		}

		const uint32_t mesh_tg_x = std::max(1u, vertex_or_mesh.workgroup_size[0]);
		const uint32_t mesh_tg_y = std::max(1u, vertex_or_mesh.workgroup_size[1]);
		const uint32_t mesh_tg_z = std::max(1u, vertex_or_mesh.workgroup_size[2]);

		NSError*                   err = nil;
		id<MTLRenderPipelineState> pso = nil;
		if (is_mesh) {
			if (@available(macOS 13.0, *)) {
				MTLMeshRenderPipelineDescriptor* mdesc = [MTLMeshRenderPipelineDescriptor new];
				mdesc.meshFunction                      = vs_fn;
				mdesc.fragmentFunction                  = fs_fn;
				mdesc.rasterSampleCount                 = std::max(1u, desc.sample_count);
				const uint32_t max_threads = desc.max_mesh_threads_per_threadgroup != 0
				                                 ? desc.max_mesh_threads_per_threadgroup
				                                 : (mesh_tg_x * mesh_tg_y * mesh_tg_z);
				mdesc.maxTotalThreadsPerMeshThreadgroup = std::max(1u, max_threads);
				if (desc.label != nullptr && desc.label[0] != '\0') {
					mdesc.label = [NSString stringWithUTF8String:desc.label];
				}
				ConfigureColorAttachments(mdesc.colorAttachments, desc);
				mdesc.depthAttachmentPixelFormat =
				    static_cast<MTLPixelFormat>(desc.depth_format);
				mdesc.stencilAttachmentPixelFormat =
				    static_cast<MTLPixelFormat>(desc.stencil_format);
				if (@available(macOS 15.0, *)) {
					pso = MetalPipelineBinaryArchive::Impl::CompilePipeline(
					    desc.binary_archive,
					    desc.binary_archive != nullptr ? desc.binary_archive->m_impl.get() : nullptr,
					    mdesc, MetalPipelineBinaryArchive::Impl::TaskKind::Mesh,
					    [&](MTLPipelineOption opts, NSError** fn_err) -> id {
						    return [device newRenderPipelineStateWithMeshDescriptor:mdesc
						                                                    options:opts
						                                                 reflection:nil
						                                                      error:fn_err];
					    },
					    desc.out_cache_hit, &err);
				} else {
					if (desc.out_cache_hit != nullptr) {
						*desc.out_cache_hit = false;
					}
					pso = [device newRenderPipelineStateWithMeshDescriptor:mdesc
					                                               options:MTLPipelineOptionNone
					                                            reflection:nil
					                                                 error:&err];
				}
			} else {
				SetError(out_error, "macOS 13.0+ is required for Metal mesh shaders");
				return nullptr;
			}
			if (pso == nil) {
				SetError(out_error, err ? err.localizedDescription.UTF8String
				                        : "newRenderPipelineStateWithMeshDescriptor failed");
				return nullptr;
			}
			return std::unique_ptr<MetalRenderPipeline>(new MetalRenderPipeline(
			    (__bridge_retained void*)pso, (__bridge_retained void*)vs_fn,
			    fs_fn != nil ? (__bridge_retained void*)fs_fn : nullptr, true, mesh_tg_x, mesh_tg_y,
			    mesh_tg_z));
		}

		MTLRenderPipelineDescriptor* pdesc = [MTLRenderPipelineDescriptor new];
		pdesc.vertexFunction               = vs_fn;
		pdesc.fragmentFunction             = fs_fn;
		pdesc.rasterSampleCount            = std::max(1u, desc.sample_count);
		if (desc.label != nullptr && desc.label[0] != '\0') {
			pdesc.label = [NSString stringWithUTF8String:desc.label];
		}
		ConfigureColorAttachments(pdesc.colorAttachments, desc);
		pdesc.depthAttachmentPixelFormat = static_cast<MTLPixelFormat>(desc.depth_format);
		pdesc.stencilAttachmentPixelFormat =
		    static_cast<MTLPixelFormat>(desc.stencil_format);

		if (!desc.is_rect_list &&
		    (!desc.vertex_attributes.empty() || !desc.vertex_layouts.empty())) {
			MTLVertexDescriptor* vdesc = [MTLVertexDescriptor new];
			for (const auto& attr: desc.vertex_attributes) {
				if (attr.location >= 31u || attr.format == 0u) {
					continue;
				}
				vdesc.attributes[attr.location].format = static_cast<MTLVertexFormat>(attr.format);
				vdesc.attributes[attr.location].offset = attr.offset;
				vdesc.attributes[attr.location].bufferIndex = attr.buffer_index;
			}
			for (const auto& lay: desc.vertex_layouts) {
				if (lay.buffer_index >= 31u) {
					continue;
				}
				if (lay.stride == 0) {
					uint32_t max_end = 16u;
					for (const auto& attr: desc.vertex_attributes) {
						if (attr.buffer_index == lay.buffer_index && attr.format != 0u) {
							max_end = std::max(max_end, attr.offset + 16u);
						}
					}
					vdesc.layouts[lay.buffer_index].stride       = (max_end + 3u) & ~3u;
					vdesc.layouts[lay.buffer_index].stepFunction = MTLVertexStepFunctionConstant;
					vdesc.layouts[lay.buffer_index].stepRate     = 0;
				} else {
					vdesc.layouts[lay.buffer_index].stride       = lay.stride;
					vdesc.layouts[lay.buffer_index].stepFunction =
					    lay.per_instance ? MTLVertexStepFunctionPerInstance
					                     : MTLVertexStepFunctionPerVertex;
					vdesc.layouts[lay.buffer_index].stepRate = 1;
				}
			}
			pdesc.vertexDescriptor = vdesc;
		}

		if (@available(macOS 11.0, *)) {
			// Depth-only render PSOs (fs == nullptr) cannot be added reliably to MTLBinaryArchive.
			auto* archive = (fs_fn != nil) ? desc.binary_archive : nullptr;
			pso           = MetalPipelineBinaryArchive::Impl::CompilePipeline(
			    archive,
			    archive != nullptr ? archive->m_impl.get() : nullptr, pdesc,
			    MetalPipelineBinaryArchive::Impl::TaskKind::Render,
			    [&](MTLPipelineOption opts, NSError** fn_err) -> id {
				    return [device newRenderPipelineStateWithDescriptor:pdesc
				                                                options:opts
				                                             reflection:nil
				                                                  error:fn_err];
			    },
			    desc.out_cache_hit, &err);
		} else {
			if (desc.out_cache_hit != nullptr) {
				*desc.out_cache_hit = false;
			}
			pso = [device newRenderPipelineStateWithDescriptor:pdesc error:&err];
		}
		if (pso == nil) {
			SetError(out_error, err ? err.localizedDescription.UTF8String
			                        : "newRenderPipelineStateWithDescriptor failed");
			return nullptr;
		}
		return std::unique_ptr<MetalRenderPipeline>(new MetalRenderPipeline(
		    (__bridge_retained void*)pso, (__bridge_retained void*)vs_fn,
		    fs_fn != nil ? (__bridge_retained void*)fs_fn : nullptr, false, 1, 1, 1));
	}
}

MetalRenderPipeline::~MetalRenderPipeline() {
	ReleaseRetained(m_pso);
	ReleaseRetained(m_vs_fn);
	ReleaseRetained(m_fs_fn);
}

uint64_t MetalRenderPipeline::ArgumentBufferLength(bool for_fragment,
                                                   uint32_t arg_buffer_slot) const {
	void* raw_fn = for_fragment ? m_fs_fn : m_vs_fn;
	if (raw_fn == nullptr) {
		return 0;
	}
	@autoreleasepool {
		id<MTLFunction>        fn  = (__bridge id<MTLFunction>)raw_fn;
		id<MTLArgumentEncoder> enc = [fn newArgumentEncoderWithBufferIndex:arg_buffer_slot];
		return enc != nil ? static_cast<uint64_t>(enc.encodedLength) : 0;
	}
}

bool MetalRenderPipeline::EncodeArgumentBuffer(bool for_fragment, uint32_t arg_buffer_slot,
                                               std::span<const MetalArgumentBufferItem> items,
                                               void* dst_mtl_buffer, uint64_t dst_offset,
                                               uint64_t* out_encoded_length,
                                               std::string* out_error) const {
	@autoreleasepool {
		id<MTLFunction> fn = (__bridge id<MTLFunction>)(for_fragment ? m_fs_fn : m_vs_fn);
		return EncodeArgumentBufferWithFunction(fn, arg_buffer_slot, items, dst_mtl_buffer,
		                                        dst_offset, out_encoded_length, out_error);
	}
}

// ============================================================================
// MetalCommandSession
// ============================================================================

MetalCommandSession::~MetalCommandSession() {
	EndActiveEncoder();
	ReleaseRetained(m_present_drawable);
	ReleaseRetained(m_arg_slab);
	for (void*& slab: m_retired_arg_slabs) {
		ReleaseRetained(slab);
	}
	m_retired_arg_slabs.clear();
	ReleaseRetained(m_cmd_buffer);
}

void MetalCommandSession::WaitForEvent(const MetalTimelineEvent* wait_event, uint64_t wait_tick) {
	if (m_cmd_buffer == nullptr || wait_event == nullptr || wait_event->NativeHandle() == nullptr ||
	    wait_tick == 0) {
		return;
	}
	@autoreleasepool {
		EndActiveEncoder();
		m_debug_waits.emplace_back(wait_event->NativeHandle(), wait_tick);
		id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
		[cmd encodeWaitForEvent:(__bridge id<MTLSharedEvent>)wait_event->NativeHandle()
		                  value:wait_tick];
	}
}

void MetalCommandSession::PresentDrawable(void* mtl_drawable) {
	ReleaseRetained(m_present_drawable);
	if (mtl_drawable == nullptr) {
		return;
	}
	@autoreleasepool {
		id<CAMetalDrawable> drawable = (__bridge id<CAMetalDrawable>)mtl_drawable;
		m_present_drawable           = (__bridge_retained void*)drawable;
	}
}

bool MetalCommandSession::Begin(void* mtl_command_queue, const MetalTimelineEvent* wait_event,
                                uint64_t wait_tick, std::string* out_error) {
	if (mtl_command_queue == nullptr || m_cmd_buffer != nullptr) {
		SetError(out_error, "invalid command queue or active session");
		return false;
	}
	@autoreleasepool {
		id<MTLCommandQueue>  queue = (__bridge id<MTLCommandQueue>)mtl_command_queue;
		id<MTLCommandBuffer> cmd;
		if (TraceCommandErrors()) {
			auto* desc = [MTLCommandBufferDescriptor new];
			desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
			cmd = [queue commandBufferWithDescriptor:desc];
		} else {
			cmd = [queue commandBuffer];
		}
		if (cmd == nil) {
			SetError(out_error, "commandBuffer returned nil");
			return false;
		}
		m_debug_waits.clear();
		m_debug_op_total = 0;
		m_active_cs_hash = 0;
		m_active_vs_hash = 0;
		m_active_fs_hash = 0;
		if (wait_event != nullptr && wait_event->NativeHandle() != nullptr) {
			m_debug_waits.emplace_back(wait_event->NativeHandle(), wait_tick);
			[cmd encodeWaitForEvent:(__bridge id<MTLSharedEvent>)wait_event->NativeHandle()
			                  value:wait_tick];
		}
		m_cmd_buffer = (__bridge_retained void*)cmd;
		return true;
	}
}

void MetalCommandSession::EndActiveEncoder() {
	if (m_blit_encoder != nullptr) {
		id<MTLBlitCommandEncoder> enc = (__bridge_transfer id<MTLBlitCommandEncoder>)m_blit_encoder;
		m_blit_encoder                = nullptr;
		[enc endEncoding];
	}
	if (m_compute_encoder != nullptr) {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge_transfer id<MTLComputeCommandEncoder>)m_compute_encoder;
		m_compute_encoder = nullptr;
		[enc endEncoding];
	}
	if (m_render_encoder != nullptr) {
		id<MTLRenderCommandEncoder> enc =
		    (__bridge_transfer id<MTLRenderCommandEncoder>)m_render_encoder;
		m_render_encoder = nullptr;
		[enc endEncoding];
	}
}

void* MetalCommandSession::EnsureBlitEncoder() {
	if (m_blit_encoder != nullptr) {
		return m_blit_encoder;
	}
	EndActiveEncoder();
	id<MTLCommandBuffer>      cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
	id<MTLBlitCommandEncoder> enc = [cmd blitCommandEncoder];
	m_blit_encoder                = (__bridge_retained void*)enc;
	return m_blit_encoder;
}

void* MetalCommandSession::EnsureComputeEncoder() {
	if (m_compute_encoder != nullptr) {
		return m_compute_encoder;
	}
	EndActiveEncoder();
	id<MTLCommandBuffer>         cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
	id<MTLComputeCommandEncoder> enc =
	    [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
	m_compute_encoder = (__bridge_retained void*)enc;
	return m_compute_encoder;
}

void MetalCommandSession::CopyBuffer(void* dst_mtl_buffer, uint64_t dst_offset,
                                     void* src_mtl_buffer, uint64_t src_offset, uint64_t size) {
	if (size == 0) {
		return;
	}
	RecordDebugOp(6, src_offset, dst_offset, static_cast<uint32_t>(size), 0, 0);
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc =
		    (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromBuffer:(__bridge id<MTLBuffer>)src_mtl_buffer
		          sourceOffset:static_cast<NSUInteger>(src_offset)
		              toBuffer:(__bridge id<MTLBuffer>)dst_mtl_buffer
		     destinationOffset:static_cast<NSUInteger>(dst_offset)
		                  size:static_cast<NSUInteger>(size)];
	}
}

bool MetalCommandSession::FillBuffer32(void* mtl_device, MetalBuffer& dst_buffer,
                                       uint64_t dst_offset, uint64_t size, uint32_t value,
                                       std::string* out_error) {
	if (size == 0) {
		return true;
	}
	if (((dst_offset | size) & 3u) != 0 || dst_offset + size > dst_buffer.Size()) {
		SetError(out_error, "FillBuffer32 requires dword alignment and valid bounds");
		return false;
	}
	const uint8_t b0 = static_cast<uint8_t>(value & 0xffu);
	if (value == (uint32_t {b0} * 0x01010101u)) {
		@autoreleasepool {
			id<MTLBlitCommandEncoder> enc =
			    (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
			[enc fillBuffer:(__bridge id<MTLBuffer>)dst_buffer.NativeHandle()
			          range:NSMakeRange(static_cast<NSUInteger>(dst_offset),
			                            static_cast<NSUInteger>(size))
			          value:b0];
		}
		return true;
	}
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
		id<MTLComputePipelineState> pso = GetFillKernelCache().Get(device, out_error);
		if (pso == nil) {
			return false;
		}
		const uint32_t count = static_cast<uint32_t>(size / sizeof(uint32_t));
		struct FillArgs {
			uint32_t count;
			uint32_t value;
		} args {count, value};
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc setComputePipelineState:pso];
		[enc setBuffer:(__bridge id<MTLBuffer>)dst_buffer.NativeHandle()
		        offset:static_cast<NSUInteger>(dst_offset)
		       atIndex:0];
		[enc setBytes:&args length:sizeof(args) atIndex:1];
		const NSUInteger width = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 256u);
		const NSUInteger tg    = (count + width - 1u) / width;
		[enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
		[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
	}
	return true;
}

void MetalCommandSession::UploadTexture2D(void* src_mtl_buffer, uint64_t src_offset,
                                          uint64_t bytes_per_row, uint64_t bytes_per_image,
                                          void* dst_mtl_texture, uint32_t mip, uint32_t slice,
                                          uint32_t width, uint32_t height, uint32_t depth) {
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc =
		    (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromBuffer:(__bridge id<MTLBuffer>)src_mtl_buffer
		               sourceOffset:static_cast<NSUInteger>(src_offset)
		          sourceBytesPerRow:static_cast<NSUInteger>(bytes_per_row)
		        sourceBytesPerImage:static_cast<NSUInteger>(bytes_per_image)
		                 sourceSize:MTLSizeMake(width, height, depth)
		                  toTexture:(__bridge id<MTLTexture>)dst_mtl_texture
		           destinationSlice:slice
		           destinationLevel:mip
		          destinationOrigin:MTLOriginMake(0, 0, 0)];
	}
}

void MetalCommandSession::ReadbackTexture2D(void* src_mtl_texture, uint32_t mip, uint32_t slice,
                                            uint32_t width, uint32_t height, void* dst_mtl_buffer,
                                            uint64_t dst_offset, uint64_t bytes_per_row) {
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc =
		    (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromTexture:(__bridge id<MTLTexture>)src_mtl_texture
		                 sourceSlice:slice
		                 sourceLevel:mip
		                sourceOrigin:MTLOriginMake(0, 0, 0)
		                  sourceSize:MTLSizeMake(width, height, 1)
		                    toBuffer:(__bridge id<MTLBuffer>)dst_mtl_buffer
		           destinationOffset:static_cast<NSUInteger>(dst_offset)
		      destinationBytesPerRow:static_cast<NSUInteger>(bytes_per_row)
		    destinationBytesPerImage:static_cast<NSUInteger>(bytes_per_row * height)];
	}
}

static MTLBlitOption ToBlitOption(uint32_t blit_option) {
	switch (blit_option) {
		case 1: return MTLBlitOptionDepthFromDepthStencil;
		case 2: return MTLBlitOptionStencilFromDepthStencil;
		default: return MTLBlitOptionNone;
	}
}

void MetalCommandSession::CopyBufferToTextureRegion(
    void* src_mtl_buffer, uint64_t src_offset, uint64_t bytes_per_row, uint64_t bytes_per_image,
    void* dst_mtl_texture, uint32_t mip, uint32_t slice, uint32_t dst_x, uint32_t dst_y,
    uint32_t dst_z, uint32_t width, uint32_t height, uint32_t depth, uint32_t blit_option) {
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc = (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromBuffer:(__bridge id<MTLBuffer>)src_mtl_buffer
		           sourceOffset:static_cast<NSUInteger>(src_offset)
		      sourceBytesPerRow:static_cast<NSUInteger>(bytes_per_row)
		    sourceBytesPerImage:static_cast<NSUInteger>(bytes_per_image)
		             sourceSize:MTLSizeMake(width, height, depth)
		              toTexture:(__bridge id<MTLTexture>)dst_mtl_texture
		       destinationSlice:slice
		       destinationLevel:mip
		      destinationOrigin:MTLOriginMake(dst_x, dst_y, dst_z)
		                options:ToBlitOption(blit_option)];
	}
}

void MetalCommandSession::CopyTextureToBufferRegion(
    void* src_mtl_texture, uint32_t mip, uint32_t slice, uint32_t src_x, uint32_t src_y,
    uint32_t src_z, uint32_t width, uint32_t height, uint32_t depth, void* dst_mtl_buffer,
    uint64_t dst_offset, uint64_t bytes_per_row, uint64_t bytes_per_image, uint32_t blit_option) {
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc = (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromTexture:(__bridge id<MTLTexture>)src_mtl_texture
		                 sourceSlice:slice
		                 sourceLevel:mip
		                sourceOrigin:MTLOriginMake(src_x, src_y, src_z)
		                  sourceSize:MTLSizeMake(width, height, depth)
		                    toBuffer:(__bridge id<MTLBuffer>)dst_mtl_buffer
		           destinationOffset:static_cast<NSUInteger>(dst_offset)
		      destinationBytesPerRow:static_cast<NSUInteger>(bytes_per_row)
		    destinationBytesPerImage:static_cast<NSUInteger>(bytes_per_image)
		                     options:ToBlitOption(blit_option)];
	}
}

void MetalCommandSession::CopyTextureRegion(void* src_mtl_texture, uint32_t src_slice,
                                            uint32_t src_mip, uint32_t src_x, uint32_t src_y,
                                            uint32_t src_z, void* dst_mtl_texture,
                                            uint32_t dst_slice, uint32_t dst_mip, uint32_t dst_x,
                                            uint32_t dst_y, uint32_t dst_z, uint32_t width,
                                            uint32_t height, uint32_t depth) {
	@autoreleasepool {
		id<MTLBlitCommandEncoder> enc = (__bridge id<MTLBlitCommandEncoder>)EnsureBlitEncoder();
		[enc copyFromTexture:(__bridge id<MTLTexture>)src_mtl_texture
		         sourceSlice:src_slice
		         sourceLevel:src_mip
		        sourceOrigin:MTLOriginMake(src_x, src_y, src_z)
		          sourceSize:MTLSizeMake(width, height, depth)
		           toTexture:(__bridge id<MTLTexture>)dst_mtl_texture
		    destinationSlice:dst_slice
		    destinationLevel:dst_mip
		   destinationOrigin:MTLOriginMake(dst_x, dst_y, dst_z)];
	}
}

void MetalCommandSession::ResolveTexture2D(void* src_mtl_texture, uint32_t src_slice,
                                           uint32_t src_mip, void* dst_mtl_texture,
                                           uint32_t dst_slice, uint32_t dst_mip, uint32_t width,
                                           uint32_t height, uint32_t layer_count) {
	@autoreleasepool {
		EndActiveEncoder();
		id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
		id<MTLTexture>       src = (__bridge id<MTLTexture>)src_mtl_texture;
		id<MTLTexture>       dst = (__bridge id<MTLTexture>)dst_mtl_texture;
		for (uint32_t layer = 0; layer < layer_count; ++layer) {
			MTLRenderPassDescriptor* rp            = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture         = src;
			rp.colorAttachments[0].slice           = src_slice + layer;
			rp.colorAttachments[0].level           = src_mip;
			rp.colorAttachments[0].resolveTexture  = dst;
			rp.colorAttachments[0].resolveSlice    = dst_slice + layer;
			rp.colorAttachments[0].resolveLevel    = dst_mip;
			rp.colorAttachments[0].loadAction      = MTLLoadActionLoad;
			rp.colorAttachments[0].storeAction     = MTLStoreActionMultisampleResolve;
			rp.renderTargetWidth                   = width;
			rp.renderTargetHeight                  = height;
			id<MTLRenderCommandEncoder> enc        = [cmd renderCommandEncoderWithDescriptor:rp];
			[enc endEncoding];
		}
	}
}

void MetalCommandSession::ClearTextureColor(void* mtl_texture_view, uint32_t width, uint32_t height,
                                            uint32_t base_mip, uint32_t mip_levels,
                                            uint32_t base_slice, uint32_t slice_count, bool is_3d,
                                            const double rgba[4]) {
	if (mtl_texture_view == nullptr || mip_levels == 0 || slice_count == 0) {
		return;
	}
	@autoreleasepool {
		EndActiveEncoder();
		id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
		id<MTLTexture>       tex = (__bridge id<MTLTexture>)mtl_texture_view;
		if ((tex.usage & MTLTextureUsageRenderTarget) == 0) {
			return;
		}
		for (uint32_t m = 0; m < mip_levels; ++m) {
			const uint32_t mip   = base_mip + m;
			const uint32_t mip_w = std::max(width >> mip, 1u);
			const uint32_t mip_h = std::max(height >> mip, 1u);
			for (uint32_t s = 0; s < slice_count; ++s) {
				MTLRenderPassDescriptor* rp     = [MTLRenderPassDescriptor renderPassDescriptor];
				rp.colorAttachments[0].texture  = tex;
				rp.colorAttachments[0].level    = mip;
				if (is_3d) {
					rp.colorAttachments[0].depthPlane = base_slice + s;
				} else {
					rp.colorAttachments[0].slice = base_slice + s;
				}
				rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
				rp.colorAttachments[0].storeAction = MTLStoreActionStore;
				rp.colorAttachments[0].clearColor =
				    MTLClearColorMake(rgba[0], rgba[1], rgba[2], rgba[3]);
				rp.renderTargetWidth            = mip_w;
				rp.renderTargetHeight           = mip_h;
				id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
				[enc endEncoding];
			}
		}
	}
}

void MetalCommandSession::ClearTextureDepthStencil(void* mtl_texture_view, uint32_t width,
                                                   uint32_t height, uint32_t base_mip,
                                                   uint32_t mip_levels, uint32_t base_slice,
                                                   uint32_t slice_count, bool clear_depth,
                                                   double depth_val, bool clear_stencil,
                                                   uint32_t stencil_val) {
	if (mtl_texture_view == nullptr || mip_levels == 0 || slice_count == 0 ||
	    (!clear_depth && !clear_stencil)) {
		return;
	}
	@autoreleasepool {
		EndActiveEncoder();
		id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
		id<MTLTexture>       tex = (__bridge id<MTLTexture>)mtl_texture_view;
		for (uint32_t m = 0; m < mip_levels; ++m) {
			const uint32_t mip   = base_mip + m;
			const uint32_t mip_w = std::max(width >> mip, 1u);
			const uint32_t mip_h = std::max(height >> mip, 1u);
			for (uint32_t s = 0; s < slice_count; ++s) {
				MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
				if (clear_depth) {
					rp.depthAttachment.texture     = tex;
					rp.depthAttachment.level       = mip;
					rp.depthAttachment.slice       = base_slice + s;
					rp.depthAttachment.loadAction  = MTLLoadActionClear;
					rp.depthAttachment.storeAction = MTLStoreActionStore;
					rp.depthAttachment.clearDepth  = depth_val;
				}
				if (clear_stencil) {
					rp.stencilAttachment.texture      = tex;
					rp.stencilAttachment.level        = mip;
					rp.stencilAttachment.slice        = base_slice + s;
					rp.stencilAttachment.loadAction   = MTLLoadActionClear;
					rp.stencilAttachment.storeAction  = MTLStoreActionStore;
					rp.stencilAttachment.clearStencil = stencil_val;
				}
				rp.renderTargetWidth            = mip_w;
				rp.renderTargetHeight           = mip_h;
				id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
				[enc endEncoding];
			}
		}
	}
}

void MetalCommandSession::BeginRenderPass(const MetalRenderPassDesc& desc) {
	RecordDebugOp(8, 0, 0, desc.width, desc.height, desc.color_count);
	@autoreleasepool {
		EndActiveEncoder();
		id<MTLCommandBuffer>     cmd = (__bridge id<MTLCommandBuffer>)m_cmd_buffer;
		MTLRenderPassDescriptor* rp  = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.renderTargetWidth         = desc.width;
		rp.renderTargetHeight        = desc.height;
		if (desc.layers > 1) {
			rp.renderTargetArrayLength = desc.layers;
		}
		if (desc.color_count == 0 && !desc.depth_stencil.has_depth &&
		    !desc.depth_stencil.has_stencil) {
			rp.defaultRasterSampleCount = std::max(1u, desc.default_sample_count);
		}
		for (uint32_t i = 0; i < desc.color_count && i < 8u; ++i) {
			if (desc.colors[i].texture_view == nullptr) {
				continue;
			}
			id<MTLTexture> ctex = (__bridge id<MTLTexture>)desc.colors[i].texture_view;
			rp.colorAttachments[i].texture = ctex;
			rp.colorAttachments[i].loadAction =
			    desc.colors[i].clear ? MTLLoadActionClear : MTLLoadActionLoad;
			rp.colorAttachments[i].storeAction = MTLStoreActionStore;
			if (desc.colors[i].clear && desc.colors[i].has_clear_u32) {
				const MTLPixelFormat pf = ctex.pixelFormat;
				const bool is_uint =
				    (pf == MTLPixelFormatR8Uint || pf == MTLPixelFormatR16Uint ||
				     pf == MTLPixelFormatRG8Uint || pf == MTLPixelFormatR32Uint ||
				     pf == MTLPixelFormatRG16Uint || pf == MTLPixelFormatRGBA8Uint ||
				     pf == MTLPixelFormatRGB10A2Uint || pf == MTLPixelFormatRG32Uint ||
				     pf == MTLPixelFormatRGBA16Uint || pf == MTLPixelFormatRGBA32Uint);
				const bool is_sint =
				    (pf == MTLPixelFormatR8Sint || pf == MTLPixelFormatR16Sint ||
				     pf == MTLPixelFormatRG8Sint || pf == MTLPixelFormatR32Sint ||
				     pf == MTLPixelFormatRG16Sint || pf == MTLPixelFormatRGBA8Sint ||
				     pf == MTLPixelFormatRG32Sint || pf == MTLPixelFormatRGBA16Sint ||
				     pf == MTLPixelFormatRGBA32Sint);
				if (is_uint) {
					rp.colorAttachments[i].clearColor = MTLClearColorMake(
					    desc.colors[i].clear_u32[0], desc.colors[i].clear_u32[1],
					    desc.colors[i].clear_u32[2], desc.colors[i].clear_u32[3]);
				} else if (is_sint) {
					rp.colorAttachments[i].clearColor = MTLClearColorMake(
					    static_cast<int32_t>(desc.colors[i].clear_u32[0]),
					    static_cast<int32_t>(desc.colors[i].clear_u32[1]),
					    static_cast<int32_t>(desc.colors[i].clear_u32[2]),
					    static_cast<int32_t>(desc.colors[i].clear_u32[3]));
				} else {
					rp.colorAttachments[i].clearColor = MTLClearColorMake(
					    desc.colors[i].clear_rgba[0], desc.colors[i].clear_rgba[1],
					    desc.colors[i].clear_rgba[2], desc.colors[i].clear_rgba[3]);
				}
			} else {
				rp.colorAttachments[i].clearColor = MTLClearColorMake(
				    desc.colors[i].clear_rgba[0], desc.colors[i].clear_rgba[1],
				    desc.colors[i].clear_rgba[2], desc.colors[i].clear_rgba[3]);
			}
		}
		if (desc.depth_stencil.has_depth && desc.depth_stencil.texture_view != nullptr) {
			rp.depthAttachment.texture =
			    (__bridge id<MTLTexture>)desc.depth_stencil.texture_view;
			rp.depthAttachment.loadAction =
			    desc.depth_stencil.clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
			rp.depthAttachment.storeAction = MTLStoreActionStore;
			rp.depthAttachment.clearDepth  = desc.depth_stencil.depth_clear;
		}
		if (desc.depth_stencil.has_stencil && desc.depth_stencil.texture_view != nullptr) {
			rp.stencilAttachment.texture =
			    (__bridge id<MTLTexture>)desc.depth_stencil.texture_view;
			rp.stencilAttachment.loadAction =
			    desc.depth_stencil.clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
			rp.stencilAttachment.storeAction  = MTLStoreActionStore;
			rp.stencilAttachment.clearStencil = desc.depth_stencil.stencil_clear;
		}
		id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
		m_render_encoder                = (__bridge_retained void*)enc;
	}
}

void MetalCommandSession::EndRenderPass() {
	if (m_render_encoder != nullptr) {
		id<MTLRenderCommandEncoder> enc =
		    (__bridge_transfer id<MTLRenderCommandEncoder>)m_render_encoder;
		m_render_encoder = nullptr;
		[enc endEncoding];
	}
}

void MetalCommandSession::SetRenderPipeline(const MetalRenderPipeline& pipeline) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	id<MTLRenderPipelineState>  pso = (__bridge id<MTLRenderPipelineState>)pipeline.PipelineHandle();
	[enc setRenderPipelineState:pso];
	m_mesh_tg_x = pipeline.MeshThreadgroupX();
	m_mesh_tg_y = pipeline.MeshThreadgroupY();
	m_mesh_tg_z = pipeline.MeshThreadgroupZ();
	m_active_vs_hash = pipeline.VertexOrMeshHash();
	m_active_fs_hash = pipeline.FragmentHash();
}

void MetalCommandSession::SetDepthStencilState(void* mtl_device,
                                               const MetalDepthStencilDesc& desc) {
	if (m_render_encoder == nullptr || mtl_device == nullptr) return;
	@autoreleasepool {
		id<MTLDevice>            device = (__bridge id<MTLDevice>)mtl_device;
		id<MTLDepthStencilState> state  = GetDepthStencilCache().Get(device, desc);
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc setDepthStencilState:state];
	}
}

void MetalCommandSession::SetViewport(double x, double y, double w, double h, double znear,
                                      double zfar) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setViewport:MTLViewport {x, y, w, h, znear, zfar}];
}

void MetalCommandSession::SetScissor(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setScissorRect:MTLScissorRect {x, y, w, h}];
}

void MetalCommandSession::SetStencilReferences(uint32_t front_ref, uint32_t back_ref) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setStencilFrontReferenceValue:front_ref backReferenceValue:back_ref];
}

void MetalCommandSession::SetBlendColor(float r, float g, float b, float a) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setBlendColorRed:r green:g blue:b alpha:a];
}

void MetalCommandSession::SetDepthBias(float constant_bias, float slope_scale, float clamp) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setDepthBias:constant_bias slopeScale:slope_scale clamp:clamp];
}

void MetalCommandSession::SetCullMode(uint32_t cull_mode) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setCullMode:static_cast<MTLCullMode>(cull_mode)];
}

void MetalCommandSession::SetFrontFacing(uint32_t winding) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setFrontFacingWinding:static_cast<MTLWinding>(winding)];
}

void MetalCommandSession::SetFillMode(bool wireframe) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setTriangleFillMode:wireframe ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
}

void MetalCommandSession::SetDepthClip(bool clip_enable) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setDepthClipMode:clip_enable ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
}

void MetalCommandSession::SetVertexBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setVertexBuffer:(__bridge id<MTLBuffer>)mtl_buffer
	              offset:static_cast<NSUInteger>(offset)
	             atIndex:slot];
}

void MetalCommandSession::SetVertexBytes(const void* data, size_t size, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setVertexBytes:data length:size atIndex:slot];
}

void MetalCommandSession::SetMeshBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	if (@available(macOS 13.0, *)) {
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc setMeshBuffer:(__bridge id<MTLBuffer>)mtl_buffer
		            offset:static_cast<NSUInteger>(offset)
		           atIndex:slot];
	}
}

void MetalCommandSession::SetMeshBytes(const void* data, size_t size, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	if (@available(macOS 13.0, *)) {
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc setMeshBytes:data length:size atIndex:slot];
	}
}

void MetalCommandSession::SetMeshTexture(void* mtl_texture, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	if (@available(macOS 13.0, *)) {
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc setMeshTexture:(__bridge id<MTLTexture>)mtl_texture atIndex:slot];
	}
}

void MetalCommandSession::SetMeshSampler(void* mtl_sampler, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	if (@available(macOS 13.0, *)) {
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc setMeshSamplerState:(__bridge id<MTLSamplerState>)mtl_sampler atIndex:slot];
	}
}

void MetalCommandSession::SetFragmentBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setFragmentBuffer:(__bridge id<MTLBuffer>)mtl_buffer
	                offset:static_cast<NSUInteger>(offset)
	               atIndex:slot];
}

void MetalCommandSession::SetFragmentBytes(const void* data, size_t size, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setFragmentBytes:data length:size atIndex:slot];
}

void MetalCommandSession::SetFragmentTexture(void* mtl_texture, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setFragmentTexture:(__bridge id<MTLTexture>)mtl_texture atIndex:slot];
}

void MetalCommandSession::SetFragmentSampler(void* mtl_sampler, uint32_t slot) {
	if (m_render_encoder == nullptr) return;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc setFragmentSamplerState:(__bridge id<MTLSamplerState>)mtl_sampler atIndex:slot];
}

void MetalCommandSession::UseRenderResources(std::span<void* const> mtl_resources, bool writable,
                                             bool vertex_stage, bool fragment_stage,
                                             bool mesh_stage) {
	if (m_render_encoder == nullptr || mtl_resources.empty()) return;
	MTLRenderStages stages = 0;
	if (vertex_stage) stages |= MTLRenderStageVertex;
	if (fragment_stage) stages |= MTLRenderStageFragment;
	if (mesh_stage) {
		if (@available(macOS 13.0, *)) {
			stages |= MTLRenderStageMesh;
		}
	}
	if (stages == 0) return;
	const MTLResourceUsage usage =
	    writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc useResources:reinterpret_cast<const id<MTLResource> __unsafe_unretained*>(
	                      mtl_resources.data())
	            count:mtl_resources.size()
	            usage:usage
	           stages:stages];
}

void MetalCommandSession::DrawPrimitives(uint32_t primitive_type, uint32_t vertex_start,
                                         uint32_t vertex_count, uint32_t instance_count,
                                         uint32_t base_instance) {
	if (m_render_encoder == nullptr || vertex_count == 0 || instance_count == 0) return;
	RecordDebugOp(3, m_active_vs_hash, m_active_fs_hash, primitive_type, vertex_count, instance_count);
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc drawPrimitives:static_cast<MTLPrimitiveType>(primitive_type)
	        vertexStart:vertex_start
	        vertexCount:vertex_count
	      instanceCount:instance_count
	       baseInstance:base_instance];
}

void MetalCommandSession::DrawIndexedPrimitives(uint32_t primitive_type, uint32_t index_count,
                                                uint32_t index_type_is_u32, void* index_mtl_buffer,
                                                uint64_t index_offset, uint32_t instance_count,
                                                int32_t base_vertex, uint32_t base_instance) {
	if (m_render_encoder == nullptr || index_mtl_buffer == nullptr || index_count == 0 ||
	    instance_count == 0) {
		return;
	}
	RecordDebugOp(4, m_active_vs_hash, m_active_fs_hash, primitive_type, index_count, instance_count);
	id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
	[enc drawIndexedPrimitives:static_cast<MTLPrimitiveType>(primitive_type)
	                indexCount:index_count
	                 indexType:index_type_is_u32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
	               indexBuffer:(__bridge id<MTLBuffer>)index_mtl_buffer
	         indexBufferOffset:static_cast<NSUInteger>(index_offset)
	             instanceCount:instance_count
	                baseVertex:base_vertex
	              baseInstance:base_instance];
}

void MetalCommandSession::DrawMeshThreadgroups(uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
	if (m_render_encoder == nullptr || tg_x == 0 || tg_y == 0 || tg_z == 0) return;
	RecordDebugOp(5, m_active_vs_hash, m_active_fs_hash, tg_x, tg_y, tg_z);
	if (@available(macOS 13.0, *)) {
		id<MTLRenderCommandEncoder> enc = (__bridge id<MTLRenderCommandEncoder>)m_render_encoder;
		[enc drawMeshThreadgroups:MTLSizeMake(tg_x, tg_y, tg_z)
		    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
		      threadsPerMeshThreadgroup:MTLSizeMake(m_mesh_tg_x, m_mesh_tg_y, m_mesh_tg_z)];
	}
}

void MetalCommandSession::SetComputePipeline(const MetalComputePipeline& pipeline) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipeline.PipelineHandle();
		[enc setComputePipelineState:pso];
		m_compute_tg_x = pipeline.ThreadgroupX();
		m_compute_tg_y = pipeline.ThreadgroupY();
		m_compute_tg_z = pipeline.ThreadgroupZ();
		m_active_cs_hash = pipeline.DebugHash();
	}
}

void MetalCommandSession::SetComputeBuffer(void* mtl_buffer, uint64_t offset, uint32_t slot) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc setBuffer:(__bridge id<MTLBuffer>)mtl_buffer
		        offset:static_cast<NSUInteger>(offset)
		       atIndex:slot];
	}
}

void MetalCommandSession::SetComputeBytes(const void* data, size_t size, uint32_t slot) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc setBytes:data length:size atIndex:slot];
	}
}

void MetalCommandSession::SetComputeTexture(void* mtl_texture, uint32_t slot) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc setTexture:(__bridge id<MTLTexture>)mtl_texture atIndex:slot];
	}
}

void MetalCommandSession::SetComputeSampler(void* mtl_sampler, uint32_t slot) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc setSamplerState:(__bridge id<MTLSamplerState>)mtl_sampler atIndex:slot];
	}
}

void MetalCommandSession::UseComputeResource(void* mtl_resource, bool writable) {
	if (mtl_resource == nullptr) {
		return;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		const MTLResourceUsage usage =
		    writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
		[enc useResource:(__bridge id<MTLResource>)mtl_resource usage:usage];
	}
}

void MetalCommandSession::UseComputeResources(std::span<void* const> mtl_resources, bool writable) {
	if (mtl_resources.empty()) {
		return;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		const MTLResourceUsage usage =
		    writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
		[enc useResources:reinterpret_cast<const id<MTLResource> __unsafe_unretained*>(
		                      mtl_resources.data())
		            count:mtl_resources.size()
		            usage:usage];
	}
}

void MetalCommandSession::ComputeMemoryBarrier(bool buffers, bool textures) {
	if (!buffers && !textures) {
		return;
	}
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		MTLBarrierScope scope = 0;
		if (buffers) scope |= MTLBarrierScopeBuffers;
		if (textures) scope |= MTLBarrierScopeTextures;
		[enc memoryBarrierWithScope:scope];
	}
}

void MetalCommandSession::DispatchThreadgroups(uint32_t tg_x, uint32_t tg_y, uint32_t tg_z) {
	RecordDebugOp(1, m_active_cs_hash, 0, tg_x, tg_y, tg_z);
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		[enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, tg_z)
		    threadsPerThreadgroup:MTLSizeMake(m_compute_tg_x, m_compute_tg_y, m_compute_tg_z)];
	}
}

void MetalCommandSession::DispatchThreadgroupsIndirect(void* indirect_mtl_buffer, uint64_t offset) {
	@autoreleasepool {
		id<MTLComputeCommandEncoder> enc =
		    (__bridge id<MTLComputeCommandEncoder>)EnsureComputeEncoder();
		id<MTLBuffer> ibuf = (__bridge id<MTLBuffer>)indirect_mtl_buffer;
		uint32_t x = 0, y = 0, z = 0;
		if (ibuf != nil && ibuf.storageMode == MTLStorageModeShared && ibuf.contents != nullptr &&
		    offset + 12 <= ibuf.length) {
			const auto* p = reinterpret_cast<const uint32_t*>(
			    static_cast<const uint8_t*>(ibuf.contents) + offset);
			x = p[0];
			y = p[1];
			z = p[2];
		}
		RecordDebugOp(2, m_active_cs_hash, offset, x, y, z);
		[enc dispatchThreadgroupsWithIndirectBuffer:ibuf
		                       indirectBufferOffset:static_cast<NSUInteger>(offset)
		                      threadsPerThreadgroup:MTLSizeMake(m_compute_tg_x, m_compute_tg_y,
		                                                        m_compute_tg_z)];
	}
}

bool MetalCommandSession::AllocateArgumentSlice(void* mtl_device, uint64_t size,
                                                void*& out_mtl_buffer, uint64_t& out_offset,
                                                void** out_mapped_ptr) {
	if (mtl_device == nullptr || size == 0) {
		return false;
	}
	const uint64_t aligned_size = (size + 255ull) & ~255ull;
	const uint64_t offset       = (m_arg_slab_offset + 255ull) & ~255ull;
	if (m_arg_slab != nullptr && offset + aligned_size <= m_arg_slab_size) {
		id<MTLBuffer> buf = (__bridge id<MTLBuffer>)m_arg_slab;
		out_mtl_buffer    = m_arg_slab;
		out_offset        = offset;
		m_arg_slab_offset = offset + aligned_size;
		if (out_mapped_ptr != nullptr) {
			*out_mapped_ptr =
			    buf.contents != nullptr ? static_cast<uint8_t*>(buf.contents) + offset : nullptr;
		}
		return true;
	}
	@autoreleasepool {
		if (m_arg_slab != nullptr) {
			m_retired_arg_slabs.push_back(m_arg_slab);
			m_arg_slab = nullptr;
		}
		const uint64_t cap = std::max<uint64_t>(65536ull, aligned_size);
		id<MTLDevice>  dev = (__bridge id<MTLDevice>)mtl_device;
		id<MTLBuffer>  buf =
		    [dev newBufferWithLength:static_cast<NSUInteger>(cap)
		                     options:(MTLResourceStorageModeShared |
		                              MTLResourceHazardTrackingModeTracked)];
		if (buf == nil) {
			return false;
		}
		buf.label         = @"KytyArgSlab";
		m_arg_slab        = (__bridge_retained void*)buf;
		m_arg_slab_size   = cap;
		m_arg_slab_offset = aligned_size;
		out_mtl_buffer    = m_arg_slab;
		out_offset        = 0;
		if (out_mapped_ptr != nullptr) {
			*out_mapped_ptr = buf.contents;
		}
		return true;
	}
}

bool MetalCommandSession::Commit(const MetalTimelineEvent* signal_event, uint64_t signal_tick,
                                 bool wait_until_completed, std::string* out_error) {
	if (m_cmd_buffer == nullptr) {
		SetError(out_error, "no active Metal command buffer");
		return false;
	}
	@autoreleasepool {
		EndActiveEncoder();
		id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)m_cmd_buffer;
		m_cmd_buffer             = nullptr;
		if (m_present_drawable != nullptr) {
			RecordDebugOp(9, 0, 0, 0, 0, 0);
			id<CAMetalDrawable> drawable =
			    (__bridge_transfer id<CAMetalDrawable>)m_present_drawable;
			m_present_drawable = nullptr;
			[cmd presentDrawable:drawable];
		}
		if (signal_event != nullptr && signal_event->NativeHandle() != nullptr) {
			[cmd encodeSignalEvent:(__bridge id<MTLSharedEvent>)signal_event->NativeHandle()
			                   value:signal_tick];
		}
		void* const event_id = signal_event != nullptr ? signal_event->NativeHandle() : nullptr;
		uint64_t    commit_seq = 0;
		{
			auto&           reg = PendingCommits();
			std::lock_guard lock(reg.mutex);
			commit_seq = reg.next_seq++;
			reg.entries.push_back({commit_seq, (__bridge_retained void*)cmd, event_id,
			                       signal_tick, std::move(m_debug_waits), m_debug_op_total,
			                       m_debug_ops});
		}
		m_debug_op_total = 0;
		m_debug_waits.clear();
		const bool trace_errors = TraceCommandErrors();
		[cmd addCompletedHandler:^(id<MTLCommandBuffer> finished) {
			if (trace_errors && finished.status == MTLCommandBufferStatusError) {
				NSError* error = finished.error;
				std::fprintf(stderr, "[metal-error] event=%p tick=%llu %s (%ld): %s\n",
				             event_id, signal_tick, error.domain.UTF8String, (long)error.code,
				             error.localizedDescription.UTF8String);
				for (id<MTLCommandBufferEncoderInfo> info in
				     error.userInfo[MTLCommandBufferEncoderInfoErrorKey]) {
					if (info.errorState == MTLCommandEncoderErrorStateFaulted ||
					    info.errorState == MTLCommandEncoderErrorStateAffected) {
						std::fprintf(stderr, "[metal-error] encoder=%s state=%ld\n",
						             info.label.UTF8String, (long)info.errorState);
					}
				}
			}
			void* released = nullptr;
			{
				auto&           reg = PendingCommits();
				std::lock_guard lock(reg.mutex);
				for (size_t i = 0; i < reg.entries.size(); ++i) {
					if (reg.entries[i].seq == commit_seq) {
						released      = reg.entries[i].cmd;
						reg.entries[i] = std::move(reg.entries.back());
						reg.entries.pop_back();
						break;
					}
				}
			}
			if (released != nullptr) {
				CFBridgingRelease(released);
			}
		}];
		[cmd commit];
		ReleaseRetained(m_arg_slab);
		for (void*& slab: m_retired_arg_slabs) {
			ReleaseRetained(slab);
		}
		m_retired_arg_slabs.clear();
		m_arg_slab_offset = 0;
		m_arg_slab_size   = 0;
		if (wait_until_completed) {
			[cmd waitUntilCompleted];
			if (cmd.status == MTLCommandBufferStatusError) {
				SetError(out_error,
				         cmd.error ? cmd.error.localizedDescription.UTF8String
				                   : "Metal command buffer execution failed");
				return false;
			}
		}
		return true;
	}
}

uint64_t MetalGetCurrentAllocatedSize(void* mtl_device) noexcept {
	if (mtl_device == nullptr) {
		return 0;
	}
	id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
	return static_cast<uint64_t>(device.currentAllocatedSize);
}

void MetalGetLayerDrawableSize(void* ca_metal_layer, uint32_t* out_width,
                               uint32_t* out_height) noexcept {
	if (out_width != nullptr) {
		*out_width = 0;
	}
	if (out_height != nullptr) {
		*out_height = 0;
	}
	if (ca_metal_layer == nullptr) {
		return;
	}
	@autoreleasepool {
		CAMetalLayer*  layer = (__bridge CAMetalLayer*)ca_metal_layer;
		const CGSize   size  = layer.drawableSize;
		if (out_width != nullptr && size.width > 0.0) {
			*out_width = static_cast<uint32_t>(size.width);
		}
		if (out_height != nullptr && size.height > 0.0) {
			*out_height = static_cast<uint32_t>(size.height);
		}
	}
}

void MetalSetLayerDisplaySync(void* ca_metal_layer, bool enabled) noexcept {
	if (ca_metal_layer == nullptr) {
		return;
	}
	@autoreleasepool {
		CAMetalLayer* layer = (__bridge CAMetalLayer*)ca_metal_layer;
		if (@available(macOS 10.13, *)) {
			layer.displaySyncEnabled = enabled ? YES : NO;
		}
	}
}

bool MetalAcquireNextDrawable(void* ca_metal_layer, void** out_drawable, void** out_texture,
                              uint32_t* out_width, uint32_t* out_height) noexcept {
	if (out_drawable != nullptr) {
		*out_drawable = nullptr;
	}
	if (out_texture != nullptr) {
		*out_texture = nullptr;
	}
	if (out_width != nullptr) {
		*out_width = 0;
	}
	if (out_height != nullptr) {
		*out_height = 0;
	}
	if (ca_metal_layer == nullptr || out_drawable == nullptr || out_texture == nullptr) {
		return false;
	}
	@autoreleasepool {
		CAMetalLayer*       layer    = (__bridge CAMetalLayer*)ca_metal_layer;
		id<CAMetalDrawable> drawable = [layer nextDrawable];
		if (drawable == nil || drawable.texture == nil) {
			return false;
		}
		id<MTLTexture> tex = drawable.texture;
		*out_texture       = (__bridge void*)tex;
		if (out_width != nullptr) {
			*out_width = static_cast<uint32_t>(tex.width);
		}
		if (out_height != nullptr) {
			*out_height = static_cast<uint32_t>(tex.height);
		}
		*out_drawable = (__bridge_retained void*)drawable;
		return true;
	}
}

void MetalReleaseDrawable(void** in_out_drawable) noexcept {
	if (in_out_drawable != nullptr) {
		ReleaseRetained(*in_out_drawable);
	}
}

void MetalWaitQueueIdle(void* mtl_command_queue) noexcept {
	if (mtl_command_queue == nullptr) {
		return;
	}
	@autoreleasepool {
		id<MTLCommandQueue>  queue = (__bridge id<MTLCommandQueue>)mtl_command_queue;
		id<MTLCommandBuffer> cmd   = [queue commandBuffer];
		if (cmd != nil) {
			[cmd commit];
			[cmd waitUntilCompleted];
		}
	}
}

void MetalDumpPendingCommandBuffers(const MetalTimelineEvent* wait_event,
                                    uint64_t target_tick,
                                    uint32_t waited_seconds) noexcept {
	std::vector<PendingCommitEntry> snapshot;
	{
		auto&           reg = PendingCommits();
		std::lock_guard lock(reg.mutex);
		snapshot.reserve(reg.entries.size());
		for (const auto& entry: reg.entries) {
			if (entry.cmd != nullptr) {
				CFRetain(entry.cmd);
			}
			snapshot.push_back(entry);
		}
	}
	const void*    ev_handle = wait_event != nullptr ? wait_event->NativeHandle() : nullptr;
	const uint64_t cur_val   = wait_event != nullptr ? wait_event->SignaledValue() : 0;
	std::fprintf(stderr,
	             "[metal-wait-stall] waited=%us target_event=%p target_tick=%llu signaled=%llu pending=%zu\n",
	             waited_seconds, ev_handle, target_tick, cur_val, snapshot.size());
	@autoreleasepool {
		for (auto& entry: snapshot) {
			id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)entry.cmd;
			entry.cmd                = nullptr;
			const long   status      = cmd != nil ? static_cast<long>(cmd.status) : -1;
			const char*  err_str     = (cmd != nil && cmd.error != nil)
			                               ? cmd.error.localizedDescription.UTF8String
			                               : "none";
			std::fprintf(stderr,
			             "  pending seq=%llu status=%ld signal=(%p,%llu) waits=%zu err=%s\n",
			             entry.seq, status, entry.signal_event, entry.signal_tick,
			             entry.waits.size(), err_str);
			for (size_t wi = 0; wi < entry.waits.size(); ++wi) {
				std::fprintf(stderr, "    wait[%zu]=(%p,%llu)\n", wi, entry.waits[wi].first,
				             entry.waits[wi].second);
			}
			const uint32_t shown = std::min<uint32_t>(entry.debug_op_total, 64u);
			const uint32_t start = entry.debug_op_total > 64u ? entry.debug_op_total - 64u : 0u;
			std::fprintf(stderr, "    ops total=%u shown=%u:\n", entry.debug_op_total, shown);
			for (uint32_t oi = start; oi < entry.debug_op_total; ++oi) {
				const auto& op = entry.debug_ops[oi % 64u];
				std::fprintf(stderr,
				             "      op[%u] kind=%u id=0x%016llx id2=0x%016llx a=%u b=%u c=%u\n",
				             oi, static_cast<unsigned>(op.kind),
				             static_cast<unsigned long long>(op.id),
				             static_cast<unsigned long long>(op.id2), op.a, op.b, op.c);
			}
		}
	}
	std::fflush(stderr);
}

std::string MetalDeviceArchiveSignature(void* mtl_device) {
	if (mtl_device == nullptr) {
		return {};
	}
	@autoreleasepool {
		id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
		const char*   name   = device.name != nil ? device.name.UTF8String : "UnknownGPU";
		NSString*     os_ver = [[NSProcessInfo processInfo] operatingSystemVersionString];
		const char*   os_str = os_ver != nil ? os_ver.UTF8String : "UnknownOS";
		std::string   sig    = "KytyMetalPA2:";
		sig += name;
		sig += ':';
		sig += std::to_string(device.registryID);
		sig += ':';
		sig += os_str;
		sig += '\n';
		return sig;
	}
}

MetalPipelineBinaryArchive::MetalPipelineBinaryArchive(std::unique_ptr<Impl> impl)
    : m_impl(std::move(impl)) {}

MetalPipelineBinaryArchive::~MetalPipelineBinaryArchive() {
	if (m_impl != nullptr) {
		m_impl->Shutdown();
	}
}

void* MetalPipelineBinaryArchive::NativeHandle() const noexcept {
	if (m_impl == nullptr) {
		return nullptr;
	}
	std::lock_guard<std::mutex> lock(m_impl->state_mutex);
	if (m_impl->write_archive != nil) {
		return (__bridge void*)m_impl->write_archive;
	}
	if (!m_impl->read_archives.empty()) {
		return (__bridge void*)m_impl->read_archives.front();
	}
	return nullptr;
}

bool MetalPipelineBinaryArchive::HasLoadedArchive() const noexcept {
	return m_impl != nullptr && m_impl->had_loaded_file;
}

void MetalPipelineBinaryArchive::SetAirCacheDirectory(const char* dir_path) {
	if (m_impl == nullptr) {
		return;
	}
	m_impl->ConfigureAirDirectory(
	    dir_path != nullptr && dir_path[0] != '\0' ? std::filesystem::path(dir_path)
	                                               : std::filesystem::path {});
}

bool MetalPipelineBinaryArchive::HasAirCache() const noexcept {
	return m_impl != nullptr && m_impl->HasAirDirectory();
}

bool MetalPipelineBinaryArchive::HasOnDiskArchives(const char* base_file_path) {
	if (base_file_path == nullptr || base_file_path[0] == '\0') {
		return false;
	}
	std::error_code ec;
	const std::filesystem::path base(base_file_path);
	if (std::filesystem::exists(base, ec) && std::filesystem::file_size(base, ec) > 0 && !ec) {
		return true;
	}
	if (!CollectShardFiles(base).empty()) {
		return true;
	}
	auto air_dir = base;
	air_dir += ".air";
	return std::filesystem::exists(air_dir, ec) && std::filesystem::is_directory(air_dir, ec) &&
	       !ec;
}

void MetalPipelineBinaryArchive::RemoveOnDiskArchives(const char* base_file_path) {
	if (base_file_path == nullptr || base_file_path[0] == '\0') {
		return;
	}
	std::error_code ec;
	const std::filesystem::path base(base_file_path);
	std::filesystem::remove(base, ec);
	std::filesystem::path base_tmp = base;
	base_tmp += ".tmp";
	std::filesystem::remove(base_tmp, ec);
	std::filesystem::path air_dir = base;
	air_dir += ".air";
	std::filesystem::remove_all(air_dir, ec);
	std::filesystem::path msl_dir = base;
	msl_dir += ".msl";
	std::filesystem::remove_all(msl_dir, ec);
	for (const auto& [idx, shard_path]: CollectShardFiles(base)) {
		static_cast<void>(idx);
		std::filesystem::remove(shard_path, ec);
		auto shard_tmp = shard_path;
		shard_tmp += ".tmp";
		std::filesystem::remove(shard_tmp, ec);
	}
}

std::unique_ptr<MetalPipelineBinaryArchive>
MetalPipelineBinaryArchive::OpenOrCreate(void* mtl_device, const char* file_path,
                                         std::string* out_error) {
	if (mtl_device == nullptr) {
		SetError(out_error, "null Metal device");
		return nullptr;
	}
	if (@available(macOS 11.0, *)) {
		@autoreleasepool {
			id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device;
			auto          impl   = std::make_unique<Impl>();
			impl->device         = device;

			if (file_path != nullptr && file_path[0] != '\0') {
				std::filesystem::path air_dir(file_path);
				air_dir += ".air";
				impl->ConfigureAirDirectory(air_dir);
				const std::filesystem::path base(file_path);
				std::error_code             ec;
				auto                        base_tmp = base;
				base_tmp += ".tmp";
				std::filesystem::remove(base_tmp, ec);
				if (std::filesystem::exists(base, ec) &&
				    std::filesystem::file_size(base, ec) > 0 && !ec) {
					MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
					bdesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path]];
					NSError*             err = nil;
					id<MTLBinaryArchive> ro =
					    [device newBinaryArchiveWithDescriptor:bdesc error:&err];
					if (ro != nil) {
						impl->read_archives.push_back(ro);
						impl->had_loaded_file = true;
					}
				}
				const auto shards = CollectShardFiles(base);
				for (const auto& [idx, shard_path]: shards) {
					impl->next_shard_index = std::max(impl->next_shard_index, idx + 1u);
					MTLBinaryArchiveDescriptor* bdesc = [MTLBinaryArchiveDescriptor new];
					bdesc.url =
					    [NSURL fileURLWithPath:[NSString stringWithUTF8String:shard_path.string().c_str()]];
					NSError*             err = nil;
					id<MTLBinaryArchive> ro =
					    [device newBinaryArchiveWithDescriptor:bdesc error:&err];
					if (ro != nil) {
						impl->read_archives.push_back(ro);
						impl->had_loaded_file = true;
					} else {
						std::filesystem::remove(shard_path, ec);
					}
				}
			}

			MTLBinaryArchiveDescriptor* empty_desc = [MTLBinaryArchiveDescriptor new];
			NSError*                    err        = nil;
			impl->write_archive = [device newBinaryArchiveWithDescriptor:empty_desc error:&err];
			if (impl->write_archive == nil) {
				SetError(out_error, err ? err.localizedDescription.UTF8String
				                        : "newBinaryArchiveWithDescriptor failed");
				return nullptr;
			}
			std::fprintf(stderr, "[binarch-open] loaded=%zu next_shard=%llu base=%s\n",
			             impl->read_archives.size(),
			             static_cast<unsigned long long>(impl->next_shard_index),
			             file_path ? file_path : "<null>");
			std::fflush(stderr);
			impl->StartWorker();
			return std::unique_ptr<MetalPipelineBinaryArchive>(
			    new MetalPipelineBinaryArchive(std::move(impl)));
		}
	}
	SetError(out_error, "MTLBinaryArchive requires macOS 11.0+");
	return nullptr;
}

void MetalPipelineBinaryArchive::RequestShardSaveAsync(const char* base_file_path) {
	if (m_impl == nullptr || base_file_path == nullptr || base_file_path[0] == '\0') {
		return;
	}
	m_impl->RequestAsyncShardSave(std::filesystem::path(base_file_path));
}

bool MetalPipelineBinaryArchive::SavePendingDeltaAtomic(const char*  base_file_path,
                                                        uint64_t*    out_saved_adds,
                                                        std::string* out_error) {
	if (m_impl == nullptr || base_file_path == nullptr || base_file_path[0] == '\0') {
		SetError(out_error, "invalid binary archive save arguments");
		return false;
	}
	if (@available(macOS 11.0, *)) {
		@autoreleasepool {
			m_impl->DrainQueue();
			return m_impl->FlushDeltaShard(std::filesystem::path(base_file_path), out_saved_adds,
			                               out_error);
		}
	}
	SetError(out_error, "MTLBinaryArchive requires macOS 11.0+");
	return false;
}

bool MetalPipelineBinaryArchive::SaveAtomic(const char* file_path, std::string* out_error) const {
	if (m_impl == nullptr || file_path == nullptr || file_path[0] == '\0') {
		SetError(out_error, "invalid binary archive save arguments");
		return false;
	}
	if (@available(macOS 11.0, *)) {
		@autoreleasepool {
			m_impl->DrainQueue();
			std::filesystem::path target(file_path);
			std::error_code       ec;
			bool                  has_existing_read = false;
			{
				std::lock_guard<std::mutex> lock(m_impl->state_mutex);
				has_existing_read = !m_impl->read_archives.empty();
			}
			if (has_existing_read && std::filesystem::exists(target, ec)) {
				return m_impl->FlushDeltaShard(target, nullptr, out_error);
			}
			std::lock_guard<std::mutex> lock(m_impl->state_mutex);
			return WriteBinaryArchiveFileAtomic(m_impl->write_archive, target, out_error);
		}
	}
	SetError(out_error, "MTLBinaryArchive requires macOS 11.0+");
	return false;
}

namespace {

bool IsIdentStartChar(char c) {
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool IsIdentChar(char c) {
	return IsIdentStartChar(c) || (c >= '0' && c <= '9');
}

std::string_view TrimSv(std::string_view sv) {
	while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
		sv.remove_prefix(1);
	}
	while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
		sv.remove_suffix(1);
	}
	return sv;
}

size_t SkipCommentOrString(std::string_view src, size_t pos) {
	if (pos + 1 < src.size() && src[pos] == '/' && src[pos + 1] == '/') {
		pos += 2;
		while (pos < src.size() && src[pos] != '\n') {
			++pos;
		}
		return pos;
	}
	if (pos + 1 < src.size() && src[pos] == '/' && src[pos + 1] == '*') {
		pos += 2;
		while (pos + 1 < src.size() && !(src[pos] == '*' && src[pos + 1] == '/')) {
			++pos;
		}
		return (pos + 1 < src.size()) ? (pos + 2) : src.size();
	}
	if (src[pos] == '"' || src[pos] == '\'') {
		const char quote = src[pos++];
		while (pos < src.size() && src[pos] != quote) {
			if (src[pos] == '\\' && pos + 1 < src.size()) {
				++pos;
			}
			++pos;
		}
		return pos < src.size() ? (pos + 1) : src.size();
	}
	return pos;
}

size_t SkipWsAndComments(std::string_view src, size_t pos) {
	while (pos < src.size()) {
		if (std::isspace(static_cast<unsigned char>(src[pos])) != 0) {
			++pos;
			continue;
		}
		if (pos + 1 < src.size() && src[pos] == '/' &&
		    (src[pos + 1] == '/' || src[pos + 1] == '*')) {
			pos = SkipCommentOrString(src, pos);
			continue;
		}
		break;
	}
	return pos;
}

size_t FindMatchingPair(std::string_view src, size_t open_pos, char open_ch, char close_ch) {
	int    depth = 1;
	size_t pos   = open_pos + 1;
	while (pos < src.size()) {
		const size_t skipped = SkipCommentOrString(src, pos);
		if (skipped != pos) {
			pos = skipped;
			continue;
		}
		if (src[pos] == open_ch) {
			++depth;
		} else if (src[pos] == close_ch) {
			if (--depth == 0) {
				return pos;
			}
		}
		++pos;
	}
	return std::string_view::npos;
}

std::vector<std::string_view> SplitTopLevelDelim(std::string_view s, char delim) {
	std::vector<std::string_view> parts;
	int                           paren   = 0;
	int                           angle   = 0;
	int                           brace   = 0;
	int                           bracket = 0;
	size_t                        start   = 0;
	for (size_t i = 0; i < s.size(); ++i) {
		const size_t skipped = SkipCommentOrString(s, i);
		if (skipped != i) {
			i = skipped - 1;
			continue;
		}
		switch (s[i]) {
			case '(': ++paren; break;
			case ')':
				if (paren > 0) --paren;
				break;
			case '<': ++angle; break;
			case '>':
				if (angle > 0) --angle;
				break;
			case '{': ++brace; break;
			case '}':
				if (brace > 0) --brace;
				break;
			case '[': ++bracket; break;
			case ']':
				if (bracket > 0) --bracket;
				break;
			default:
				if (s[i] == delim && paren == 0 && angle == 0 && brace == 0 && bracket == 0) {
					parts.push_back(TrimSv(s.substr(start, i - start)));
					start = i + 1;
				}
				break;
		}
	}
	if (start <= s.size()) {
		const auto tail = TrimSv(s.substr(start));
		if (!tail.empty()) {
			parts.push_back(tail);
		}
	}
	return parts;
}

std::string StripMslAttributes(std::string_view decl, std::vector<std::string>& out_attrs) {
	out_attrs.clear();
	std::string out;
	out.reserve(decl.size());
	size_t i = 0;
	while (i < decl.size()) {
		if (i + 1 < decl.size() && decl[i] == '[' && decl[i + 1] == '[') {
			const size_t close = decl.find("]]", i + 2);
			if (close != std::string_view::npos) {
				out_attrs.emplace_back(TrimSv(decl.substr(i + 2, close - (i + 2))));
				i = close + 2;
				continue;
			}
		}
		out.push_back(decl[i++]);
	}
	return std::string(TrimSv(out));
}

struct ParsedDecl {
	std::string type;
	std::string name;
	uint32_t    array_count = 0;
};

ParsedDecl SplitTypeAndName(std::string_view clean_decl) {
	ParsedDecl res {};
	clean_decl = TrimSv(clean_decl);
	if (clean_decl.empty()) {
		return res;
	}
	if (clean_decl.back() == ']') {
		const size_t open = clean_decl.rfind('[');
		if (open != std::string_view::npos) {
			const auto count_sv = TrimSv(clean_decl.substr(open + 1, clean_decl.size() - open - 2));
			uint32_t   count    = 0;
			for (char c: count_sv) {
				if (c >= '0' && c <= '9') {
					count = count * 10u + static_cast<uint32_t>(c - '0');
				}
			}
			res.array_count = std::max(1u, count);
			clean_decl      = TrimSv(clean_decl.substr(0, open));
		}
	}
	size_t end = clean_decl.size();
	size_t pos = end;
	while (pos > 0 && IsIdentChar(clean_decl[pos - 1])) {
		--pos;
	}
	if (pos < end && IsIdentStartChar(clean_decl[pos])) {
		res.name = std::string(clean_decl.substr(pos, end - pos));
		res.type = std::string(TrimSv(clean_decl.substr(0, pos)));
	}
	return res;
}

struct MslStructMember {
	std::string              type;
	std::string              name;
	uint32_t                 array_count = 0;
	std::vector<std::string> attrs;
};

bool ParseMslStructBody(std::string_view src, size_t limit, std::string_view struct_name,
                        std::vector<MslStructMember>& out_members) {
	out_members.clear();
	size_t pos = 0;
	while (pos < limit) {
		const size_t skipped = SkipCommentOrString(src, pos);
		if (skipped != pos) {
			pos = skipped;
			continue;
		}
		if (src.substr(pos, 6) == "struct" &&
		    (pos == 0 || !IsIdentChar(src[pos - 1])) &&
		    (pos + 6 < limit && !IsIdentChar(src[pos + 6]))) {
			size_t p = SkipWsAndComments(src, pos + 6);
			size_t n_start = p;
			while (p < limit && IsIdentChar(src[p])) {
				++p;
			}
			if (src.substr(n_start, p - n_start) == struct_name) {
				p = SkipWsAndComments(src, p);
				if (p < limit && src[p] == '{') {
					const size_t close = FindMatchingPair(src, p, '{', '}');
					if (close == std::string_view::npos || close > limit) {
						return false;
					}
					const auto body  = src.substr(p + 1, close - (p + 1));
					const auto stmts = SplitTopLevelDelim(body, ';');
					for (const auto stmt: stmts) {
						std::vector<std::string> attrs;
						const auto               clean = StripMslAttributes(stmt, attrs);
						const auto               decl  = SplitTypeAndName(clean);
						if (!decl.type.empty() && !decl.name.empty()) {
							out_members.push_back(MslStructMember {
							    decl.type, decl.name, decl.array_count, std::move(attrs)});
						}
					}
					return true;
				}
			}
		}
		++pos;
	}
	return false;
}

bool ParseUintAfterPrefix(std::string_view attr, std::string_view prefix, uint32_t& out_val) {
	if (!attr.starts_with(prefix)) {
		return false;
	}
	size_t i = prefix.size();
	if (i >= attr.size() || attr[i] < '0' || attr[i] > '9') {
		return false;
	}
	uint32_t v = 0;
	while (i < attr.size() && attr[i] >= '0' && attr[i] <= '9') {
		v = v * 10u + static_cast<uint32_t>(attr[i++] - '0');
	}
	out_val = v;
	return true;
}

void ParseVectorScalarType(std::string_view type_name, std::string_view& out_scalar,
                           uint32_t& out_comps) {
	out_comps  = 1;
	out_scalar = type_name;
	if (!type_name.empty() && type_name.back() >= '2' && type_name.back() <= '4') {
		out_comps  = static_cast<uint32_t>(type_name.back() - '0');
		out_scalar = type_name.substr(0, type_name.size() - 1);
	}
}

bool IsIntegerMslType(std::string_view type_name) {
	std::string_view scalar;
	uint32_t         comps = 1;
	ParseVectorScalarType(type_name, scalar, comps);
	return scalar == "int" || scalar == "uint" || scalar == "short" || scalar == "ushort" ||
	       scalar == "char" || scalar == "uchar" || scalar == "bool";
}

std::string CastDecodedVec4ToMslType(std::string_view expr4, std::string_view src_scalar,
                                     std::string_view dst_type) {
	std::string_view dst_scalar;
	uint32_t         dst_comps = 4;
	ParseVectorScalarType(dst_type, dst_scalar, dst_comps);

	std::string vec_expr;
	if (dst_scalar == src_scalar) {
		vec_expr = std::string(expr4);
	} else {
		vec_expr = std::string(dst_scalar) + "4(" + std::string(expr4) + ")";
	}
	switch (dst_comps) {
		case 1: return "(" + vec_expr + ").x";
		case 2: return "(" + vec_expr + ").xy";
		case 3: return "(" + vec_expr + ").xyz";
		default: return vec_expr;
	}
}

std::string BuildDecodeVertexAttrExpr(uint32_t mtl_format, std::string_view buf_var,
                                      std::string_view off_expr, std::string_view dst_type) {
	const auto u8n = [&](uint32_t i) {
		return "float(" + std::string(buf_var) + "[(" + std::string(off_expr) + ") + " +
		       std::to_string(i) + "u]) / 255.0f";
	};
	const auto s8n = [&](uint32_t i) {
		return "max(float(as_type<char>(" + std::string(buf_var) + "[(" + std::string(off_expr) +
		       ") + " + std::to_string(i) + "u])) / 127.0f, -1.0f)";
	};
	const auto u8r = [&](uint32_t i) {
		return "uint(" + std::string(buf_var) + "[(" + std::string(off_expr) + ") + " +
		       std::to_string(i) + "u])";
	};
	const auto s8r = [&](uint32_t i) {
		return "int(as_type<char>(" + std::string(buf_var) + "[(" + std::string(off_expr) +
		       ") + " + std::to_string(i) + "u]))";
	};
	const auto u16r = [&](uint32_t i) {
		return "kyty_rl_load_u16(" + std::string(buf_var) + ", (" + std::string(off_expr) +
		       ") + " + std::to_string(i * 2u) + "u)";
	};
	const auto s16r = [&](uint32_t i) {
		return "kyty_rl_load_s16(" + std::string(buf_var) + ", (" + std::string(off_expr) +
		       ") + " + std::to_string(i * 2u) + "u)";
	};
	const auto f16r = [&](uint32_t i) {
		return "kyty_rl_load_f16(" + std::string(buf_var) + ", (" + std::string(off_expr) +
		       ") + " + std::to_string(i * 2u) + "u)";
	};
	const auto u32r = [&](uint32_t i) {
		return "kyty_rl_load_u32(" + std::string(buf_var) + ", (" + std::string(off_expr) +
		       ") + " + std::to_string(i * 4u) + "u)";
	};
	const auto s32r = [&](uint32_t i) {
		return "as_type<int>(" + u32r(i) + ")";
	};
	const auto f32r = [&](uint32_t i) {
		return "kyty_rl_load_f32(" + std::string(buf_var) + ", (" + std::string(off_expr) +
		       ") + " + std::to_string(i * 4u) + "u)";
	};

	std::string      src4;
	std::string_view src_scalar = "float";
	switch (static_cast<MTLVertexFormat>(mtl_format)) {
		case MTLVertexFormatUCharNormalized:
			src4 = "float4(" + u8n(0) + ", 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatUChar2Normalized:
			src4 = "float4(" + u8n(0) + ", " + u8n(1) + ", 0.0f, 1.0f)";
			break;
		case MTLVertexFormatUChar4Normalized:
			src4 = "float4(" + u8n(0) + ", " + u8n(1) + ", " + u8n(2) + ", " + u8n(3) + ")";
			break;
		case MTLVertexFormatUChar4Normalized_BGRA:
			src4 = "float4(" + u8n(2) + ", " + u8n(1) + ", " + u8n(0) + ", " + u8n(3) + ")";
			break;
		case MTLVertexFormatCharNormalized:
			src4 = "float4(" + s8n(0) + ", 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatChar2Normalized:
			src4 = "float4(" + s8n(0) + ", " + s8n(1) + ", 0.0f, 1.0f)";
			break;
		case MTLVertexFormatChar4Normalized:
			src4 = "float4(" + s8n(0) + ", " + s8n(1) + ", " + s8n(2) + ", " + s8n(3) + ")";
			break;
		case MTLVertexFormatUChar:
			src_scalar = "uint";
			src4       = "uint4(" + u8r(0) + ", 0u, 0u, 1u)";
			break;
		case MTLVertexFormatUChar2:
			src_scalar = "uint";
			src4       = "uint4(" + u8r(0) + ", " + u8r(1) + ", 0u, 1u)";
			break;
		case MTLVertexFormatUChar4:
			src_scalar = "uint";
			src4       = "uint4(" + u8r(0) + ", " + u8r(1) + ", " + u8r(2) + ", " + u8r(3) + ")";
			break;
		case MTLVertexFormatChar:
			src_scalar = "int";
			src4       = "int4(" + s8r(0) + ", 0, 0, 1)";
			break;
		case MTLVertexFormatChar2:
			src_scalar = "int";
			src4       = "int4(" + s8r(0) + ", " + s8r(1) + ", 0, 1)";
			break;
		case MTLVertexFormatChar4:
			src_scalar = "int";
			src4       = "int4(" + s8r(0) + ", " + s8r(1) + ", " + s8r(2) + ", " + s8r(3) + ")";
			break;
		case MTLVertexFormatUShortNormalized:
			src4 = "float4(float(" + u16r(0) + ") / 65535.0f, 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatUShort2Normalized:
			src4 = "float4(float(" + u16r(0) + ") / 65535.0f, float(" + u16r(1) +
			       ") / 65535.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatUShort4Normalized:
			src4 = "float4(float(" + u16r(0) + ") / 65535.0f, float(" + u16r(1) +
			       ") / 65535.0f, float(" + u16r(2) + ") / 65535.0f, float(" + u16r(3) +
			       ") / 65535.0f)";
			break;
		case MTLVertexFormatShortNormalized:
			src4 = "float4(max(float(" + s16r(0) + ") / 32767.0f, -1.0f), 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatShort2Normalized:
			src4 = "float4(max(float(" + s16r(0) + ") / 32767.0f, -1.0f), max(float(" + s16r(1) +
			       ") / 32767.0f, -1.0f), 0.0f, 1.0f)";
			break;
		case MTLVertexFormatShort4Normalized:
			src4 = "float4(max(float(" + s16r(0) + ") / 32767.0f, -1.0f), max(float(" + s16r(1) +
			       ") / 32767.0f, -1.0f), max(float(" + s16r(2) +
			       ") / 32767.0f, -1.0f), max(float(" + s16r(3) + ") / 32767.0f, -1.0f))";
			break;
		case MTLVertexFormatUShort:
			src_scalar = "uint";
			src4       = "uint4(" + u16r(0) + ", 0u, 0u, 1u)";
			break;
		case MTLVertexFormatUShort2:
			src_scalar = "uint";
			src4       = "uint4(" + u16r(0) + ", " + u16r(1) + ", 0u, 1u)";
			break;
		case MTLVertexFormatUShort4:
			src_scalar = "uint";
			src4       = "uint4(" + u16r(0) + ", " + u16r(1) + ", " + u16r(2) + ", " + u16r(3) + ")";
			break;
		case MTLVertexFormatShort:
			src_scalar = "int";
			src4       = "int4(" + s16r(0) + ", 0, 0, 1)";
			break;
		case MTLVertexFormatShort2:
			src_scalar = "int";
			src4       = "int4(" + s16r(0) + ", " + s16r(1) + ", 0, 1)";
			break;
		case MTLVertexFormatShort4:
			src_scalar = "int";
			src4       = "int4(" + s16r(0) + ", " + s16r(1) + ", " + s16r(2) + ", " + s16r(3) + ")";
			break;
		case MTLVertexFormatHalf:
			src4 = "float4(" + f16r(0) + ", 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatHalf2:
			src4 = "float4(" + f16r(0) + ", " + f16r(1) + ", 0.0f, 1.0f)";
			break;
		case MTLVertexFormatHalf4:
			src4 = "float4(" + f16r(0) + ", " + f16r(1) + ", " + f16r(2) + ", " + f16r(3) + ")";
			break;
		case MTLVertexFormatFloat:
			src4 = "float4(" + f32r(0) + ", 0.0f, 0.0f, 1.0f)";
			break;
		case MTLVertexFormatFloat2:
			src4 = "float4(" + f32r(0) + ", " + f32r(1) + ", 0.0f, 1.0f)";
			break;
		case MTLVertexFormatFloat3:
			src4 = "float4(" + f32r(0) + ", " + f32r(1) + ", " + f32r(2) + ", 1.0f)";
			break;
		case MTLVertexFormatFloat4:
			src4 = "float4(" + f32r(0) + ", " + f32r(1) + ", " + f32r(2) + ", " + f32r(3) + ")";
			break;
		case MTLVertexFormatUInt:
			src_scalar = "uint";
			src4       = "uint4(" + u32r(0) + ", 0u, 0u, 1u)";
			break;
		case MTLVertexFormatUInt2:
			src_scalar = "uint";
			src4       = "uint4(" + u32r(0) + ", " + u32r(1) + ", 0u, 1u)";
			break;
		case MTLVertexFormatUInt3:
			src_scalar = "uint";
			src4       = "uint4(" + u32r(0) + ", " + u32r(1) + ", " + u32r(2) + ", 1u)";
			break;
		case MTLVertexFormatUInt4:
			src_scalar = "uint";
			src4       = "uint4(" + u32r(0) + ", " + u32r(1) + ", " + u32r(2) + ", " + u32r(3) + ")";
			break;
		case MTLVertexFormatInt:
			src_scalar = "int";
			src4       = "int4(" + s32r(0) + ", 0, 0, 1)";
			break;
		case MTLVertexFormatInt2:
			src_scalar = "int";
			src4       = "int4(" + s32r(0) + ", " + s32r(1) + ", 0, 1)";
			break;
		case MTLVertexFormatInt3:
			src_scalar = "int";
			src4       = "int4(" + s32r(0) + ", " + s32r(1) + ", " + s32r(2) + ", 1)";
			break;
		case MTLVertexFormatInt4:
			src_scalar = "int";
			src4       = "int4(" + s32r(0) + ", " + s32r(1) + ", " + s32r(2) + ", " + s32r(3) + ")";
			break;
		case MTLVertexFormatUInt1010102Normalized:
			src4 = "kyty_rl_load_u1010102n(" + std::string(buf_var) + ", " + std::string(off_expr) + ")";
			break;
		case MTLVertexFormatInt1010102Normalized:
			src4 = "kyty_rl_load_s1010102n(" + std::string(buf_var) + ", " + std::string(off_expr) + ")";
			break;
		case MTLVertexFormatFloatRG11B10:
			src4 = "kyty_rl_load_rg11b10f(" + std::string(buf_var) + ", " + std::string(off_expr) + ")";
			break;
		case MTLVertexFormatFloatRGB9E5:
			src4 = "kyty_rl_load_rgb9e5f(" + std::string(buf_var) + ", " + std::string(off_expr) + ")";
			break;
		default: return std::string(dst_type) + "(0)";
	}
	return CastDecodedVec4ToMslType(src4, src_scalar, dst_type);
}

struct ParsedVsParam {
	enum class Kind {
		Resource,
		StageIn,
		VertexId,
		InstanceId,
		BaseVertex,
		BaseInstance,
	};
	Kind        kind = Kind::Resource;
	std::string raw_decl;
	std::string clean_decl;
	std::string type;
	std::string name;
};

bool LocateVertexEntry(std::string_view src, std::string_view expected_entry, size_t& out_sig_start,
                       size_t& out_paren_open, size_t& out_paren_close,
                       std::string& out_struct_name) {
	size_t pos = 0;
	while (pos < src.size()) {
		const size_t skipped = SkipCommentOrString(src, pos);
		if (skipped != pos) {
			pos = skipped;
			continue;
		}
		if (pos + 6 <= src.size() && src.substr(pos, 6) == "vertex" &&
		    (pos == 0 || !IsIdentChar(src[pos - 1])) &&
		    (pos + 6 < src.size() && !IsIdentChar(src[pos + 6]))) {
			size_t p = SkipWsAndComments(src, pos + 6);
			const size_t ret_start = p;
			while (p < src.size() && IsIdentChar(src[p])) {
				++p;
			}
			const auto ret_name = src.substr(ret_start, p - ret_start);
			p                   = SkipWsAndComments(src, p);
			const size_t fn_start = p;
			while (p < src.size() && IsIdentChar(src[p])) {
				++p;
			}
			const auto fn_name = src.substr(fn_start, p - fn_start);
			p                  = SkipWsAndComments(src, p);
			if (!ret_name.empty() && fn_name == expected_entry && p < src.size() && src[p] == '(') {
				const size_t close = FindMatchingPair(src, p, '(', ')');
				if (close != std::string_view::npos) {
					const size_t body = SkipWsAndComments(src, close + 1);
					if (body < src.size() && src[body] == '{') {
						out_sig_start   = pos;
						out_paren_open  = p;
						out_paren_close = close;
						out_struct_name = std::string(ret_name);
						return true;
					}
				}
			}
		}
		++pos;
	}
	return false;
}

} // namespace

MetalAbiTranslatedShader BuildMetalRectListVertexShader(
    const MetalAbiTranslatedShader&              vs_shader,
    std::span<const MetalVertexAttributeDesc>    vertex_attributes,
    std::span<const MetalVertexBufferLayoutDesc> vertex_layouts,
    std::span<const MetalRectListParamMap>       param_map,
    bool                                         has_pixel_shader) {
	MetalAbiTranslatedShader out = vs_shader;
	if (!vs_shader.ok || vs_shader.stage != MetalShaderStage::Vertex ||
	    vs_shader.msl_source.empty()) {
		out.ok    = false;
		out.error = "BuildMetalRectListVertexShader requires a valid vertex Metal shader";
		return out;
	}

	const std::string_view src = vs_shader.msl_source;
	const std::string entry = vs_shader.entry_point.empty() ? "main0" : vs_shader.entry_point;

	size_t      sig_start = 0, paren_open = 0, paren_close = 0;
	std::string out_struct_name;
	if (!LocateVertexEntry(src, entry, sig_start, paren_open, paren_close, out_struct_name)) {
		out.ok    = false;
		out.error = "BuildMetalRectListVertexShader failed to locate vertex entry function";
		return out;
	}

	std::vector<MslStructMember> out_members;
	if (!ParseMslStructBody(src, sig_start, out_struct_name, out_members)) {
		out.ok    = false;
		out.error = "BuildMetalRectListVertexShader failed to parse vertex output struct";
		return out;
	}

	const auto raw_params =
	    SplitTopLevelDelim(src.substr(paren_open + 1, paren_close - (paren_open + 1)), ',');
	std::vector<ParsedVsParam> parsed_params;
	std::string                in_struct_name;
	uint32_t                   used_buffer_mask = 0;
	for (const auto p_sv: raw_params) {
		ParsedVsParam            vp {};
		std::vector<std::string> attrs;
		vp.raw_decl   = std::string(p_sv);
		vp.clean_decl = StripMslAttributes(p_sv, attrs);
		const auto dn = SplitTypeAndName(vp.clean_decl);
		vp.type       = dn.type;
		vp.name       = dn.name;
		for (const auto& attr: attrs) {
			uint32_t buf_slot = 0;
			if (attr == "stage_in") {
				vp.kind        = ParsedVsParam::Kind::StageIn;
				in_struct_name = vp.type;
			} else if (attr == "vertex_id") {
				vp.kind = ParsedVsParam::Kind::VertexId;
			} else if (attr == "instance_id") {
				vp.kind = ParsedVsParam::Kind::InstanceId;
			} else if (attr == "base_vertex") {
				vp.kind = ParsedVsParam::Kind::BaseVertex;
			} else if (attr == "base_instance") {
				vp.kind = ParsedVsParam::Kind::BaseInstance;
			} else if (ParseUintAfterPrefix(attr, "buffer(", buf_slot) && buf_slot < 31u) {
				used_buffer_mask |= (1u << buf_slot);
			}
		}
		parsed_params.push_back(std::move(vp));
	}

	if ((used_buffer_mask & ((1u << 21u) | (1u << 22u))) != 0u) {
		out.ok    = false;
		out.error = "BuildMetalRectListVertexShader reserved buffer slot 21/22 already in use";
		return out;
	}

	std::vector<MslStructMember> in_members;
	if (!in_struct_name.empty()) {
		if (!ParseMslStructBody(src, sig_start, in_struct_name, in_members)) {
			out.ok    = false;
			out.error = "BuildMetalRectListVertexShader failed to parse vertex input struct";
			return out;
		}
	}

	std::unordered_map<uint32_t, const MslStructMember*> in_attr_by_loc;
	for (const auto& m: in_members) {
		for (const auto& attr: m.attrs) {
			uint32_t loc = 0;
			if (ParseUintAfterPrefix(attr, "attribute(", loc)) {
				in_attr_by_loc[loc] = &m;
			}
		}
	}

	std::unordered_map<uint32_t, const MetalVertexBufferLayoutDesc*> layout_by_buf;
	for (const auto& lay: vertex_layouts) {
		layout_by_buf[lay.buffer_index] = &lay;
	}

	struct UsedAttrBind {
		const MetalVertexAttributeDesc* attr = nullptr;
		const MslStructMember*          member = nullptr;
	};
	std::vector<UsedAttrBind> used_attrs;
	std::vector<uint32_t>     vb_slots;
	if (!in_struct_name.empty()) {
		for (const auto& attr: vertex_attributes) {
			const auto it = in_attr_by_loc.find(attr.location);
			if (it == in_attr_by_loc.end() || attr.format == 0u) {
				continue;
			}
			used_attrs.push_back({&attr, it->second});
			if (std::find(vb_slots.begin(), vb_slots.end(), attr.buffer_index) == vb_slots.end()) {
				vb_slots.push_back(attr.buffer_index);
			}
		}
		std::sort(vb_slots.begin(), vb_slots.end());
	}

	const MslStructMember*              pos_field        = nullptr;
	const MslStructMember*              point_size_field = nullptr;
	const MslStructMember*              layer_field      = nullptr;
	const MslStructMember*              viewport_field   = nullptr;
	std::vector<const MslStructMember*> clip_fields;
	std::vector<const MslStructMember*> cull_fields;
	struct UserOutField {
		const MslStructMember* member      = nullptr;
		uint32_t               loc         = 0;
		bool                   has_flat    = false;
		bool                   has_nopersp = false;
	};
	std::vector<UserOutField>              user_fields;
	std::unordered_map<uint32_t, size_t>   user_idx_by_loc;
	for (const auto& m: out_members) {
		bool is_builtin = false;
		uint32_t loc    = UINT32_MAX;
		bool flat       = false;
		bool nopersp    = false;
		for (const auto& attr: m.attrs) {
			if (attr == "position") {
				pos_field  = &m;
				is_builtin = true;
			} else if (attr == "point_size") {
				point_size_field = &m;
				is_builtin       = true;
			} else if (attr == "clip_distance") {
				clip_fields.push_back(&m);
				is_builtin = true;
			} else if (attr == "cull_distance") {
				cull_fields.push_back(&m);
				is_builtin = true;
			} else if (attr == "render_target_array_index") {
				layer_field = &m;
				is_builtin  = true;
			} else if (attr == "viewport_array_index") {
				viewport_field = &m;
				is_builtin     = true;
			} else if (attr == "flat") {
				flat = true;
			} else if (attr == "center_no_perspective" || attr == "sample_no_perspective" ||
			           attr == "centroid_no_perspective") {
				nopersp = true;
			} else {
				ParseUintAfterPrefix(attr, "user(locn", loc);
			}
		}
		if (!is_builtin && loc != UINT32_MAX) {
			user_idx_by_loc[loc] = user_fields.size();
			user_fields.push_back({&m, loc, flat, nopersp});
		}
	}
	if (pos_field == nullptr) {
		out.ok    = false;
		out.error = "BuildMetalRectListVertexShader vertex output struct missing [[position]]";
		return out;
	}

	std::ostringstream helper_sig;
	helper_sig << "static " << out_struct_name << " kyty_rectlist_vs(";
	for (size_t i = 0; i < parsed_params.size(); ++i) {
		if (i > 0) {
			helper_sig << ", ";
		}
		helper_sig << parsed_params[i].clean_decl;
	}
	helper_sig << ")";

	std::string transformed;
	transformed.reserve(src.size() + 4096);
	transformed.append(src.substr(0, sig_start));
	transformed.append(helper_sig.str());
	transformed.append(src.substr(paren_close + 1));

	std::ostringstream ss;
	ss << "\nstruct KytyRectListParams\n{\n"
	   << "    int base_vertex;\n"
	   << "    uint base_instance;\n"
	   << "    uint indexed;\n"
	   << "    uint index_is_u32;\n"
	   << "    uint ib_sub_offset;\n"
	   << "    float vp_width;\n"
	   << "    float vp_height;\n"
	   << "    uint _pad2;\n"
	   << "};\n\n";

	ss << "inline uint kyty_rl_load_u16(const device uchar* p, uint off)\n{\n"
	   << "    return uint(p[off]) | (uint(p[off + 1u]) << 8u);\n"
	   << "}\n"
	   << "inline int kyty_rl_load_s16(const device uchar* p, uint off)\n{\n"
	   << "    return int(as_type<short>(ushort(kyty_rl_load_u16(p, off))));\n"
	   << "}\n"
	   << "inline uint kyty_rl_load_u32(const device uchar* p, uint off)\n{\n"
	   << "    return uint(p[off]) | (uint(p[off + 1u]) << 8u) | (uint(p[off + 2u]) << 16u) | (uint(p[off + 3u]) << 24u);\n"
	   << "}\n"
	   << "inline float kyty_rl_load_f32(const device uchar* p, uint off)\n{\n"
	   << "    return as_type<float>(kyty_rl_load_u32(p, off));\n"
	   << "}\n"
	   << "inline float kyty_rl_load_f16(const device uchar* p, uint off)\n{\n"
	   << "    return float(as_type<half>(ushort(kyty_rl_load_u16(p, off))));\n"
	   << "}\n"
	   << "inline float4 kyty_rl_load_u1010102n(const device uchar* p, uint off)\n{\n"
	   << "    uint w = kyty_rl_load_u32(p, off);\n"
	   << "    return float4(float(w & 0x3ffu) / 1023.0f, float((w >> 10u) & 0x3ffu) / 1023.0f, float((w >> 20u) & 0x3ffu) / 1023.0f, float((w >> 30u) & 0x3u) / 3.0f);\n"
	   << "}\n"
	   << "inline float4 kyty_rl_load_s1010102n(const device uchar* p, uint off)\n{\n"
	   << "    uint w = kyty_rl_load_u32(p, off);\n"
	   << "    int s0 = as_type<int>(w << 22u) >> 22;\n"
	   << "    int s1 = as_type<int>(w << 12u) >> 22;\n"
	   << "    int s2 = as_type<int>(w << 2u) >> 22;\n"
	   << "    int s3 = as_type<int>(w) >> 30;\n"
	   << "    return float4(max(float(s0) / 511.0f, -1.0f), max(float(s1) / 511.0f, -1.0f), max(float(s2) / 511.0f, -1.0f), max(float(s3), -1.0f));\n"
	   << "}\n"
	   << "inline float kyty_rl_smallfloat(uint raw, uint mant_bits)\n{\n"
	   << "    uint exp_v = (raw >> mant_bits) & 0x1fu;\n"
	   << "    uint mant = raw & ((1u << mant_bits) - 1u);\n"
	   << "    if (exp_v == 0u) return ldexp(float(mant), -14 - int(mant_bits));\n"
	   << "    if (exp_v == 31u) return mant == 0u ? INFINITY : NAN;\n"
	   << "    return ldexp(float((1u << mant_bits) | mant), int(exp_v) - 15 - int(mant_bits));\n"
	   << "}\n"
	   << "inline float4 kyty_rl_load_rg11b10f(const device uchar* p, uint off)\n{\n"
	   << "    uint w = kyty_rl_load_u32(p, off);\n"
	   << "    return float4(kyty_rl_smallfloat(w & 0x7ffu, 6u), kyty_rl_smallfloat((w >> 11u) & 0x7ffu, 6u), kyty_rl_smallfloat((w >> 22u) & 0x3ffu, 5u), 1.0f);\n"
	   << "}\n"
	   << "inline float4 kyty_rl_load_rgb9e5f(const device uchar* p, uint off)\n{\n"
	   << "    uint w = kyty_rl_load_u32(p, off);\n"
	   << "    float s = ldexp(1.0f, int((w >> 27u) & 0x1fu) - 24);\n"
	   << "    return float4(float(w & 0x1ffu) * s, float((w >> 9u) & 0x1ffu) * s, float((w >> 18u) & 0x1ffu) * s, 1.0f);\n"
	   << "}\n"
	   << "template <typename T>\n"
	   << "inline T kyty_rect_interp(T v0, T v1, T v2, float b0, float b1, float b2)\n{\n"
	   << "    return T(b0) * v0 + T(b1) * v1 + T(b2) * v2;\n"
	   << "}\n"
	   << "template <typename T>\n"
	   << "inline T kyty_rect_pick(T v0, T v1, T v2, uint slot)\n{\n"
	   << "    return (slot == 0u) ? v0 : ((slot == 1u) ? v1 : v2);\n"
	   << "}\n\n";

	if (!in_struct_name.empty()) {
		ss << "inline " << in_struct_name << " kyty_rl_decode_in(uint kyty_vid, uint kyty_iid";
		for (const uint32_t slot: vb_slots) {
			ss << ", const device uchar* kyty_vb_" << slot;
		}
		ss << ")\n{\n"
		   << "    " << in_struct_name << " vin = {};\n";
		for (const auto& ua: used_attrs) {
			const auto lit = layout_by_buf.find(ua.attr->buffer_index);
			const uint32_t stride = (lit != layout_by_buf.end()) ? lit->second->stride : 0u;
			const bool     per_inst =
			    (lit != layout_by_buf.end()) ? lit->second->per_instance : false;
			std::ostringstream off_ss;
			if (stride == 0u) {
				off_ss << ua.attr->offset << "u";
			} else {
				off_ss << (per_inst ? "kyty_iid" : "kyty_vid") << " * " << stride << "u + "
				       << ua.attr->offset << "u";
			}
			const std::string buf_var = "kyty_vb_" + std::to_string(ua.attr->buffer_index);
			ss << "    vin." << ua.member->name << " = "
			   << BuildDecodeVertexAttrExpr(ua.attr->format, buf_var, off_ss.str(),
			                                ua.member->type)
			   << ";\n";
		}
		ss << "    return vin;\n}\n\n";
	}

	struct OutEmitSpec {
		std::string type;
		std::string out_name;
		std::string src_name;
		uint32_t    out_loc    = 0;
		bool        flat_annot = false;
		bool        nopersp    = false;
		bool        flat_eval  = false;
		bool        is_int     = false;
	};
	std::vector<OutEmitSpec> out_specs;
	std::vector<uint32_t>    claimed_out_locs;
	const auto               has_claimed = [&](uint32_t loc) {
		return std::find(claimed_out_locs.begin(), claimed_out_locs.end(), loc) !=
		       claimed_out_locs.end();
	};
	for (const auto& pm: param_map) {
		const auto it = user_idx_by_loc.find(pm.input_location);
		if (it == user_idx_by_loc.end() || has_claimed(pm.output_location)) {
			continue;
		}
		const auto& uf     = user_fields[it->second];
		const bool  is_int = IsIntegerMslType(uf.member->type);
		out_specs.push_back(OutEmitSpec {
		    .type       = uf.member->type,
		    .out_name   = "rl_out_" + std::to_string(pm.output_location),
		    .src_name   = uf.member->name,
		    .out_loc    = pm.output_location,
		    .flat_annot = uf.has_flat || is_int,
		    .nopersp    = uf.has_nopersp && !pm.flat && !is_int,
		    .flat_eval  = pm.flat || uf.has_flat || is_int,
		    .is_int     = is_int,
		});
		claimed_out_locs.push_back(pm.output_location);
	}
	for (const auto& uf: user_fields) {
		if (has_claimed(uf.loc)) {
			continue;
		}
		const bool is_int = IsIntegerMslType(uf.member->type);
		out_specs.push_back(OutEmitSpec {
		    .type       = uf.member->type,
		    .out_name   = "rl_out_" + std::to_string(uf.loc),
		    .src_name   = uf.member->name,
		    .out_loc    = uf.loc,
		    .flat_annot = uf.has_flat || is_int,
		    .nopersp    = uf.has_nopersp && !is_int,
		    .flat_eval  = uf.has_flat || is_int,
		    .is_int     = is_int,
		});
		claimed_out_locs.push_back(uf.loc);
	}
	static_cast<void>(has_pixel_shader);

	ss << "struct kyty_rectlist_out\n{\n";
	for (const auto& os: out_specs) {
		ss << "    " << os.type << " " << os.out_name << " [[user(locn" << os.out_loc << ")]]";
		if (os.flat_annot) {
			ss << " [[flat]]";
		} else if (os.nopersp) {
			ss << " [[center_no_perspective]]";
		}
		ss << ";\n";
	}
	ss << "    " << pos_field->type << " " << pos_field->name << " [[position]];\n";
	if (point_size_field != nullptr) {
		ss << "    " << point_size_field->type << " " << point_size_field->name
		   << " [[point_size]];\n";
	}
	for (const auto* cf: clip_fields) {
		ss << "    " << cf->type << " " << cf->name << " [[clip_distance]]";
		if (cf->array_count > 0) {
			ss << " [" << cf->array_count << "]";
		}
		ss << ";\n";
	}
	for (const auto* cf: cull_fields) {
		ss << "    " << cf->type << " " << cf->name << " [[cull_distance]]";
		if (cf->array_count > 0) {
			ss << " [" << cf->array_count << "]";
		}
		ss << ";\n";
	}
	if (layer_field != nullptr) {
		ss << "    " << layer_field->type << " " << layer_field->name
		   << " [[render_target_array_index]];\n";
	}
	if (viewport_field != nullptr) {
		ss << "    " << viewport_field->type << " " << viewport_field->name
		   << " [[viewport_array_index]];\n";
	}
	ss << "};\n\n";

	ss << "vertex kyty_rectlist_out kyty_rectlist_main(\n";
	bool need_comma = false;
	for (const auto& vp: parsed_params) {
		if (vp.kind != ParsedVsParam::Kind::Resource) {
			continue;
		}
		ss << (need_comma ? ",\n    " : "    ") << vp.raw_decl;
		need_comma = true;
	}
	for (const uint32_t slot: vb_slots) {
		ss << (need_comma ? ",\n    " : "    ") << "const device uchar* kyty_vb_" << slot
		   << " [[buffer(" << slot << ")]]";
		need_comma = true;
	}
	ss << (need_comma ? ",\n    " : "    ") << "const device uchar* kyty_ib [[buffer(21)]],\n"
	   << "    constant KytyRectListParams& kyty_rl [[buffer(22)]],\n"
	   << "    uint kyty_raw_vid [[vertex_id]],\n"
	   << "    uint kyty_raw_iid [[instance_id]])\n{\n";

	ss << "    uint rect_id = kyty_raw_vid / 6u;\n"
	   << "    uint tri_slot = kyty_raw_vid % 6u;\n"
	   << "    uint kyty_vids[3];\n"
	   << "    for (uint c = 0u; c < 3u; ++c)\n    {\n"
	   << "        uint raw_elem = rect_id * 3u + c;\n"
	   << "        uint src_idx = raw_elem;\n"
	   << "        if (kyty_rl.indexed != 0u)\n        {\n"
	   << "            uint off = kyty_rl.ib_sub_offset + ((kyty_rl.index_is_u32 != 0u) ? (raw_elem * 4u) : (raw_elem * 2u));\n"
	   << "            src_idx = (kyty_rl.index_is_u32 != 0u) ? kyty_rl_load_u32(kyty_ib, off) : kyty_rl_load_u16(kyty_ib, off);\n"
	   << "        }\n"
	   << "        kyty_vids[c] = uint(int(src_idx) + kyty_rl.base_vertex);\n"
	   << "    }\n\n";

	const auto emit_vs_call = [&](uint32_t c) {
		ss << "    " << out_struct_name << " v" << c << " = kyty_rectlist_vs(";
		for (size_t i = 0; i < parsed_params.size(); ++i) {
			if (i > 0) {
				ss << ", ";
			}
			const auto& vp = parsed_params[i];
			switch (vp.kind) {
				case ParsedVsParam::Kind::Resource: ss << vp.name; break;
				case ParsedVsParam::Kind::StageIn:
					ss << "kyty_rl_decode_in(kyty_vids[" << c << "], kyty_raw_iid";
					for (const uint32_t slot: vb_slots) {
						ss << ", kyty_vb_" << slot;
					}
					ss << ")";
					break;
				case ParsedVsParam::Kind::VertexId:
					ss << vp.type << "(kyty_vids[" << c << "])";
					break;
				case ParsedVsParam::Kind::InstanceId:
					ss << vp.type << "(kyty_raw_iid)";
					break;
				case ParsedVsParam::Kind::BaseVertex:
					ss << vp.type << "(kyty_rl.base_vertex)";
					break;
				case ParsedVsParam::Kind::BaseInstance:
					ss << vp.type << "(kyty_rl.base_instance)";
					break;
			}
		}
		ss << ");\n";
	};
	emit_vs_call(0);
	emit_vs_call(1);
	emit_vs_call(2);

	ss << "\n    float vp_w = (kyty_rl.vp_width > 0.0f) ? kyty_rl.vp_width : 1.0f;\n"
	   << "    float vp_h = (kyty_rl.vp_height > 0.0f) ? kyty_rl.vp_height : 1.0f;\n"
	   << "    float vp_max = max(vp_w, vp_h);\n"
	   << "    float2 vp_scale = float2(vp_w, vp_h) / vp_max;\n"
	   << "    float2 p0xy = ((abs(v0." << pos_field->name << ".w) > 1e-20f) ? (v0." << pos_field->name
	   << ".xy / v0." << pos_field->name << ".w) : v0." << pos_field->name << ".xy) * vp_scale;\n"
	   << "    float2 p1xy = ((abs(v1." << pos_field->name << ".w) > 1e-20f) ? (v1." << pos_field->name
	   << ".xy / v1." << pos_field->name << ".w) : v1." << pos_field->name << ".xy) * vp_scale;\n"
	   << "    float2 p2xy = ((abs(v2." << pos_field->name << ".w) > 1e-20f) ? (v2." << pos_field->name
	   << ".xy / v2." << pos_field->name << ".w) : v2." << pos_field->name << ".xy) * vp_scale;\n"
	   << "    bool2 eq0 = (p0xy == p1xy);\n"
	   << "    bool2 eq1 = (p1xy == p2xy);\n"
	   << "    bool2 eq2 = (p2xy == p0xy);\n"
	   << "    bool edge0 = (eq0.x && eq2.y) || (eq0.y && eq2.x);\n"
	   << "    bool edge1 = (eq1.x && eq0.y) || (eq1.y && eq0.x);\n"
	   << "    bool edge2 = (eq2.x && eq1.y) || (eq2.y && eq1.x);\n"
	   << "    uint vertex_index = 0u;\n"
	   << "    if (edge0) {\n"
	   << "        vertex_index = 0u;\n"
	   << "    } else if (edge1) {\n"
	   << "        vertex_index = 1u;\n"
	   << "    } else if (edge2) {\n"
	   << "        vertex_index = 2u;\n"
	   << "    } else {\n"
	   << "        // Rotated, sheared, or projective quads fail exact axis equality;\n"
	   << "        // pick the corner closest to orthogonal in isotropic viewport space.\n"
	   << "        float2 e0a = p1xy - p0xy;\n"
	   << "        float2 e0b = p2xy - p0xy;\n"
	   << "        float2 e1a = p2xy - p1xy;\n"
	   << "        float2 e1b = p0xy - p1xy;\n"
	   << "        float2 e2a = p0xy - p2xy;\n"
	   << "        float2 e2b = p1xy - p2xy;\n"
	   << "        float d0 = dot(e0a, e0a) * dot(e0b, e0b);\n"
	   << "        float d1 = dot(e1a, e1a) * dot(e1b, e1b);\n"
	   << "        float d2 = dot(e2a, e2a) * dot(e2b, e2b);\n"
	   << "        float ab0 = dot(e0a, e0b);\n"
	   << "        float ab1 = dot(e1a, e1b);\n"
	   << "        float ab2 = dot(e2a, e2b);\n"
	   << "        float c0 = (d0 > 0.0f) ? ((ab0 * ab0) / d0) : 2.0f;\n"
	   << "        float c1 = (d1 > 0.0f) ? ((ab1 * ab1) / d1) : 2.0f;\n"
	   << "        float c2 = (d2 > 0.0f) ? ((ab2 * ab2) / d2) : 2.0f;\n"
	   << "        float best_cos = c0;\n"
	   << "        if (c1 < best_cos) { best_cos = c1; vertex_index = 1u; }\n"
	   << "        if (c2 < best_cos) { vertex_index = 2u; }\n"
	   << "    }\n"
	   << "    float b0 = (vertex_index == 0u) ? -1.0f : 1.0f;\n"
	   << "    float b1 = (vertex_index == 1u) ? -1.0f : 1.0f;\n"
	   << "    float b2 = (vertex_index == 2u) ? -1.0f : 1.0f;\n"
	   << "    const uint corner_map[6] = {0u, 1u, 2u, 1u, 3u, 2u};\n"
	   << "    uint quad_corner = corner_map[tri_slot];\n"
	   << "    bool is_fourth = (quad_corner == 3u);\n"
	   << "    uint src_slot = (vertex_index + quad_corner) % 3u;\n\n"
	   << "    kyty_rectlist_out out = {};\n"
	   << "    out." << pos_field->name << " = is_fourth ? kyty_rect_interp(v0." << pos_field->name
	   << ", v1." << pos_field->name << ", v2." << pos_field->name
	   << ", b0, b1, b2) : kyty_rect_pick(v0." << pos_field->name << ", v1." << pos_field->name
	   << ", v2." << pos_field->name << ", src_slot);\n";

	if (point_size_field != nullptr) {
		ss << "    out." << point_size_field->name << " = is_fourth ? kyty_rect_interp(v0."
		   << point_size_field->name << ", v1." << point_size_field->name << ", v2."
		   << point_size_field->name << ", b0, b1, b2) : kyty_rect_pick(v0."
		   << point_size_field->name << ", v1." << point_size_field->name << ", v2."
		   << point_size_field->name << ", src_slot);\n";
	}
	const auto emit_dist_fields = [&](const std::vector<const MslStructMember*>& fields) {
		for (const auto* cf: fields) {
			if (cf->array_count > 0) {
				ss << "    for (uint k = 0u; k < " << cf->array_count << "u; ++k)\n"
				   << "        out." << cf->name << "[k] = is_fourth ? kyty_rect_interp(v0."
				   << cf->name << "[k], v1." << cf->name << "[k], v2." << cf->name
				   << "[k], b0, b1, b2) : kyty_rect_pick(v0." << cf->name << "[k], v1."
				   << cf->name << "[k], v2." << cf->name << "[k], src_slot);\n";
			} else {
				ss << "    out." << cf->name << " = is_fourth ? kyty_rect_interp(v0." << cf->name
				   << ", v1." << cf->name << ", v2." << cf->name
				   << ", b0, b1, b2) : kyty_rect_pick(v0." << cf->name << ", v1." << cf->name
				   << ", v2." << cf->name << ", src_slot);\n";
			}
		}
	};
	emit_dist_fields(clip_fields);
	emit_dist_fields(cull_fields);
	if (layer_field != nullptr) {
		ss << "    out." << layer_field->name << " = v0." << layer_field->name << ";\n";
	}
	if (viewport_field != nullptr) {
		ss << "    out." << viewport_field->name << " = v0." << viewport_field->name << ";\n";
	}
	for (const auto& os: out_specs) {
		if (os.flat_eval) {
			ss << "    out." << os.out_name << " = v0." << os.src_name << ";\n";
		} else if (os.is_int) {
			ss << "    out." << os.out_name << " = is_fourth ? v0." << os.src_name
			   << " : kyty_rect_pick(v0." << os.src_name << ", v1." << os.src_name << ", v2."
			   << os.src_name << ", src_slot);\n";
		} else {
			ss << "    out." << os.out_name << " = is_fourth ? kyty_rect_interp(v0." << os.src_name
			   << ", v1." << os.src_name << ", v2." << os.src_name
			   << ", b0, b1, b2) : kyty_rect_pick(v0." << os.src_name << ", v1." << os.src_name
			   << ", v2." << os.src_name << ", src_slot);\n";
		}
	}
	ss << "    return out;\n}\n";

	transformed.append(ss.str());
	out.entry_point = "kyty_rectlist_main";
	out.msl_source  = std::move(transformed);
	return out;
}

} // namespace Libs::Graphics
