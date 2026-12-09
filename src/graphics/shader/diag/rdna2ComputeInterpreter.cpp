#include "graphics/shader/diag/rdna2ComputeInterpreter.h"

#include <fmt/format.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace Libs::Graphics::ShaderDiag {

namespace Decoder = Libs::Graphics::ShaderRecompiler::Decoder;

namespace {

using Decoder::Instruction;
using Decoder::Opcode;
using Decoder::Operand;
using Decoder::OperandKind;

constexpr uint32_t kNumSgprs   = 106u;
constexpr uint32_t kNumVgprs   = 256u;
constexpr uint32_t kMaxLanes   = 64u;
constexpr uint32_t kLdsSize    = 65536u;
constexpr uint64_t kScratchCap = 65536ull;

struct DecodedVSharp {
	uint64_t base48         = 0;
	uint32_t stride         = 0;
	bool     swizzle_enable = false;
	uint32_t num_records    = 0;
	uint32_t dst_sel        = 0;
	uint32_t data_format    = 0;
	uint32_t index_stride   = 0;
	bool     add_tid_enable = false;
	uint32_t oob_select     = 0;
	uint32_t type           = 0;

	static DecodedVSharp FromDwords(const std::array<uint32_t, 4>& dwords) noexcept {
		DecodedVSharp v {};
		v.base48         = static_cast<uint64_t>(dwords[0]) |
		                   ((static_cast<uint64_t>(dwords[1]) & 0xffffull) << 32u);
		v.stride         = (dwords[1] >> 16u) & 0x3fffu;
		v.swizzle_enable = ((dwords[1] >> 31u) & 1u) != 0u;
		v.num_records    = dwords[2];
		v.dst_sel        = dwords[3] & 0xfffu;
		v.data_format    = (dwords[3] >> 12u) & 0x7fu;
		v.index_stride   = (dwords[3] >> 21u) & 0x3u;
		v.add_tid_enable = ((dwords[3] >> 23u) & 1u) != 0u;
		v.oob_select     = (dwords[3] >> 28u) & 0x3u;
		v.type           = (dwords[3] >> 30u) & 0x3u;
		return v;
	}

	[[nodiscard]] uint64_t ScalarByteSize() const noexcept {
		return stride == 0u ? static_cast<uint64_t>(num_records)
		                    : static_cast<uint64_t>(stride) * static_cast<uint64_t>(num_records);
	}
};

struct WaveState {
	uint32_t                                        wave_size = 64u;
	uint32_t                                        wg[3]     = {0, 0, 0};
	uint32_t                                        wave_id   = 0;
	size_t                                          inst_idx  = 0;
	uint32_t                                        pc        = 0;
	uint64_t                                        exec      = 0;
	uint64_t                                        vcc       = 0;
	uint32_t                                        m0        = 0;
	bool                                            scc       = false;
	bool                                            halted    = false;
	bool                                            at_barrier = false;
	uint64_t                                        steps     = 0;
	std::array<uint32_t, kNumSgprs>                 sgpr {};
	std::array<std::array<uint32_t, kMaxLanes>, kNumVgprs> vgpr {};
	std::array<std::vector<uint8_t>, kMaxLanes>     scratch {};

	[[nodiscard]] uint64_t WaveMask() const noexcept {
		return wave_size == 32u ? 0xffffffffull : 0xffffffffffffffffull;
	}

	[[nodiscard]] uint64_t ActiveExec() const noexcept {
		return exec & WaveMask();
	}

	[[nodiscard]] uint64_t ActiveVcc() const noexcept {
		return vcc & WaveMask();
	}
};

inline float FlushDenormF32(float v, bool flush) noexcept {
	if (!flush) {
		return v;
	}
	const uint32_t bits = std::bit_cast<uint32_t>(v);
	if ((bits & 0x7fffffffu) < 0x00800000u) {
		return std::bit_cast<float>(bits & 0x80000000u);
	}
	return v;
}

inline uint32_t FlushDenormF32Bits(uint32_t bits, bool flush) noexcept {
	if (flush && (bits & 0x7fffffffu) < 0x00800000u) {
		return bits & 0x80000000u;
	}
	return bits;
}

inline uint32_t ApplyFloatResultModifiers(const Operand& dst, float val) noexcept {
	if (dst.omod == 1u) {
		val *= 2.0f;
	} else if (dst.omod == 2u) {
		val *= 4.0f;
	} else if (dst.omod == 3u) {
		val *= 0.5f;
	}
	if (dst.clamp) {
		if (std::isnan(val)) {
			val = 0.0f;
		} else if (val < 0.0f) {
			val = 0.0f;
		} else if (val > 1.0f) {
			val = 1.0f;
		}
	}
	return std::bit_cast<uint32_t>(val);
}

inline uint32_t ApplyFloatSourceModifiersBits(const Operand& src, uint32_t bits) noexcept {
	if (src.absolute) {
		bits &= 0x7fffffffu;
	}
	if (src.negate) {
		bits ^= 0x80000000u;
	}
	return bits;
}

inline uint64_t ApplyDoubleSourceModifiersBits(const Operand& src, uint64_t bits) noexcept {
	if (src.absolute) {
		bits &= 0x7fffffffffffffffull;
	}
	if (src.negate) {
		bits ^= 0x8000000000000000ull;
	}
	return bits;
}

inline bool HasUnsupportedOperandFlags(const Operand& op, bool allow_abs_neg,
                                       bool allow_clamp_omod, bool allow_sdwa_src,
                                       bool allow_sdwa_dst, bool allow_op_sel, bool is_dst,
                                       std::string& out_err, uint32_t pc,
                                       Opcode opcode) noexcept {
	if (op.dpp || op.dpp8 || (!allow_op_sel && op.op_sel) || op.op_sel_hi || op.negate_hi) {
		out_err = fmt::format("unsupported DPP/OP_SEL modifier on {} at pc 0x{:08x}",
		                      magic_enum::enum_name(opcode), pc);
		return true;
	}
	if (op.sdwa_sel > 6u || op.sdwa_dst_unused > 2u) {
		out_err = fmt::format("invalid SDWA selector/unused on {} at pc 0x{:08x}",
		                      magic_enum::enum_name(opcode), pc);
		return true;
	}
	if (is_dst) {
		if (!allow_sdwa_dst && (op.sdwa_sel != 6u || op.sdwa_sext)) {
			out_err = fmt::format("unsupported dst SDWA modifier on {} at pc 0x{:08x}",
			                      magic_enum::enum_name(opcode), pc);
			return true;
		}
	} else if (!allow_sdwa_src && (op.sdwa_sel != 6u || op.sdwa_sext)) {
		return true;
	}
	if (!allow_abs_neg && (op.absolute || op.negate)) {
		return true;
	}
	if (!allow_clamp_omod && (op.clamp || op.omod != 0u)) {
		return true;
	}
	return false;
}

bool CheckInstructionModifiers(const Instruction& inst, bool allow_src_abs_neg,
                               bool allow_dst_clamp_omod, std::string& out_err,
                               bool allow_sdwa_src = false, bool allow_sdwa_dst = false,
                               bool allow_op_sel = false) {
	if (HasUnsupportedOperandFlags(inst.dst, false, allow_dst_clamp_omod, allow_sdwa_src,
	                               allow_sdwa_dst, false, true, out_err, inst.pc, inst.opcode)) {
		if (out_err.empty()) {
			out_err = fmt::format("unsupported dst modifier on {} at pc 0x{:08x}",
			                      magic_enum::enum_name(inst.opcode), inst.pc);
		}
		return false;
	}
	if (inst.dst2.kind != OperandKind::Unknown) {
		std::string tmp_err;
		if (HasUnsupportedOperandFlags(inst.dst2, false, false, false, false, false, true, tmp_err,
		                               inst.pc, inst.opcode)) {
			out_err = tmp_err.empty()
			              ? fmt::format("unsupported dst2 modifier on {} at pc 0x{:08x}",
			                            magic_enum::enum_name(inst.opcode), inst.pc)
			              : tmp_err;
			return false;
		}
	}
	const Operand* srcs[4] = {&inst.src0, &inst.src1, &inst.src2, &inst.src3};
	for (uint32_t i = 0; i < inst.src_count && i < 4u; ++i) {
		std::string tmp_err;
		if (HasUnsupportedOperandFlags(*srcs[i], allow_src_abs_neg, false, allow_sdwa_src,
		                               allow_sdwa_dst, allow_op_sel, false, tmp_err, inst.pc,
		                               inst.opcode)) {
			out_err = tmp_err.empty()
			              ? fmt::format("unsupported src{} modifier on {} at pc 0x{:08x}", i,
			                            magic_enum::enum_name(inst.opcode), inst.pc)
			              : tmp_err;
			return false;
		}
	}
	return true;
}

inline void DecodeSdwaSelect(uint32_t sel, uint32_t& out_offset, uint32_t& out_width) noexcept {
	if (sel <= 3u) {
		out_offset = sel * 8u;
		out_width  = 8u;
	} else if (sel == 4u) {
		out_offset = 0u;
		out_width  = 16u;
	} else {
		out_offset = 16u;
		out_width  = 16u;
	}
}

bool ApplySdwaSourceU32(const Operand& op, uint32_t raw_val, uint32_t pc, uint32_t& out_val,
                        std::string& out_err) {
	if (op.sdwa_sel == 6u) {
		out_val = raw_val;
		return true;
	}
	if (op.sdwa_sel > 6u) {
		out_err = fmt::format("invalid SDWA source selector {} at pc 0x{:08x}", op.sdwa_sel, pc);
		return false;
	}
	uint32_t offset = 0;
	uint32_t width  = 32u;
	DecodeSdwaSelect(op.sdwa_sel, offset, width);
	const uint32_t mask      = (width == 32u) ? 0xffffffffu : ((1u << width) - 1u);
	uint32_t       extracted = (raw_val >> offset) & mask;
	if (op.sdwa_sext && width < 32u) {
		const uint32_t shift = 32u - width;
		extracted            = static_cast<uint32_t>(static_cast<int32_t>(extracted << shift) >> shift);
	}
	out_val = extracted;
	return true;
}

bool ApplySdwaDestinationU32(const Operand& dst, uint32_t old_val, uint32_t val, uint32_t pc,
                             uint32_t& out_val, std::string& out_err) {
	if (dst.sdwa_sel == 6u) {
		out_val = val;
		return true;
	}
	if (dst.sdwa_sel > 6u) {
		out_err = fmt::format("invalid SDWA destination selector {} at pc 0x{:08x}", dst.sdwa_sel,
		                      pc);
		return false;
	}
	uint32_t offset = 0;
	uint32_t width  = 32u;
	DecodeSdwaSelect(dst.sdwa_sel, offset, width);
	const uint32_t mask    = (1u << width) - 1u;
	const uint32_t payload = val & mask;
	switch (dst.sdwa_dst_unused) {
		case 0u: // PAD: zero unused bits
			out_val = payload << offset;
			return true;
		case 1u: { // SEXT: pad lower unused bits with 0, sign-extend upper bits from MSB of selected subfield
			const uint32_t shift = 32u - width;
			const uint32_t sext  = static_cast<uint32_t>(static_cast<int32_t>(payload << shift) >> shift);
			out_val              = sext << offset;
			return true;
		}
		case 2u: // PRESERVE: keep prior VGPR bits outside selected subfield
			out_val = (old_val & ~(mask << offset)) | (payload << offset);
			return true;
		default:
			out_err = fmt::format("reserved SDWA DST_U mode {} at pc 0x{:08x}", dst.sdwa_dst_unused,
			                      pc);
			return false;
	}
}

bool ReadScalarU32(const WaveState& w, const Operand& op, uint32_t& out_val,
                   std::string& out_err) {
	switch (op.kind) {
		case OperandKind::LiteralConstant:
		case OperandKind::IntegerInlineConstant:
		case OperandKind::FloatInlineConstant: out_val = op.value; return true;
		case OperandKind::Null:
		case OperandKind::SharedBase:
		case OperandKind::PrivateBase:
		case OperandKind::PopsExitingWaveId: out_val = 0u; return true;
		case OperandKind::Sgpr:
			if (op.reg >= kNumSgprs) {
				out_err = fmt::format("SGPR s{} out of range at pc 0x{:08x}", op.reg, w.pc);
				return false;
			}
			out_val = w.sgpr[op.reg];
			return true;
		case OperandKind::VccLo: out_val = static_cast<uint32_t>(w.vcc & 0xffffffffull); return true;
		case OperandKind::VccHi: out_val = static_cast<uint32_t>(w.vcc >> 32u); return true;
		case OperandKind::ExecLo: out_val = static_cast<uint32_t>(w.exec & 0xffffffffull); return true;
		case OperandKind::ExecHi: out_val = static_cast<uint32_t>(w.exec >> 32u); return true;
		case OperandKind::M0: out_val = w.m0; return true;
		case OperandKind::Scc: out_val = w.scc ? 1u : 0u; return true;
		case OperandKind::VccZ: out_val = w.ActiveVcc() == 0ull ? 1u : 0u; return true;
		case OperandKind::ExecZ: out_val = w.ActiveExec() == 0ull ? 1u : 0u; return true;
		default:
			out_err = fmt::format("invalid scalar source operand kind {} at pc 0x{:08x}",
			                      static_cast<uint32_t>(op.kind), w.pc);
			return false;
	}
}

bool ReadScalarU64(const WaveState& w, const Operand& op, bool sign_extend_literal,
                   uint64_t& out_val, std::string& out_err) {
	switch (op.kind) {
		case OperandKind::Null: out_val = 0ull; return true;
		case OperandKind::PrivateBase:
			out_val = static_cast<uint64_t>(Decoder::PrivateApertureHigh) << 32u;
			return true;
		case OperandKind::SharedBase:
			out_val = static_cast<uint64_t>(Decoder::SharedApertureHigh) << 32u;
			return true;
		case OperandKind::ExecLo: out_val = w.exec; return true;
		case OperandKind::VccLo: out_val = w.vcc; return true;
		case OperandKind::IntegerInlineConstant:
			out_val = op.signed_val < 0
			              ? static_cast<uint64_t>(static_cast<int64_t>(op.signed_val))
			              : static_cast<uint64_t>(op.value);
			return true;
		case OperandKind::LiteralConstant:
			out_val = sign_extend_literal
			              ? static_cast<uint64_t>(static_cast<int64_t>(std::bit_cast<int32_t>(op.value)))
			              : static_cast<uint64_t>(op.value);
			return true;
		case OperandKind::FloatInlineConstant:
			out_val = op.value == 0x3e22f983u
			              ? 0x3fc45f306dc9c882ull
			              : std::bit_cast<uint64_t>(
			                    static_cast<double>(std::bit_cast<float>(op.value)));
			return true;
		case OperandKind::Sgpr:
			if (op.reg + 1u >= kNumSgprs) {
				out_err = fmt::format("SGPR pair s{}:{} out of range at pc 0x{:08x}", op.reg,
				                      op.reg + 1u, w.pc);
				return false;
			}
			out_val = static_cast<uint64_t>(w.sgpr[op.reg]) |
			          (static_cast<uint64_t>(w.sgpr[op.reg + 1u]) << 32u);
			return true;
		default:
			out_err = fmt::format("invalid 64-bit scalar source kind {} at pc 0x{:08x}",
			                      static_cast<uint32_t>(op.kind), w.pc);
			return false;
	}
}

bool ReadScalarMask(const WaveState& w, const Operand& op, bool force_64, uint64_t& out_val,
                    std::string& out_err) {
	if (!force_64 && w.wave_size == 32u) {
		uint32_t val32 = 0;
		if (!ReadScalarU32(w, op, val32, out_err)) {
			return false;
		}
		out_val = static_cast<uint64_t>(val32);
		return true;
	}
	return ReadScalarU64(w, op, false, out_val, out_err);
}

bool WriteScalarU32(WaveState& w, const Operand& dst, uint32_t value, std::string& out_err) {
	switch (dst.kind) {
		case OperandKind::Null: return true;
		case OperandKind::Sgpr:
			if (dst.reg >= kNumSgprs) {
				out_err = fmt::format("SGPR dst s{} out of range at pc 0x{:08x}", dst.reg, w.pc);
				return false;
			}
			w.sgpr[dst.reg] = value;
			return true;
		case OperandKind::VccLo:
			w.vcc = (w.vcc & 0xffffffff00000000ull) | static_cast<uint64_t>(value);
			return true;
		case OperandKind::VccHi:
			w.vcc = (w.vcc & 0x00000000ffffffffull) | (static_cast<uint64_t>(value) << 32u);
			return true;
		case OperandKind::ExecLo:
			w.exec = (w.exec & 0xffffffff00000000ull) | static_cast<uint64_t>(value);
			return true;
		case OperandKind::ExecHi:
			w.exec = (w.exec & 0x00000000ffffffffull) | (static_cast<uint64_t>(value) << 32u);
			return true;
		case OperandKind::M0: w.m0 = value; return true;
		case OperandKind::Scc: w.scc = (value != 0u); return true;
		default:
			out_err = fmt::format("invalid scalar dst kind {} at pc 0x{:08x}",
			                      static_cast<uint32_t>(dst.kind), w.pc);
			return false;
	}
}

bool WriteScalarMask(WaveState& w, const Operand& dst, uint64_t value, bool force_64,
                     std::string& out_err) {
	const bool write_64 = force_64 || w.wave_size == 64u;
	if (!write_64) {
		return WriteScalarU32(w, dst, static_cast<uint32_t>(value & 0xffffffffull), out_err);
	}
	switch (dst.kind) {
		case OperandKind::Null: return true;
		case OperandKind::Sgpr:
			if (dst.reg + 1u >= kNumSgprs) {
				out_err = fmt::format("SGPR pair dst s{}:{} out of range at pc 0x{:08x}", dst.reg,
				                      dst.reg + 1u, w.pc);
				return false;
			}
			w.sgpr[dst.reg]      = static_cast<uint32_t>(value & 0xffffffffull);
			w.sgpr[dst.reg + 1u] = static_cast<uint32_t>(value >> 32u);
			return true;
		case OperandKind::VccLo:
		case OperandKind::VccHi: w.vcc = value; return true;
		case OperandKind::ExecLo:
		case OperandKind::ExecHi: w.exec = value & w.WaveMask(); return true;
		default:
			out_err = fmt::format("invalid 64-bit scalar dst kind {} at pc 0x{:08x}",
			                      static_cast<uint32_t>(dst.kind), w.pc);
			return false;
	}
}

bool ReadLaneU32(const WaveState& w, const Operand& op, uint32_t lane, uint32_t& out_val,
                 std::string& out_err) {
	uint32_t raw = 0;
	if (op.kind == OperandKind::Vgpr) {
		if (op.reg >= kNumVgprs) {
			out_err = fmt::format("VGPR v{} out of range at pc 0x{:08x}", op.reg, w.pc);
			return false;
		}
		raw = w.vgpr[op.reg][lane];
	} else if (!ReadScalarU32(w, op, raw, out_err)) {
		return false;
	}
	return ApplySdwaSourceU32(op, raw, w.pc, out_val, out_err);
}

bool ReadLaneU64(const WaveState& w, const Operand& op, uint32_t lane, bool sign_extend_literal,
                 uint64_t& out_val, std::string& out_err) {
	if (op.kind == OperandKind::Vgpr) {
		if (op.reg + 1u >= kNumVgprs) {
			out_err = fmt::format("VGPR pair v{}:{} out of range at pc 0x{:08x}", op.reg,
			                      op.reg + 1u, w.pc);
			return false;
		}
		out_val = static_cast<uint64_t>(w.vgpr[op.reg][lane]) |
		          (static_cast<uint64_t>(w.vgpr[op.reg + 1u][lane]) << 32u);
		return true;
	}
	return ReadScalarU64(w, op, sign_extend_literal, out_val, out_err);
}

bool WriteLaneU32(WaveState& w, const Operand& dst, uint32_t lane, uint32_t val,
                  std::string& out_err) {
	if (dst.kind != OperandKind::Vgpr || dst.reg >= kNumVgprs) {
		out_err = fmt::format("invalid VGPR dst v{} at pc 0x{:08x}", dst.reg, w.pc);
		return false;
	}
	uint32_t final_val = val;
	if (!ApplySdwaDestinationU32(dst, w.vgpr[dst.reg][lane], val, w.pc, final_val, out_err)) {
		return false;
	}
	w.vgpr[dst.reg][lane] = final_val;
	return true;
}

bool WriteLaneU32Reg(WaveState& w, uint32_t reg, uint32_t lane, uint32_t val,
                     std::string& out_err) {
	if (reg >= kNumVgprs) {
		out_err = fmt::format("VGPR v{} out of range at pc 0x{:08x}", reg, w.pc);
		return false;
	}
	w.vgpr[reg][lane] = val;
	return true;
}

bool WriteLaneU64(WaveState& w, const Operand& dst, uint32_t lane, uint64_t val,
                  std::string& out_err) {
	if (dst.kind != OperandKind::Vgpr || dst.reg + 1u >= kNumVgprs) {
		out_err = fmt::format("invalid VGPR pair dst v{}:{} at pc 0x{:08x}", dst.reg, dst.reg + 1u,
		                      w.pc);
		return false;
	}
	w.vgpr[dst.reg][lane]      = static_cast<uint32_t>(val & 0xffffffffull);
	w.vgpr[dst.reg + 1u][lane] = static_cast<uint32_t>(val >> 32u);
	return true;
}

bool ReadLaneF32(const WaveState& w, const Operand& op, uint32_t lane, bool flush_denorms,
                 float& out_val, std::string& out_err) {
	uint32_t bits = 0;
	if (!ReadLaneU32(w, op, lane, bits, out_err)) {
		return false;
	}
	bits    = ApplyFloatSourceModifiersBits(op, bits);
	bits    = FlushDenormF32Bits(bits, flush_denorms);
	out_val = std::bit_cast<float>(bits);
	return true;
}

bool ReadLaneF32RawMod(const WaveState& w, const Operand& op, uint32_t lane, uint32_t& out_bits,
                       std::string& out_err) {
	uint32_t bits = 0;
	if (!ReadLaneU32(w, op, lane, bits, out_err)) {
		return false;
	}
	out_bits = ApplyFloatSourceModifiersBits(op, bits);
	return true;
}

float HalfBitsToFloat(uint16_t h) noexcept {
	const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
	const uint32_t exp  = (h >> 10u) & 0x1fu;
	const uint32_t mant = h & 0x03ffu;
	if (exp == 0u) {
		if (mant == 0u) {
			return std::bit_cast<float>(sign);
		}
		const float f = std::ldexpf(static_cast<float>(mant), -24);
		return sign != 0u ? -f : f;
	}
	if (exp == 0x1fu) {
		if (mant == 0u) {
			return std::bit_cast<float>(sign | 0x7f800000u);
		}
		const uint32_t f_mant = (mant << 13u) | 0x00400000u;
		return std::bit_cast<float>(sign | 0x7f800000u | f_mant);
	}
	return std::bit_cast<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

bool ReadLane16Bits(const WaveState& w, const Operand& op, uint32_t lane, bool is_float16,
                    uint16_t& out_bits, std::string& out_err) {
	uint32_t raw = 0;
	if (op.kind == OperandKind::Vgpr) {
		if (op.reg >= kNumVgprs) {
			out_err = fmt::format("VGPR v{} out of range at pc 0x{:08x}", op.reg, w.pc);
			return false;
		}
		raw = w.vgpr[op.reg][lane];
	} else if (op.kind == OperandKind::FloatInlineConstant) {
		const uint32_t v = op.value;
		raw              = (v == 0x3e22f983u)
		                       ? 0x3118u
		                       : (((v >> 16u) & 0x8000u) |
                             ((((v >> 23u) & 0xffu) - 112u) << 10u));
	} else if (!ReadScalarU32(w, op, raw, out_err)) {
		return false;
	}

	uint32_t offset = op.op_sel ? 16u : 0u;
	uint32_t width  = 16u;
	if (op.sdwa_sel <= 3u) {
		offset = op.sdwa_sel * 8u;
		width  = 8u;
	} else if (op.sdwa_sel == 4u || op.sdwa_sel == 5u) {
		offset = op.sdwa_sel == 5u ? 16u : 0u;
	} else if (op.sdwa_sel > 6u) {
		out_err = fmt::format("invalid SDWA source selector {} at pc 0x{:08x}", op.sdwa_sel, w.pc);
		return false;
	}

	const uint32_t mask      = (width == 8u) ? 0xffu : 0xffffu;
	uint32_t       extracted = (raw >> offset) & mask;
	if (width == 8u && op.sdwa_sext) {
		const uint32_t shift = 32u - 8u;
		extracted = static_cast<uint32_t>(static_cast<int32_t>(extracted << shift) >> shift) & 0xffffu;
	}
	if (is_float16) {
		if (op.absolute) {
			extracted &= 0x7fffu;
		}
		if (op.negate) {
			extracted ^= 0x8000u;
		}
	}
	out_bits = static_cast<uint16_t>(extracted & 0xffffu);
	return true;
}

[[maybe_unused]] bool ReadLaneF64(const WaveState& w, const Operand& op, uint32_t lane,
                                  double& out_val, std::string& out_err) {
	uint64_t bits = 0;
	if (op.kind == OperandKind::LiteralConstant) {
		bits = static_cast<uint64_t>(op.value) << 32u;
	} else if (!ReadLaneU64(w, op, lane, false, bits, out_err)) {
		return false;
	}
	bits    = ApplyDoubleSourceModifiersBits(op, bits);
	out_val = std::bit_cast<double>(bits);
	return true;
}

bool IsCmpxOpcode(Opcode op) noexcept {
	switch (op) {
		case Opcode::V_CMPX_LT_F32:
		case Opcode::V_CMPX_EQ_F32:
		case Opcode::V_CMPX_LE_F32:
		case Opcode::V_CMPX_GT_F32:
		case Opcode::V_CMPX_LG_F32:
		case Opcode::V_CMPX_GE_F32:
		case Opcode::V_CMPX_O_F32:
		case Opcode::V_CMPX_U_F32:
		case Opcode::V_CMPX_NGE_F32:
		case Opcode::V_CMPX_NLG_F32:
		case Opcode::V_CMPX_NGT_F32:
		case Opcode::V_CMPX_NLE_F32:
		case Opcode::V_CMPX_NEQ_F32:
		case Opcode::V_CMPX_NLT_F32:
		case Opcode::V_CMPX_F_F32:
		case Opcode::V_CMPX_TRU_F32:
		case Opcode::V_CMPX_CLASS_F32:
		case Opcode::V_CMPX_F_I32:
		case Opcode::V_CMPX_T_I32:
		case Opcode::V_CMPX_LT_I32:
		case Opcode::V_CMPX_EQ_I32:
		case Opcode::V_CMPX_LE_I32:
		case Opcode::V_CMPX_GT_I32:
		case Opcode::V_CMPX_NE_I32:
		case Opcode::V_CMPX_GE_I32:
		case Opcode::V_CMPX_F_U32:
		case Opcode::V_CMPX_T_U32:
		case Opcode::V_CMPX_LT_U32:
		case Opcode::V_CMPX_EQ_U32:
		case Opcode::V_CMPX_LE_U32:
		case Opcode::V_CMPX_GT_U32:
		case Opcode::V_CMPX_NE_U32:
		case Opcode::V_CMPX_GE_U32:
		case Opcode::V_CMPX_LT_I16:
		case Opcode::V_CMPX_EQ_I16:
		case Opcode::V_CMPX_LE_I16:
		case Opcode::V_CMPX_GT_I16:
		case Opcode::V_CMPX_NE_I16:
		case Opcode::V_CMPX_GE_I16:
		case Opcode::V_CMPX_LT_U16:
		case Opcode::V_CMPX_EQ_U16:
		case Opcode::V_CMPX_LE_U16:
		case Opcode::V_CMPX_GT_U16:
		case Opcode::V_CMPX_NE_U16:
		case Opcode::V_CMPX_GE_U16:
		case Opcode::V_CMPX_CLASS_F16:
		case Opcode::V_CMPX_F_F16:
		case Opcode::V_CMPX_LT_F16:
		case Opcode::V_CMPX_EQ_F16:
		case Opcode::V_CMPX_LE_F16:
		case Opcode::V_CMPX_GT_F16:
		case Opcode::V_CMPX_LG_F16:
		case Opcode::V_CMPX_GE_F16:
		case Opcode::V_CMPX_O_F16:
		case Opcode::V_CMPX_U_F16:
		case Opcode::V_CMPX_NGE_F16:
		case Opcode::V_CMPX_NLG_F16:
		case Opcode::V_CMPX_NGT_F16:
		case Opcode::V_CMPX_NLE_F16:
		case Opcode::V_CMPX_NEQ_F16:
		case Opcode::V_CMPX_NLT_F16:
		case Opcode::V_CMPX_TRU_F16:
		case Opcode::V_CMPX_F_I64:
		case Opcode::V_CMPX_LT_I64:
		case Opcode::V_CMPX_EQ_I64:
		case Opcode::V_CMPX_LE_I64:
		case Opcode::V_CMPX_GT_I64:
		case Opcode::V_CMPX_NE_I64:
		case Opcode::V_CMPX_GE_I64:
		case Opcode::V_CMPX_T_I64:
		case Opcode::V_CMPX_F_U64:
		case Opcode::V_CMPX_LT_U64:
		case Opcode::V_CMPX_EQ_U64:
		case Opcode::V_CMPX_LE_U64:
		case Opcode::V_CMPX_GT_U64:
		case Opcode::V_CMPX_NE_U64:
		case Opcode::V_CMPX_GE_U64:
		case Opcode::V_CMPX_T_U64: return true;
		default: return false;
	}
}

uint32_t MinMaxF32Bits(uint32_t lhs_bits, uint32_t rhs_bits, bool is_max) noexcept {
	const auto is_nan = [](uint32_t b) {
		return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u);
	};
	const auto is_zero = [](uint32_t b) { return (b & 0x7fffffffu) == 0u; };
	if (is_nan(lhs_bits)) {
		return rhs_bits;
	}
	if (is_nan(rhs_bits)) {
		return lhs_bits;
	}
	if (is_zero(lhs_bits) && is_zero(rhs_bits)) {
		return is_max ? (lhs_bits & rhs_bits) : (lhs_bits | rhs_bits);
	}
	const float lhs = std::bit_cast<float>(lhs_bits);
	const float rhs = std::bit_cast<float>(rhs_bits);
	const bool  pick_lhs = is_max ? (lhs >= rhs) : (lhs < rhs);
	return pick_lhs ? lhs_bits : rhs_bits;
}

bool ClassifyF32(uint32_t bits, uint32_t mask) noexcept {
	const bool     sign     = (bits & 0x80000000u) != 0u;
	const uint32_t exp      = (bits >> 23u) & 0xffu;
	const uint32_t mant     = bits & 0x007fffffu;
	const bool     is_snan  = (exp == 0xffu) && (mant != 0u) && ((mant & 0x00400000u) == 0u);
	const bool     is_qnan  = (exp == 0xffu) && ((mant & 0x00400000u) != 0u);
	const bool     is_inf   = (exp == 0xffu) && (mant == 0u);
	const bool     is_norm  = (exp > 0u) && (exp < 0xffu);
	const bool     is_den   = (exp == 0u) && (mant != 0u);
	const bool     is_zero  = (exp == 0u) && (mant == 0u);

	uint32_t cls = 0u;
	if (is_snan) cls |= 1u << 0u;
	if (is_qnan) cls |= 1u << 1u;
	if (is_inf && sign) cls |= 1u << 2u;
	if (is_norm && sign) cls |= 1u << 3u;
	if (is_den && sign) cls |= 1u << 4u;
	if (is_zero && sign) cls |= 1u << 5u;
	if (is_zero && !sign) cls |= 1u << 6u;
	if (is_den && !sign) cls |= 1u << 7u;
	if (is_norm && !sign) cls |= 1u << 8u;
	if (is_inf && !sign) cls |= 1u << 9u;
	return (cls & mask) != 0u;
}

uint32_t ConvertF32ToU32(float f) noexcept {
	if (std::isnan(f) || f <= 0.0f) {
		return 0u;
	}
	if (f >= 4294967296.0f) {
		return 0xffffffffu;
	}
	return static_cast<uint32_t>(std::truncf(f));
}

uint32_t ConvertF32ToI32(float f) noexcept {
	if (std::isnan(f)) {
		return 0u;
	}
	if (f <= -2147483648.0f) {
		return 0x80000000u;
	}
	if (f >= 2147483648.0f) {
		return 0x7fffffffu;
	}
	return static_cast<uint32_t>(static_cast<int32_t>(std::truncf(f)));
}

bool ComputeBufferAccess(const WaveState& w, const Instruction& inst, const DecodedVSharp& v,
                         uint32_t lane, uint32_t first_src_idx, uint32_t bytes_per_comp,
                         uint64_t& out_base_addr, uint32_t& out_offset, uint32_t& out_index,
                         uint32_t& out_soffset, std::string& out_err) {
	uint32_t vindex  = 0;
	uint32_t voffset = 0;
	uint32_t soffset = 0;

	if (inst.idxen && inst.offen) {
		if (!ReadLaneU32(w, inst.src0, lane, vindex, out_err)) return false;
		if (inst.src0.kind != OperandKind::Vgpr || inst.src0.reg + 1u >= kNumVgprs) {
			out_err = fmt::format("MUBUF idxen+offen vaddr out of range at pc 0x{:08x}", w.pc);
			return false;
		}
		voffset = w.vgpr[inst.src0.reg + 1u][lane];
	} else if (inst.idxen) {
		if (!ReadLaneU32(w, inst.src0, lane, vindex, out_err)) return false;
	} else if (inst.offen) {
		if (!ReadLaneU32(w, inst.src0, lane, voffset, out_err)) return false;
	}
	(void)first_src_idx;
	if (!ReadScalarU32(w, inst.src2, soffset, out_err)) return false;

	const uint32_t index  = vindex + (v.add_tid_enable ? (lane & 63u) : 0u);
	const uint32_t offset = voffset + inst.offset;
	const bool     swz    = v.swizzle_enable && v.stride != 0u;

	uint64_t rel_byte = 0;
	if (swz) {
		const uint32_t index_shift = v.index_stride + 3u;
		const uint32_t indices     = 1u << index_shift;
		const uint32_t index_msb   = index >> index_shift;
		const uint32_t index_lsb   = index & (indices - 1u);
		const uint32_t offset_msb  = offset & ~3u;
		const uint32_t offset_lsb  = offset & 3u;
		const uint64_t msb =
		    (static_cast<uint64_t>(index_msb) * v.stride + offset_msb) * indices;
		const uint64_t lsb = (static_cast<uint64_t>(index_lsb) << 2u) + offset_lsb;
		rel_byte           = msb + lsb + soffset;
	} else {
		rel_byte = static_cast<uint64_t>(index) * v.stride + offset + soffset;
	}
	const uint64_t align_mask = bytes_per_comp >= 4u ? ~3ull
	                            : bytes_per_comp == 2u ? ~1ull
	                                                   : ~0ull;
	out_base_addr = (v.base48 + rel_byte) & align_mask;
	out_offset    = offset;
	out_index     = index;
	out_soffset   = soffset;
	return true;
}

bool BufferComponentInBounds(const DecodedVSharp& v, uint32_t index, uint32_t offset,
                             uint32_t soffset, uint32_t displacement, uint32_t bytes) noexcept {
	if (v.base48 == 0ull || v.data_format == 0u) {
		return false;
	}
	const uint64_t off_c = static_cast<uint64_t>(offset) + displacement;
	switch (v.oob_select) {
		case 0u:
			return (index < v.num_records) && (off_c < static_cast<uint64_t>(v.stride));
		case 1u:
			return index < v.num_records;
		case 2u:
			return v.num_records != 0u;
		case 3u: {
			if (soffset > v.num_records) {
				return false;
			}
			const uint32_t raw_records = v.num_records - soffset;
			if (v.swizzle_enable && v.stride != 0u) {
				return (index < raw_records) && (v.stride >= bytes) &&
				       (off_c <= static_cast<uint64_t>(v.stride) - bytes);
			}
			const uint64_t linear_off = static_cast<uint64_t>(index) * v.stride + off_c;
			return (raw_records >= bytes) && (linear_off <= raw_records - bytes);
		}
		default: return false;
	}
}

bool ComputeFlatOrGlobalAddr(const WaveState& w, const Instruction& inst, uint32_t lane,
                             uint64_t& out_addr, std::string& out_err) {
	uint64_t base_or_full = 0;
	if (inst.src1.kind == OperandKind::Vgpr) {
		uint32_t lo = 0;
		uint32_t hi = 0;
		if (!ReadLaneU32(w, inst.src0, lane, lo, out_err) ||
		    !ReadLaneU32(w, inst.src1, lane, hi, out_err)) {
			return false;
		}
		base_or_full = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
	} else {
		uint64_t sbase = 0;
		uint32_t voff  = 0;
		if (!ReadScalarU64(w, inst.src1, false, sbase, out_err) ||
		    !ReadLaneU32(w, inst.src0, lane, voff, out_err)) {
			return false;
		}
		base_or_full = sbase + static_cast<uint64_t>(voff);
	}
	const int64_t imm = static_cast<int64_t>(static_cast<int32_t>(inst.offset));
	out_addr          = static_cast<uint64_t>(static_cast<int64_t>(base_or_full) + imm);
	return true;
}

bool ReadFlatMemory(const WaveState& w, GuestMemoryView& mem, const std::array<uint8_t, kLdsSize>& lds,
                    uint32_t segment, uint32_t lane, uint64_t addr, void* dst, size_t size,
                    std::string& out_err) {
	const uint32_t hi = static_cast<uint32_t>(addr >> 32u);
	if (segment == 1u || (segment == 0u && hi == Decoder::PrivateApertureHigh)) {
		const uint64_t off = addr & 0xffffffffull;
		if (off + size > w.scratch[lane].size()) {
			out_err = fmt::format("scratch read OOB at 0x{:016x} size {} (pc 0x{:08x})", addr,
			                      size, w.pc);
			return false;
		}
		std::memcpy(dst, w.scratch[lane].data() + off, size);
		return true;
	}
	if (segment == 0u && hi == Decoder::SharedApertureHigh) {
		const uint64_t off = addr & 0xffffull;
		if (off + size > lds.size()) {
			out_err = fmt::format("flat LDS read OOB at 0x{:016x} size {} (pc 0x{:08x})", addr,
			                      size, w.pc);
			return false;
		}
		std::memcpy(dst, lds.data() + off, size);
		return true;
	}
	return mem.ReadBytes(addr, dst, size, &out_err);
}

bool WriteFlatMemory(WaveState& w, GuestMemoryView& mem, std::array<uint8_t, kLdsSize>& lds,
                     uint32_t segment, uint32_t lane, uint64_t addr, const void* src, size_t size,
                     std::string& out_err) {
	const uint32_t hi = static_cast<uint32_t>(addr >> 32u);
	if (segment == 1u || (segment == 0u && hi == Decoder::PrivateApertureHigh)) {
		const uint64_t off = addr & 0xffffffffull;
		if (off + size > kScratchCap) {
			out_err = fmt::format("scratch write OOB at 0x{:016x} size {} (pc 0x{:08x})", addr,
			                      size, w.pc);
			return false;
		}
		if (off + size > w.scratch[lane].size()) {
			w.scratch[lane].resize(static_cast<size_t>(off + size), 0);
		}
		std::memcpy(w.scratch[lane].data() + off, src, size);
		return true;
	}
	if (segment == 0u && hi == Decoder::SharedApertureHigh) {
		const uint64_t off = addr & 0xffffull;
		if (off + size > lds.size()) {
			out_err = fmt::format("flat LDS write OOB at 0x{:016x} size {} (pc 0x{:08x})", addr,
			                      size, w.pc);
			return false;
		}
		std::memcpy(lds.data() + off, src, size);
		return true;
	}
	return mem.WriteBytes(addr, src, size, &out_err);
}

uint32_t ShiftRightArithmetic32(uint32_t v, uint32_t shift) noexcept {
	return static_cast<uint32_t>(static_cast<int32_t>(v) >> (shift & 31u));
}

uint64_t ShiftRightArithmetic64(uint64_t v, uint32_t shift) noexcept {
	return static_cast<uint64_t>(static_cast<int64_t>(v) >> (shift & 63u));
}

bool StepWaveInstruction(WaveState& w, const std::vector<Instruction>& instructions,
                         const std::unordered_map<uint32_t, size_t>& pc_to_index,
                         GuestMemoryView& mem, std::array<uint8_t, kLdsSize>& lds,
                         const InterpreterOptions& options, std::string& out_err) {
	if (w.inst_idx >= instructions.size()) {
		out_err = fmt::format("PC out of program bounds (inst_idx={} / {})", w.inst_idx,
		                      instructions.size());
		return false;
	}
	const Instruction& inst = instructions[w.inst_idx];
	w.pc                    = inst.pc;
	if (inst.opcode == Opcode::UNKNOWN || inst.opcode == Opcode::UNSUPPORTED) {
		out_err = fmt::format("unknown/unsupported opcode {} (id=0x{:02x}) at pc 0x{:08x}: {}",
		                      magic_enum::enum_name(inst.opcode), inst.opcode_id, inst.pc,
		                      inst.unsupported_reason);
		return false;
	}

	const uint64_t active_exec = w.ActiveExec();
	size_t         next_idx    = w.inst_idx + 1u;

	const auto jump_to_target = [&]() -> bool {
		auto it = pc_to_index.find(inst.branch_target);
		if (it == pc_to_index.end()) {
			out_err = fmt::format("branch target 0x{:08x} not found from pc 0x{:08x}",
			                      inst.branch_target, inst.pc);
			return false;
		}
		next_idx = it->second;
		return true;
	};

	const auto set_exec_mask = [&](uint64_t new_exec) {
		w.exec = new_exec & w.WaveMask();
	};

	switch (inst.opcode) {
		// Control / Nops / Barriers
		case Opcode::S_NOP:
		case Opcode::S_WAITCNT:
		case Opcode::S_WAITCNT_VSCNT:
		case Opcode::S_WAITCNT_DEPCTR:
		case Opcode::S_INST_PREFETCH:
		case Opcode::S_SLEEP:
		case Opcode::S_SETPRIO:
		case Opcode::S_SETREG_B32:
		case Opcode::S_SENDMSG:
		case Opcode::S_TTRACEDATA:
		case Opcode::V_NOP: break;

		case Opcode::S_ENDPGM:
			w.halted = true;
			return true;

		case Opcode::S_BARRIER:
			w.at_barrier = true;
			w.inst_idx   = next_idx;
			return true;

		case Opcode::S_BRANCH:
			if (!jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_SCC0:
			if (!w.scc && !jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_SCC1:
			if (w.scc && !jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_VCCZ:
			if (w.ActiveVcc() == 0ull && !jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_VCCNZ:
			if (w.ActiveVcc() != 0ull && !jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_EXECZ:
			if (w.ActiveExec() == 0ull && !jump_to_target()) return false;
			break;
		case Opcode::S_CBRANCH_EXECNZ:
			if (w.ActiveExec() != 0ull && !jump_to_target()) return false;
			break;

		// Scalar ALU (32-bit & 64-bit)
		case Opcode::S_MOV_B32:
		case Opcode::S_MOVK_I32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t v = 0;
			if (!ReadScalarU32(w, inst.src0, v, out_err)) return false;
			if (!WriteScalarU32(w, inst.dst, v, out_err)) return false;
			break;
		}
		case Opcode::S_MOV_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t v = 0;
			if (!ReadScalarU64(w, inst.src0, false, v, out_err)) return false;
			if (!WriteScalarMask(w, inst.dst, v, true, out_err)) return false;
			break;
		}
		case Opcode::S_CMOV_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (w.scc) {
				uint64_t v = 0;
				if (!ReadScalarU64(w, inst.src0, false, v, out_err)) return false;
				if (!WriteScalarMask(w, inst.dst, v, true, out_err)) return false;
			}
			break;
		}
		case Opcode::S_CSELECT_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t a = 0, b = 0;
			if (!ReadScalarU32(w, inst.src0, a, out_err) ||
			    !ReadScalarU32(w, inst.src1, b, out_err))
				return false;
			if (!WriteScalarU32(w, inst.dst, w.scc ? a : b, out_err)) return false;
			break;
		}
		case Opcode::S_CSELECT_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t a = 0, b = 0;
			if (!ReadScalarU64(w, inst.src0, false, a, out_err) ||
			    !ReadScalarU64(w, inst.src1, false, b, out_err))
				return false;
			if (!WriteScalarMask(w, inst.dst, w.scc ? a : b, true, out_err)) return false;
			break;
		}
		case Opcode::S_GETPC_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const uint64_t pc_addr = options.shader_base_address + inst.pc + 4ull;
			if (!WriteScalarMask(w, inst.dst, pc_addr, true, out_err)) return false;
			break;
		}
		case Opcode::S_AND_SAVEEXEC_B32:
		case Opcode::S_ANDN1_SAVEEXEC_B32:
		case Opcode::S_ORN2_SAVEEXEC_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const uint32_t old = static_cast<uint32_t>(w.exec & 0xffffffffull);
			uint32_t       src = 0;
			if (!ReadScalarU32(w, inst.src0, src, out_err)) return false;
			uint32_t res = 0;
			if (inst.opcode == Opcode::S_AND_SAVEEXEC_B32) res = old & src;
			else if (inst.opcode == Opcode::S_ANDN1_SAVEEXEC_B32) res = (~old) & src;
			else res = old | (~src);
			if (!WriteScalarU32(w, inst.dst, old, out_err)) return false;
			w.exec = (w.exec & 0xffffffff00000000ull) | static_cast<uint64_t>(res);
			w.scc  = (res != 0u);
			break;
		}
		case Opcode::S_AND_SAVEEXEC_B64:
		case Opcode::S_ANDN1_SAVEEXEC_B64:
		case Opcode::S_ORN2_SAVEEXEC_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const uint64_t old = w.ActiveExec();
			uint64_t       src = 0;
			if (!ReadScalarU64(w, inst.src0, false, src, out_err)) return false;
			src &= w.WaveMask();
			uint64_t res = 0;
			if (inst.opcode == Opcode::S_AND_SAVEEXEC_B64) res = old & src;
			else if (inst.opcode == Opcode::S_ANDN1_SAVEEXEC_B64) res = (~old) & src;
			else res = old | (~src);
			res &= w.WaveMask();
			if (!WriteScalarMask(w, inst.dst, old, true, out_err)) return false;
			set_exec_mask(res);
			w.scc = (res != 0ull);
			break;
		}
		case Opcode::S_NOT_B32:
		case Opcode::S_BREV_B32:
		case Opcode::S_BCNT0_I32_B32:
		case Opcode::S_BCNT1_I32_B32:
		case Opcode::S_FF0_I32_B32:
		case Opcode::S_FF1_I32_B32:
		case Opcode::S_FLBIT_I32_B32:
		case Opcode::S_ABS_I32:
		case Opcode::S_SEXT_I32_I8:
		case Opcode::S_SEXT_I32_I16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t s = 0;
			if (!ReadScalarU32(w, inst.src0, s, out_err)) return false;
			uint32_t res = 0;
			switch (inst.opcode) {
				case Opcode::S_NOT_B32:
					res   = ~s;
					w.scc = (res != 0u);
					break;
				case Opcode::S_BREV_B32: {
					uint32_t r = 0;
					for (uint32_t b = 0; b < 32u; ++b) {
						if ((s >> b) & 1u) r |= 1u << (31u - b);
					}
					res = r;
					break;
				}
				case Opcode::S_BCNT0_I32_B32:
					res   = static_cast<uint32_t>(std::popcount(~s));
					w.scc = (res != 0u);
					break;
				case Opcode::S_BCNT1_I32_B32:
					res   = static_cast<uint32_t>(std::popcount(s));
					w.scc = (res != 0u);
					break;
				case Opcode::S_FF0_I32_B32:
					res = (~s == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countr_zero(~s));
					break;
				case Opcode::S_FF1_I32_B32:
					res = (s == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countr_zero(s));
					break;
				case Opcode::S_FLBIT_I32_B32:
					res = (s == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countl_zero(s));
					break;
				case Opcode::S_ABS_I32: {
					const int32_t si = static_cast<int32_t>(s);
					res              = static_cast<uint32_t>(si < 0 ? -static_cast<int64_t>(si) : si);
					w.scc            = (res != 0u);
					break;
				}
				case Opcode::S_SEXT_I32_I8:
					res = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(s & 0xffu)));
					break;
				case Opcode::S_SEXT_I32_I16:
					res = static_cast<uint32_t>(
					    static_cast<int32_t>(static_cast<int16_t>(s & 0xffffu)));
					break;
				default: break;
			}
			if (!WriteScalarU32(w, inst.dst, res, out_err)) return false;
			break;
		}
		case Opcode::S_NOT_B64:
		case Opcode::S_BREV_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t s = 0;
			if (!ReadScalarU64(w, inst.src0, false, s, out_err)) return false;
			uint64_t res = 0;
			if (inst.opcode == Opcode::S_NOT_B64) {
				res   = ~s;
				w.scc = (res != 0ull);
			} else {
				for (uint32_t b = 0; b < 64u; ++b) {
					if ((s >> b) & 1ull) res |= 1ull << (63u - b);
				}
			}
			if (!WriteScalarMask(w, inst.dst, res, true, out_err)) return false;
			break;
		}
		case Opcode::S_BCNT0_I32_B64:
		case Opcode::S_BCNT1_I32_B64:
		case Opcode::S_FF0_I32_B64:
		case Opcode::S_FF1_I32_B64:
		case Opcode::S_FLBIT_I32_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t s = 0;
			if (!ReadScalarU64(w, inst.src0, false, s, out_err)) return false;
			uint32_t res = 0;
			switch (inst.opcode) {
				case Opcode::S_BCNT0_I32_B64:
					res   = static_cast<uint32_t>(std::popcount(~s));
					w.scc = (res != 0u);
					break;
				case Opcode::S_BCNT1_I32_B64:
					res   = static_cast<uint32_t>(std::popcount(s));
					w.scc = (res != 0u);
					break;
				case Opcode::S_FF0_I32_B64:
					res = (~s == 0ull) ? 0xffffffffu : static_cast<uint32_t>(std::countr_zero(~s));
					break;
				case Opcode::S_FF1_I32_B64:
					res = (s == 0ull) ? 0xffffffffu : static_cast<uint32_t>(std::countr_zero(s));
					break;
				case Opcode::S_FLBIT_I32_B64:
					res = (s == 0ull) ? 0xffffffffu : static_cast<uint32_t>(std::countl_zero(s));
					break;
				default: break;
			}
			if (!WriteScalarU32(w, inst.dst, res, out_err)) return false;
			break;
		}
		case Opcode::S_BITSET0_B32:
		case Opcode::S_BITSET1_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t off = 0, old = 0;
			if (!ReadScalarU32(w, inst.src0, off, out_err) ||
			    !ReadScalarU32(w, inst.dst, old, out_err))
				return false;
			const uint32_t bit = 1u << (off & 31u);
			const uint32_t res = (inst.opcode == Opcode::S_BITSET1_B32) ? (old | bit) : (old & ~bit);
			if (!WriteScalarU32(w, inst.dst, res, out_err)) return false;
			break;
		}
		case Opcode::S_BITSET0_B64:
		case Opcode::S_BITSET1_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t off = 0;
			uint64_t old = 0;
			if (!ReadScalarU32(w, inst.src0, off, out_err) ||
			    !ReadScalarU64(w, inst.dst, false, old, out_err))
				return false;
			const uint64_t bit = 1ull << (off & 63u);
			const uint64_t res = (inst.opcode == Opcode::S_BITSET1_B64) ? (old | bit) : (old & ~bit);
			if (!WriteScalarMask(w, inst.dst, res, true, out_err)) return false;
			break;
		}

		// Scalar 32-bit binary ops
		case Opcode::S_ADD_U32:
		case Opcode::S_ADDC_U32:
		case Opcode::S_SUB_U32:
		case Opcode::S_SUBB_U32:
		case Opcode::S_ADD_I32:
		case Opcode::S_SUB_I32:
		case Opcode::S_ABSDIFF_I32:
		case Opcode::S_LSHL1_ADD_U32:
		case Opcode::S_LSHL2_ADD_U32:
		case Opcode::S_LSHL3_ADD_U32:
		case Opcode::S_LSHL4_ADD_U32:
		case Opcode::S_MIN_I32:
		case Opcode::S_MAX_I32:
		case Opcode::S_MIN_U32:
		case Opcode::S_MAX_U32:
		case Opcode::S_AND_B32:
		case Opcode::S_ANDN2_B32:
		case Opcode::S_OR_B32:
		case Opcode::S_ORN2_B32:
		case Opcode::S_XOR_B32:
		case Opcode::S_NAND_B32:
		case Opcode::S_NOR_B32:
		case Opcode::S_XNOR_B32:
		case Opcode::S_LSHL_B32:
		case Opcode::S_LSHR_B32:
		case Opcode::S_ASHR_I32:
		case Opcode::S_MUL_I32:
		case Opcode::S_MULK_I32:
		case Opcode::S_MUL_HI_U32:
		case Opcode::S_MUL_HI_I32:
		case Opcode::S_BFM_B32:
		case Opcode::S_BFE_U32:
		case Opcode::S_BFE_I32:
		case Opcode::S_PACK_LL_B32_B16:
		case Opcode::S_PACK_LH_B32_B16:
		case Opcode::S_PACK_HH_B32_B16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t a = 0, b = 0;
			if (!ReadScalarU32(w, inst.src0, a, out_err) ||
			    !ReadScalarU32(w, inst.src1, b, out_err))
				return false;
			uint32_t res = 0;
			switch (inst.opcode) {
				case Opcode::S_ADD_U32: {
					const uint64_t sum = static_cast<uint64_t>(a) + b;
					res                = static_cast<uint32_t>(sum);
					w.scc              = (sum >> 32u) != 0ull;
					break;
				}
				case Opcode::S_ADDC_U32: {
					const uint64_t sum = static_cast<uint64_t>(a) + b + (w.scc ? 1ull : 0ull);
					res                = static_cast<uint32_t>(sum);
					w.scc              = (sum >> 32u) != 0ull;
					break;
				}
				case Opcode::S_SUB_U32:
					res   = a - b;
					w.scc = b > a;
					break;
				case Opcode::S_SUBB_U32: {
					const uint32_t cin     = w.scc ? 1u : 0u;
					const uint32_t partial = a - b;
					res                    = partial - cin;
					w.scc                  = (b > a) || (cin > partial);
					break;
				}
				case Opcode::S_ADD_I32: {
					res   = a + b;
					w.scc = ((((a ^ res) & (b ^ res)) >> 31u) != 0u);
					break;
				}
				case Opcode::S_SUB_I32: {
					res   = a - b;
					w.scc = ((((a ^ b) & (a ^ res)) >> 31u) != 0u);
					break;
				}
				case Opcode::S_ABSDIFF_I32: {
					const int64_t d = static_cast<int64_t>(static_cast<int32_t>(a)) -
					                  static_cast<int64_t>(static_cast<int32_t>(b));
					res   = static_cast<uint32_t>(d < 0 ? -d : d);
					w.scc = (res != 0u);
					break;
				}
				case Opcode::S_LSHL1_ADD_U32:
				case Opcode::S_LSHL2_ADD_U32:
				case Opcode::S_LSHL3_ADD_U32:
				case Opcode::S_LSHL4_ADD_U32: {
					const uint32_t sh =
					    inst.opcode == Opcode::S_LSHL1_ADD_U32   ? 1u
					    : inst.opcode == Opcode::S_LSHL2_ADD_U32 ? 2u
					    : inst.opcode == Opcode::S_LSHL3_ADD_U32 ? 3u
					                                             : 4u;
					const uint32_t shifted = a << sh;
					res                    = shifted + b;
					w.scc                  = (res < shifted) || ((a >> (32u - sh)) != 0u);
					break;
				}
				case Opcode::S_MIN_I32:
					res   = static_cast<uint32_t>(std::min(static_cast<int32_t>(a), static_cast<int32_t>(b)));
					w.scc = static_cast<int32_t>(a) < static_cast<int32_t>(b);
					break;
				case Opcode::S_MAX_I32:
					res   = static_cast<uint32_t>(std::max(static_cast<int32_t>(a), static_cast<int32_t>(b)));
					w.scc = static_cast<int32_t>(a) > static_cast<int32_t>(b);
					break;
				case Opcode::S_MIN_U32:
					res   = std::min(a, b);
					w.scc = a < b;
					break;
				case Opcode::S_MAX_U32:
					res   = std::max(a, b);
					w.scc = a > b;
					break;
				case Opcode::S_AND_B32: res = a & b; w.scc = res != 0u; break;
				case Opcode::S_ANDN2_B32: res = a & ~b; w.scc = res != 0u; break;
				case Opcode::S_OR_B32: res = a | b; w.scc = res != 0u; break;
				case Opcode::S_ORN2_B32: res = a | ~b; w.scc = res != 0u; break;
				case Opcode::S_XOR_B32: res = a ^ b; w.scc = res != 0u; break;
				case Opcode::S_NAND_B32: res = ~(a & b); w.scc = res != 0u; break;
				case Opcode::S_NOR_B32: res = ~(a | b); w.scc = res != 0u; break;
				case Opcode::S_XNOR_B32: res = ~(a ^ b); w.scc = res != 0u; break;
				case Opcode::S_LSHL_B32: res = a << (b & 31u); w.scc = res != 0u; break;
				case Opcode::S_LSHR_B32: res = a >> (b & 31u); w.scc = res != 0u; break;
				case Opcode::S_ASHR_I32:
					res   = ShiftRightArithmetic32(a, b);
					w.scc = res != 0u;
					break;
				case Opcode::S_MUL_I32:
				case Opcode::S_MULK_I32:
					res = static_cast<uint32_t>(static_cast<int32_t>(a) * static_cast<int32_t>(b));
					break;
				case Opcode::S_MUL_HI_U32:
					res = static_cast<uint32_t>(
					    (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32u);
					break;
				case Opcode::S_MUL_HI_I32:
					res = static_cast<uint32_t>(
					    (static_cast<int64_t>(static_cast<int32_t>(a)) *
					     static_cast<int64_t>(static_cast<int32_t>(b))) >>
					    32u);
					break;
				case Opcode::S_BFM_B32: {
					const uint32_t width  = a & 31u;
					const uint32_t offset = b & 31u;
					const uint64_t mask   = ((1ull << width) - 1ull) << offset;
					res                   = static_cast<uint32_t>(mask);
					break;
				}
				case Opcode::S_BFE_U32:
				case Opcode::S_BFE_I32: {
					const uint32_t off   = b & 31u;
					const uint32_t raw_w = (b >> 16u) & 0x7fu;
					const uint32_t cnt   = std::min(raw_w, 32u - off);
					if (cnt == 0u) {
						res = 0u;
					} else {
						const uint32_t m = cnt == 32u ? 0xffffffffu : ((1u << cnt) - 1u);
						res              = (a >> off) & m;
						if (inst.opcode == Opcode::S_BFE_I32 && cnt < 32u &&
						    ((res >> (cnt - 1u)) & 1u) != 0u) {
							res |= ~m;
						}
					}
					w.scc = res != 0u;
					break;
				}
				case Opcode::S_PACK_LL_B32_B16:
					res = (a & 0xffffu) | ((b & 0xffffu) << 16u);
					break;
				case Opcode::S_PACK_LH_B32_B16:
					res = (a & 0xffffu) | (b & 0xffff0000u);
					break;
				case Opcode::S_PACK_HH_B32_B16:
					res = (a >> 16u) | (b & 0xffff0000u);
					break;
				default: break;
			}
			if (!WriteScalarU32(w, inst.dst, res, out_err)) return false;
			break;
		}

		// Scalar 64-bit binary ops
		case Opcode::S_AND_B64:
		case Opcode::S_ANDN2_B64:
		case Opcode::S_OR_B64:
		case Opcode::S_ORN2_B64:
		case Opcode::S_XOR_B64:
		case Opcode::S_NAND_B64:
		case Opcode::S_NOR_B64:
		case Opcode::S_XNOR_B64:
		case Opcode::S_LSHL_B64:
		case Opcode::S_LSHR_B64:
		case Opcode::S_ASHR_I64:
		case Opcode::S_BFM_B64:
		case Opcode::S_BFE_U64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const bool is_shift = inst.opcode == Opcode::S_LSHL_B64 ||
			                      inst.opcode == Opcode::S_LSHR_B64 ||
			                      inst.opcode == Opcode::S_ASHR_I64 ||
			                      inst.opcode == Opcode::S_BFE_U64;
			uint64_t a = 0, b = 0;
			if (!ReadScalarU64(w, inst.src0, inst.opcode == Opcode::S_ASHR_I64, a, out_err))
				return false;
			if (is_shift) {
				uint32_t sh = 0;
				if (!ReadScalarU32(w, inst.src1, sh, out_err)) return false;
				b = sh;
			} else if (inst.opcode == Opcode::S_BFM_B64) {
				uint32_t cnt = 0, off = 0;
				if (!ReadScalarU32(w, inst.src0, cnt, out_err) ||
				    !ReadScalarU32(w, inst.src1, off, out_err))
					return false;
				a = cnt;
				b = off;
			} else {
				if (!ReadScalarU64(w, inst.src1, false, b, out_err)) return false;
			}
			uint64_t res = 0;
			switch (inst.opcode) {
				case Opcode::S_AND_B64: res = a & b; w.scc = res != 0ull; break;
				case Opcode::S_ANDN2_B64: res = a & ~b; w.scc = res != 0ull; break;
				case Opcode::S_OR_B64: res = a | b; w.scc = res != 0ull; break;
				case Opcode::S_ORN2_B64: res = a | ~b; w.scc = res != 0ull; break;
				case Opcode::S_XOR_B64: res = a ^ b; w.scc = res != 0ull; break;
				case Opcode::S_NAND_B64: res = ~(a & b); w.scc = res != 0ull; break;
				case Opcode::S_NOR_B64: res = ~(a | b); w.scc = res != 0ull; break;
				case Opcode::S_XNOR_B64: res = ~(a ^ b); w.scc = res != 0ull; break;
				case Opcode::S_LSHL_B64: res = a << (b & 63u); w.scc = res != 0ull; break;
				case Opcode::S_LSHR_B64: res = a >> (b & 63u); w.scc = res != 0ull; break;
				case Opcode::S_ASHR_I64:
					res   = ShiftRightArithmetic64(a, static_cast<uint32_t>(b));
					w.scc = res != 0ull;
					break;
				case Opcode::S_BFM_B64: {
					const uint32_t cnt  = static_cast<uint32_t>(a) & 63u;
					const uint32_t off  = static_cast<uint32_t>(b) & 63u;
					const uint64_t mask = cnt == 64u ? ~0ull : ((1ull << cnt) - 1ull);
					res                 = mask << off;
					break;
				}
				case Opcode::S_BFE_U64: {
					const uint32_t off   = static_cast<uint32_t>(b) & 63u;
					const uint32_t raw_w = (static_cast<uint32_t>(b) >> 16u) & 0x7fu;
					const uint32_t cnt   = std::min(raw_w, 64u - off);
					if (cnt == 0u) {
						res = 0ull;
					} else {
						const uint64_t m = cnt == 64u ? ~0ull : ((1ull << cnt) - 1ull);
						res              = (a >> off) & m;
					}
					w.scc = res != 0ull;
					break;
				}
				default: break;
			}
			if (!WriteScalarMask(w, inst.dst, res, true, out_err)) return false;
			break;
		}

		// Scalar comparisons (SOPC)
		case Opcode::S_CMP_EQ_I32:
		case Opcode::S_CMP_LG_I32:
		case Opcode::S_CMP_GT_I32:
		case Opcode::S_CMP_GE_I32:
		case Opcode::S_CMP_LT_I32:
		case Opcode::S_CMP_LE_I32:
		case Opcode::S_CMP_EQ_U32:
		case Opcode::S_CMP_LG_U32:
		case Opcode::S_CMP_GT_U32:
		case Opcode::S_CMP_GE_U32:
		case Opcode::S_CMP_LT_U32:
		case Opcode::S_CMP_LE_U32:
		case Opcode::S_BITCMP0_B32:
		case Opcode::S_BITCMP1_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t a = 0, b = 0;
			if (!ReadScalarU32(w, inst.src0, a, out_err) ||
			    !ReadScalarU32(w, inst.src1, b, out_err))
				return false;
			const int32_t ia = static_cast<int32_t>(a);
			const int32_t ib = static_cast<int32_t>(b);
			switch (inst.opcode) {
				case Opcode::S_CMP_EQ_I32:
				case Opcode::S_CMP_EQ_U32: w.scc = (a == b); break;
				case Opcode::S_CMP_LG_I32:
				case Opcode::S_CMP_LG_U32: w.scc = (a != b); break;
				case Opcode::S_CMP_GT_I32: w.scc = (ia > ib); break;
				case Opcode::S_CMP_GE_I32: w.scc = (ia >= ib); break;
				case Opcode::S_CMP_LT_I32: w.scc = (ia < ib); break;
				case Opcode::S_CMP_LE_I32: w.scc = (ia <= ib); break;
				case Opcode::S_CMP_GT_U32: w.scc = (a > b); break;
				case Opcode::S_CMP_GE_U32: w.scc = (a >= b); break;
				case Opcode::S_CMP_LT_U32: w.scc = (a < b); break;
				case Opcode::S_CMP_LE_U32: w.scc = (a <= b); break;
				case Opcode::S_BITCMP0_B32: w.scc = (((a >> (b & 31u)) & 1u) == 0u); break;
				case Opcode::S_BITCMP1_B32: w.scc = (((a >> (b & 31u)) & 1u) != 0u); break;
				default: break;
			}
			break;
		}
		case Opcode::S_CMP_EQ_U64:
		case Opcode::S_CMP_LG_U64:
		case Opcode::S_BITCMP0_B64:
		case Opcode::S_BITCMP1_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t a = 0;
			if (!ReadScalarU64(w, inst.src0, false, a, out_err)) return false;
			if (inst.opcode == Opcode::S_CMP_EQ_U64 || inst.opcode == Opcode::S_CMP_LG_U64) {
				uint64_t b = 0;
				if (!ReadScalarU64(w, inst.src1, false, b, out_err)) return false;
				w.scc = (inst.opcode == Opcode::S_CMP_EQ_U64) ? (a == b) : (a != b);
			} else {
				uint32_t bit = 0;
				if (!ReadScalarU32(w, inst.src1, bit, out_err)) return false;
				const bool set = ((a >> (bit & 63u)) & 1ull) != 0ull;
				w.scc          = (inst.opcode == Opcode::S_BITCMP1_B64) ? set : !set;
			}
			break;
		}

		// Scalar memory (SMEM)
		case Opcode::S_LOAD_DWORD:
		case Opcode::S_LOAD_DWORDX2:
		case Opcode::S_LOAD_DWORDX4:
		case Opcode::S_LOAD_DWORDX8:
		case Opcode::S_LOAD_DWORDX16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t base = 0;
			uint32_t soff = 0;
			if (!ReadScalarU64(w, inst.src0, false, base, out_err) ||
			    !ReadScalarU32(w, inst.src1, soff, out_err))
				return false;
			const int64_t  imm = static_cast<int64_t>(static_cast<int32_t>(inst.offset));
			const uint64_t addr =
			    static_cast<uint64_t>((static_cast<int64_t>(base & ~3ull) +
			                           static_cast<int64_t>(soff & ~3u) + imm) &
			                          ~3ll);
			uint32_t base_dst = 0;
			if (inst.dst.kind == OperandKind::Sgpr) {
				base_dst = inst.dst.reg;
			} else if (inst.dst.kind == OperandKind::VccLo) {
				base_dst = 106u;
			} else if (inst.dst.kind == OperandKind::VccHi) {
				base_dst = 107u;
			} else {
				out_err = fmt::format("invalid S_LOAD dst kind {} at pc 0x{:08x}",
				                      static_cast<uint32_t>(inst.dst.kind), w.pc);
				return false;
			}
			for (uint32_t c = 0; c < inst.data_dwords; ++c) {
				uint32_t val = 0;
				if (!mem.ReadU32(addr + static_cast<uint64_t>(c) * 4ull, val, &out_err)) {
					out_err = fmt::format("S_LOAD unmapped read at pc 0x{:08x}: {}", w.pc, out_err);
					return false;
				}
				const uint32_t reg_code = base_dst + c;
				Operand        dst_op {};
				if (reg_code < kNumSgprs) {
					dst_op.kind = OperandKind::Sgpr;
					dst_op.reg  = reg_code;
				} else if (reg_code == 106u) {
					dst_op.kind = OperandKind::VccLo;
				} else if (reg_code == 107u) {
					dst_op.kind = OperandKind::VccHi;
				} else {
					out_err = fmt::format("S_LOAD dst reg {} out of range at pc 0x{:08x}", reg_code,
					                      w.pc);
					return false;
				}
				if (!WriteScalarU32(w, dst_op, val, out_err)) return false;
			}
			break;
		}
		case Opcode::S_BUFFER_LOAD_DWORD:
		case Opcode::S_BUFFER_LOAD_DWORDX2:
		case Opcode::S_BUFFER_LOAD_DWORDX4:
		case Opcode::S_BUFFER_LOAD_DWORDX8:
		case Opcode::S_BUFFER_LOAD_DWORDX16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.src0.kind != OperandKind::Sgpr || inst.src0.reg + 3u >= kNumSgprs) {
				out_err = fmt::format("S_BUFFER_LOAD invalid V# base at pc 0x{:08x}", w.pc);
				return false;
			}
			const std::array<uint32_t, 4> dwords {
			    w.sgpr[inst.src0.reg + 0u],
			    w.sgpr[inst.src0.reg + 1u],
			    w.sgpr[inst.src0.reg + 2u],
			    w.sgpr[inst.src0.reg + 3u],
			};
			const auto v = DecodedVSharp::FromDwords(dwords);
			uint32_t   soff = 0;
			if (!ReadScalarU32(w, inst.src1, soff, out_err)) return false;
			const int64_t  imm = static_cast<int64_t>(static_cast<int32_t>(inst.offset));
			const int64_t  off0 = static_cast<int64_t>(soff & ~3u) + (imm & ~3ll);
			const uint64_t size = v.ScalarByteSize();
			uint32_t       base_dst = 0;
			if (inst.dst.kind == OperandKind::Sgpr) {
				base_dst = inst.dst.reg;
			} else if (inst.dst.kind == OperandKind::VccLo) {
				base_dst = 106u;
			} else if (inst.dst.kind == OperandKind::VccHi) {
				base_dst = 107u;
			} else {
				out_err = fmt::format("invalid S_BUFFER_LOAD dst kind {} at pc 0x{:08x}",
				                      static_cast<uint32_t>(inst.dst.kind), w.pc);
				return false;
			}
			for (uint32_t c = 0; c < inst.data_dwords; ++c) {
				const int64_t off_c = off0 + static_cast<int64_t>(c) * 4ll;
				uint32_t      val   = 0;
				if (v.base48 != 0ull && off_c >= 0 &&
				    static_cast<uint64_t>(off_c) + 4ull <= size) {
					const uint64_t addr = (v.base48 & ~3ull) + static_cast<uint64_t>(off_c);
					if (!mem.ReadU32(addr, val, &out_err)) {
						out_err = fmt::format("S_BUFFER_LOAD unmapped read at pc 0x{:08x}: {}",
						                      w.pc, out_err);
						return false;
					}
				}
				const uint32_t reg_code = base_dst + c;
				Operand        dst_op {};
				if (reg_code < kNumSgprs) {
					dst_op.kind = OperandKind::Sgpr;
					dst_op.reg  = reg_code;
				} else if (reg_code == 106u) {
					dst_op.kind = OperandKind::VccLo;
				} else if (reg_code == 107u) {
					dst_op.kind = OperandKind::VccHi;
				} else {
					out_err = fmt::format("S_BUFFER_LOAD dst reg {} out of range at pc 0x{:08x}",
					                      reg_code, w.pc);
					return false;
				}
				if (!WriteScalarU32(w, dst_op, val, out_err)) return false;
			}
			break;
		}

		// Vector cross-lane / scalar-lane ops
		case Opcode::V_READFIRSTLANE_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const uint32_t lane =
			    active_exec != 0ull ? static_cast<uint32_t>(std::countr_zero(active_exec)) : 0u;
			uint32_t val = 0;
			if (!ReadLaneU32(w, inst.src0, lane, val, out_err)) return false;
			if (!WriteScalarU32(w, inst.dst, val, out_err)) return false;
			break;
		}
		case Opcode::V_READLANE_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t lane_idx = 0;
			if (!ReadScalarU32(w, inst.src1, lane_idx, out_err)) return false;
			lane_idx &= (w.wave_size == 32u ? 31u : 63u);
			uint32_t val = 0;
			if (!ReadLaneU32(w, inst.src0, lane_idx, val, out_err)) return false;
			if (!WriteScalarU32(w, inst.dst, val, out_err)) return false;
			break;
		}
		case Opcode::V_WRITELANE_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint32_t val = 0, lane_idx = 0;
			if (!ReadScalarU32(w, inst.src0, val, out_err) ||
			    !ReadScalarU32(w, inst.src1, lane_idx, out_err))
				return false;
			lane_idx &= (w.wave_size == 32u ? 31u : 63u);
			if (!WriteLaneU32(w, inst.dst, lane_idx, val, out_err)) return false;
			break;
		}
		case Opcode::V_MOVRELS_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.src0.kind != OperandKind::Vgpr || inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("V_MOVRELS_B32 requires VGPRs at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t off = w.m0 & 0xffu;
			if (inst.src0.reg + off >= kNumVgprs) {
				out_err = fmt::format("V_MOVRELS_B32 src v{}+{} out of range at pc 0x{:08x}",
				                      inst.src0.reg, off, w.pc);
				return false;
			}
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				if (!WriteLaneU32(w, inst.dst, lane, w.vgpr[inst.src0.reg + off][lane], out_err))
					return false;
			}
			break;
		}
		case Opcode::V_MOVRELD_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("V_MOVRELD_B32 requires VGPR dst at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t off = w.m0 & 0xffu;
			if (inst.dst.reg + off >= kNumVgprs) {
				out_err = fmt::format("V_MOVRELD_B32 dst v{}+{} out of range at pc 0x{:08x}",
				                      inst.dst.reg, off, w.pc);
				return false;
			}
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t v = 0;
				if (!ReadLaneU32(w, inst.src0, lane, v, out_err)) return false;
				if (!WriteLaneU32Reg(w, inst.dst.reg + off, lane, v, out_err)) return false;
			}
			break;
		}

		// Vector move / select
		case Opcode::V_MOV_B32: {
			if (!CheckInstructionModifiers(inst, true, true, out_err, true, true)) return false;
			const bool has_fp_mod =
			    inst.src0.absolute || inst.src0.negate || inst.dst.clamp || inst.dst.omod != 0u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t val = 0;
				if (has_fp_mod) {
					uint32_t bits = 0;
					if (!ReadLaneF32RawMod(w, inst.src0, lane, bits, out_err)) return false;
					val = ApplyFloatResultModifiers(inst.dst, std::bit_cast<float>(bits));
				} else {
					if (!ReadLaneU32(w, inst.src0, lane, val, out_err)) return false;
				}
				if (!WriteLaneU32(w, inst.dst, lane, val, out_err)) return false;
			}
			break;
		}
		case Opcode::V_CNDMASK_B32: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, true)) return false;
			Operand mask_op {};
			mask_op.kind = OperandKind::VccLo;
			if (inst.src_count >= 3u) {
				mask_op = inst.src2;
			}
			uint64_t mask_bits = 0;
			if (!ReadScalarMask(w, mask_op, false, mask_bits, out_err)) return false;
			const bool fp_mod = inst.src0.absolute || inst.src0.negate ||
			                    inst.src1.absolute || inst.src1.negate;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				const bool cond = ((mask_bits >> lane) & 1ull) != 0ull;
				const Operand& sel = cond ? inst.src1 : inst.src0;
				uint32_t       val = 0;
				if (fp_mod) {
					if (!ReadLaneF32RawMod(w, sel, lane, val, out_err)) return false;
				} else {
					if (!ReadLaneU32(w, sel, lane, val, out_err)) return false;
				}
				if (!WriteLaneU32(w, inst.dst, lane, val, out_err)) return false;
			}
			break;
		}

		// Vector integer ALU
		case Opcode::V_NOT_B32:
		case Opcode::V_BFREV_B32:
		case Opcode::V_FFBH_U32:
		case Opcode::V_FFBH_I32:
		case Opcode::V_FFBL_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err, true, true)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t s = 0;
				if (!ReadLaneU32(w, inst.src0, lane, s, out_err)) return false;
				uint32_t res = 0;
				switch (inst.opcode) {
					case Opcode::V_NOT_B32: res = ~s; break;
					case Opcode::V_BFREV_B32: {
						uint32_t r = 0;
						for (uint32_t b = 0; b < 32u; ++b) {
							if ((s >> b) & 1u) r |= 1u << (31u - b);
						}
						res = r;
						break;
					}
					case Opcode::V_FFBH_U32:
						res = (s == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countl_zero(s));
						break;
					case Opcode::V_FFBH_I32: {
						const uint32_t v = (static_cast<int32_t>(s) < 0) ? ~s : s;
						res = (v == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countl_zero(v));
						break;
					}
					case Opcode::V_FFBL_B32:
						res = (s == 0u) ? 0xffffffffu : static_cast<uint32_t>(std::countr_zero(s));
						break;
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
			}
			break;
		}

		case Opcode::V_ADD_NC_U32:
		case Opcode::V_SUB_NC_U32:
		case Opcode::V_SUBREV_NC_U32:
		case Opcode::V_ADD_I32:
		case Opcode::V_ADDC_U32:
		case Opcode::V_SUB_I32:
		case Opcode::V_SUBREV_I32:
		case Opcode::V_SUB_CO_CI_U32:
		case Opcode::V_SUBREV_CO_CI_U32:
		case Opcode::V_MIN_I32:
		case Opcode::V_MAX_I32:
		case Opcode::V_MIN_U32:
		case Opcode::V_MAX_U32:
		case Opcode::V_MUL_I32_I24:
		case Opcode::V_MUL_U32_U24:
		case Opcode::V_MUL_LO_U32:
		case Opcode::V_MUL_LO_I32:
		case Opcode::V_MUL_HI_U32:
		case Opcode::V_MUL_HI_I32:
		case Opcode::V_AND_B32:
		case Opcode::V_OR_B32:
		case Opcode::V_XOR_B32:
		case Opcode::V_XNOR_B32:
		case Opcode::V_LSHL_B32:
		case Opcode::V_LSHLREV_B32:
		case Opcode::V_LSHR_B32:
		case Opcode::V_LSHRREV_B32:
		case Opcode::V_ASHR_I32:
		case Opcode::V_ASHRREV_I32:
		case Opcode::V_BFM_B32:
		case Opcode::V_BCNT_U32_B32:
		case Opcode::V_MBCNT_LO_U32_B32:
		case Opcode::V_MBCNT_HI_U32_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err, true, true)) return false;
			const bool has_carry_out = inst.opcode == Opcode::V_ADD_I32 ||
			                           inst.opcode == Opcode::V_ADDC_U32 ||
			                           inst.opcode == Opcode::V_SUB_I32 ||
			                           inst.opcode == Opcode::V_SUBREV_I32 ||
			                           inst.opcode == Opcode::V_SUB_CO_CI_U32 ||
			                           inst.opcode == Opcode::V_SUBREV_CO_CI_U32;
			const bool has_carry_in = inst.opcode == Opcode::V_ADDC_U32 ||
			                          inst.opcode == Opcode::V_SUB_CO_CI_U32 ||
			                          inst.opcode == Opcode::V_SUBREV_CO_CI_U32;
			uint64_t carry_in_mask = 0;
			if (has_carry_in) {
				if (!ReadScalarMask(w, inst.src2, false, carry_in_mask, out_err)) return false;
			}
			uint64_t carry_out_mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t a = 0, b = 0;
				if (!ReadLaneU32(w, inst.src0, lane, a, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, b, out_err))
					return false;
				uint32_t res = 0;
				switch (inst.opcode) {
					case Opcode::V_ADD_NC_U32: res = a + b; break;
					case Opcode::V_SUB_NC_U32: res = a - b; break;
					case Opcode::V_SUBREV_NC_U32: res = b - a; break;
					case Opcode::V_ADD_I32: {
						const uint64_t s = static_cast<uint64_t>(a) + b;
						res              = static_cast<uint32_t>(s);
						if ((s >> 32u) != 0ull) carry_out_mask |= (1ull << lane);
						break;
					}
					case Opcode::V_ADDC_U32: {
						const uint64_t cin = ((carry_in_mask >> lane) & 1ull);
						const uint64_t s   = static_cast<uint64_t>(a) + b + cin;
						res                = static_cast<uint32_t>(s);
						if ((s >> 32u) != 0ull) carry_out_mask |= (1ull << lane);
						break;
					}
					case Opcode::V_SUB_I32:
					case Opcode::V_SUBREV_I32: {
						const uint32_t lhs = inst.opcode == Opcode::V_SUB_I32 ? a : b;
						const uint32_t rhs = inst.opcode == Opcode::V_SUB_I32 ? b : a;
						res                = lhs - rhs;
						if (rhs > lhs) carry_out_mask |= (1ull << lane);
						break;
					}
					case Opcode::V_SUB_CO_CI_U32:
					case Opcode::V_SUBREV_CO_CI_U32: {
						const uint32_t lhs = inst.opcode == Opcode::V_SUB_CO_CI_U32 ? a : b;
						const uint32_t rhs = inst.opcode == Opcode::V_SUB_CO_CI_U32 ? b : a;
						const uint32_t cin = ((carry_in_mask >> lane) & 1ull) ? 1u : 0u;
						const uint32_t p   = lhs - rhs;
						res                = p - cin;
						if (rhs > lhs || cin > p) carry_out_mask |= (1ull << lane);
						break;
					}
					case Opcode::V_MIN_I32:
						res = static_cast<uint32_t>(
						    std::min(static_cast<int32_t>(a), static_cast<int32_t>(b)));
						break;
					case Opcode::V_MAX_I32:
						res = static_cast<uint32_t>(
						    std::max(static_cast<int32_t>(a), static_cast<int32_t>(b)));
						break;
					case Opcode::V_MIN_U32: res = std::min(a, b); break;
					case Opcode::V_MAX_U32: res = std::max(a, b); break;
					case Opcode::V_MUL_I32_I24: {
						const int32_t sa = static_cast<int32_t>(a << 8u) >> 8;
						const int32_t sb = static_cast<int32_t>(b << 8u) >> 8;
						res              = static_cast<uint32_t>(sa * sb);
						break;
					}
					case Opcode::V_MUL_U32_U24:
						res = (a & 0x00ffffffu) * (b & 0x00ffffffu);
						break;
					case Opcode::V_MUL_LO_U32:
					case Opcode::V_MUL_LO_I32: res = a * b; break;
					case Opcode::V_MUL_HI_U32:
						res = static_cast<uint32_t>(
						    (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32u);
						break;
					case Opcode::V_MUL_HI_I32:
						res = static_cast<uint32_t>(
						    (static_cast<int64_t>(static_cast<int32_t>(a)) *
						     static_cast<int64_t>(static_cast<int32_t>(b))) >>
						    32u);
						break;
					case Opcode::V_AND_B32: res = a & b; break;
					case Opcode::V_OR_B32: res = a | b; break;
					case Opcode::V_XOR_B32: res = a ^ b; break;
					case Opcode::V_XNOR_B32: res = ~(a ^ b); break;
					case Opcode::V_LSHL_B32: res = a << (b & 31u); break;
					case Opcode::V_LSHLREV_B32: res = b << (a & 31u); break;
					case Opcode::V_LSHR_B32: res = a >> (b & 31u); break;
					case Opcode::V_LSHRREV_B32: res = b >> (a & 31u); break;
					case Opcode::V_ASHR_I32: res = ShiftRightArithmetic32(a, b); break;
					case Opcode::V_ASHRREV_I32: res = ShiftRightArithmetic32(b, a); break;
					case Opcode::V_BFM_B32: {
						const uint64_t m = ((1ull << (a & 31u)) - 1ull) << (b & 31u);
						res              = static_cast<uint32_t>(m);
						break;
					}
					case Opcode::V_BCNT_U32_B32:
						res = static_cast<uint32_t>(std::popcount(a)) + b;
						break;
					case Opcode::V_MBCNT_LO_U32_B32: {
						const uint32_t mask = lane < 32u ? ((1u << lane) - 1u) : 0xffffffffu;
						res = static_cast<uint32_t>(std::popcount(a & mask)) + b;
						break;
					}
					case Opcode::V_MBCNT_HI_U32_B32: {
						const uint32_t mask =
						    lane >= 32u ? ((1u << (lane - 32u)) - 1u) : 0u;
						res = static_cast<uint32_t>(std::popcount(a & mask)) + b;
						break;
					}
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
			}
			if (has_carry_out) {
				if (!WriteScalarMask(w, inst.dst2, carry_out_mask, false, out_err)) return false;
			}
			break;
		}

		// Vector 64-bit shift ops
		case Opcode::V_LSHLREV_B64:
		case Opcode::V_LSHRREV_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t sh = 0;
				uint64_t v  = 0;
				if (!ReadLaneU32(w, inst.src0, lane, sh, out_err) ||
				    !ReadLaneU64(w, inst.src1, lane, false, v, out_err))
					return false;
				const uint64_t res =
				    inst.opcode == Opcode::V_LSHLREV_B64 ? (v << (sh & 63u)) : (v >> (sh & 63u));
				if (!WriteLaneU64(w, inst.dst, lane, res, out_err)) return false;
			}
			break;
		}

		// Vector 3-operand integer ALU
		case Opcode::V_BFE_U32:
		case Opcode::V_BFE_I32:
		case Opcode::V_BFI_B32:
		case Opcode::V_ALIGNBIT_B32:
		case Opcode::V_ALIGNBYTE_B32:
		case Opcode::V_MIN3_I32:
		case Opcode::V_MIN3_U32:
		case Opcode::V_MAX3_I32:
		case Opcode::V_MAX3_U32:
		case Opcode::V_MED3_I32:
		case Opcode::V_MED3_U32:
		case Opcode::V_SAD_U32:
		case Opcode::V_ADD3_U32:
		case Opcode::V_LSHL_ADD_U32:
		case Opcode::V_ADD_LSHL_U32:
		case Opcode::V_XAD_U32:
		case Opcode::V_LSHL_OR_B32:
		case Opcode::V_AND_OR_B32:
		case Opcode::V_OR3_B32:
		case Opcode::V_XOR3_B32:
		case Opcode::V_MAD_I32_I24:
		case Opcode::V_MAD_U32_U24: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t a = 0, b = 0, c = 0;
				if (!ReadLaneU32(w, inst.src0, lane, a, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, b, out_err) ||
				    !ReadLaneU32(w, inst.src2, lane, c, out_err))
					return false;
				uint32_t res = 0;
				switch (inst.opcode) {
					case Opcode::V_BFE_U32:
					case Opcode::V_BFE_I32: {
						const uint32_t off = b & 31u;
						const uint32_t cnt = std::min(c & 31u, 32u - off);
						if (cnt == 0u) {
							res = 0u;
						} else {
							const uint32_t m = cnt == 32u ? 0xffffffffu : ((1u << cnt) - 1u);
							res              = (a >> off) & m;
							if (inst.opcode == Opcode::V_BFE_I32 && cnt < 32u &&
							    ((res >> (cnt - 1u)) & 1u) != 0u) {
								res |= ~m;
							}
						}
						break;
					}
					case Opcode::V_BFI_B32: res = (a & b) | (~a & c); break;
					case Opcode::V_ALIGNBIT_B32: {
						const uint32_t sh = c & 31u;
						res               = sh == 0u ? b : ((b >> sh) | (a << (32u - sh)));
						break;
					}
					case Opcode::V_ALIGNBYTE_B32: {
						const uint32_t sh = (c & 3u) * 8u;
						res               = sh == 0u ? b : ((b >> sh) | (a << (32u - sh)));
						break;
					}
					case Opcode::V_MIN3_I32:
						res = static_cast<uint32_t>(std::min(
						    {static_cast<int32_t>(a), static_cast<int32_t>(b), static_cast<int32_t>(c)}));
						break;
					case Opcode::V_MIN3_U32: res = std::min({a, b, c}); break;
					case Opcode::V_MAX3_I32:
						res = static_cast<uint32_t>(std::max(
						    {static_cast<int32_t>(a), static_cast<int32_t>(b), static_cast<int32_t>(c)}));
						break;
					case Opcode::V_MAX3_U32: res = std::max({a, b, c}); break;
					case Opcode::V_MED3_I32: {
						const int32_t ia = static_cast<int32_t>(a);
						const int32_t ib = static_cast<int32_t>(b);
						const int32_t ic = static_cast<int32_t>(c);
						res = static_cast<uint32_t>(
						    std::max(std::min(ia, ib), std::min(std::max(ia, ib), ic)));
						break;
					}
					case Opcode::V_MED3_U32:
						res = std::max(std::min(a, b), std::min(std::max(a, b), c));
						break;
					case Opcode::V_SAD_U32:
						res = (std::max(a, b) - std::min(a, b)) + c;
						break;
					case Opcode::V_ADD3_U32: res = a + b + c; break;
					case Opcode::V_LSHL_ADD_U32: res = (a << (b & 31u)) + c; break;
					case Opcode::V_ADD_LSHL_U32: res = (a + b) << (c & 31u); break;
					case Opcode::V_XAD_U32: res = (a ^ b) + c; break;
					case Opcode::V_LSHL_OR_B32: res = (a << (b & 31u)) | c; break;
					case Opcode::V_AND_OR_B32: res = (a & b) | c; break;
					case Opcode::V_OR3_B32: res = a | b | c; break;
					case Opcode::V_XOR3_B32: res = a ^ b ^ c; break;
					case Opcode::V_MAD_I32_I24: {
						const int32_t sa = static_cast<int32_t>(a << 8u) >> 8;
						const int32_t sb = static_cast<int32_t>(b << 8u) >> 8;
						res              = static_cast<uint32_t>(sa * sb) + c;
						break;
					}
					case Opcode::V_MAD_U32_U24:
						res = (a & 0x00ffffffu) * (b & 0x00ffffffu) + c;
						break;
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
			}
			break;
		}
		case Opcode::V_MAD_U64_U32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			uint64_t carry_mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t a = 0, b = 0;
				uint64_t c = 0;
				if (!ReadLaneU32(w, inst.src0, lane, a, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, b, out_err) ||
				    !ReadLaneU64(w, inst.src2, lane, false, c, out_err))
					return false;
				const uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
				const uint64_t sum  = prod + c;
				if (sum < prod) carry_mask |= (1ull << lane);
				if (!WriteLaneU64(w, inst.dst, lane, sum, out_err)) return false;
			}
			if (inst.dst2.kind != OperandKind::Unknown && inst.dst2.kind != OperandKind::Null) {
				if (!WriteScalarMask(w, inst.dst2, carry_mask, false, out_err)) return false;
			}
			break;
		}

		// Vector conversions
		case Opcode::V_CVT_F32_U32:
		case Opcode::V_CVT_F32_I32:
		case Opcode::V_CVT_F32_UBYTE0:
		case Opcode::V_CVT_F32_UBYTE1:
		case Opcode::V_CVT_F32_UBYTE2:
		case Opcode::V_CVT_F32_UBYTE3: {
			if (!CheckInstructionModifiers(inst, false, true, out_err, true, true)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t u = 0;
				if (!ReadLaneU32(w, inst.src0, lane, u, out_err)) return false;
				float f = 0.0f;
				switch (inst.opcode) {
					case Opcode::V_CVT_F32_U32: f = static_cast<float>(u); break;
					case Opcode::V_CVT_F32_I32: f = static_cast<float>(static_cast<int32_t>(u)); break;
					case Opcode::V_CVT_F32_UBYTE0: f = static_cast<float>(u & 0xffu); break;
					case Opcode::V_CVT_F32_UBYTE1: f = static_cast<float>((u >> 8u) & 0xffu); break;
					case Opcode::V_CVT_F32_UBYTE2: f = static_cast<float>((u >> 16u) & 0xffu); break;
					case Opcode::V_CVT_F32_UBYTE3: f = static_cast<float>((u >> 24u) & 0xffu); break;
					default: break;
				}
				const uint32_t res = ApplyFloatResultModifiers(inst.dst, f);
				if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
			}
			break;
		}
		case Opcode::V_CVT_U32_F32:
		case Opcode::V_CVT_I32_F32:
		case Opcode::V_CVT_RPI_I32_F32:
		case Opcode::V_CVT_FLR_I32_F32: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, true)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t bits = 0;
				if (!ReadLaneF32RawMod(w, inst.src0, lane, bits, out_err)) return false;
				const float f   = FlushDenormF32(std::bit_cast<float>(bits), options.flush_f32_denorm_inputs);
				uint32_t    res = 0;
				switch (inst.opcode) {
					case Opcode::V_CVT_U32_F32: res = ConvertF32ToU32(f); break;
					case Opcode::V_CVT_I32_F32: res = ConvertF32ToI32(f); break;
					case Opcode::V_CVT_RPI_I32_F32: res = ConvertF32ToI32(std::floorf(f + 0.5f)); break;
					case Opcode::V_CVT_FLR_I32_F32: res = ConvertF32ToI32(std::floorf(f)); break;
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
			}
			break;
		}

		// Vector F32 unary / binary / ternary
		case Opcode::V_RCP_F32:
		case Opcode::V_RCP_IFLAG_F32:
		case Opcode::V_FRACT_F32:
		case Opcode::V_TRUNC_F32:
		case Opcode::V_CEIL_F32:
		case Opcode::V_FLOOR_F32:
		case Opcode::V_RNDNE_F32:
		case Opcode::V_SQRT_F32:
		case Opcode::V_RSQ_F32:
		case Opcode::V_EXP_F32:
		case Opcode::V_LOG_F32:
		case Opcode::V_SIN_F32:
		case Opcode::V_COS_F32: {
			if (!CheckInstructionModifiers(inst, true, true, out_err, true, true)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t bits = 0;
				if (!ReadLaneF32RawMod(w, inst.src0, lane, bits, out_err)) return false;
				const bool flush = inst.opcode != Opcode::V_RCP_IFLAG_F32 &&
				                   options.flush_f32_denorm_inputs;
				const float a   = FlushDenormF32(std::bit_cast<float>(bits), flush);
				float       res = 0.0f;
				switch (inst.opcode) {
					case Opcode::V_RCP_F32:
					case Opcode::V_RCP_IFLAG_F32: res = 1.0f / a; break;
					case Opcode::V_FRACT_F32: res = a - std::floorf(a); break;
					case Opcode::V_TRUNC_F32: res = std::truncf(a); break;
					case Opcode::V_CEIL_F32: res = std::ceilf(a); break;
					case Opcode::V_FLOOR_F32: res = std::floorf(a); break;
					case Opcode::V_RNDNE_F32: res = std::nearbyintf(a); break;
					case Opcode::V_SQRT_F32: res = std::sqrtf(a); break;
					case Opcode::V_RSQ_F32: res = 1.0f / std::sqrtf(a); break;
					case Opcode::V_EXP_F32: res = std::exp2f(a); break;
					case Opcode::V_LOG_F32: res = std::log2f(a); break;
					case Opcode::V_SIN_F32:
						res = std::sinf(a * 6.2831853071795864769f);
						break;
					case Opcode::V_COS_F32:
						res = std::cosf(a * 6.2831853071795864769f);
						break;
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, ApplyFloatResultModifiers(inst.dst, res),
				                  out_err))
					return false;
			}
			break;
		}
		case Opcode::V_ADD_F32:
		case Opcode::V_SUB_F32:
		case Opcode::V_SUBREV_F32:
		case Opcode::V_MUL_F32:
		case Opcode::V_MIN_F32:
		case Opcode::V_MAX_F32:
		case Opcode::V_LDEXP_F32: {
			if (!CheckInstructionModifiers(inst, true, true, out_err, true, true)) return false;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t ab = 0, bb = 0;
				if (!ReadLaneF32RawMod(w, inst.src0, lane, ab, out_err) ||
				    !ReadLaneF32RawMod(w, inst.src1, lane, bb, out_err))
					return false;
				if (inst.opcode == Opcode::V_MIN_F32 || inst.opcode == Opcode::V_MAX_F32) {
					const uint32_t mb = MinMaxF32Bits(ab, bb, inst.opcode == Opcode::V_MAX_F32);
					const uint32_t res = ApplyFloatResultModifiers(inst.dst, std::bit_cast<float>(mb));
					if (!WriteLaneU32(w, inst.dst, lane, res, out_err)) return false;
					continue;
				}
				if (inst.opcode == Opcode::V_LDEXP_F32) {
					uint32_t exp_u = 0;
					if (!ReadLaneU32(w, inst.src1, lane, exp_u, out_err)) return false;
					const float a   = FlushDenormF32(std::bit_cast<float>(ab), options.flush_f32_denorm_inputs);
					const float res = std::ldexpf(a, static_cast<int32_t>(exp_u));
					if (!WriteLaneU32(w, inst.dst, lane, ApplyFloatResultModifiers(inst.dst, res),
					                  out_err))
						return false;
					continue;
				}
				const float a = FlushDenormF32(std::bit_cast<float>(ab), options.flush_f32_denorm_inputs);
				const float b = FlushDenormF32(std::bit_cast<float>(bb), options.flush_f32_denorm_inputs);
				float       res = 0.0f;
				switch (inst.opcode) {
					case Opcode::V_ADD_F32: res = a + b; break;
					case Opcode::V_SUB_F32: res = a - b; break;
					case Opcode::V_SUBREV_F32: res = b - a; break;
					case Opcode::V_MUL_F32: res = a * b; break;
					default: break;
				}
				if (!WriteLaneU32(w, inst.dst, lane, ApplyFloatResultModifiers(inst.dst, res),
				                  out_err))
					return false;
			}
			break;
		}
		case Opcode::V_MAC_F32:
		case Opcode::V_MAD_F32:
		case Opcode::V_MADMK_F32:
		case Opcode::V_MADAK_F32:
		case Opcode::V_FMAC_F32:
		case Opcode::V_FMA_F32:
		case Opcode::V_FMAMK_F32:
		case Opcode::V_FMAAK_F32:
		case Opcode::V_MIN3_F32:
		case Opcode::V_MAX3_F32:
		case Opcode::V_MED3_F32: {
			if (!CheckInstructionModifiers(inst, true, true, out_err)) return false;
			const bool is_acc = inst.opcode == Opcode::V_MAC_F32 || inst.opcode == Opcode::V_FMAC_F32;
			const bool is_fma = inst.opcode == Opcode::V_FMAC_F32 ||
			                    inst.opcode == Opcode::V_FMA_F32 ||
			                    inst.opcode == Opcode::V_FMAMK_F32 ||
			                    inst.opcode == Opcode::V_FMAAK_F32;
			const Operand& op_c = is_acc ? inst.dst : inst.src2;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t ab = 0, bb = 0, cb = 0;
				if (!ReadLaneF32RawMod(w, inst.src0, lane, ab, out_err) ||
				    !ReadLaneF32RawMod(w, inst.src1, lane, bb, out_err) ||
				    !ReadLaneF32RawMod(w, op_c, lane, cb, out_err))
					return false;
				if (inst.opcode == Opcode::V_MIN3_F32) {
					const uint32_t m = MinMaxF32Bits(MinMaxF32Bits(ab, bb, false), cb, false);
					if (!WriteLaneU32(w, inst.dst, lane,
					                  ApplyFloatResultModifiers(inst.dst, std::bit_cast<float>(m)),
					                  out_err))
						return false;
					continue;
				}
				if (inst.opcode == Opcode::V_MAX3_F32) {
					const uint32_t m = MinMaxF32Bits(MinMaxF32Bits(ab, bb, true), cb, true);
					if (!WriteLaneU32(w, inst.dst, lane,
					                  ApplyFloatResultModifiers(inst.dst, std::bit_cast<float>(m)),
					                  out_err))
						return false;
					continue;
				}
				if (inst.opcode == Opcode::V_MED3_F32) {
					const auto is_nan = [](uint32_t x) {
						return ((x & 0x7f800000u) == 0x7f800000u) && ((x & 0x007fffffu) != 0u);
					};
					uint32_t m = 0;
					if (is_nan(ab) || is_nan(bb) || is_nan(cb)) {
						m = MinMaxF32Bits(MinMaxF32Bits(ab, bb, false), cb, false);
					} else {
						const uint32_t min_ab = MinMaxF32Bits(ab, bb, false);
						const uint32_t max_ab = MinMaxF32Bits(ab, bb, true);
						m = MinMaxF32Bits(min_ab, MinMaxF32Bits(max_ab, cb, false), true);
					}
					if (!WriteLaneU32(w, inst.dst, lane,
					                  ApplyFloatResultModifiers(inst.dst, std::bit_cast<float>(m)),
					                  out_err))
						return false;
					continue;
				}
				const float a = FlushDenormF32(std::bit_cast<float>(ab), options.flush_f32_denorm_inputs);
				const float b = FlushDenormF32(std::bit_cast<float>(bb), options.flush_f32_denorm_inputs);
				const float c = is_acc ? std::bit_cast<float>(cb)
				                       : FlushDenormF32(std::bit_cast<float>(cb),
				                                        options.flush_f32_denorm_inputs);
				const float res = is_fma ? std::fmaf(a, b, c) : (a * b + c);
				if (!WriteLaneU32(w, inst.dst, lane, ApplyFloatResultModifiers(inst.dst, res),
				                  out_err))
					return false;
			}
			break;
		}

		// Vector comparisons (V_CMP_* / V_CMPX_*)
		case Opcode::V_CMP_CLASS_F32:
		case Opcode::V_CMPX_CLASS_F32: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, false)) return false;
			const bool cmpx = inst.opcode == Opcode::V_CMPX_CLASS_F32;
			uint64_t   mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t bits = 0, cls_mask = 0;
				if (!ReadLaneF32RawMod(w, inst.src0, lane, bits, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, cls_mask, out_err))
					return false;
				if (ClassifyF32(bits, cls_mask & 0x3ffu)) {
					mask |= (1ull << lane);
				}
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_F_I32:
		case Opcode::V_CMP_F_U32:
		case Opcode::V_CMP_T_I32:
		case Opcode::V_CMP_T_U32:
		case Opcode::V_CMPX_F_I32:
		case Opcode::V_CMPX_F_U32:
		case Opcode::V_CMPX_T_I32:
		case Opcode::V_CMPX_T_U32:
		case Opcode::V_CMP_F_F32:
		case Opcode::V_CMP_TRU_F32:
		case Opcode::V_CMPX_F_F32:
		case Opcode::V_CMPX_TRU_F32:
		case Opcode::V_CMP_F_F16:
		case Opcode::V_CMP_TRU_F16:
		case Opcode::V_CMPX_F_F16:
		case Opcode::V_CMPX_TRU_F16:
		case Opcode::V_CMP_F_I64:
		case Opcode::V_CMP_F_U64:
		case Opcode::V_CMP_T_I64:
		case Opcode::V_CMP_T_U64:
		case Opcode::V_CMPX_F_I64:
		case Opcode::V_CMPX_F_U64:
		case Opcode::V_CMPX_T_I64:
		case Opcode::V_CMPX_T_U64: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, false, true)) {
				return false;
			}
			const bool is_true = inst.opcode == Opcode::V_CMP_T_I32 ||
			                     inst.opcode == Opcode::V_CMP_T_U32 ||
			                     inst.opcode == Opcode::V_CMPX_T_I32 ||
			                     inst.opcode == Opcode::V_CMPX_T_U32 ||
			                     inst.opcode == Opcode::V_CMP_TRU_F32 ||
			                     inst.opcode == Opcode::V_CMPX_TRU_F32 ||
			                     inst.opcode == Opcode::V_CMP_TRU_F16 ||
			                     inst.opcode == Opcode::V_CMPX_TRU_F16 ||
			                     inst.opcode == Opcode::V_CMP_T_I64 ||
			                     inst.opcode == Opcode::V_CMP_T_U64 ||
			                     inst.opcode == Opcode::V_CMPX_T_I64 ||
			                     inst.opcode == Opcode::V_CMPX_T_U64;
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			const uint64_t mask = is_true ? active_exec : 0ull;
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_EQ_I32:
		case Opcode::V_CMP_NE_I32:
		case Opcode::V_CMP_LT_I32:
		case Opcode::V_CMP_LE_I32:
		case Opcode::V_CMP_GT_I32:
		case Opcode::V_CMP_GE_I32:
		case Opcode::V_CMP_EQ_U32:
		case Opcode::V_CMP_NE_U32:
		case Opcode::V_CMP_LT_U32:
		case Opcode::V_CMP_LE_U32:
		case Opcode::V_CMP_GT_U32:
		case Opcode::V_CMP_GE_U32:
		case Opcode::V_CMPX_LT_I32:
		case Opcode::V_CMPX_EQ_I32:
		case Opcode::V_CMPX_LE_I32:
		case Opcode::V_CMPX_GT_I32:
		case Opcode::V_CMPX_NE_I32:
		case Opcode::V_CMPX_GE_I32:
		case Opcode::V_CMPX_LT_U32:
		case Opcode::V_CMPX_EQ_U32:
		case Opcode::V_CMPX_LE_U32:
		case Opcode::V_CMPX_GT_U32:
		case Opcode::V_CMPX_NE_U32:
		case Opcode::V_CMPX_GE_U32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err, true, false)) return false;
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			uint64_t mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t a = 0, b = 0;
				if (!ReadLaneU32(w, inst.src0, lane, a, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, b, out_err))
					return false;
				const int32_t ia = static_cast<int32_t>(a);
				const int32_t ib = static_cast<int32_t>(b);
				bool          r  = false;
				switch (inst.opcode) {
					case Opcode::V_CMP_EQ_I32:
					case Opcode::V_CMP_EQ_U32:
					case Opcode::V_CMPX_EQ_I32:
					case Opcode::V_CMPX_EQ_U32: r = (a == b); break;
					case Opcode::V_CMP_NE_I32:
					case Opcode::V_CMP_NE_U32:
					case Opcode::V_CMPX_NE_I32:
					case Opcode::V_CMPX_NE_U32: r = (a != b); break;
					case Opcode::V_CMP_LT_I32:
					case Opcode::V_CMPX_LT_I32: r = (ia < ib); break;
					case Opcode::V_CMP_LE_I32:
					case Opcode::V_CMPX_LE_I32: r = (ia <= ib); break;
					case Opcode::V_CMP_GT_I32:
					case Opcode::V_CMPX_GT_I32: r = (ia > ib); break;
					case Opcode::V_CMP_GE_I32:
					case Opcode::V_CMPX_GE_I32: r = (ia >= ib); break;
					case Opcode::V_CMP_LT_U32:
					case Opcode::V_CMPX_LT_U32: r = (a < b); break;
					case Opcode::V_CMP_LE_U32:
					case Opcode::V_CMPX_LE_U32: r = (a <= b); break;
					case Opcode::V_CMP_GT_U32:
					case Opcode::V_CMPX_GT_U32: r = (a > b); break;
					case Opcode::V_CMP_GE_U32:
					case Opcode::V_CMPX_GE_U32: r = (a >= b); break;
					default: break;
				}
				if (r) mask |= (1ull << lane);
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_LT_I64:
		case Opcode::V_CMP_EQ_I64:
		case Opcode::V_CMP_LE_I64:
		case Opcode::V_CMP_GT_I64:
		case Opcode::V_CMP_NE_I64:
		case Opcode::V_CMP_GE_I64:
		case Opcode::V_CMP_LT_U64:
		case Opcode::V_CMP_EQ_U64:
		case Opcode::V_CMP_LE_U64:
		case Opcode::V_CMP_GT_U64:
		case Opcode::V_CMP_NE_U64:
		case Opcode::V_CMP_GE_U64:
		case Opcode::V_CMPX_LT_I64:
		case Opcode::V_CMPX_EQ_I64:
		case Opcode::V_CMPX_LE_I64:
		case Opcode::V_CMPX_GT_I64:
		case Opcode::V_CMPX_NE_I64:
		case Opcode::V_CMPX_GE_I64:
		case Opcode::V_CMPX_LT_U64:
		case Opcode::V_CMPX_EQ_U64:
		case Opcode::V_CMPX_LE_U64:
		case Opcode::V_CMPX_GT_U64:
		case Opcode::V_CMPX_NE_U64:
		case Opcode::V_CMPX_GE_U64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			const bool sign_ext =
			    inst.opcode == Opcode::V_CMP_LT_I64 || inst.opcode == Opcode::V_CMP_EQ_I64 ||
			    inst.opcode == Opcode::V_CMP_LE_I64 || inst.opcode == Opcode::V_CMP_GT_I64 ||
			    inst.opcode == Opcode::V_CMP_NE_I64 || inst.opcode == Opcode::V_CMP_GE_I64 ||
			    inst.opcode == Opcode::V_CMPX_LT_I64 || inst.opcode == Opcode::V_CMPX_EQ_I64 ||
			    inst.opcode == Opcode::V_CMPX_LE_I64 || inst.opcode == Opcode::V_CMPX_GT_I64 ||
			    inst.opcode == Opcode::V_CMPX_NE_I64 || inst.opcode == Opcode::V_CMPX_GE_I64;
			uint64_t mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t a = 0, b = 0;
				if (!ReadLaneU64(w, inst.src0, lane, sign_ext, a, out_err) ||
				    !ReadLaneU64(w, inst.src1, lane, sign_ext, b, out_err))
					return false;
				const int64_t ia = static_cast<int64_t>(a);
				const int64_t ib = static_cast<int64_t>(b);
				bool          r  = false;
				switch (inst.opcode) {
					case Opcode::V_CMP_EQ_I64:
					case Opcode::V_CMP_EQ_U64:
					case Opcode::V_CMPX_EQ_I64:
					case Opcode::V_CMPX_EQ_U64: r = (a == b); break;
					case Opcode::V_CMP_NE_I64:
					case Opcode::V_CMP_NE_U64:
					case Opcode::V_CMPX_NE_I64:
					case Opcode::V_CMPX_NE_U64: r = (a != b); break;
					case Opcode::V_CMP_LT_I64:
					case Opcode::V_CMPX_LT_I64: r = (ia < ib); break;
					case Opcode::V_CMP_LE_I64:
					case Opcode::V_CMPX_LE_I64: r = (ia <= ib); break;
					case Opcode::V_CMP_GT_I64:
					case Opcode::V_CMPX_GT_I64: r = (ia > ib); break;
					case Opcode::V_CMP_GE_I64:
					case Opcode::V_CMPX_GE_I64: r = (ia >= ib); break;
					case Opcode::V_CMP_LT_U64:
					case Opcode::V_CMPX_LT_U64: r = (a < b); break;
					case Opcode::V_CMP_LE_U64:
					case Opcode::V_CMPX_LE_U64: r = (a <= b); break;
					case Opcode::V_CMP_GT_U64:
					case Opcode::V_CMPX_GT_U64: r = (a > b); break;
					case Opcode::V_CMP_GE_U64:
					case Opcode::V_CMPX_GE_U64: r = (a >= b); break;
					default: break;
				}
				if (r) mask |= (1ull << lane);
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_LT_F32:
		case Opcode::V_CMP_EQ_F32:
		case Opcode::V_CMP_LE_F32:
		case Opcode::V_CMP_GT_F32:
		case Opcode::V_CMP_LG_F32:
		case Opcode::V_CMP_GE_F32:
		case Opcode::V_CMP_O_F32:
		case Opcode::V_CMP_U_F32:
		case Opcode::V_CMP_NGE_F32:
		case Opcode::V_CMP_NLG_F32:
		case Opcode::V_CMP_NGT_F32:
		case Opcode::V_CMP_NLE_F32:
		case Opcode::V_CMP_NEQ_F32:
		case Opcode::V_CMP_NLT_F32:
		case Opcode::V_CMPX_LT_F32:
		case Opcode::V_CMPX_EQ_F32:
		case Opcode::V_CMPX_LE_F32:
		case Opcode::V_CMPX_GT_F32:
		case Opcode::V_CMPX_LG_F32:
		case Opcode::V_CMPX_GE_F32:
		case Opcode::V_CMPX_O_F32:
		case Opcode::V_CMPX_U_F32:
		case Opcode::V_CMPX_NGE_F32:
		case Opcode::V_CMPX_NLG_F32:
		case Opcode::V_CMPX_NGT_F32:
		case Opcode::V_CMPX_NLE_F32:
		case Opcode::V_CMPX_NEQ_F32:
		case Opcode::V_CMPX_NLT_F32: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, false)) return false;
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			uint64_t mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				float a = 0.0f, b = 0.0f;
				if (!ReadLaneF32(w, inst.src0, lane, options.flush_f32_denorm_inputs, a, out_err) ||
				    !ReadLaneF32(w, inst.src1, lane, options.flush_f32_denorm_inputs, b, out_err))
					return false;
				const bool unord = std::isnan(a) || std::isnan(b);
				bool       r     = false;
				switch (inst.opcode) {
					case Opcode::V_CMP_LT_F32:
					case Opcode::V_CMPX_LT_F32: r = !unord && (a < b); break;
					case Opcode::V_CMP_EQ_F32:
					case Opcode::V_CMPX_EQ_F32: r = !unord && (a == b); break;
					case Opcode::V_CMP_LE_F32:
					case Opcode::V_CMPX_LE_F32: r = !unord && (a <= b); break;
					case Opcode::V_CMP_GT_F32:
					case Opcode::V_CMPX_GT_F32: r = !unord && (a > b); break;
					case Opcode::V_CMP_LG_F32:
					case Opcode::V_CMPX_LG_F32: r = !unord && (a != b); break;
					case Opcode::V_CMP_GE_F32:
					case Opcode::V_CMPX_GE_F32: r = !unord && (a >= b); break;
					case Opcode::V_CMP_O_F32:
					case Opcode::V_CMPX_O_F32: r = !unord; break;
					case Opcode::V_CMP_U_F32:
					case Opcode::V_CMPX_U_F32: r = unord; break;
					case Opcode::V_CMP_NGE_F32:
					case Opcode::V_CMPX_NGE_F32: r = unord || (a < b); break;
					case Opcode::V_CMP_NLG_F32:
					case Opcode::V_CMPX_NLG_F32: r = unord || (a == b); break;
					case Opcode::V_CMP_NGT_F32:
					case Opcode::V_CMPX_NGT_F32: r = unord || (a <= b); break;
					case Opcode::V_CMP_NLE_F32:
					case Opcode::V_CMPX_NLE_F32: r = unord || (a > b); break;
					case Opcode::V_CMP_NEQ_F32:
					case Opcode::V_CMPX_NEQ_F32: r = unord || (a != b); break;
					case Opcode::V_CMP_NLT_F32:
					case Opcode::V_CMPX_NLT_F32: r = unord || (a >= b); break;
					default: break;
				}
				if (r) mask |= (1ull << lane);
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_LT_I16:
		case Opcode::V_CMP_EQ_I16:
		case Opcode::V_CMP_LE_I16:
		case Opcode::V_CMP_GT_I16:
		case Opcode::V_CMP_NE_I16:
		case Opcode::V_CMP_GE_I16:
		case Opcode::V_CMPX_LT_I16:
		case Opcode::V_CMPX_EQ_I16:
		case Opcode::V_CMPX_LE_I16:
		case Opcode::V_CMPX_GT_I16:
		case Opcode::V_CMPX_NE_I16:
		case Opcode::V_CMPX_GE_I16:
		case Opcode::V_CMP_LT_U16:
		case Opcode::V_CMP_EQ_U16:
		case Opcode::V_CMP_LE_U16:
		case Opcode::V_CMP_GT_U16:
		case Opcode::V_CMP_NE_U16:
		case Opcode::V_CMP_GE_U16:
		case Opcode::V_CMPX_LT_U16:
		case Opcode::V_CMPX_EQ_U16:
		case Opcode::V_CMPX_LE_U16:
		case Opcode::V_CMPX_GT_U16:
		case Opcode::V_CMPX_NE_U16:
		case Opcode::V_CMPX_GE_U16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err, true, false, true)) {
				return false;
			}
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			uint64_t   mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint16_t a = 0, b = 0;
				if (!ReadLane16Bits(w, inst.src0, lane, false, a, out_err) ||
				    !ReadLane16Bits(w, inst.src1, lane, false, b, out_err))
					return false;
				const int16_t ia = static_cast<int16_t>(a);
				const int16_t ib = static_cast<int16_t>(b);
				bool          r  = false;
				switch (inst.opcode) {
					case Opcode::V_CMP_EQ_I16:
					case Opcode::V_CMP_EQ_U16:
					case Opcode::V_CMPX_EQ_I16:
					case Opcode::V_CMPX_EQ_U16: r = (a == b); break;
					case Opcode::V_CMP_NE_I16:
					case Opcode::V_CMP_NE_U16:
					case Opcode::V_CMPX_NE_I16:
					case Opcode::V_CMPX_NE_U16: r = (a != b); break;
					case Opcode::V_CMP_LT_I16:
					case Opcode::V_CMPX_LT_I16: r = (ia < ib); break;
					case Opcode::V_CMP_LE_I16:
					case Opcode::V_CMPX_LE_I16: r = (ia <= ib); break;
					case Opcode::V_CMP_GT_I16:
					case Opcode::V_CMPX_GT_I16: r = (ia > ib); break;
					case Opcode::V_CMP_GE_I16:
					case Opcode::V_CMPX_GE_I16: r = (ia >= ib); break;
					case Opcode::V_CMP_LT_U16:
					case Opcode::V_CMPX_LT_U16: r = (a < b); break;
					case Opcode::V_CMP_LE_U16:
					case Opcode::V_CMPX_LE_U16: r = (a <= b); break;
					case Opcode::V_CMP_GT_U16:
					case Opcode::V_CMPX_GT_U16: r = (a > b); break;
					case Opcode::V_CMP_GE_U16:
					case Opcode::V_CMPX_GE_U16: r = (a >= b); break;
					default: break;
				}
				if (r) mask |= (1ull << lane);
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		case Opcode::V_CMP_LT_F16:
		case Opcode::V_CMP_EQ_F16:
		case Opcode::V_CMP_LE_F16:
		case Opcode::V_CMP_GT_F16:
		case Opcode::V_CMP_LG_F16:
		case Opcode::V_CMP_GE_F16:
		case Opcode::V_CMP_O_F16:
		case Opcode::V_CMP_U_F16:
		case Opcode::V_CMP_NGE_F16:
		case Opcode::V_CMP_NLG_F16:
		case Opcode::V_CMP_NGT_F16:
		case Opcode::V_CMP_NLE_F16:
		case Opcode::V_CMP_NEQ_F16:
		case Opcode::V_CMP_NLT_F16:
		case Opcode::V_CMPX_LT_F16:
		case Opcode::V_CMPX_EQ_F16:
		case Opcode::V_CMPX_LE_F16:
		case Opcode::V_CMPX_GT_F16:
		case Opcode::V_CMPX_LG_F16:
		case Opcode::V_CMPX_GE_F16:
		case Opcode::V_CMPX_O_F16:
		case Opcode::V_CMPX_U_F16:
		case Opcode::V_CMPX_NGE_F16:
		case Opcode::V_CMPX_NLG_F16:
		case Opcode::V_CMPX_NGT_F16:
		case Opcode::V_CMPX_NLE_F16:
		case Opcode::V_CMPX_NEQ_F16:
		case Opcode::V_CMPX_NLT_F16: {
			if (!CheckInstructionModifiers(inst, true, false, out_err, true, false, true)) {
				return false;
			}
			const bool cmpx = IsCmpxOpcode(inst.opcode);
			uint64_t   mask = 0;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint16_t ha = 0, hb = 0;
				if (!ReadLane16Bits(w, inst.src0, lane, true, ha, out_err) ||
				    !ReadLane16Bits(w, inst.src1, lane, true, hb, out_err))
					return false;
				const float a     = HalfBitsToFloat(ha);
				const float b     = HalfBitsToFloat(hb);
				const bool  unord = std::isnan(a) || std::isnan(b);
				bool        r     = false;
				switch (inst.opcode) {
					case Opcode::V_CMP_LT_F16:
					case Opcode::V_CMPX_LT_F16: r = !unord && (a < b); break;
					case Opcode::V_CMP_EQ_F16:
					case Opcode::V_CMPX_EQ_F16: r = !unord && (a == b); break;
					case Opcode::V_CMP_LE_F16:
					case Opcode::V_CMPX_LE_F16: r = !unord && (a <= b); break;
					case Opcode::V_CMP_GT_F16:
					case Opcode::V_CMPX_GT_F16: r = !unord && (a > b); break;
					case Opcode::V_CMP_LG_F16:
					case Opcode::V_CMPX_LG_F16: r = !unord && (a != b); break;
					case Opcode::V_CMP_GE_F16:
					case Opcode::V_CMPX_GE_F16: r = !unord && (a >= b); break;
					case Opcode::V_CMP_O_F16:
					case Opcode::V_CMPX_O_F16: r = !unord; break;
					case Opcode::V_CMP_U_F16:
					case Opcode::V_CMPX_U_F16: r = unord; break;
					case Opcode::V_CMP_NGE_F16:
					case Opcode::V_CMPX_NGE_F16: r = unord || (a < b); break;
					case Opcode::V_CMP_NLG_F16:
					case Opcode::V_CMPX_NLG_F16: r = unord || (a == b); break;
					case Opcode::V_CMP_NGT_F16:
					case Opcode::V_CMPX_NGT_F16: r = unord || (a <= b); break;
					case Opcode::V_CMP_NLE_F16:
					case Opcode::V_CMPX_NLE_F16: r = unord || (a > b); break;
					case Opcode::V_CMP_NEQ_F16:
					case Opcode::V_CMPX_NEQ_F16: r = unord || (a != b); break;
					case Opcode::V_CMP_NLT_F16:
					case Opcode::V_CMPX_NLT_F16: r = unord || (a >= b); break;
					default: break;
				}
				if (r) mask |= (1ull << lane);
			}
			if (cmpx) {
				set_exec_mask(mask);
			} else {
				if (!WriteScalarMask(w, inst.dst, mask, false, out_err)) return false;
			}
			break;
		}

		// MUBUF loads, stores, atomics
		case Opcode::BUFFER_LOAD_UBYTE:
		case Opcode::BUFFER_LOAD_SBYTE:
		case Opcode::BUFFER_LOAD_USHORT:
		case Opcode::BUFFER_LOAD_SSHORT:
		case Opcode::BUFFER_LOAD_DWORD:
		case Opcode::BUFFER_LOAD_DWORDX2:
		case Opcode::BUFFER_LOAD_DWORDX3:
		case Opcode::BUFFER_LOAD_DWORDX4: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.src1.kind != OperandKind::Sgpr || inst.src1.reg + 3u >= kNumSgprs) {
				out_err = fmt::format("BUFFER_LOAD invalid V# base at pc 0x{:08x}", w.pc);
				return false;
			}
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("BUFFER_LOAD requires VGPR dst at pc 0x{:08x}", w.pc);
				return false;
			}
			const auto v = DecodedVSharp::FromDwords({
			    w.sgpr[inst.src1.reg + 0u],
			    w.sgpr[inst.src1.reg + 1u],
			    w.sgpr[inst.src1.reg + 2u],
			    w.sgpr[inst.src1.reg + 3u],
			});
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t addr = 0;
				uint32_t off = 0, idx = 0, soff = 0;
				if (!ComputeBufferAccess(w, inst, v, lane, 0u, bytes_per_comp, addr, off, idx,
				                         soff, out_err))
					return false;
				for (uint32_t c = 0; c < comps; ++c) {
					uint32_t val = 0;
					if (BufferComponentInBounds(v, idx, off, soff, c * 4u, bytes_per_comp)) {
						const uint64_t caddr = addr + static_cast<uint64_t>(c) * 4ull;
						if (bytes_per_comp == 4u) {
							if (!mem.ReadU32(caddr, val, &out_err)) {
								out_err = fmt::format("BUFFER_LOAD unmapped at pc 0x{:08x}: {}",
								                      w.pc, out_err);
								return false;
							}
						} else if (bytes_per_comp == 2u) {
							uint16_t raw16 = 0;
							if (!mem.ReadBytes(caddr, &raw16, 2u, &out_err)) {
								out_err = fmt::format("BUFFER_LOAD16 unmapped at pc 0x{:08x}: {}",
								                      w.pc, out_err);
								return false;
							}
							val = inst.data_signed
							          ? static_cast<uint32_t>(static_cast<int32_t>(
							                static_cast<int16_t>(raw16)))
							          : static_cast<uint32_t>(raw16);
						} else {
							uint8_t raw8 = 0;
							if (!mem.ReadBytes(caddr, &raw8, 1u, &out_err)) {
								out_err = fmt::format("BUFFER_LOAD8 unmapped at pc 0x{:08x}: {}",
								                      w.pc, out_err);
								return false;
							}
							val = inst.data_signed
							          ? static_cast<uint32_t>(static_cast<int32_t>(
							                static_cast<int8_t>(raw8)))
							          : static_cast<uint32_t>(raw8);
						}
					}
					if (!WriteLaneU32Reg(w, inst.dst.reg + c, lane, val, out_err)) return false;
				}
			}
			break;
		}
		case Opcode::BUFFER_STORE_BYTE:
		case Opcode::BUFFER_STORE_SHORT:
		case Opcode::BUFFER_STORE_DWORD:
		case Opcode::BUFFER_STORE_DWORDX2:
		case Opcode::BUFFER_STORE_DWORDX3:
		case Opcode::BUFFER_STORE_DWORDX4: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.src1.kind != OperandKind::Sgpr || inst.src1.reg + 3u >= kNumSgprs) {
				out_err = fmt::format("BUFFER_STORE invalid V# base at pc 0x{:08x}", w.pc);
				return false;
			}
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("BUFFER_STORE requires VGPR vdata at pc 0x{:08x}", w.pc);
				return false;
			}
			const auto v = DecodedVSharp::FromDwords({
			    w.sgpr[inst.src1.reg + 0u],
			    w.sgpr[inst.src1.reg + 1u],
			    w.sgpr[inst.src1.reg + 2u],
			    w.sgpr[inst.src1.reg + 3u],
			});
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			if (inst.dst.reg + comps > kNumVgprs) {
				out_err = fmt::format("BUFFER_STORE vdata out of range at pc 0x{:08x}", w.pc);
				return false;
			}
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t addr = 0;
				uint32_t off = 0, idx = 0, soff = 0;
				if (!ComputeBufferAccess(w, inst, v, lane, 1u, bytes_per_comp, addr, off, idx,
				                         soff, out_err))
					return false;
				for (uint32_t c = 0; c < comps; ++c) {
					if (!BufferComponentInBounds(v, idx, off, soff, c * 4u, bytes_per_comp)) {
						continue;
					}
					const uint64_t caddr = addr + static_cast<uint64_t>(c) * 4ull;
					const uint32_t val   = w.vgpr[inst.dst.reg + c][lane];
					if (bytes_per_comp == 4u) {
						if (!mem.WriteU32(caddr, val, &out_err)) {
							out_err = fmt::format("BUFFER_STORE unmapped at pc 0x{:08x}: {}",
							                      w.pc, out_err);
							return false;
						}
					} else if (bytes_per_comp == 2u) {
						const uint16_t v16 = static_cast<uint16_t>(val & 0xffffu);
						if (!mem.WriteBytes(caddr, &v16, 2u, &out_err)) {
							out_err = fmt::format("BUFFER_STORE16 unmapped at pc 0x{:08x}: {}",
							                      w.pc, out_err);
							return false;
						}
					} else {
						const uint8_t v8 = static_cast<uint8_t>(val & 0xffu);
						if (!mem.WriteBytes(caddr, &v8, 1u, &out_err)) {
							out_err = fmt::format("BUFFER_STORE8 unmapped at pc 0x{:08x}: {}",
							                      w.pc, out_err);
							return false;
						}
					}
				}
			}
			break;
		}
		case Opcode::BUFFER_ATOMIC_SWAP:
		case Opcode::BUFFER_ATOMIC_CMPSWAP:
		case Opcode::BUFFER_ATOMIC_ADD:
		case Opcode::BUFFER_ATOMIC_SUB:
		case Opcode::BUFFER_ATOMIC_SMIN:
		case Opcode::BUFFER_ATOMIC_UMIN:
		case Opcode::BUFFER_ATOMIC_SMAX:
		case Opcode::BUFFER_ATOMIC_UMAX:
		case Opcode::BUFFER_ATOMIC_AND:
		case Opcode::BUFFER_ATOMIC_OR:
		case Opcode::BUFFER_ATOMIC_XOR: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.src1.kind != OperandKind::Sgpr || inst.src1.reg + 3u >= kNumSgprs) {
				out_err = fmt::format("BUFFER_ATOMIC invalid V# base at pc 0x{:08x}", w.pc);
				return false;
			}
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("BUFFER_ATOMIC requires VGPR vdata at pc 0x{:08x}", w.pc);
				return false;
			}
			const auto v = DecodedVSharp::FromDwords({
			    w.sgpr[inst.src1.reg + 0u],
			    w.sgpr[inst.src1.reg + 1u],
			    w.sgpr[inst.src1.reg + 2u],
			    w.sgpr[inst.src1.reg + 3u],
			});
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t addr = 0;
				uint32_t off = 0, idx = 0, soff = 0;
				if (!ComputeBufferAccess(w, inst, v, lane, 1u, 4u, addr, off, idx, soff, out_err))
					return false;
				uint32_t old = 0;
				if (BufferComponentInBounds(v, idx, off, soff, 0u, 4u)) {
					const uint32_t d0 = w.vgpr[inst.dst.reg][lane];
					bool           ok = false;
					switch (inst.opcode) {
						case Opcode::BUFFER_ATOMIC_SWAP:
							ok = mem.AtomicSwapU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_CMPSWAP: {
							if (inst.dst.reg + 1u >= kNumVgprs) {
								out_err = fmt::format("CMPSWAP vdata+1 OOB at pc 0x{:08x}", w.pc);
								return false;
							}
							ok = mem.AtomicCmpSwapU32(addr, d0, w.vgpr[inst.dst.reg + 1u][lane],
							                          old, &out_err);
							break;
						}
						case Opcode::BUFFER_ATOMIC_ADD:
							ok = mem.AtomicAddU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_SUB:
							ok = mem.AtomicSubU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_SMIN:
							ok = mem.AtomicMinI32(addr, static_cast<int32_t>(d0), old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_UMIN:
							ok = mem.AtomicMinU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_SMAX:
							ok = mem.AtomicMaxI32(addr, static_cast<int32_t>(d0), old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_UMAX:
							ok = mem.AtomicMaxU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_AND:
							ok = mem.AtomicAndU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_OR:
							ok = mem.AtomicOrU32(addr, d0, old, &out_err);
							break;
						case Opcode::BUFFER_ATOMIC_XOR:
							ok = mem.AtomicXorU32(addr, d0, old, &out_err);
							break;
						default: break;
					}
					if (!ok) {
						out_err = fmt::format("BUFFER_ATOMIC unmapped at pc 0x{:08x}: {}", w.pc,
						                      out_err);
						return false;
					}
				}
				if (inst.glc) {
					if (!WriteLaneU32(w, inst.dst, lane, old, out_err)) return false;
				}
			}
			break;
		}

		// FLAT / GLOBAL / SCRATCH loads & stores
		case Opcode::FLAT_LOAD_UBYTE:
		case Opcode::FLAT_LOAD_SBYTE:
		case Opcode::FLAT_LOAD_USHORT:
		case Opcode::FLAT_LOAD_SSHORT:
		case Opcode::FLAT_LOAD_DWORD:
		case Opcode::FLAT_LOAD_DWORDX2:
		case Opcode::FLAT_LOAD_DWORDX3:
		case Opcode::FLAT_LOAD_DWORDX4: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("FLAT_LOAD requires VGPR dst at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t addr = 0;
				if (!ComputeFlatOrGlobalAddr(w, inst, lane, addr, out_err)) return false;
				for (uint32_t c = 0; c < comps; ++c) {
					const uint64_t caddr = addr + static_cast<uint64_t>(c) * 4ull;
					uint32_t       val   = 0;
					if (bytes_per_comp == 4u) {
						if (!ReadFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &val, 4u,
						                    out_err)) {
							return false;
						}
					} else if (bytes_per_comp == 2u) {
						uint16_t raw16 = 0;
						if (!ReadFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &raw16,
						                    2u, out_err)) {
							return false;
						}
						val = inst.data_signed
						          ? static_cast<uint32_t>(
						                static_cast<int32_t>(static_cast<int16_t>(raw16)))
						          : static_cast<uint32_t>(raw16);
					} else {
						uint8_t raw8 = 0;
						if (!ReadFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &raw8,
						                    1u, out_err)) {
							return false;
						}
						val = inst.data_signed
						          ? static_cast<uint32_t>(
						                static_cast<int32_t>(static_cast<int8_t>(raw8)))
						          : static_cast<uint32_t>(raw8);
					}
					if (!WriteLaneU32Reg(w, inst.dst.reg + c, lane, val, out_err)) return false;
				}
			}
			break;
		}
		case Opcode::FLAT_STORE_BYTE:
		case Opcode::FLAT_STORE_SHORT:
		case Opcode::FLAT_STORE_DWORD:
		case Opcode::FLAT_STORE_DWORDX2:
		case Opcode::FLAT_STORE_DWORDX3:
		case Opcode::FLAT_STORE_DWORDX4: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("FLAT_STORE requires VGPR data at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			if (inst.dst.reg + comps > kNumVgprs) {
				out_err = fmt::format("FLAT_STORE data VGPR out of range at pc 0x{:08x}", w.pc);
				return false;
			}
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint64_t addr = 0;
				if (!ComputeFlatOrGlobalAddr(w, inst, lane, addr, out_err)) return false;
				for (uint32_t c = 0; c < comps; ++c) {
					const uint64_t caddr = addr + static_cast<uint64_t>(c) * 4ull;
					const uint32_t val   = w.vgpr[inst.dst.reg + c][lane];
					if (bytes_per_comp == 4u) {
						if (!WriteFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &val,
						                     4u, out_err))
							return false;
					} else if (bytes_per_comp == 2u) {
						const uint16_t v16 = static_cast<uint16_t>(val & 0xffffu);
						if (!WriteFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &v16,
						                     2u, out_err))
							return false;
					} else {
						const uint8_t v8 = static_cast<uint8_t>(val & 0xffu);
						if (!WriteFlatMemory(w, mem, lds, inst.memory_segment, lane, caddr, &v8, 1u,
						                     out_err))
							return false;
					}
				}
			}
			break;
		}

		// LDS (DS_*)
		case Opcode::DS_READ_B32:
		case Opcode::DS_READ_B64:
		case Opcode::DS_READ_B96:
		case Opcode::DS_READ_B128:
		case Opcode::DS_READ_I8:
		case Opcode::DS_READ_U8:
		case Opcode::DS_READ_I16:
		case Opcode::DS_READ_U16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.gds || inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("DS_READ unsupported GDS or dst at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t base_addr = 0;
				if (!ReadLaneU32(w, inst.src0, lane, base_addr, out_err)) return false;
				const uint32_t addr = (base_addr + inst.offset) & 0xffffu;
				if (addr + comps * bytes_per_comp > kLdsSize) {
					out_err = fmt::format("DS_READ LDS OOB addr=0x{:x} pc=0x{:08x}", addr, w.pc);
					return false;
				}
				for (uint32_t c = 0; c < comps; ++c) {
					uint32_t val = 0;
					if (bytes_per_comp == 4u) {
						std::memcpy(&val, lds.data() + ((addr + c * 4u) & 0xfffcu), 4u);
					} else if (bytes_per_comp == 2u) {
						uint16_t v16 = 0;
						std::memcpy(&v16, lds.data() + (addr & 0xfffeu), 2u);
						val = inst.data_signed
						          ? static_cast<uint32_t>(
						                static_cast<int32_t>(static_cast<int16_t>(v16)))
						          : static_cast<uint32_t>(v16);
					} else {
						const uint8_t v8 = lds[addr];
						val = inst.data_signed
						          ? static_cast<uint32_t>(
						                static_cast<int32_t>(static_cast<int8_t>(v8)))
						          : static_cast<uint32_t>(v8);
					}
					if (!WriteLaneU32Reg(w, inst.dst.reg + c, lane, val, out_err)) return false;
				}
			}
			break;
		}
		case Opcode::DS_WRITE_B32:
		case Opcode::DS_WRITE_B64:
		case Opcode::DS_WRITE_B96:
		case Opcode::DS_WRITE_B128:
		case Opcode::DS_WRITE_B8:
		case Opcode::DS_WRITE_B16: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.gds || inst.src1.kind != OperandKind::Vgpr) {
				out_err = fmt::format("DS_WRITE unsupported GDS or data0 at pc 0x{:08x}", w.pc);
				return false;
			}
			const uint32_t bytes_per_comp = inst.data_bits / 8u;
			const uint32_t comps          = inst.data_bits == 32u ? inst.data_dwords : 1u;
			if (inst.src1.reg + comps > kNumVgprs) {
				out_err = fmt::format("DS_WRITE data VGPR OOB at pc 0x{:08x}", w.pc);
				return false;
			}
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t base_addr = 0;
				if (!ReadLaneU32(w, inst.src0, lane, base_addr, out_err)) return false;
				const uint32_t addr = (base_addr + inst.offset) & 0xffffu;
				if (addr + comps * bytes_per_comp > kLdsSize) {
					out_err = fmt::format("DS_WRITE LDS OOB addr=0x{:x} pc=0x{:08x}", addr, w.pc);
					return false;
				}
				for (uint32_t c = 0; c < comps; ++c) {
					const uint32_t val = w.vgpr[inst.src1.reg + c][lane];
					if (bytes_per_comp == 4u) {
						std::memcpy(lds.data() + ((addr + c * 4u) & 0xfffcu), &val, 4u);
					} else if (bytes_per_comp == 2u) {
						const uint16_t v16 = static_cast<uint16_t>(val & 0xffffu);
						std::memcpy(lds.data() + (addr & 0xfffeu), &v16, 2u);
					} else {
						lds[addr] = static_cast<uint8_t>(val & 0xffu);
					}
				}
			}
			break;
		}
		case Opcode::DS_READ2_B32:
		case Opcode::DS_READ2ST64_B32:
		case Opcode::DS_READ2_B64:
		case Opcode::DS_READ2ST64_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.gds || inst.dst.kind != OperandKind::Vgpr) {
				out_err = fmt::format("DS_READ2 unsupported GDS or dst at pc 0x{:08x}", w.pc);
				return false;
			}
			const bool     is64 = inst.opcode == Opcode::DS_READ2_B64 ||
			                      inst.opcode == Opcode::DS_READ2ST64_B64;
			const uint32_t dwords_each = is64 ? 2u : 1u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t base_addr = 0;
				if (!ReadLaneU32(w, inst.src0, lane, base_addr, out_err)) return false;
				const uint32_t a0 = (base_addr + inst.offset) & 0xfffcu;
				const uint32_t a1 = (base_addr + inst.secondary_offset) & 0xfffcu;
				for (uint32_t c = 0; c < dwords_each; ++c) {
					uint32_t v0 = 0, v1 = 0;
					std::memcpy(&v0, lds.data() + ((a0 + c * 4u) & 0xfffcu), 4u);
					std::memcpy(&v1, lds.data() + ((a1 + c * 4u) & 0xfffcu), 4u);
					if (!WriteLaneU32Reg(w, inst.dst.reg + c, lane, v0, out_err)) return false;
					if (!WriteLaneU32Reg(w, inst.dst.reg + dwords_each + c, lane, v1, out_err))
						return false;
				}
			}
			break;
		}
		case Opcode::DS_WRITE2_B32:
		case Opcode::DS_WRITE2ST64_B32:
		case Opcode::DS_WRITE2_B64:
		case Opcode::DS_WRITE2ST64_B64: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.gds || inst.src1.kind != OperandKind::Vgpr ||
			    inst.src2.kind != OperandKind::Vgpr) {
				out_err = fmt::format("DS_WRITE2 invalid operands at pc 0x{:08x}", w.pc);
				return false;
			}
			const bool     is64 = inst.opcode == Opcode::DS_WRITE2_B64 ||
			                      inst.opcode == Opcode::DS_WRITE2ST64_B64;
			const uint32_t dwords_each = is64 ? 2u : 1u;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t base_addr = 0;
				if (!ReadLaneU32(w, inst.src0, lane, base_addr, out_err)) return false;
				const uint32_t a0 = (base_addr + inst.offset) & 0xfffcu;
				const uint32_t a1 = (base_addr + inst.secondary_offset) & 0xfffcu;
				for (uint32_t c = 0; c < dwords_each; ++c) {
					const uint32_t v0 = w.vgpr[inst.src1.reg + c][lane];
					const uint32_t v1 = w.vgpr[inst.src2.reg + c][lane];
					std::memcpy(lds.data() + ((a0 + c * 4u) & 0xfffcu), &v0, 4u);
					std::memcpy(lds.data() + ((a1 + c * 4u) & 0xfffcu), &v1, 4u);
				}
			}
			break;
		}
		case Opcode::DS_ADD_U32:
		case Opcode::DS_ADD_RTN_U32:
		case Opcode::DS_SUB_U32:
		case Opcode::DS_SUB_RTN_U32:
		case Opcode::DS_MIN_I32:
		case Opcode::DS_MIN_RTN_I32:
		case Opcode::DS_MAX_I32:
		case Opcode::DS_MAX_RTN_I32:
		case Opcode::DS_MIN_U32:
		case Opcode::DS_MIN_RTN_U32:
		case Opcode::DS_MAX_U32:
		case Opcode::DS_MAX_RTN_U32:
		case Opcode::DS_AND_B32:
		case Opcode::DS_AND_RTN_B32:
		case Opcode::DS_OR_B32:
		case Opcode::DS_OR_RTN_B32:
		case Opcode::DS_XOR_B32:
		case Opcode::DS_XOR_RTN_B32:
		case Opcode::DS_WRXCHG_RTN_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.gds) {
				out_err = fmt::format("DS atomic GDS unsupported at pc 0x{:08x}", w.pc);
				return false;
			}
			const bool returns_val =
			    inst.opcode == Opcode::DS_ADD_RTN_U32 || inst.opcode == Opcode::DS_SUB_RTN_U32 ||
			    inst.opcode == Opcode::DS_MIN_RTN_I32 || inst.opcode == Opcode::DS_MAX_RTN_I32 ||
			    inst.opcode == Opcode::DS_MIN_RTN_U32 || inst.opcode == Opcode::DS_MAX_RTN_U32 ||
			    inst.opcode == Opcode::DS_AND_RTN_B32 || inst.opcode == Opcode::DS_OR_RTN_B32 ||
			    inst.opcode == Opcode::DS_XOR_RTN_B32 || inst.opcode == Opcode::DS_WRXCHG_RTN_B32;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t base_addr = 0, operand = 0;
				if (!ReadLaneU32(w, inst.src0, lane, base_addr, out_err) ||
				    !ReadLaneU32(w, inst.src1, lane, operand, out_err))
					return false;
				const uint32_t addr = (base_addr + inst.offset) & 0xfffcu;
				if (addr + 4u > kLdsSize) {
					out_err = fmt::format("DS atomic LDS OOB addr=0x{:x} pc=0x{:08x}", addr, w.pc);
					return false;
				}
				uint32_t old = 0;
				std::memcpy(&old, lds.data() + addr, 4u);
				uint32_t next = old;
				switch (inst.opcode) {
					case Opcode::DS_ADD_U32:
					case Opcode::DS_ADD_RTN_U32: next = old + operand; break;
					case Opcode::DS_SUB_U32:
					case Opcode::DS_SUB_RTN_U32: next = old - operand; break;
					case Opcode::DS_MIN_I32:
					case Opcode::DS_MIN_RTN_I32:
						next = static_cast<uint32_t>(
						    std::min(static_cast<int32_t>(old), static_cast<int32_t>(operand)));
						break;
					case Opcode::DS_MAX_I32:
					case Opcode::DS_MAX_RTN_I32:
						next = static_cast<uint32_t>(
						    std::max(static_cast<int32_t>(old), static_cast<int32_t>(operand)));
						break;
					case Opcode::DS_MIN_U32:
					case Opcode::DS_MIN_RTN_U32: next = std::min(old, operand); break;
					case Opcode::DS_MAX_U32:
					case Opcode::DS_MAX_RTN_U32: next = std::max(old, operand); break;
					case Opcode::DS_AND_B32:
					case Opcode::DS_AND_RTN_B32: next = old & operand; break;
					case Opcode::DS_OR_B32:
					case Opcode::DS_OR_RTN_B32: next = old | operand; break;
					case Opcode::DS_XOR_B32:
					case Opcode::DS_XOR_RTN_B32: next = old ^ operand; break;
					case Opcode::DS_WRXCHG_RTN_B32: next = operand; break;
					default: break;
				}
				std::memcpy(lds.data() + addr, &next, 4u);
				if (returns_val) {
					if (!WriteLaneU32(w, inst.dst, lane, old, out_err)) return false;
				}
			}
			break;
		}
		case Opcode::DS_SWIZZLE_B32: {
			if (!CheckInstructionModifiers(inst, false, false, out_err)) return false;
			if (inst.dst.kind != OperandKind::Vgpr || inst.src0.kind != OperandKind::Vgpr) {
				out_err = fmt::format("DS_SWIZZLE_B32 requires VGPRs at pc 0x{:08x}", w.pc);
				return false;
			}
			std::array<uint32_t, kMaxLanes> orig {};
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				orig[lane] = w.vgpr[inst.src0.reg][lane];
			}
			const uint32_t off = inst.offset & 0xffffu;
			for (uint32_t lane = 0; lane < w.wave_size; ++lane) {
				if (((active_exec >> lane) & 1ull) == 0ull) continue;
				uint32_t src_lane = lane;
				if ((off & 0x8000u) != 0u) {
					const uint32_t quad_sel = (off >> (2u * (lane & 3u))) & 3u;
					src_lane                = (lane & ~3u) | quad_sel;
				} else {
					const uint32_t and_m = off & 0x1fu;
					const uint32_t or_m  = (off >> 5u) & 0x1fu;
					const uint32_t xor_m = (off >> 10u) & 0x1fu;
					src_lane = (lane & 0x20u) | (((lane & and_m) | or_m) ^ xor_m);
				}
				const uint32_t val =
				    (src_lane < w.wave_size && ((active_exec >> src_lane) & 1ull) != 0ull)
				        ? orig[src_lane]
				        : 0u;
				if (!WriteLaneU32(w, inst.dst, lane, val, out_err)) return false;
			}
			break;
		}

		default:
			out_err = fmt::format("unimplemented opcode {} (id=0x{:02x}) at pc 0x{:08x}",
			                      magic_enum::enum_name(inst.opcode), inst.opcode_id, inst.pc);
			return false;
	}

	w.inst_idx = next_idx;
	return true;
}

} // namespace

void GuestMemoryView::Clear() {
	m_pages.clear();
}

bool GuestMemoryView::MapRange(uint64_t guest_address, std::span<const uint8_t> bytes,
                               bool preserve_written, std::string* out_error) {
	if (bytes.empty()) {
		return true;
	}
	if (guest_address > UINT64_MAX - bytes.size()) {
		if (out_error != nullptr) {
			*out_error = fmt::format("MapRange address overflow: 0x{:016x} + 0x{:x}",
			                         guest_address, bytes.size());
		}
		return false;
	}
	for (size_t i = 0; i < bytes.size(); ++i) {
		const uint64_t addr     = guest_address + i;
		const uint64_t page_id  = addr >> kPageShift;
		const uint64_t page_off = addr & (kPageSize - 1ull);
		auto&          page     = m_pages[page_id];
		const uint64_t word_idx = page_off >> 6u;
		const uint64_t bit_mask = 1ull << (page_off & 63u);
		if (preserve_written && (page.written_mask[word_idx] & bit_mask) != 0ull) {
			continue;
		}
		page.data[page_off] = bytes[i];
		page.valid_mask[word_idx] |= bit_mask;
	}
	return true;
}

bool GuestMemoryView::MapZeroedRange(uint64_t guest_address, uint64_t size, bool preserve_written,
                                     std::string* out_error) {
	if (size == 0ull) {
		return true;
	}
	if (guest_address > UINT64_MAX - size) {
		if (out_error != nullptr) {
			*out_error = fmt::format("MapZeroedRange address overflow: 0x{:016x} + 0x{:x}",
			                         guest_address, size);
		}
		return false;
	}
	for (uint64_t i = 0; i < size; ++i) {
		const uint64_t addr     = guest_address + i;
		const uint64_t page_id  = addr >> kPageShift;
		const uint64_t page_off = addr & (kPageSize - 1ull);
		auto&          page     = m_pages[page_id];
		const uint64_t word_idx = page_off >> 6u;
		const uint64_t bit_mask = 1ull << (page_off & 63u);
		if (preserve_written && (page.written_mask[word_idx] & bit_mask) != 0ull) {
			continue;
		}
		page.data[page_off] = 0;
		page.valid_mask[word_idx] |= bit_mask;
	}
	return true;
}

bool GuestMemoryView::IsMapped(uint64_t guest_address, uint64_t size) const noexcept {
	if (size == 0ull) {
		return true;
	}
	if (guest_address > UINT64_MAX - size) {
		return false;
	}
	for (uint64_t i = 0; i < size; ++i) {
		const uint64_t addr     = guest_address + i;
		const auto     it       = m_pages.find(addr >> kPageShift);
		if (it == m_pages.end()) {
			return false;
		}
		const uint64_t page_off = addr & (kPageSize - 1ull);
		if (((it->second.valid_mask[page_off >> 6u] >> (page_off & 63u)) & 1ull) == 0ull) {
			return false;
		}
	}
	return true;
}

bool GuestMemoryView::ReadBytes(uint64_t guest_address, void* dst, size_t size,
                                std::string* out_error) const {
	auto* out = static_cast<uint8_t*>(dst);
	if (size == 0u) {
		return true;
	}
	if (guest_address > UINT64_MAX - size) {
		if (out_error != nullptr) {
			*out_error = fmt::format("unmapped read (overflow) at 0x{:016x} size {}",
			                         guest_address, size);
		}
		return false;
	}
	for (size_t i = 0; i < size; ++i) {
		const uint64_t addr     = guest_address + i;
		const auto     it       = m_pages.find(addr >> kPageShift);
		if (it == m_pages.end()) {
			if (out_error != nullptr) {
				*out_error = fmt::format("unmapped guest read at 0x{:016x} (base 0x{:016x}, size {})",
				                         addr, guest_address, size);
			}
			return false;
		}
		const uint64_t page_off = addr & (kPageSize - 1ull);
		if (((it->second.valid_mask[page_off >> 6u] >> (page_off & 63u)) & 1ull) == 0ull) {
			if (out_error != nullptr) {
				*out_error = fmt::format("unmapped guest byte read at 0x{:016x} (base 0x{:016x}, size {})",
				                         addr, guest_address, size);
			}
			return false;
		}
		out[i] = it->second.data[page_off];
	}
	return true;
}

bool GuestMemoryView::WriteBytes(uint64_t guest_address, const void* src, size_t size,
                                 std::string* out_error) {
	const auto* in = static_cast<const uint8_t*>(src);
	if (size == 0u) {
		return true;
	}
	if (guest_address > UINT64_MAX - size) {
		if (out_error != nullptr) {
			*out_error = fmt::format("unmapped write (overflow) at 0x{:016x} size {}",
			                         guest_address, size);
		}
		return false;
	}
	for (size_t i = 0; i < size; ++i) {
		const uint64_t addr = guest_address + i;
		const auto     it   = m_pages.find(addr >> kPageShift);
		if (it == m_pages.end()) {
			if (out_error != nullptr) {
				*out_error = fmt::format("unmapped guest write at 0x{:016x} (base 0x{:016x}, size {})",
				                         addr, guest_address, size);
			}
			return false;
		}
		const uint64_t page_off = addr & (kPageSize - 1ull);
		const uint64_t word_idx = page_off >> 6u;
		const uint64_t bit_mask = 1ull << (page_off & 63u);
		if ((it->second.valid_mask[word_idx] & bit_mask) == 0ull) {
			if (out_error != nullptr) {
				*out_error = fmt::format(
				    "unmapped guest byte write at 0x{:016x} (base 0x{:016x}, size {})", addr,
				    guest_address, size);
			}
			return false;
		}
		it->second.data[page_off] = in[i];
		it->second.written_mask[word_idx] |= bit_mask;
	}
	return true;
}

bool GuestMemoryView::ReadU32(uint64_t guest_address, uint32_t& out_value,
                              std::string* out_error) const {
	return ReadBytes(guest_address, &out_value, sizeof(uint32_t), out_error);
}

bool GuestMemoryView::WriteU32(uint64_t guest_address, uint32_t value, std::string* out_error) {
	return WriteBytes(guest_address, &value, sizeof(uint32_t), out_error);
}

bool GuestMemoryView::AtomicAddU32(uint64_t guest_address, uint32_t addend, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, out_old + addend, out_error);
}

bool GuestMemoryView::AtomicSwapU32(uint64_t guest_address, uint32_t desired, uint32_t& out_old,
                                    std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, desired, out_error);
}

bool GuestMemoryView::AtomicCmpSwapU32(uint64_t guest_address, uint32_t desired, uint32_t expected,
                                       uint32_t& out_old, std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	if (out_old == expected) {
		return WriteU32(guest_address, desired, out_error);
	}
	return true;
}

bool GuestMemoryView::AtomicSubU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, out_old - operand, out_error);
}

bool GuestMemoryView::AtomicMinI32(uint64_t guest_address, int32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	const uint32_t next = static_cast<uint32_t>(std::min(static_cast<int32_t>(out_old), operand));
	return WriteU32(guest_address, next, out_error);
}

bool GuestMemoryView::AtomicMinU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, std::min(out_old, operand), out_error);
}

bool GuestMemoryView::AtomicMaxI32(uint64_t guest_address, int32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	const uint32_t next = static_cast<uint32_t>(std::max(static_cast<int32_t>(out_old), operand));
	return WriteU32(guest_address, next, out_error);
}

bool GuestMemoryView::AtomicMaxU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, std::max(out_old, operand), out_error);
}

bool GuestMemoryView::AtomicAndU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, out_old & operand, out_error);
}

bool GuestMemoryView::AtomicOrU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                  std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, out_old | operand, out_error);
}

bool GuestMemoryView::AtomicXorU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
                                   std::string* out_error) {
	if (!ReadU32(guest_address, out_old, out_error)) return false;
	return WriteU32(guest_address, out_old ^ operand, out_error);
}

bool GuestMemoryView::ExtractRange(uint64_t guest_address, uint64_t size,
                                   std::vector<uint8_t>& out_bytes,
                                   std::string* out_error) const {
	out_bytes.resize(static_cast<size_t>(size));
	return ReadBytes(guest_address, out_bytes.data(), static_cast<size_t>(size), out_error);
}

bool Rdna2ComputeInterpreter::PopulateMemoryFromCapture(const CapturedComputeDispatch& capture,
                                                        GuestMemoryView&               memory,
                                                        const InterpreterOptions&      options,
                                                        std::string*                   out_error) {
	const bool preserve = options.preserve_written_on_chain;
	for (const auto& page: capture.srt_pages) {
		const auto slice = capture.Slice(page.blob_offset, page.size);
		if (!slice.empty()) {
			if (!memory.MapRange(page.guest_address, slice, preserve, out_error)) {
				return false;
			}
		} else if (page.size > 0) {
			if (!memory.MapZeroedRange(page.guest_address, page.size, preserve, out_error)) {
				return false;
			}
		}
	}
	for (const auto& buf: capture.buffers) {
		if (buf.guest_address == 0) {
			continue;
		}
		std::span<const uint8_t> data;
		if (options.prefer_pre_mtl) {
			const auto mtl = capture.Slice(buf.pre_mtl_offset, buf.pre_mtl_size);
			if (mtl.size() > buf.align_adj) {
				data = mtl.subspan(buf.align_adj);
			}
		}
		if (data.empty()) {
			data = capture.Slice(buf.pre_guest_offset, buf.pre_guest_size);
		}
		if (data.empty() && !options.prefer_pre_mtl) {
			const auto mtl = capture.Slice(buf.pre_mtl_offset, buf.pre_mtl_size);
			if (mtl.size() > buf.align_adj) {
				data = mtl.subspan(buf.align_adj);
			}
		}
		if (!data.empty()) {
			if (!memory.MapRange(buf.guest_address, data, preserve, out_error)) {
				return false;
			}
		} else if (buf.guest_size > 0) {
			if (!memory.MapZeroedRange(buf.guest_address, buf.guest_size, preserve, out_error)) {
				return false;
			}
		}
	}
	return true;
}

InterpreterResult Rdna2ComputeInterpreter::Run(const CapturedComputeDispatch& capture,
                                               GuestMemoryView&               memory,
                                               const InterpreterOptions&      options) {
	InterpreterResult result {};
	if (capture.code.empty()) {
		result.error = "empty shader code";
		return result;
	}
	if (capture.wave_size != 32u && capture.wave_size != 64u) {
		result.error = fmt::format("invalid wave_size {}", capture.wave_size);
		return result;
	}

	Decoder::Program decoded;
	Decoder::DecodeProgram(capture.code, decoded);
	if (decoded.instructions.empty()) {
		result.error = "decoded program has zero instructions";
		return result;
	}
	std::unordered_map<uint32_t, size_t> pc_to_index;
	pc_to_index.reserve(decoded.instructions.size());
	for (size_t i = 0; i < decoded.instructions.size(); ++i) {
		pc_to_index.emplace(decoded.instructions[i].pc, i);
	}

	const uint32_t local_x = std::max(capture.local_size[0], 1u);
	const uint32_t local_y = std::max(capture.local_size[1], 1u);
	const uint32_t local_z = std::max(capture.local_size[2], 1u);
	const uint64_t total_threads_u64 =
	    static_cast<uint64_t>(local_x) * local_y * local_z;
	if (total_threads_u64 == 0ull || total_threads_u64 > 4096ull) {
		result.error = fmt::format("unsupported workgroup thread count {}", total_threads_u64);
		return result;
	}
	const uint32_t total_threads = static_cast<uint32_t>(total_threads_u64);
	const uint32_t num_waves     = (total_threads + capture.wave_size - 1u) / capture.wave_size;
	const uint32_t gx_count      = std::max(capture.group_count[0], 1u);
	const uint32_t gy_count      = std::max(capture.group_count[1], 1u);
	const uint32_t gz_count      = std::max(capture.group_count[2], 1u);

	const uint32_t wg_reg =
	    options.workgroup_register_override >= 0
	        ? static_cast<uint32_t>(options.workgroup_register_override)
	        : capture.user_data_base + static_cast<uint32_t>(capture.user_data.size());

	std::array<uint8_t, kLdsSize> lds {};

	for (uint32_t wg_z = 0; wg_z < gz_count; ++wg_z) {
		for (uint32_t wg_y = 0; wg_y < gy_count; ++wg_y) {
			for (uint32_t wg_x = 0; wg_x < gx_count; ++wg_x) {
				lds.fill(0);
				std::vector<WaveState> waves(num_waves);
				for (uint32_t w = 0; w < num_waves; ++w) {
					WaveState& ws = waves[w];
					ws.wave_size  = capture.wave_size;
					ws.wg[0]      = wg_x;
					ws.wg[1]      = wg_y;
					ws.wg[2]      = wg_z;
					ws.wave_id    = w;

					for (size_t i = 0; i < capture.user_data.size(); ++i) {
						const uint32_t r = capture.user_data_base + static_cast<uint32_t>(i);
						if (r < kNumSgprs) {
							ws.sgpr[r] = capture.user_data[i];
						}
					}

					uint32_t reg_off = 0;
					const bool g_en[3] = {
					    options.override_group_id_enable ? options.group_id_enable[0] : true,
					    options.override_group_id_enable ? options.group_id_enable[1] : true,
					    options.override_group_id_enable ? options.group_id_enable[2] : true,
					};
					const uint32_t wg_vals[3] = {wg_x, wg_y, wg_z};
					for (uint32_t axis = 0; axis < 3u; ++axis) {
						if (g_en[axis] && wg_reg + reg_off < kNumSgprs) {
							ws.sgpr[wg_reg + reg_off++] = wg_vals[axis];
						}
					}
					if (options.tg_size_en && wg_reg + reg_off < kNumSgprs) {
						const uint32_t clamped_waves = std::min(num_waves, 0x3fu);
						const uint32_t first_bit     = (w == 0u) ? 0x80000000u : 0u;
						ws.sgpr[wg_reg + reg_off] =
						    first_bit | (w << 20u) | clamped_waves;
					}

					for (uint32_t lane = 0; lane < capture.wave_size; ++lane) {
						const uint32_t tid = w * capture.wave_size + lane;
						if (tid >= total_threads) {
							continue;
						}
						const uint32_t lx = tid % local_x;
						const uint32_t ly = (tid / local_x) % local_y;
						const uint32_t lz = tid / (local_x * local_y);
						bool           active = true;
						if (capture.use_thread_dimensions) {
							const uint64_t gtx = static_cast<uint64_t>(wg_x) * local_x + lx;
							const uint64_t gty = static_cast<uint64_t>(wg_y) * local_y + ly;
							const uint64_t gtz = static_cast<uint64_t>(wg_z) * local_z + lz;
							active = gtx < capture.dispatch_threads_num[0] &&
							         gty < capture.dispatch_threads_num[1] &&
							         gtz < capture.dispatch_threads_num[2];
						}
						if (active) {
							ws.exec |= (1ull << lane);
						}
						ws.vgpr[0][lane] = lx;
						if (options.thread_ids_num_override >= 2 ||
						    (options.thread_ids_num_override < 0 && local_y > 1u)) {
							ws.vgpr[1][lane] = ly;
						}
						if (options.thread_ids_num_override >= 3 ||
						    (options.thread_ids_num_override < 0 && local_z > 1u)) {
							ws.vgpr[2][lane] = lz;
						}
					}
					++result.total_waves;
				}

				while (true) {
					bool any_running = false;
					bool any_alive   = false;
					for (uint32_t w = 0; w < num_waves; ++w) {
						WaveState& ws = waves[w];
						if (ws.halted) {
							continue;
						}
						any_alive = true;
						if (ws.at_barrier) {
							continue;
						}
						any_running = true;
						while (!ws.halted && !ws.at_barrier) {
							if (ws.steps >= options.max_steps_per_wave) {
								result.ok           = false;
								result.error        = fmt::format(
                                    "step budget exceeded ({}) at pc 0x{:08x} wg=({},{},{}) wave={} exec=0x{:016x}",
                                    options.max_steps_per_wave, ws.pc, wg_x, wg_y, wg_z, w,
                                    ws.ActiveExec());
								result.error_pc     = ws.pc;
								result.error_wg[0]  = wg_x;
								result.error_wg[1]  = wg_y;
								result.error_wg[2]  = wg_z;
								result.error_wave   = w;
								result.error_exec   = ws.ActiveExec();
								return result;
							}
							std::string step_err;
							if (std::getenv("KYTY_TRACE_INTERP") != nullptr && w == 0u &&
							    wg_x == 0u && wg_y == 0u && wg_z == 0u && ws.steps < 64u) {
								const auto& cur_inst = decoded.instructions[ws.inst_idx];
								std::fprintf(
								    stderr,
								    "  [TRACE step=%llu] %s | exec=0x%016llx vcc=0x%016llx scc=%d s4=%u s6=0x%x s8=0x%x v1[0]=0x%x v4[0]=0x%x v5[0]=0x%x\n",
								    static_cast<unsigned long long>(ws.steps),
								    Decoder::InstructionToString(cur_inst).c_str(),
								    static_cast<unsigned long long>(ws.ActiveExec()),
								    static_cast<unsigned long long>(ws.ActiveVcc()),
								    ws.scc ? 1 : 0, ws.sgpr[4], ws.sgpr[6], ws.sgpr[8],
								    ws.vgpr[1][0], ws.vgpr[4][0], ws.vgpr[5][0]);
							}
							if (!StepWaveInstruction(ws, decoded.instructions, pc_to_index, memory,
							                         lds, options, step_err)) {
								result.ok           = false;
								result.error        = fmt::format(
                                    "{} (wg=({},{},{}), wave={}, exec=0x{:016x})", step_err, wg_x,
                                    wg_y, wg_z, w, ws.ActiveExec());
								result.error_pc     = ws.pc;
								result.error_wg[0]  = wg_x;
								result.error_wg[1]  = wg_y;
								result.error_wg[2]  = wg_z;
								result.error_wave   = w;
								result.error_exec   = ws.ActiveExec();
								return result;
							}
							++ws.steps;
							++result.total_steps;
						}
					}
					if (!any_alive) {
						break;
					}
					if (!any_running) {
						// All non-halted waves reached S_BARRIER.
						++result.total_barriers;
						for (auto& ws: waves) {
							if (!ws.halted) {
								ws.at_barrier = false;
							}
						}
					}
				}
			}
		}
	}

	result.ok = true;
	return result;
}

} // namespace Libs::Graphics::ShaderDiag
