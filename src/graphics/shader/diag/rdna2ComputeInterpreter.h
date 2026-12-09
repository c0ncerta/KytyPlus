#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_RDNA2_COMPUTE_INTERPRETER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_RDNA2_COMPUTE_INTERPRETER_H_

#include "graphics/shader/diag/computeCapture.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ShaderDiag {

class GuestMemoryView {
public:
	static constexpr uint64_t kPageSize  = 4096ull;
	static constexpr uint64_t kPageShift = 12u;

	struct Page {
		std::array<uint8_t, kPageSize>  data {};
		std::array<uint64_t, 64>        valid_mask {};
		std::array<uint64_t, 64>        written_mask {};
	};

	void Clear();

	bool MapRange(uint64_t guest_address, std::span<const uint8_t> bytes,
	              bool preserve_written = false, std::string* out_error = nullptr);
	bool MapZeroedRange(uint64_t guest_address, uint64_t size,
	                    bool preserve_written = false, std::string* out_error = nullptr);

	[[nodiscard]] bool IsMapped(uint64_t guest_address, uint64_t size) const noexcept;
	[[nodiscard]] bool ReadBytes(uint64_t guest_address, void* dst, size_t size,
	                             std::string* out_error = nullptr) const;
	[[nodiscard]] bool WriteBytes(uint64_t guest_address, const void* src, size_t size,
	                              std::string* out_error = nullptr);

	[[nodiscard]] bool ReadU32(uint64_t guest_address, uint32_t& out_value,
	                           std::string* out_error = nullptr) const;
	[[nodiscard]] bool WriteU32(uint64_t guest_address, uint32_t value,
	                            std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicAddU32(uint64_t guest_address, uint32_t addend, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicSwapU32(uint64_t guest_address, uint32_t desired, uint32_t& out_old,
	                                 std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicCmpSwapU32(uint64_t guest_address, uint32_t desired, uint32_t expected,
	                                    uint32_t& out_old, std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicSubU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicMinI32(uint64_t guest_address, int32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicMinU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicMaxI32(uint64_t guest_address, int32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicMaxU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicAndU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicOrU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                               std::string* out_error = nullptr);
	[[nodiscard]] bool AtomicXorU32(uint64_t guest_address, uint32_t operand, uint32_t& out_old,
	                                std::string* out_error = nullptr);

	[[nodiscard]] bool ExtractRange(uint64_t guest_address, uint64_t size,
	                                std::vector<uint8_t>& out_bytes,
	                                std::string* out_error = nullptr) const;

	[[nodiscard]] const std::unordered_map<uint64_t, Page>& Pages() const noexcept {
		return m_pages;
	}

private:
	std::unordered_map<uint64_t, Page> m_pages;
};

struct InterpreterOptions {
	uint64_t max_steps_per_wave          = 2000000ull;
	bool     flush_f32_denorm_inputs     = true;
	bool     prefer_pre_mtl              = true;
	bool     preserve_written_on_chain   = false;
	int32_t  workgroup_register_override = -1;
	int32_t  thread_ids_num_override     = -1;
	bool     override_group_id_enable    = false;
	bool     group_id_enable[3]          = {true, true, true};
	bool     tg_size_en                  = false;
	uint64_t shader_base_address         = 0x0000000100000000ull;
};

struct InterpreterResult {
	bool        ok              = false;
	std::string error;
	uint32_t    error_pc        = 0;
	uint32_t    error_wg[3]     = {0, 0, 0};
	uint32_t    error_wave      = 0;
	uint64_t    error_exec      = 0;
	uint64_t    total_steps     = 0;
	uint64_t    total_waves     = 0;
	uint64_t    total_barriers  = 0;
};

class Rdna2ComputeInterpreter {
public:
	[[nodiscard]] static bool PopulateMemoryFromCapture(
	    const CapturedComputeDispatch& capture, GuestMemoryView& memory,
	    const InterpreterOptions& options = {}, std::string* out_error = nullptr);

	[[nodiscard]] static InterpreterResult Run(
	    const CapturedComputeDispatch& capture, GuestMemoryView& memory,
	    const InterpreterOptions& options = {});
};

} // namespace Libs::Graphics::ShaderDiag

#endif // EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_DIAG_RDNA2_COMPUTE_INTERPRETER_H_

