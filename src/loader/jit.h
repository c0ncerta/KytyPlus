#ifndef EMULATOR_INCLUDE_EMULATOR_LOADER_JIT_H_
#define EMULATOR_INCLUDE_EMULATOR_LOADER_JIT_H_

#include "common/abi.h"
#include <cstdint>
#include <cstring>

namespace Loader::Jit {

#pragma pack(1)

struct JmpWithIndex {
	void SetIndex(uint32_t index) { *reinterpret_cast<uint32_t*>(&code[1]) = index; }

	void SetFunc(void* handler) {
		auto func_addr = reinterpret_cast<int64_t>(handler);
		auto rip_addr  = reinterpret_cast<int64_t>(&code[10]);
		auto offset64  = func_addr - rip_addr;
		auto offset32  = static_cast<uint32_t>(static_cast<uint64_t>(offset64) & 0xffffffffu);

		*reinterpret_cast<uint32_t*>(&code[6]) = offset32;
	}

	static uint64_t GetSize() { return 16; }

	// 68 00 00 00 00          push     <index>
	// E9 E0 FF FF FF          jmp      <handler>
	uint8_t code[16] = {0x68, 0x00, 0x00, 0x00, 0x00, 0xE9, 0x00, 0x00,
	                    0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
};

struct CallPlt {
	explicit CallPlt(uint32_t table_size) {
		for (uint32_t index = 0; index < table_size; index++) {
			auto* c = new (&code[32] + JmpWithIndex::GetSize() * index) JmpWithIndex;
			c->SetIndex(index);
			c->SetFunc(this);
		}
	}

	void SetPltGot(uint64_t vaddr) { *reinterpret_cast<uint64_t*>(&code[2]) = vaddr; }

	uint64_t GetAddr(uint32_t index) {
		return reinterpret_cast<uint64_t>(&code[32] + JmpWithIndex::GetSize() * index);
	}

	static uint64_t GetSize(uint32_t table_size) {
		return 32 + JmpWithIndex::GetSize() * table_size;
	}

	// 0:  49 bb 88 77 66 55 44    movabs r11,0x1122334455667788
	// 7:  33 22 11
	// a:  41 ff 73 08             push   QWORD PTR [r11+0x8]
	// e:  41 ff 63 10             jmp    QWORD PTR [r11+0x10]
	uint8_t code[32] = {0x49, 0xBB, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x41, 0xFF,
	                    0x73, 0x08, 0x41, 0xFF, 0x63, 0x10, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
};

struct JmpRax {
	template <class Handler>
	void SetFunc(Handler func) {
		*reinterpret_cast<Handler*>(&code[2]) = func;
	}

	// mov rax, 0x1122334455667788
	// jmp rax
	uint8_t code[16] = {0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xFF, 0xE0};
};

inline bool WriteRel32(uint8_t* disp_ptr, const uint8_t* next_rip, uint64_t target) {
	const auto diff = static_cast<int64_t>(target) - reinterpret_cast<int64_t>(next_rip);
	if (diff < INT32_MIN || diff > INT32_MAX) {
		return false;
	}
	const auto disp = static_cast<uint32_t>(static_cast<uint64_t>(diff) & 0xffffffffu);
	std::memcpy(disp_ptr, &disp, sizeof(disp));
	return true;
}

struct Jmp9 {
	bool SetFunc(uint64_t func_addr) { return WriteRel32(&code[2], &code[6], func_addr); }

	static uint64_t GetSize() { return 9; }

	// rex.w; jmp stub
	// nops
	// REX.W is required because a retained 0x66 operand-size prefix on a near branch
	// would otherwise execute 16-bit IP truncation instead of a full 32-bit offset.
	uint8_t code[9] = {0x48, 0xE9, 0x00, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90};
};

struct TlsSiteStub {
	bool SetHandler(uint64_t func_addr) { return WriteRel32(&code[6], &code[10], func_addr); }

	bool SetReturn(uint64_t return_addr) { return WriteRel32(&code[19], &code[23], return_addr); }

	static uint64_t GetSize() { return 24; }
	static uint64_t GetTestTrampolineOffset() { return 0x400; }

	// lea rsp,[rsp-0x80]   -- skip caller's 128-byte SysV red zone before call writes [rsp-8]
	// call handler
	// lea rsp,[rsp+0x80]
	// jmp return_addr
	// nop
	uint8_t code[24] = {0x48, 0x8D, 0x64, 0x24, 0x80, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8D,
	                    0xA4, 0x24, 0x80, 0x00, 0x00, 0x00, 0xE9, 0x00, 0x00, 0x00, 0x00, 0x90};
};

struct TlsRegStub {
	// Nine-byte MOV r64, FS:[0]. REX.R extends the destination register.
	static int DecodeLoadReg(const uint8_t* instruction) {
		constexpr uint8_t absolute_zero[] = {0x25, 0, 0, 0, 0};
		if (instruction[0] != 0x64 || (instruction[1] != 0x48 && instruction[1] != 0x4c) ||
		    instruction[2] != 0x8b || (instruction[3] & 0xc7u) != 0x04 ||
		    std::memcmp(instruction + 4, absolute_zero, sizeof(absolute_zero)) != 0) {
			return -1;
		}
		return ((instruction[3] >> 3u) & 7u) + ((instruction[1] & 4u) ? 8 : 0);
	}

	template <class Handler>
	void SetFunc(Handler func) {
		auto func_addr = reinterpret_cast<int64_t>(reinterpret_cast<void*>(func));
		auto rip_addr  = reinterpret_cast<int64_t>(&code[13]);
		auto offset64  = func_addr - rip_addr;
		auto offset32  = static_cast<uint32_t>(static_cast<uint64_t>(offset64) & 0xffffffffu);

		*reinterpret_cast<uint32_t*>(&code[9]) = offset32;
	}

	void SetOutputReg(uint8_t reg) {
		// In MOV r/m64, RAX the destination extension is REX.B.
		code[13] = reg >= 8 ? 0x49 : 0x48;
		code[15] = 0xc0u | (reg & 7u);
	}

	static uint64_t GetOffset(uint8_t reg) {
		return 0x100 + static_cast<uint64_t>(reg) * GetSize();
	}
	static uint64_t GetSize() { return 32; }

	// lea rsp,[rsp-0x80]
	// nop
	// push rax
	// call safe_call
	// mov <reg>,rax
	// pop rax
	// lea rsp,[rsp+0x80]
	// ret
	uint8_t code[32] = {0x48, 0x8D, 0x64, 0x24, 0x80, 0x66, 0x90, 0x50, 0xE8, 0x00, 0x00,
	                    0x00, 0x00, 0x48, 0x89, 0xC0, 0x58, 0x48, 0x8D, 0xA4, 0x24, 0x80,
	                    0x00, 0x00, 0x00, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
};

struct SafeCall {
	using func_t = KYTY_MS_ABI uint8_t* (*)();

	void SetFunc(func_t func) { *reinterpret_cast<func_t*>(&code[0x22]) = func; }

	static uint64_t GetSize() { return 0x1000; }

	uint8_t code[0x90] = {
	    /*00*/ 0x48, 0x8d, 0x64, 0x24, 0x80,             // lea    rsp,[rsp-0x80]
	    /*05*/ 0x66, 0x90,                               // nop
	    /*07*/ 0x9c,                                     // pushfq
	    /*08*/ 0x51,                                     // push   rcx
	    /*09*/ 0x52,                                     // push   rdx
	    /*0a*/ 0x41, 0x50,                               // push   r8
	    /*0c*/ 0x41, 0x51,                               // push   r9
	    /*0e*/ 0x41, 0x52,                               // push   r10
	    /*10*/ 0x41, 0x53,                               // push   r11
	    /*12*/ 0x53,                                     // push   rbx
	    /*13*/ 0x57,                                     // push   rdi
	    /*14*/ 0x56,                                     // push   rsi
	    /*15*/ 0x48, 0x89, 0xe3,                         // mov    rbx,rsp
	    /*18*/ 0x48, 0x83, 0xe4, 0xf0,                   // and    rsp,0xfffffffffffffff0
	    /*1c*/ 0x48, 0x83, 0xec, 0x20,                   // sub    rsp,0x20
	    /*20*/ 0x48, 0xb9, 0x88, 0x77, 0x66, 0x55, 0x44,
	    0x33,        0x22, 0x11, // movabs rcx,0x1122334455667788
	    /*2a*/ 0xff, 0xd1,       // call   rcx
	    /*2c*/ 0x48, 0x89, 0xc1, // mov    rcx,rax
	    /*2f*/ 0x48, 0x89, 0xdc, // mov    rsp,rbx
	    /*32*/ 0x48, 0x89, 0xc8, // mov    rax,rcx
	    /*35*/ 0x5e,             // pop    rsi
	    /*36*/ 0x5f,             // pop    rdi
	    /*37*/ 0x5b,             // pop    rbx
	    /*38*/ 0x41, 0x5b,       // pop    r11
	    /*3a*/ 0x41, 0x5a,       // pop    r10
	    /*3c*/ 0x41, 0x59,       // pop    r9
	    /*3e*/ 0x41, 0x58,       // pop    r8
	    /*40*/ 0x5a,             // pop    rdx
	    /*41*/ 0x59,             // pop    rcx
	    /*42*/ 0x9d,             // popfq
	    /*43*/ 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00,
	    0x00,        // lea    rsp,[rsp+0x80]
	    /*4b*/ 0xc3, // ret
	};
};

#pragma pack()

} // namespace Loader::Jit

#endif /* EMULATOR_INCLUDE_EMULATOR_LOADER_JIT_H_ */
