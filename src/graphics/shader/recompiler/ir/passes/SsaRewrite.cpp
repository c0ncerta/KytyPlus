#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <bit>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct SccTag {
	auto operator<=>(const SccTag&) const = default;
};
struct ThreadBitScalarReg {
	ScalarReg reg {};
	auto      operator<=>(const ThreadBitScalarReg&) const = default;
};
struct ScalarMaskTag {
	ScalarReg reg {};
	auto      operator<=>(const ScalarMaskTag&) const = default;
};
struct ExecTag {
	auto operator<=>(const ExecTag&) const = default;
};
struct ExecLoTag {
	auto operator<=>(const ExecLoTag&) const = default;
};
struct ExecHiTag {
	auto operator<=>(const ExecHiTag&) const = default;
};
struct VccTag {
	auto operator<=>(const VccTag&) const = default;
};
struct VccLoTag {
	auto operator<=>(const VccLoTag&) const = default;
};
struct VccHiTag {
	auto operator<=>(const VccHiTag&) const = default;
};
struct M0Tag {
	auto operator<=>(const M0Tag&) const = default;
};
struct GotoVariable {
	uint32_t index                                  = 0;
	auto     operator<=>(const GotoVariable&) const = default;
};
struct BankSlotTag {
	uint32_t slot                                  = 0;
	auto     operator<=>(const BankSlotTag&) const = default;
};

using Variable =
    std::variant<ScalarReg, ThreadBitScalarReg, ScalarMaskTag, VectorReg, GotoVariable, BankSlotTag,
                 SccTag, ExecTag, ExecLoTag, ExecHiTag, VccTag, VccLoTag, VccHiTag, M0Tag>;
using ValueMap = std::unordered_map<Block*, Value>;

struct DefTable {
	const Value& Get(Block* block, ScalarReg reg) {
		if (RegIndex(reg) >= NumScalarRegs) {
			EXIT("SSA scalar read index is out of range: %u", RegIndex(reg));
		}
		return block->ssa_sreg_values[RegIndex(reg)];
	}
	void Set(Block* block, ScalarReg reg, Value value) {
		if (RegIndex(reg) >= NumScalarRegs) {
			EXIT("SSA scalar write index is out of range: %u", RegIndex(reg));
		}
		block->ssa_sreg_values[RegIndex(reg)] = value;
	}
	const Value& Get(Block* block, ThreadBitScalarReg value) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		return block->ssa_thread_bit_sreg_values[RegIndex(value.reg)];
	}
	void Set(Block* block, ThreadBitScalarReg value, Value definition) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		block->ssa_thread_bit_sreg_values[RegIndex(value.reg)] = definition;
	}
	const Value& Get(Block* block, ScalarMaskTag value) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		return block->ssa_sreg_mask_tags[RegIndex(value.reg)];
	}
	void Set(Block* block, ScalarMaskTag value, Value definition) {
		EXIT_IF(RegIndex(value.reg) >= NumScalarRegs);
		block->ssa_sreg_mask_tags[RegIndex(value.reg)] = definition;
	}

	const Value& Get(Block* block, VectorReg reg) {
		EXIT_IF(RegIndex(reg) >= NumVectorRegs);
		return block->ssa_vreg_values[RegIndex(reg)];
	}
	void Set(Block* block, VectorReg reg, Value value) {
		EXIT_IF(RegIndex(reg) >= NumVectorRegs);
		block->ssa_vreg_values[RegIndex(reg)] = value;
	}
	const Value& Get(Block* block, GotoVariable value) {
		return goto_variables[value.index][block];
	}
	void Set(Block* block, GotoVariable value, Value definition) {
		goto_variables[value.index][block] = definition;
	}
	const Value& Get(Block* block, BankSlotTag value) { return bank_slots[value.slot][block]; }
	void         Set(Block* block, BankSlotTag value, Value definition) {
		bank_slots[value.slot][block] = definition;
	}

	const Value& Get(Block* block, SccTag) { return scc[block]; }
	void         Set(Block* block, SccTag, Value value) { scc[block] = value; }
	const Value& Get(Block* block, ExecTag) { return exec[block]; }
	void         Set(Block* block, ExecTag, Value value) { exec[block] = value; }
	const Value& Get(Block* block, ExecLoTag) { return exec_lo[block]; }
	void         Set(Block* block, ExecLoTag, Value value) { exec_lo[block] = value; }
	const Value& Get(Block* block, ExecHiTag) { return exec_hi[block]; }
	void         Set(Block* block, ExecHiTag, Value value) { exec_hi[block] = value; }
	const Value& Get(Block* block, VccTag) { return vcc[block]; }
	void         Set(Block* block, VccTag, Value value) { vcc[block] = value; }
	const Value& Get(Block* block, VccLoTag) { return vcc_lo[block]; }
	void         Set(Block* block, VccLoTag, Value value) { vcc_lo[block] = value; }
	const Value& Get(Block* block, VccHiTag) { return vcc_hi[block]; }
	void         Set(Block* block, VccHiTag, Value value) { vcc_hi[block] = value; }
	const Value& Get(Block* block, M0Tag) { return m0[block]; }
	void         Set(Block* block, M0Tag, Value value) { m0[block] = value; }

	ValueMap                               scc;
	ValueMap                               exec;
	ValueMap                               exec_lo;
	ValueMap                               exec_hi;
	ValueMap                               vcc;
	ValueMap                               vcc_lo;
	ValueMap                               vcc_hi;
	ValueMap                               m0;
	std::unordered_map<uint32_t, ValueMap> goto_variables;
	std::unordered_map<uint32_t, ValueMap> bank_slots;
};

Value InitialValue(ScalarReg) {
	return Value(0u);
}
Value InitialValue(ThreadBitScalarReg) {
	return Value(false);
}
Value InitialValue(ScalarMaskTag) {
	return Value(false);
}
Value InitialValue(VectorReg) {
	return Value(0u);
}
Value InitialValue(GotoVariable) {
	return Value(false);
}
Value InitialValue(BankSlotTag) {
	return Value(0u);
}
Value InitialValue(SccTag) {
	return Value(false);
}
Value InitialValue(ExecTag) {
	return Value(false);
}
Value InitialValue(ExecLoTag) {
	return Value(0u);
}
Value InitialValue(ExecHiTag) {
	return Value(0u);
}
Value InitialValue(VccTag) {
	return Value(false);
}
Value InitialValue(VccLoTag) {
	return Value(0u);
}
Value InitialValue(VccHiTag) {
	return Value(0u);
}
Value InitialValue(M0Tag) {
	return Value(0u);
}

enum class ReadStep { Start, SetValue, PushPhiArgument };

struct ReadState {
	Block*   block = nullptr;
	Value    result;
	Inst*    phi  = nullptr;
	size_t   pred = 0;
	ReadStep step = ReadStep::Start;
};

class Pass {
public:
	template <typename T>
	void Write(T variable, Block* block, Value value) {
		definitions.Set(block, variable, value);
	}

	template <typename T>
	Value Read(T variable, Block* root) {
		stack.assign({{}, {.block = root}});
		const auto prepare_phi = [&]() {
			auto&      state        = stack.back();
			const auto predecessors = state.block->ImmPredecessors();
			if (state.pred == predecessors.size()) {
				const auto result = TryRemoveTrivialPhi(*state.phi, InitialValue(variable));
				const auto block  = state.block;
				stack.pop_back();
				stack.back().result = result;
				Write(variable, block, result);
				return;
			}
			state.step = ReadStep::PushPhiArgument;
			stack.push_back({.block = predecessors[state.pred]});
		};

		do {
			auto& state = stack.back();
			auto* block = state.block;
			switch (state.step) {
				case ReadStep::Start: {
					if (const auto& def = definitions.Get(block, variable); !def.IsEmpty()) {
						state.result = def;
					} else if (!sealed_blocks.contains(block)) {
						auto& phi = *block->PrependNewInst(block->begin(), ValueOpcode::Phi);
						phi.SetFlags(InitialValue(variable).GetType());
						incomplete_phis[block][Variable(variable)] = &phi;
						state.result                               = Value(&phi);
					} else if (const auto predecessors = block->ImmPredecessors();
					           predecessors.size() == 1) {
						state.step = ReadStep::SetValue;
						stack.push_back({.block = predecessors.front()});
						break;
					} else {
						auto& phi = *block->PrependNewInst(block->begin(), ValueOpcode::Phi);
						phi.SetFlags(InitialValue(variable).GetType());
						Write(variable, block, Value(&phi));
						state.phi = &phi;
						prepare_phi();
						break;
					}
					[[fallthrough]];
				}
				case ReadStep::SetValue: {
					const auto result = state.result;
					Write(variable, block, result);
					stack.pop_back();
					stack.back().result = result;
					break;
				}
				case ReadStep::PushPhiArgument: {
					const auto predecessors = block->ImmPredecessors();
					state.phi->AddPhiOperand(predecessors[state.pred], state.result);
					state.pred++;
					prepare_phi();
					break;
				}
			}
		} while (stack.size() > 1);
		return stack.back().result;
	}

	void Seal(Block* block, bool mark_block = true) {
		if (const auto found = incomplete_phis.find(block); found != incomplete_phis.end()) {
			for (auto& [variable, phi]: found->second) {
				std::visit([&](auto value) { AddPhiOperands(value, *phi, block); }, variable);
			}
		}
		sealed_blocks.insert(block);
		if (mark_block) {
			block->SsaSeal();
		}
	}

private:
	template <typename T>
	Value AddPhiOperands(T variable, Inst& phi, Block* block) {
		for (auto* predecessor: block->ImmPredecessors()) {
			phi.AddPhiOperand(predecessor, Read(variable, predecessor));
		}
		return TryRemoveTrivialPhi(phi, InitialValue(variable));
	}

	Value TryRemoveTrivialPhi(Inst& phi, Value initial_value) {
		Value same;
		for (size_t index = 0; index < phi.NumArgs(); index++) {
			const auto operand = phi.Arg(index).Resolve();
			if (operand == same.Resolve() || operand == Value(&phi)) {
				continue;
			}
			if (!same.IsEmpty()) {
				return Value(&phi);
			}
			same = operand;
		}
		if (same.IsEmpty()) {
			same = initial_value;
		}
		const auto users = phi.Uses();
		phi.ReplaceUsesWith(same);
		for (const auto& use: users) {
			if (use.user->GetOpcode() == ValueOpcode::Phi) {
				TryRemoveTrivialPhi(*use.user, initial_value);
			}
		}
		return same;
	}

	std::unordered_map<Block*, std::map<Variable, Inst*>> incomplete_phis;
	std::unordered_set<const Block*>                      sealed_blocks;
	DefTable                                              definitions;
	std::vector<ReadState>                               stack;
};

void VisitInstruction(Pass& pass, Block* block, Inst& inst) {
	switch (inst.GetOpcode()) {
		case ValueOpcode::SetScalarRegister:
			pass.Write(inst.Arg(0).ScalarRegister(), block, inst.Arg(1));
			break;
		case ValueOpcode::SetThreadBitScalarRegister:
			pass.Write(ThreadBitScalarReg {inst.Arg(0).ScalarRegister()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetScalarMaskTag:
			pass.Write(ScalarMaskTag {inst.Arg(0).ScalarRegister()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetVectorRegister:
			pass.Write(inst.Arg(0).VectorRegister(), block, inst.Arg(1));
			break;
		case ValueOpcode::SetGotoVariable:
			pass.Write(GotoVariable {inst.Arg(0).U32()}, block, inst.Arg(1));
			break;
		case ValueOpcode::SetScc: pass.Write(SccTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetExec: pass.Write(ExecTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetExecLo: pass.Write(ExecLoTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetExecHi: pass.Write(ExecHiTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetVcc: pass.Write(VccTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetVccLo: pass.Write(VccLoTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetVccHi: pass.Write(VccHiTag {}, block, inst.Arg(0)); break;
		case ValueOpcode::SetM0: pass.Write(M0Tag {}, block, inst.Arg(0)); break;
		case ValueOpcode::GetScalarRegister:
			inst.ReplaceUsesWith(pass.Read(inst.Arg(0).ScalarRegister(), block));
			break;
		case ValueOpcode::GetThreadBitScalarRegister:
			inst.ReplaceUsesWith(
			    pass.Read(ThreadBitScalarReg {inst.Arg(0).ScalarRegister()}, block));
			break;
		case ValueOpcode::GetScalarMaskTag:
			inst.ReplaceUsesWith(pass.Read(ScalarMaskTag {inst.Arg(0).ScalarRegister()}, block));
			break;
		case ValueOpcode::GetVectorRegister:
			inst.ReplaceUsesWith(pass.Read(inst.Arg(0).VectorRegister(), block));
			break;
		case ValueOpcode::GetGotoVariable:
			inst.ReplaceUsesWith(pass.Read(GotoVariable {inst.Arg(0).U32()}, block));
			break;
		case ValueOpcode::GetScc: inst.ReplaceUsesWith(pass.Read(SccTag {}, block)); break;
		case ValueOpcode::GetExec: inst.ReplaceUsesWith(pass.Read(ExecTag {}, block)); break;
		case ValueOpcode::GetExecLo: inst.ReplaceUsesWith(pass.Read(ExecLoTag {}, block)); break;
		case ValueOpcode::GetExecHi: inst.ReplaceUsesWith(pass.Read(ExecHiTag {}, block)); break;
		case ValueOpcode::GetVcc: inst.ReplaceUsesWith(pass.Read(VccTag {}, block)); break;
		case ValueOpcode::GetVccLo: inst.ReplaceUsesWith(pass.Read(VccLoTag {}, block)); break;
		case ValueOpcode::GetVccHi: inst.ReplaceUsesWith(pass.Read(VccHiTag {}, block)); break;
		case ValueOpcode::GetM0: inst.ReplaceUsesWith(pass.Read(M0Tag {}, block)); break;
		default: break;
	}
}

} // namespace

void RewriteToSsa(const BlockList& blocks) {
	Pass pass;
	for (auto* block: blocks) {
		for (auto& inst: *block) {
			VisitInstruction(pass, block, inst);
		}
	}
	for (auto* block: blocks) {
		pass.Seal(block);
	}
}

namespace {

constexpr uint64_t kVectorBankMovRelFlag = 1u;

struct U32Range {
	uint32_t min = 0u;
	uint32_t max = UINT32_MAX;

	[[nodiscard]] static constexpr U32Range Full() { return {}; }
	[[nodiscard]] static constexpr U32Range Empty() { return {UINT32_MAX, 0u}; }
	[[nodiscard]] constexpr bool            IsEmpty() const { return min > max; }
	[[nodiscard]] constexpr bool            Contains(uint32_t value) const {
		return value >= min && value <= max;
	}
	[[nodiscard]] constexpr U32Range Join(U32Range other) const {
		if (IsEmpty()) return other;
		if (other.IsEmpty()) return *this;
		return {std::min(min, other.min), std::max(max, other.max)};
	}
};

uint32_t MaskUpTo(uint32_t max_value) {
	if (max_value == 0u) return 0u;
	const auto width = 32u - static_cast<uint32_t>(std::countl_zero(max_value));
	return width >= 32u ? UINT32_MAX : ((uint32_t {1} << width) - 1u);
}

struct CfgInfo {
	std::unordered_map<const Block*, size_t> indices;
	std::vector<std::vector<bool>>           dominators;
	std::vector<std::vector<bool>>           reachable;

	explicit CfgInfo(const BlockList& blocks) {
		const size_t n = blocks.size();
		for (size_t i = 0; i < n; ++i) {
			indices.emplace(blocks[i], i);
		}
		dominators.assign(n, std::vector<bool>(n, true));
		dominators[0].assign(n, false);
		dominators[0][0] = true;
		bool changed     = true;
		while (changed) {
			changed = false;
			for (size_t i = 1; i < n; ++i) {
				std::vector<bool> next(n, true);
				for (const auto* pred: blocks[i]->ImmPredecessors()) {
					const auto pi = indices.at(pred);
					for (size_t k = 0; k < n; ++k) {
						next[k] = next[k] && dominators[pi][k];
					}
				}
				next[i] = true;
				if (next != dominators[i]) {
					dominators[i] = std::move(next);
					changed       = true;
				}
			}
		}
		reachable.assign(n, std::vector<bool>(n, false));
		std::vector<size_t> pending;
		for (size_t src = 0; src < n; ++src) {
			pending.clear();
			for (const auto* succ: blocks[src]->ImmSuccessors()) {
				pending.push_back(indices.at(succ));
			}
			while (!pending.empty()) {
				const size_t dst = pending.back();
				pending.pop_back();
				if (reachable[src][dst]) continue;
				reachable[src][dst] = true;
				for (const auto* succ: blocks[dst]->ImmSuccessors()) {
					pending.push_back(indices.at(succ));
				}
			}
		}
	}

	bool Dominates(const Block* def, const Block* use) const {
		return dominators[indices.at(use)][indices.at(def)];
	}
	bool StrictlyDominates(const Block* def, size_t def_pos, const Block* use,
	                       size_t use_pos) const {
		return def == use ? def_pos < use_pos : Dominates(def, use);
	}
	bool CanReachAfter(const Block* from, size_t from_pos, const Block* to,
	                   size_t to_pos) const {
		return (from == to && from_pos < to_pos) || reachable[indices.at(from)][indices.at(to)];
	}
};

struct BankOp {
	const Block* block      = nullptr;
	size_t       pos        = 0;
	Inst*        inst       = nullptr;
	bool         is_store   = false;
	bool         is_movrel  = false;
	bool         dyn_index  = false;
	uint32_t     const_slot = UINT32_MAX;
	U32Range     range;
};

struct GuardFact {
	Value variable;
	Value limit;
	bool  inclusive = false;
};

void CollectConditionFacts(Value cond, bool positive, std::vector<GuardFact>& facts,
                           uint32_t depth = 0) {
	if (depth >= 16u || cond.IsEmpty()) return;
	cond             = cond.Resolve();
	const auto* inst = cond.TryInstruction();
	if (inst == nullptr) return;
	switch (inst->GetOpcode()) {
		case ValueOpcode::ConditionRef:
			CollectConditionFacts(inst->Arg(0), positive, facts, depth + 1u);
			return;
		case ValueOpcode::LogicalNot:
			CollectConditionFacts(inst->Arg(0), !positive, facts, depth + 1u);
			return;
		case ValueOpcode::LogicalAnd:
			if (positive) {
				CollectConditionFacts(inst->Arg(0), true, facts, depth + 1u);
				CollectConditionFacts(inst->Arg(1), true, facts, depth + 1u);
			}
			return;
		case ValueOpcode::LogicalOr:
			if (!positive) {
				CollectConditionFacts(inst->Arg(0), false, facts, depth + 1u);
				CollectConditionFacts(inst->Arg(1), false, facts, depth + 1u);
			}
			return;
		case ValueOpcode::ULessThan32:
			facts.push_back(positive ? GuardFact {inst->Arg(0).Resolve(), inst->Arg(1).Resolve(), false}
			                         : GuardFact {inst->Arg(1).Resolve(), inst->Arg(0).Resolve(), true});
			return;
		case ValueOpcode::ULessThanEqual32:
			if (positive) {
				facts.push_back({inst->Arg(0).Resolve(), inst->Arg(1).Resolve(), true});
			} else {
				facts.push_back({inst->Arg(1).Resolve(), inst->Arg(0).Resolve(), false});
			}
			return;
		case ValueOpcode::UGreaterThan32:
			if (positive) {
				facts.push_back({inst->Arg(1).Resolve(), inst->Arg(0).Resolve(), false});
			} else {
				facts.push_back({inst->Arg(0).Resolve(), inst->Arg(1).Resolve(), true});
			}
			return;
		case ValueOpcode::UGreaterThanEqual32:
			if (positive) {
				facts.push_back({inst->Arg(1).Resolve(), inst->Arg(0).Resolve(), true});
			} else {
				facts.push_back({inst->Arg(0).Resolve(), inst->Arg(1).Resolve(), false});
			}
			return;
		default: return;
	}
}

void CollectGuardsForUse(const BlockList& blocks, const CfgInfo& cfg, const Block* at_block,
                         Value extra_cond, std::vector<GuardFact>& out_facts) {
	if (!extra_cond.IsEmpty()) {
		CollectConditionFacts(extra_cond, true, out_facts);
	}
	for (const auto* succ: blocks) {
		if (!cfg.Dominates(succ, at_block) || succ->ImmPredecessors().size() != 1u) {
			continue;
		}
		const auto* pred = succ->ImmPredecessors().front();
		if (pred->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    pred->terminator.true_block == pred->terminator.false_block) {
			continue;
		}
		if (pred->terminator.true_block == succ) {
			CollectConditionFacts(pred->condition, true, out_facts);
		} else if (pred->terminator.false_block == succ) {
			CollectConditionFacts(pred->condition, false, out_facts);
		}
	}
}

class BankAliasAnalyzer {
public:
	BankAliasAnalyzer(const Program& program, std::vector<BankOp>& ops)
	    : m_program(program), m_cfg(program.blocks), m_ops(ops) {
		for (size_t i = 0; i < m_ops.size(); ++i) {
			if (m_ops[i].is_store && m_ops[i].dyn_index) {
				m_dyn_stores.push_back(i);
			}
		}
	}

	void Run() {
		bool changed = true;
		for (size_t iter = 0; changed && iter < 8u; ++iter) {
			changed = false;
			for (const size_t idx: m_dyn_stores) {
				auto&      op      = m_ops[idx];
				const auto updated = EvalIndex(op.inst->Arg(0), op.block, op.inst->Arg(2));
				if (updated.min > op.range.min || updated.max < op.range.max) {
					op.range.min = std::max(op.range.min, updated.min);
					op.range.max = std::min(op.range.max, updated.max);
					changed      = true;
				}
			}
		}
		for (auto& op: m_ops) {
			if (!op.is_movrel) continue;
			if (!op.dyn_index) {
				op.range = {op.const_slot, op.const_slot};
			} else if (!op.is_store) {
				op.range = EvalIndex(op.inst->Arg(0), op.block, {});
			}
		}
	}

private:
	U32Range EvalIndex(Value index_val, const Block* block, Value extra_guard) {
		std::vector<GuardFact> guards;
		CollectGuardsForUse(m_program.blocks, m_cfg, block, extra_guard, guards);
		std::unordered_set<const Inst*> visiting;
		return EvalValue(index_val, block, guards, nullptr, visiting);
	}

	U32Range EvalValue(Value value, const Block* at_block, const std::vector<GuardFact>& guards,
	                   const std::pair<const Inst*, U32Range>* override_load,
	                   std::unordered_set<const Inst*>& visiting, uint32_t depth = 0) {
		if (depth > 32u || value.IsEmpty()) return U32Range::Full();
		value = value.Resolve();
		if (value.IsImmediate()) {
			if (value.GetType() != Type::U32) return U32Range::Full();
			const uint32_t c = value.U32();
			return {c, c};
		}
		if (value.GetType() != Type::U32) return U32Range::Full();
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return U32Range::Full();

		if (override_load != nullptr && inst == override_load->first) {
			return override_load->second;
		}

		U32Range result = U32Range::Full();
		if (inst->GetOpcode() == ValueOpcode::LoadVectorBankU32) {
			const auto slot_val = inst->Arg(0).Resolve();
			if (slot_val.IsImmediate() && slot_val.GetType() == Type::U32) {
				result = ResolveLoadRange(inst, slot_val.U32(), override_load);
			}
		} else if (!visiting.contains(inst)) {
			visiting.insert(inst);
			result = EvalInst(*inst, at_block, guards, override_load, visiting, depth);
			visiting.erase(inst);
		}

		for (const auto& g: guards) {
			if (g.variable.Resolve() != value) continue;
			const auto lim = EvalValue(g.limit, at_block, guards, override_load, visiting, depth + 1u);
			if (lim.IsEmpty()) return U32Range::Empty();
			if (g.inclusive) {
				result.max = std::min(result.max, lim.max);
			} else if (lim.max == 0u) {
				return U32Range::Empty();
			} else {
				result.max = std::min(result.max, lim.max - 1u);
			}
		}
		return result;
	}

	U32Range EvalInst(const Inst& inst, const Block* at_block, const std::vector<GuardFact>& guards,
	                  const std::pair<const Inst*, U32Range>* override_load,
	                  std::unordered_set<const Inst*>& visiting, uint32_t depth) {
		const auto eval = [&](Value arg, const std::vector<GuardFact>& g) {
			return EvalValue(arg, at_block, g, override_load, visiting, depth + 1u);
		};
		switch (inst.GetOpcode()) {
			case ValueOpcode::BitwiseAnd32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				return {0u, std::min(a.max, b.max)};
			}
			case ValueOpcode::BitwiseOr32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				if (a.min == a.max && b.min == b.max) {
					const uint32_t v = a.min | b.min;
					return {v, v};
				}
				return {0u, MaskUpTo(a.max) | MaskUpTo(b.max)};
			}
			case ValueOpcode::ShiftRightLogical32: {
				const auto sh = inst.Arg(1).Resolve();
				if (!sh.IsImmediate() || sh.GetType() != Type::U32) return U32Range::Full();
				const auto a = eval(inst.Arg(0), guards);
				if (a.IsEmpty()) return U32Range::Empty();
				if (sh.U32() >= 32u) return {0u, 0u};
				return {a.min >> sh.U32(), a.max >> sh.U32()};
			}
			case ValueOpcode::ShiftLeftLogical32: {
				const auto sh = inst.Arg(1).Resolve();
				if (!sh.IsImmediate() || sh.GetType() != Type::U32 || sh.U32() >= 32u) {
					return U32Range::Full();
				}
				const auto a = eval(inst.Arg(0), guards);
				if (a.IsEmpty()) return U32Range::Empty();
				if (a.max > (UINT32_MAX >> sh.U32())) return U32Range::Full();
				return {a.min << sh.U32(), a.max << sh.U32()};
			}
			case ValueOpcode::IAdd32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				if (a.max > UINT32_MAX - b.max) return U32Range::Full();
				return {a.min + b.min, a.max + b.max};
			}
			case ValueOpcode::ISub32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				if (a.min < b.max) return U32Range::Full();
				return {a.min - b.max, a.max - b.min};
			}
			case ValueOpcode::UMin32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				return {std::min(a.min, b.min), std::min(a.max, b.max)};
			}
			case ValueOpcode::UMax32: {
				const auto a = eval(inst.Arg(0), guards);
				const auto b = eval(inst.Arg(1), guards);
				if (a.IsEmpty() || b.IsEmpty()) return U32Range::Empty();
				return {std::max(a.min, b.min), std::max(a.max, b.max)};
			}
			case ValueOpcode::SelectU32: {
				const auto cond = inst.Arg(0).Resolve();
				if (cond.IsImmediate() && cond.GetType() == Type::U1) {
					return eval(cond.U1() ? inst.Arg(1) : inst.Arg(2), guards);
				}
				auto t_guards = guards;
				CollectConditionFacts(cond, true, t_guards);
				auto f_guards = guards;
				CollectConditionFacts(cond, false, f_guards);
				return eval(inst.Arg(1), t_guards).Join(eval(inst.Arg(2), f_guards));
			}
			case ValueOpcode::Phi: {
				auto joined = U32Range::Empty();
				for (size_t i = 0; i < inst.NumArgs(); ++i) {
					const auto* src_block = inst.PhiBlock(i);
					std::vector<GuardFact> arm_guards;
					CollectGuardsForUse(m_program.blocks, m_cfg, src_block, {}, arm_guards);
					joined = joined.Join(EvalValue(inst.Arg(i), src_block, arm_guards, override_load,
					                               visiting, depth + 1u));
					if (joined.max == UINT32_MAX) return U32Range::Full();
				}
				return joined;
			}
			default: return U32Range::Full();
		}
	}

	U32Range ResolveLoadRange(const Inst* load_inst, uint32_t slot,
	                          const std::pair<const Inst*, U32Range>* override_load) {
		if (!m_active_slots.insert(slot).second) {
			return U32Range::Full();
		}
		const size_t load_op_idx = FindOpIndex(load_inst);
		const auto*  load_block  = m_ops[load_op_idx].block;
		const size_t load_pos    = m_ops[load_op_idx].pos;

		std::vector<size_t> pending_dyn;
		for (const size_t ds_idx: m_dyn_stores) {
			const auto& ds = m_ops[ds_idx];
			if (ds.range.Contains(slot) &&
			    m_cfg.CanReachAfter(ds.block, ds.pos, load_block, load_pos)) {
				pending_dyn.push_back(ds_idx);
			}
		}

		U32Range result;
		if (pending_dyn.empty()) {
			result = ResolveSlotBackward(slot, load_block, load_pos, {}, override_load);
		} else if (override_load == nullptr &&
		           std::ranges::all_of(pending_dyn, [&](size_t ds_idx) {
			           const auto& ds = m_ops[ds_idx];
			           return m_cfg.StrictlyDominates(load_block, load_pos, ds.block, ds.pos);
		           })) {
			std::unordered_set<const Inst*> skipped;
			for (const size_t ds_idx: pending_dyn) skipped.insert(m_ops[ds_idx].inst);
			const auto pre_range = ResolveSlotBackward(slot, load_block, load_pos, skipped, nullptr);
			if (pre_range.max < UINT32_MAX) {
				const std::pair<const Inst*, U32Range> assumed {load_inst, pre_range};
				bool                                   disjoint = true;
				for (const size_t ds_idx: pending_dyn) {
					const auto& ds = m_ops[ds_idx];
					std::vector<GuardFact> guards;
					CollectGuardsForUse(m_program.blocks, m_cfg, ds.block, ds.inst->Arg(2), guards);
					std::unordered_set<const Inst*> visiting;
					const auto dr = EvalValue(ds.inst->Arg(0), ds.block, guards, &assumed, visiting);
					if (dr.Contains(slot)) {
						disjoint = false;
						break;
					}
				}
				if (disjoint) {
					result = pre_range;
				}
			}
		}
		m_active_slots.erase(slot);
		return result;
	}

	U32Range ResolveSlotBackward(uint32_t slot, const Block* load_block, size_t before_pos,
	                             const std::unordered_set<const Inst*>&  skip_dyn,
	                             const std::pair<const Inst*, U32Range>* override_load) {
		std::unordered_set<const Block*> visited_full;
		auto scan = [&](auto&& self, const Block* block, size_t end_pos) -> U32Range {
			const auto it = m_block_ops.find(block);
			if (it != m_block_ops.end()) {
				for (size_t k = it->second.size(); k-- > 0;) {
					const auto& op = m_ops[it->second[k]];
					if (op.pos >= end_pos || !op.is_store) continue;
					if (op.dyn_index) {
						if (!skip_dyn.contains(op.inst) && op.range.Contains(slot)) {
							return U32Range::Full();
						}
						continue;
					}
					if (op.const_slot != slot) continue;
					const auto cond = op.inst->Arg(2).Resolve();
					if (cond.IsImmediate() && cond.GetType() == Type::U1) {
						if (!cond.U1()) continue;
						std::vector<GuardFact> guards;
						CollectGuardsForUse(m_program.blocks, m_cfg, block, {}, guards);
						std::unordered_set<const Inst*> visiting;
						return EvalValue(op.inst->Arg(1), block, guards, override_load, visiting);
					}
					std::vector<GuardFact> guards;
					CollectGuardsForUse(m_program.blocks, m_cfg, block, cond, guards);
					std::unordered_set<const Inst*> visiting;
					const auto write_r =
					    EvalValue(op.inst->Arg(1), block, guards, override_load, visiting);
					if (write_r.max == UINT32_MAX) return U32Range::Full();
					return write_r.Join(self(self, block, op.pos));
				}
			}
			if (block->ImmPredecessors().empty()) {
				return {0u, 0u};
			}
			auto joined = U32Range::Empty();
			for (const auto* pred: block->ImmPredecessors()) {
				if (!visited_full.insert(pred).second) continue;
				joined = joined.Join(self(self, pred, SIZE_MAX));
				if (joined.max == UINT32_MAX) return U32Range::Full();
			}
			return joined;
		};
		EnsureBlockOps();
		return scan(scan, load_block, before_pos);
	}

	size_t FindOpIndex(const Inst* inst) const {
		for (size_t i = 0; i < m_ops.size(); ++i) {
			if (m_ops[i].inst == inst) return i;
		}
		EXIT("VectorBank operation missing from index");
	}

	void EnsureBlockOps() {
		if (!m_block_ops.empty() || m_ops.empty()) return;
		for (size_t i = 0; i < m_ops.size(); ++i) {
			m_block_ops[m_ops[i].block].push_back(i);
		}
	}

	const Program&                                      m_program;
	CfgInfo                                             m_cfg;
	std::vector<BankOp>&                                m_ops;
	std::vector<size_t>                                 m_dyn_stores;
	std::unordered_map<const Block*, std::vector<size_t>> m_block_ops;
	std::unordered_set<uint32_t>                        m_active_slots;
};

} // namespace

void PromoteVectorBankToSsa(Program& program) {
	if (program.vector_bank_dwords == 0u || program.blocks.empty()) {
		return;
	}
	std::vector<BankOp> ops;
	for (const auto* block: program.blocks) {
		size_t pos = 0;
		for (const auto& inst: *block) {
			const auto opcode = inst.GetOpcode();
			if (opcode == ValueOpcode::LoadVectorBankU32 ||
			    opcode == ValueOpcode::StoreVectorBankU32) {
				const auto     slot = inst.Arg(0).Resolve();
				const bool     imm  = slot.IsImmediate() && slot.GetType() == Type::U32;
				const uint32_t idx  = imm ? slot.U32() : UINT32_MAX;
				const bool     movrel =
				    (inst.Flags<uint64_t>() & kVectorBankMovRelFlag) != 0u || !imm;
				ops.push_back({block, pos, const_cast<Inst*>(&inst),
				               opcode == ValueOpcode::StoreVectorBankU32, movrel, !imm, idx, {}});
			}
			++pos;
		}
	}
	if (ops.empty()) {
		return;
	}

	BankAliasAnalyzer(program, ops).Run();
	std::vector<bool> aliased(program.vector_bank_dwords, false);
	for (const auto& op: ops) {
		if (!op.is_movrel || op.range.IsEmpty()) continue;
		const uint32_t lo = std::min(op.range.min, program.vector_bank_dwords);
		const uint32_t hi = std::min(op.range.max, program.vector_bank_dwords - 1u);
		for (uint32_t s = lo; s <= hi; ++s) {
			aliased[s] = true;
		}
	}
	if (std::ranges::all_of(aliased, [](bool v) { return v; })) {
		return;
	}

	Pass pass;
	for (auto* block: program.blocks) {
		auto& insts = block->Instructions();
		for (auto it = insts.begin(); it != insts.end();) {
			auto&      inst   = *it;
			const auto opcode = inst.GetOpcode();
			if (opcode == ValueOpcode::StoreVectorBankU32) {
				const auto slot = inst.Arg(0).Resolve();
				if (slot.IsImmediate() && slot.GetType() == Type::U32 &&
				    slot.U32() < program.vector_bank_dwords && !aliased[slot.U32()]) {
					const BankSlotTag tag {slot.U32()};
					const auto        cond = inst.Arg(2).Resolve();
					const auto        val  = inst.Arg(1).Resolve();
					if (cond.IsImmediate() && cond.GetType() == Type::U1) {
						if (cond.U1()) {
							pass.Write(tag, block, val);
						}
					} else {
						const auto prev = pass.Read(tag, block);
						auto&      sel =
						    *block->PrependNewInst(it, ValueOpcode::SelectU32, {cond, val, prev});
						pass.Write(tag, block, Value(&sel));
					}
					inst.Invalidate();
					it = insts.erase(it);
					continue;
				}
			} else if (opcode == ValueOpcode::LoadVectorBankU32) {
				const auto slot = inst.Arg(0).Resolve();
				if (slot.IsImmediate() && slot.GetType() == Type::U32 &&
				    slot.U32() < program.vector_bank_dwords && !aliased[slot.U32()]) {
					inst.ReplaceUsesWith(pass.Read(BankSlotTag {slot.U32()}, block));
				}
			}
			++it;
		}
	}
	for (auto* block: program.blocks) {
		pass.Seal(block, false);
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
