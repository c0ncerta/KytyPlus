#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

void RewriteToSsa(const BlockList& blocks);
void PromoteVectorBankToSsa(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
