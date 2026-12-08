// =============================================================================
// jit/x86_64/x86_64_lower.cpp — SysV x86_64 Per-Instruction IR Lowering
// =============================================================================
//
// Lowers individual flat-IR instructions into SysV AMD64 machine code inside
// `EmitCtx`:
//   - Condition-code mapping (`ToX86Cc`, `SwapX86Cc`, `InvertX86Cc`).
//   - Two-address non-aliasing 64-bit / 32-bit ALU and folded-immediate lowering.
//   - Hazard-free variable (`CL`) and immediate shift lowering.
//   - Exact RISC-V signed/unsigned 64-bit and 32-bit `DIV`/`REM` lowering
//     guarding `#DE` (`b == 0` and `INT_MIN / -1`) plus `MUL_H`/`MUL_HU`/`MUL_HSU`.
//   - Fail-safe `LiveFlags` (`EFLAGS`) reuse across `SET_COND` -> flag-preserving
//     moves/stores -> `BRANCH_COND(EQ/NE, dst, 0)`.
//   - Inline SoftTLB loads/stores, forced 5-byte `0xE9 rel32` direct exits,
//     2048-entry `JumpCache` indirect exits, trap exits, C-ABI helpers, and `mfence`.
// =============================================================================

#include "jit/x86_64/x86_64_emitter.hpp"

#include <cstddef>
#include <cstdint>

namespace prism::x86_64_detail {
namespace {

using namespace asmjit;

x86::CondCode ToX86Cc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return x86::CondCode::kE;
    case CondCode::NE:
      return x86::CondCode::kNE;
    case CondCode::LT:
      return x86::CondCode::kL;
    case CondCode::LT_U:
      return x86::CondCode::kB;
    case CondCode::GE:
      return x86::CondCode::kGE;
    case CondCode::GE_U:
      return x86::CondCode::kAE;
  }

  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "X86_64Backend: invalid IR CondCode");
  }
  return x86::CondCode::kE;
}

// Returns the x86_64 condition for `(src2 <op> src1)` when the constant operand
// was in `src1` and we emit `cmp src2, imm32` (`c < a` becomes `a > c`, etc.).
x86::CondCode SwapX86Cc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return x86::CondCode::kE;
    case CondCode::NE:
      return x86::CondCode::kNE;
    case CondCode::LT:
      return x86::CondCode::kG;
    case CondCode::LT_U:
      return x86::CondCode::kA;
    case CondCode::GE:
      return x86::CondCode::kLE;
    case CondCode::GE_U:
      return x86::CondCode::kBE;
  }

  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "X86_64Backend: invalid IR CondCode");
  }
  return x86::CondCode::kE;
}

// Returns the logical inverse of an x86_64 condition code (used when
// `BRANCH_COND` tests `EQ 0` against live EFLAGS from a preceding `SET_COND`).
x86::CondCode InvertX86Cc(x86::CondCode cc) noexcept {
  return x86::negateCond(cc);
}

// Explicit opt-in whitelist of IR opcodes whose x86_64 lowering is guaranteed
// NEVER to modify EFLAGS. Every other opcode (including any future `IrOp`)
// clears `ctx.live_flags` automatically. Note that `CONST_I64` is deliberately
// omitted so non-elided `CONST_I64(0)` can emit 2-byte `xor r32, r32`; elided
// constants emit zero instructions and are bypassed before invalidation.
constexpr bool IrOpPreservesX86_64Flags(IrOp op) noexcept {
  switch (op) {
    case IrOp::MOV:
    case IrOp::READ_GPR:
    case IrOp::WRITE_GPR:
    case IrOp::READ_FPR:
    case IrOp::WRITE_FPR:
    case IrOp::READ_PC_PAGE_BASE:
    case IrOp::SEXT8:
    case IrOp::SEXT16:
    case IrOp::ZEXT16:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::REV8:
    case IrOp::FENCE:
      return true;
    default:
      return false;
  }
}

// Emits `CPOP` / `CPOP_W` using `popcnt` when supported, or a branchless SWAR
// popcount fallback on baseline AMD64 hosts (safely stashing `rax` into
// caller-saved `xmm0` iff `dst` itself is spilled so `r10`/`r11` remain free
// as SWAR scratches and `rsp` never shifts mid-TB).
void EmitX86Cpop(EmitCtx& ctx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;
  const bool is_w = (inst.op == IrOp::CPOP_W);
  const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
  const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);

  if (ctx.caps.has_popcnt) {
    if (is_w) {
      ctx.Check(a.popcnt(d.r32(), s.r32()), "popcnt32");
    } else {
      ctx.Check(a.popcnt(d, s), "popcnt64");
    }
    ctx.CommitDst(inst.dst, d);
    return;
  }

  // SWAR fallback requires `work` distinct from scratch `r10` and `r11`.
  const bool spill_rax = (d.id() == x86::r10.id());
  const x86::Gpq work = spill_rax ? x86::rax : d;

  if (spill_rax) {
    // Save `rax` into `xmm0` rather than pushing onto the stack: `xmm0` is
    // SysV caller-saved, never live across IR instructions, unused in this
    // scalar SWAR fallback, and SSE2 `movq` is guaranteed on 100% of x86_64
    // CPUs with zero `rsp` shift.
    ctx.Check(a.movq(x86::xmm0, x86::rax), "movq save rax cpop");
  }
  if (is_w) {
    ctx.Check(a.mov(work.r32(), s.r32()), "mov cpopw zext");
  } else if (work.id() != s.id()) {
    ctx.Check(a.mov(work, s), "mov cpop work");
  }

  // Standard 64-bit SWAR popcount:
  //   x = x - ((x >> 1) & 0x5555555555555555)
  //   x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
  //   x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0f
  //   x = (x * 0x0101010101010101) >> 56
  ctx.Check(a.mov(x86::r10, work), "swar1 copy");
  ctx.Check(a.shr(x86::r10, 1), "swar1 shr");
  ctx.Check(a.mov(x86::r11, 0x5555'5555'5555'5555ULL), "swar1 mask");
  ctx.Check(a.and_(x86::r10, x86::r11), "swar1 and");
  ctx.Check(a.sub(work, x86::r10), "swar1 sub");

  ctx.Check(a.mov(x86::r11, 0x3333'3333'3333'3333ULL), "swar2 mask");
  ctx.Check(a.mov(x86::r10, work), "swar2 copy");
  ctx.Check(a.and_(work, x86::r11), "swar2 and lo");
  ctx.Check(a.shr(x86::r10, 2), "swar2 shr");
  ctx.Check(a.and_(x86::r10, x86::r11), "swar2 and hi");
  ctx.Check(a.add(work, x86::r10), "swar2 add");

  ctx.Check(a.mov(x86::r10, work), "swar3 copy");
  ctx.Check(a.shr(x86::r10, 4), "swar3 shr");
  ctx.Check(a.add(work, x86::r10), "swar3 add");
  ctx.Check(a.mov(x86::r11, 0x0F0F'0F0F'0F0F'0F0FULL), "swar3 mask");
  ctx.Check(a.and_(work, x86::r11), "swar3 and");

  ctx.Check(a.mov(x86::r11, 0x0101'0101'0101'0101ULL), "swar4 mul_const");
  ctx.Check(a.imul(work, x86::r11), "swar4 imul");
  ctx.Check(a.shr(work, 56), "swar4 shr");

  if (spill_rax) {
    ctx.Check(a.mov(x86::r10, x86::rax), "mov cpop out");
    ctx.Check(a.movq(x86::rax, x86::xmm0), "movq restore rax cpop");
    ctx.CommitDst(inst.dst, x86::r10);
  } else {
    ctx.CommitDst(inst.dst, work);
  }
}

// Emits `CLMUL` / `CLMUL_H` / `CLMUL_R` using `pclmulqdq` when supported, or
// a counterless 3-register inline shift-xor loop on baseline AMD64 hosts.
void EmitX86Clmul(EmitCtx& ctx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;
  const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
  const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
  const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);

  if (ctx.caps.has_pclmulqdq) {
    ctx.Check(a.movq(x86::xmm0, a1), "movq clmul a1");
    ctx.Check(a.movq(x86::xmm1, a2), "movq clmul a2");
    ctx.Check(a.pclmulqdq(x86::xmm0, x86::xmm1, 0), "pclmulqdq");

    if (inst.op == IrOp::CLMUL) {
      ctx.Check(a.movq(d, x86::xmm0), "movq clmul lo");
    } else if (inst.op == IrOp::CLMUL_H) {
      ctx.Check(a.psrldq(x86::xmm0, 8), "psrldq clmul hi");
      ctx.Check(a.movq(d, x86::xmm0), "movq clmul hi");
    } else {
      // `clmulr(a, b)` equals `(hi << 1) | (lo >> 63)` via `shrd lo, hi, 63`.
      ctx.Check(a.movq(d, x86::xmm0), "movq clmulr lo");
      ctx.Check(a.psrldq(x86::xmm0, 8), "psrldq clmulr hi");
      ctx.Check(a.movq(x86::r11, x86::xmm0), "movq clmulr hi");
      ctx.Check(a.shrd(d, x86::r11, 63), "shrd clmulr");
    }
    ctx.CommitDst(inst.dst, d);
    return;
  }

  // Scalar fallback: stage operands into scratch `r10`/`r11` so the loop
  // accumulator (`d`, or `rax` when `dst` is spilled) never aliases inputs.
  if (a1.id() != x86::r10.id()) {
    ctx.Check(a.mov(x86::r10, a1), "mov clmul scalar a1");
  }
  if (a2.id() != x86::r11.id()) {
    ctx.Check(a.mov(x86::r11, a2), "mov clmul scalar a2");
  }

  const bool spill_rax = (d.id() == x86::r10.id());
  const x86::Gpq acc = spill_rax ? x86::rax : d;
  if (spill_rax) {
    // Save `rax` into `xmm0` rather than pushing onto the stack: `xmm0` is
    // SysV caller-saved, never live across IR instructions, unused in this
    // scalar loop, and SSE2 `movq` is guaranteed on 100% of x86_64 CPUs with
    // zero `rsp` shift.
    ctx.Check(a.movq(x86::xmm0, x86::rax), "movq save rax clmul");
  }

  const asmjit::Label loop = a.newLabel();
  const asmjit::Label skip = a.newLabel();
  const asmjit::Label done = a.newLabel();

  ctx.Check(a.xor_(acc.r32(), acc.r32()), "xor clmul acc");
  ctx.Check(a.test(x86::r11, x86::r11), "test clmul b==0");
  ctx.Check(a.jz(done), "jz clmul b==0");

  if (inst.op == IrOp::CLMUL) {
    ctx.Check(a.bind(loop), "bind clmul loop");
    ctx.Check(a.test(x86::r11, 1), "test clmul bit0");
    ctx.Check(a.jz(skip), "jz clmul skip");
    ctx.Check(a.xor_(acc, x86::r10), "xor clmul");
    ctx.Check(a.bind(skip), "bind clmul skip");
    ctx.Check(a.shl(x86::r10, 1), "shl clmul a");
    ctx.Check(a.shr(x86::r11, 1), "shr clmul b");
    ctx.Check(a.jnz(loop), "jnz clmul loop");
  } else {
    if (inst.op == IrOp::CLMUL_H) {
      ctx.Check(a.shr(x86::r10, 1), "shr clmulh pre");
    }
    ctx.Check(a.bind(loop), "bind clmulhr loop");
    // `shl r11, 1` shifts MSB of `b` into CF and sets ZF when remaining bits == 0.
    ctx.Check(a.shl(x86::r11, 1), "shl clmulhr b");
    ctx.Check(a.jnc(skip), "jnc clmulhr skip");
    ctx.Check(a.xor_(acc, x86::r10), "xor clmulhr");
    ctx.Check(a.bind(skip), "bind clmulhr skip");
    ctx.Check(a.shr(x86::r10, 1), "shr clmulhr a");
    ctx.Check(a.test(x86::r11, x86::r11), "test clmulhr b");
    ctx.Check(a.jnz(loop), "jnz clmulhr loop");
  }

  ctx.Check(a.bind(done), "bind clmul done");
  if (spill_rax) {
    ctx.Check(a.mov(x86::r10, x86::rax), "mov clmul out");
    ctx.Check(a.movq(x86::rax, x86::xmm0), "movq restore rax clmul");
    ctx.CommitDst(inst.dst, x86::r10);
  } else {
    ctx.CommitDst(inst.dst, acc);
  }
}

// Loads `src2` into a register guaranteed NOT to be `RAX` or `RDX` (using `r11`
// if spilled or allocated to `RAX`/`RDX`), then loads `src1` into `RAX`.
// Leaves `RDX` and `r10` free for `mul`/`imul`/`div`/`idiv` lowering.
x86::Gpq PrepareRaxAndRhs(EmitCtx& ctx, IrTemp src1, IrTemp src2) {
  x86::Assembler& a = ctx.a;
  const TempLocation& loc2 = ctx.regalloc.locations[src2];
  x86::Gpq rhs = x86::r11;

  if (loc2.is_spilled) {
    ctx.LoadSpill(x86::r11, loc2.spill_offset);
  } else if (loc2.reg == kRaxId || loc2.reg == kRdxId) {
    ctx.Check(a.mov(x86::r11, x86::gpq(loc2.reg)), "mov div/mul rhs");
  } else {
    rhs = x86::gpq(loc2.reg);
  }

  const TempLocation& loc1 = ctx.regalloc.locations[src1];
  if (loc1.is_spilled) {
    ctx.LoadSpill(x86::rax, loc1.spill_offset);
  } else if (loc1.reg != kRaxId) {
    ctx.Check(a.mov(x86::rax, x86::gpq(loc1.reg)), "mov div/mul lhs");
  }

  return rhs;
}

// Emits exact RISC-V signed 64-bit (`DIV`/`REM`) or 32-bit (`DIV_W`/`REM_W`)
// division/remainder without ever triggering x86_64 `#DE`.
void EmitSignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
  x86::Assembler& a = ctx.a;
  const x86::Gpq divisor = PrepareRaxAndRhs(ctx, inst.src1, inst.src2);

  const Label not_zero = a.newLabel();
  const Label compute = a.newLabel();
  const Label done = a.newLabel();

  if (is_w) {
    // Guard `b32 == 0`: `DIV_W -> -1`, `REM_W -> sext32(a32)`.
    ctx.Check(a.test(divisor.r32(), divisor.r32()), "test divw_zero");
    ctx.Check(a.jnz(not_zero), "jnz divw_not_zero");
    if (is_rem) {
      ctx.Check(a.mov(x86::edx, x86::eax), "mov remw_zero");
    } else {
      ctx.Check(a.mov(x86::eax, -1), "mov divw_zero");
    }
    ctx.Check(a.jmp(done), "jmp divw_done");

    // Guard `a32 == INT32_MIN && b32 == -1`: `DIV_W -> sext32(INT32_MIN)`, `REM_W -> 0`.
    ctx.Check(a.bind(not_zero), "bind divw_not_zero");
    ctx.Check(a.cmp(divisor.r32(), -1), "cmp divw_neg1");
    ctx.Check(a.jne(compute), "jne divw_compute");
    ctx.Check(a.cmp(x86::eax, static_cast<int32_t>(0x80000000U)), "cmp divw_int32_min");
    ctx.Check(a.jne(compute), "jne divw_compute2");
    if (is_rem) {
      ctx.Check(a.xor_(x86::edx, x86::edx), "xor remw_ovf");
    }
    ctx.Check(a.jmp(done), "jmp divw_ovf_done");

    ctx.Check(a.bind(compute), "bind divw_compute");
    ctx.Check(a.cdq(), "cdq");
    ctx.Check(a.idiv(divisor.r32()), "idiv32");

    ctx.Check(a.bind(done), "bind divw_done");
    const x86::Gpq res = is_rem ? x86::rdx : x86::rax;
    ctx.Check(a.movsxd(res, res.r32()), "movsxd divw_res");
    ctx.CommitDst(inst.dst, res);
    return;
  }

  // Guard `b64 == 0`: `DIV -> -1`, `REM -> a`.
  ctx.Check(a.test(divisor, divisor), "test div64_zero");
  ctx.Check(a.jnz(not_zero), "jnz div64_not_zero");
  if (is_rem) {
    ctx.Check(a.mov(x86::rdx, x86::rax), "mov rem64_zero");
  } else {
    ctx.Check(a.mov(x86::rax, -1), "mov div64_zero");
  }
  ctx.Check(a.jmp(done), "jmp div64_done");

  // Guard `a64 == INT64_MIN && b64 == -1`: `DIV -> INT64_MIN`, `REM -> 0`.
  ctx.Check(a.bind(not_zero), "bind div64_not_zero");
  ctx.Check(a.cmp(divisor, -1), "cmp div64_neg1");
  ctx.Check(a.jne(compute), "jne div64_compute");
  ctx.Check(a.mov(x86::r10, uint64_t{0x8000000000000000ULL}), "mov int64_min");
  ctx.Check(a.cmp(x86::rax, x86::r10), "cmp div64_int64_min");
  ctx.Check(a.jne(compute), "jne div64_compute2");
  if (is_rem) {
    ctx.Check(a.xor_(x86::edx, x86::edx), "xor rem64_ovf");
  }
  ctx.Check(a.jmp(done), "jmp div64_ovf_done");

  ctx.Check(a.bind(compute), "bind div64_compute");
  ctx.Check(a.cqo(), "cqo");
  ctx.Check(a.idiv(divisor), "idiv64");

  ctx.Check(a.bind(done), "bind div64_done");
  ctx.CommitDst(inst.dst, is_rem ? x86::rdx : x86::rax);
}

// Emits exact RISC-V unsigned 64-bit (`DIV_U`/`REM_U`) or 32-bit
// (`DIV_UW`/`REM_UW`) division/remainder without ever triggering `#DE`.
void EmitUnsignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
  x86::Assembler& a = ctx.a;
  const x86::Gpq divisor = PrepareRaxAndRhs(ctx, inst.src1, inst.src2);

  const Label not_zero = a.newLabel();
  const Label done = a.newLabel();

  if (is_w) {
    ctx.Check(a.test(divisor.r32(), divisor.r32()), "test divuw_zero");
    ctx.Check(a.jnz(not_zero), "jnz divuw_not_zero");
    if (is_rem) {
      ctx.Check(a.mov(x86::edx, x86::eax), "mov remuw_zero");
    } else {
      ctx.Check(a.mov(x86::eax, -1), "mov divuw_zero");
    }
    ctx.Check(a.jmp(done), "jmp divuw_done");

    ctx.Check(a.bind(not_zero), "bind divuw_not_zero");
    ctx.Check(a.xor_(x86::edx, x86::edx), "xor edx divuw");
    ctx.Check(a.div(divisor.r32()), "div32");

    ctx.Check(a.bind(done), "bind divuw_done");
    const x86::Gpq res = is_rem ? x86::rdx : x86::rax;
    ctx.Check(a.movsxd(res, res.r32()), "movsxd divuw_res");
    ctx.CommitDst(inst.dst, res);
    return;
  }

  ctx.Check(a.test(divisor, divisor), "test divu64_zero");
  ctx.Check(a.jnz(not_zero), "jnz divu64_not_zero");
  if (is_rem) {
    ctx.Check(a.mov(x86::rdx, x86::rax), "mov remu64_zero");
  } else {
    ctx.Check(a.mov(x86::rax, -1), "mov divu64_zero");
  }
  ctx.Check(a.jmp(done), "jmp divu64_done");

  ctx.Check(a.bind(not_zero), "bind divu64_not_zero");
  ctx.Check(a.xor_(x86::edx, x86::edx), "xor edx divu64");
  ctx.Check(a.div(divisor), "div64");

  ctx.Check(a.bind(done), "bind divu64_done");
  ctx.CommitDst(inst.dst, is_rem ? x86::rdx : x86::rax);
}

// Emits a variable shift (`SHL`/`SHR_U`/`SHR_S` or `*_W`) with shift count in
// `CL` (`RCX`), safely handling all aliasing cases (`src1` in `RCX`, `dst` in
// `RCX`, `dst` reusing dying `src2`'s register, or spilled operands).
void EmitVarShift(EmitCtx& ctx, const IrInst& inst, bool is_w) {
  x86::Assembler& a = ctx.a;

  // Step 1: Resolve `src1` into a register guaranteed NOT to be `RCX`.
  x86::Gpq lhs = ctx.ReadTemp(inst.src1, x86::r10);
  if (lhs.id() == kRcxId) {
    ctx.Check(a.mov(x86::r10, x86::rcx), "mov shift lhs from rcx");
    lhs = x86::r10;
  }

  // Step 2: Load `src2` (shift count) into `RCX` without clobbering `lhs`.
  const TempLocation& loc2 = ctx.regalloc.locations[inst.src2];
  if (loc2.is_spilled) {
    ctx.LoadSpill(x86::rcx, loc2.spill_offset);
  } else if (loc2.reg != kRcxId) {
    ctx.Check(a.mov(x86::rcx, x86::gpq(loc2.reg)), "mov shift count to rcx");
  }

  // Step 3: Shift inside a working register distinct from `RCX`.
  const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
  const x86::Gpq work = (d.id() == kRcxId) ? x86::r10 : d;

  if (is_w) {
    if (work.id() != lhs.id()) {
      ctx.Check(a.mov(work.r32(), lhs.r32()), "mov shiftw lhs");
    }
    if (inst.op == IrOp::SHL_W) {
      ctx.Check(a.shl(work.r32(), x86::cl), "shlw cl");
    } else if (inst.op == IrOp::SHR_UW) {
      ctx.Check(a.shr(work.r32(), x86::cl), "shrw cl");
    } else if (inst.op == IrOp::SHR_SW) {
      ctx.Check(a.sar(work.r32(), x86::cl), "sarw cl");
    } else if (inst.op == IrOp::ROL_W) {
      ctx.Check(a.rol(work.r32(), x86::cl), "rolw cl");
    } else {
      ctx.Check(a.ror(work.r32(), x86::cl), "rorw cl");
    }
    ctx.Check(a.movsxd(d, work.r32()), "movsxd shiftw");
    ctx.CommitDst(inst.dst, d);
    return;
  }

  if (work.id() != lhs.id()) {
    ctx.Check(a.mov(work, lhs), "mov shift lhs");
  }
  if (inst.op == IrOp::SHL) {
    ctx.Check(a.shl(work, x86::cl), "shl cl");
  } else if (inst.op == IrOp::SHR_U) {
    ctx.Check(a.shr(work, x86::cl), "shr cl");
  } else if (inst.op == IrOp::SHR_S) {
    ctx.Check(a.sar(work, x86::cl), "sar cl");
  } else if (inst.op == IrOp::ROL) {
    ctx.Check(a.rol(work, x86::cl), "rol cl");
  } else {
    ctx.Check(a.ror(work, x86::cl), "ror cl");
  }
  ctx.CommitDst(inst.dst, work);
}

// Emits `cmp reg, imm32` (or shorter `test reg, reg` when `imm_val == 0`).
void EmitCmpImm64(EmitCtx& ctx, const x86::Gpq& reg, uint64_t imm_val) {
  if (imm_val == 0ULL) {
    ctx.Check(ctx.a.test(reg, reg), "test reg, reg");
  } else {
    ctx.Check(ctx.a.cmp(reg, static_cast<int32_t>(imm_val)), "cmp reg, imm32");
  }
}

// Lowers constants, temp moves, and architectural `CpuState` register/page-base
// transfers (`CONST_I64`, `MOV`, `READ_GPR`, `WRITE_GPR`, `READ_FPR`,
// `WRITE_FPR`, `READ_PC_PAGE_BASE`). Every op here except `CONST_I64` preserves
// live x86_64 EFLAGS (`READ_GPR x0` uses `mov r32, 0`, never `xor`).
void EmitStateAndMoveInst(EmitCtx& ctx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::CONST_I64: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      EmitMovU64(ctx, d, inst.imm);
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MOV: {
      const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
      const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
      if (!dst_loc.is_spilled && !src_loc.is_spilled) {
        if (dst_loc.reg != src_loc.reg) {
          ctx.Check(a.mov(x86::gpq(dst_loc.reg), x86::gpq(src_loc.reg)), "mov");
        }
      } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
        ctx.LoadSpill(x86::gpq(dst_loc.reg), src_loc.spill_offset);
      } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
        ctx.StoreSpill(x86::gpq(src_loc.reg), dst_loc.spill_offset);
      } else {
        ctx.LoadSpill(x86::r10, src_loc.spill_offset);
        ctx.StoreSpill(x86::r10, dst_loc.spill_offset);
      }
      return;
    }

    case IrOp::READ_GPR: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (inst.subop == 0U) {
        // Use `mov r32, 0` instead of `xor` so `READ_GPR` remains 100% EFLAGS-preserving.
        ctx.Check(a.mov(d.r32(), 0), "mov read_x0");
      } else {
        ctx.Check(a.mov(d, x86::qword_ptr(x86::r12, static_cast<int32_t>(inst.subop) * 8)),
                  "mov read_gpr");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_GPR: {
      if (inst.subop == 0U) {
        return;
      }
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(a.mov(x86::qword_ptr(x86::r12, static_cast<int32_t>(inst.subop) * 8), s),
                "mov write_gpr");
      return;
    }

    case IrOp::READ_FPR: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(
          a.mov(d, x86::qword_ptr(x86::r12, kFprOffset + static_cast<int32_t>(inst.subop) * 8)),
          "mov read_fpr");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_FPR: {
      // Unlike `WRITE_GPR`, `f0` is a normal read-write FP register; `mov`
      // preserves live x86_64 EFLAGS just like `WRITE_GPR`.
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(
          a.mov(x86::qword_ptr(x86::r12, kFprOffset + static_cast<int32_t>(inst.subop) * 8), s),
          "mov write_fpr");
      return;
    }

    case IrOp::READ_PC_PAGE_BASE: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.mov(d, x86::qword_ptr(x86::r12, kPcPageBaseOffset)), "mov pc_page_base");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    default:
      return;
  }
}

// Lowers 64-bit and 32-bit `W`-variant integer ALU, `lea` shifted-add fusion,
// folded-immediate / 2-address register ops, immediate & `CL` shifts/rotates,
// high-half multiplies (`MUL_H*`), and exact `#DE`-guarded `DIV`/`REM` ops.
void EmitAluAndShiftInst(EmitCtx& ctx, size_t idx, const IrInst& inst, FoldSlot fold) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);

      // Fused shifted-add (`Zba` `sh{1,2,3}add[.uw]` and scaled RV64I indexing).
      if (inst.op == IrOp::ADD && ctx.folding.shifted_add[idx].shift != 0U) {
        const ShiftedAddFusion& f = ctx.folding.shifted_add[idx];
        const x86::Gpq base_reg = ctx.ReadTemp(f.base, x86::r10);
        const x86::Gpq scaled_reg = ctx.ReadTemp(f.scaled, x86::r11);
        ctx.Check(a.lea(d, x86::ptr(base_reg, scaled_reg, f.shift)), "lea shifted_add");
        ctx.CommitDst(inst.dst, d);
        return;
      }

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const int32_t imm32 = static_cast<int32_t>(ctx.folding.const_val[imm_temp]);
        const x86::Gpq a1 = ctx.ReadTemp(var_temp, x86::r10);

        if (inst.op == IrOp::AND && imm32 == 0) {
          ctx.Check(a.xor_(d.r32(), d.r32()), "xor and0");
          ctx.CommitDst(inst.dst, d);
          return;
        }

        if (d.id() != a1.id()) {
          ctx.Check(a.mov(d, a1), "mov alu_imm lhs");
        }
        if (imm32 != 0) {
          switch (inst.op) {
            case IrOp::ADD:
              ctx.Check(a.add(d, imm32), "add imm32");
              break;
            case IrOp::SUB:
              ctx.Check(a.sub(d, imm32), "sub imm32");
              break;
            case IrOp::AND:
              ctx.Check(a.and_(d, imm32), "and imm32");
              break;
            case IrOp::OR:
              ctx.Check(a.or_(d, imm32), "or imm32");
              break;
            case IrOp::XOR:
              ctx.Check(a.xor_(d, imm32), "xor imm32");
              break;
            default:
              break;
          }
        }
        ctx.CommitDst(inst.dst, d);
        return;
      }

      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);

      if (inst.op == IrOp::SUB) {
        // Non-commutative 2-address guard: if `d` aliases `a2` (dying `src2`),
        // compute into scratch `r10` first so `a2` is never overwritten early.
        const x86::Gpq work = (d.id() == a2.id() && d.id() != a1.id()) ? x86::r10 : d;
        if (work.id() != a1.id()) {
          ctx.Check(a.mov(work, a1), "mov sub lhs");
        }
        ctx.Check(a.sub(work, a2), "sub");
        ctx.CommitDst(inst.dst, work);
        return;
      }

      // Commutative ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`): if `d` already
      // matches either `a1` or `a2`, emit a single 2-address instruction.
      x86::Gpq rhs = a2;
      if (d.id() == a1.id()) {
        rhs = a2;
      } else if (d.id() == a2.id()) {
        rhs = a1;
      } else {
        ctx.Check(a.mov(d, a1), "mov alu lhs");
        rhs = a2;
      }

      switch (inst.op) {
        case IrOp::ADD:
          ctx.Check(a.add(d, rhs), "add");
          break;
        case IrOp::MUL:
          ctx.Check(a.imul(d, rhs), "imul64");
          break;
        case IrOp::AND:
          ctx.Check(a.and_(d, rhs), "and");
          break;
        case IrOp::OR:
          ctx.Check(a.or_(d, rhs), "or");
          break;
        case IrOp::XOR:
          ctx.Check(a.xor_(d, rhs), "xor");
          break;
        default:
          break;
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ROL:
    case IrOp::ROR: {
      if (fold == FoldSlot::SRC2) {
        const uint32_t shamt = static_cast<uint32_t>(ctx.folding.const_val[inst.src2] & 63ULL);
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
        if (d.id() != a1.id()) {
          ctx.Check(a.mov(d, a1), "mov shift_imm lhs");
        }
        if (shamt != 0U) {
          if (inst.op == IrOp::SHL) {
            ctx.Check(a.shl(d, shamt), "shl imm");
          } else if (inst.op == IrOp::SHR_U) {
            ctx.Check(a.shr(d, shamt), "shr imm");
          } else if (inst.op == IrOp::SHR_S) {
            ctx.Check(a.sar(d, shamt), "sar imm");
          } else if (inst.op == IrOp::ROL) {
            ctx.Check(a.rol(d, shamt), "rol imm");
          } else {
            ctx.Check(a.ror(d, shamt), "ror imm");
          }
        }
        ctx.CommitDst(inst.dst, d);
        return;
      }

      EmitVarShift(ctx, inst, /*is_w=*/false);
      return;
    }

    case IrOp::MUL_H: {
      const x86::Gpq rhs = PrepareRaxAndRhs(ctx, inst.src1, inst.src2);
      ctx.Check(a.imul(rhs), "imul128 mul_h");
      ctx.CommitDst(inst.dst, x86::rdx);
      return;
    }

    case IrOp::MUL_HU: {
      const x86::Gpq rhs = PrepareRaxAndRhs(ctx, inst.src1, inst.src2);
      ctx.Check(a.mul(rhs), "mul128 mul_hu");
      ctx.CommitDst(inst.dst, x86::rdx);
      return;
    }

    case IrOp::MUL_HSU: {
      // Exact identity: `high64(int64(a) * uint64(b)) == umulh(a, b) - ((int64(a) < 0) ? b : 0)`.
      const x86::Gpq rhs = PrepareRaxAndRhs(ctx, inst.src1, inst.src2);
      ctx.Check(a.mov(x86::r10, x86::rax), "mov mulhsu sign");
      ctx.Check(a.sar(x86::r10, 63), "sar mulhsu sign_mask");
      ctx.Check(a.and_(x86::r10, rhs), "and mulhsu corr");
      ctx.Check(a.mul(rhs), "mul128 mulhsu");
      ctx.Check(a.sub(x86::rdx, x86::r10), "sub mulhsu");
      ctx.CommitDst(inst.dst, x86::rdx);
      return;
    }

    case IrOp::DIV:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
      return;
    case IrOp::REM:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
      return;
    case IrOp::DIV_W:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
      return;
    case IrOp::REM_W:
      EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
      return;
    case IrOp::DIV_U:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
      return;
    case IrOp::REM_U:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
      return;
    case IrOp::DIV_UW:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
      return;
    case IrOp::REM_UW:
      EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
      return;

    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const int32_t imm32 =
            static_cast<int32_t>(static_cast<uint32_t>(ctx.folding.const_val[imm_temp]));
        const x86::Gpq a1 = ctx.ReadTemp(var_temp, x86::r10);

        if (imm32 == 0) {
          ctx.Check(a.movsxd(d, a1.r32()), "movsxd addsubw_imm0");
          ctx.CommitDst(inst.dst, d);
          return;
        }

        if (d.id() != a1.id()) {
          ctx.Check(a.mov(d.r32(), a1.r32()), "mov addsubw_imm lhs");
        }
        if (inst.op == IrOp::ADD_W) {
          ctx.Check(a.add(d.r32(), imm32), "addw imm32");
        } else {
          ctx.Check(a.sub(d.r32(), imm32), "subw imm32");
        }
        ctx.Check(a.movsxd(d, d.r32()), "movsxd addsubw_imm");
        ctx.CommitDst(inst.dst, d);
        return;
      }

      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);

      if (inst.op == IrOp::SUB_W) {
        const x86::Gpq work = (d.id() == a2.id() && d.id() != a1.id()) ? x86::r10 : d;
        if (work.id() != a1.id()) {
          ctx.Check(a.mov(work.r32(), a1.r32()), "mov subw lhs");
        }
        ctx.Check(a.sub(work.r32(), a2.r32()), "subw");
        ctx.Check(a.movsxd(d, work.r32()), "movsxd subw");
        ctx.CommitDst(inst.dst, d);
        return;
      }

      x86::Gpq rhs = a2;
      if (d.id() == a1.id()) {
        rhs = a2;
      } else if (d.id() == a2.id()) {
        rhs = a1;
      } else {
        ctx.Check(a.mov(d.r32(), a1.r32()), "mov aluw lhs");
        rhs = a2;
      }

      if (inst.op == IrOp::ADD_W) {
        ctx.Check(a.add(d.r32(), rhs.r32()), "addw");
      } else {
        ctx.Check(a.imul(d.r32(), rhs.r32()), "imul32");
      }
      ctx.Check(a.movsxd(d, d.r32()), "movsxd aluw");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::ROL_W:
    case IrOp::ROR_W: {
      if (fold == FoldSlot::SRC2) {
        const uint32_t shamt = static_cast<uint32_t>(ctx.folding.const_val[inst.src2] & 31ULL);
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
        if (shamt == 0U) {
          ctx.Check(a.movsxd(d, a1.r32()), "movsxd shiftw0");
        } else {
          if (d.id() != a1.id()) {
            ctx.Check(a.mov(d.r32(), a1.r32()), "mov shiftw_imm lhs");
          }
          if (inst.op == IrOp::SHL_W) {
            ctx.Check(a.shl(d.r32(), shamt), "shlw imm");
          } else if (inst.op == IrOp::SHR_UW) {
            ctx.Check(a.shr(d.r32(), shamt), "shrw imm");
          } else if (inst.op == IrOp::SHR_SW) {
            ctx.Check(a.sar(d.r32(), shamt), "sarw imm");
          } else if (inst.op == IrOp::ROL_W) {
            ctx.Check(a.rol(d.r32(), shamt), "rolw imm");
          } else {
            ctx.Check(a.ror(d.r32(), shamt), "rorw imm");
          }
          ctx.Check(a.movsxd(d, d.r32()), "movsxd shiftw_imm");
        }
        ctx.CommitDst(inst.dst, d);
        return;
      }

      EmitVarShift(ctx, inst, /*is_w=*/true);
      return;
    }

    default:
      return;
  }
}

// Lowers sign/zero width extensions (`SEXT*`/`ZEXT*`), RV64 `Zbb`/`Zbc`
// bit-manipulation ops (`ANDN`/`ORN`/`XNOR`, `MIN*`/`MAX*`, `CLZ*`/`CTZ*`,
// `CPOP*`, `REV8`, `ORC_B`, `CLMUL*`), and `Zicond` conditional-zero ops.
void EmitBitmanipAndExtInst(EmitCtx& ctx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::SEXT8: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.movsx(d, s.r8Lo()), "movsx sext8");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SEXT16: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.movsx(d, s.r16()), "movsx sext16");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ZEXT16: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.movzx(d.r32(), s.r16()), "movzx zext16");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::SEXT32: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.movsxd(d, s.r32()), "movsxd sext32");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ZEXT32: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.mov(d.r32(), s.r32()), "mov zext32");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ANDN: {
      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.caps.has_bmi1) {
        // BMI1 `andn dst, src1, src2` computes `(~src1) & src2`.
        ctx.Check(a.andn(d, a2, a1), "andn bmi1");
        ctx.CommitDst(inst.dst, d);
        return;
      }
      const x86::Gpq work = (d.id() == a2.id() && d.id() != a1.id()) ? x86::r10 : d;
      if (a2.id() != x86::r11.id()) {
        ctx.Check(a.mov(x86::r11, a2), "mov andn rhs");
      }
      ctx.Check(a.not_(x86::r11), "not andn rhs");
      if (work.id() != a1.id()) {
        ctx.Check(a.mov(work, a1), "mov andn lhs");
      }
      ctx.Check(a.and_(work, x86::r11), "and andn");
      ctx.CommitDst(inst.dst, work);
      return;
    }

    case IrOp::ORN: {
      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      const x86::Gpq work = (d.id() == a2.id() && d.id() != a1.id()) ? x86::r10 : d;
      if (a2.id() != x86::r11.id()) {
        ctx.Check(a.mov(x86::r11, a2), "mov orn rhs");
      }
      ctx.Check(a.not_(x86::r11), "not orn rhs");
      if (work.id() != a1.id()) {
        ctx.Check(a.mov(work, a1), "mov orn lhs");
      }
      ctx.Check(a.or_(work, x86::r11), "or orn");
      ctx.CommitDst(inst.dst, work);
      return;
    }

    case IrOp::XNOR: {
      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      x86::Gpq rhs = a2;
      if (d.id() == a2.id()) {
        rhs = a1;
      } else if (d.id() != a1.id()) {
        ctx.Check(a.mov(d, a1), "mov xnor lhs");
      }
      ctx.Check(a.xor_(d, rhs), "xor xnor");
      ctx.Check(a.not_(d), "not xnor");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MIN:
    case IrOp::MIN_U:
    case IrOp::MAX:
    case IrOp::MAX_U: {
      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      const x86::Gpq work = (d.id() == a2.id() && d.id() != a1.id()) ? x86::r10 : d;
      if (work.id() != a1.id()) {
        ctx.Check(a.mov(work, a1), "mov minmax lhs");
      }
      ctx.Check(a.cmp(work, a2), "cmp minmax");
      if (inst.op == IrOp::MIN) {
        ctx.Check(a.cmovg(work, a2), "cmovg min");
      } else if (inst.op == IrOp::MIN_U) {
        ctx.Check(a.cmova(work, a2), "cmova minu");
      } else if (inst.op == IrOp::MAX) {
        ctx.Check(a.cmovl(work, a2), "cmovl max");
      } else {
        ctx.Check(a.cmovb(work, a2), "cmovb maxu");
      }
      ctx.CommitDst(inst.dst, work);
      return;
    }

    case IrOp::CLZ: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.caps.has_lzcnt) {
        ctx.Check(a.lzcnt(d, s), "lzcnt64");
      } else {
        // Branchless baseline AMD64: `bsr` sets ZF when `s == 0`; `127 ^ 63 == 64`.
        ctx.Check(a.bsr(d, s), "bsr clz64");
        ctx.Check(a.mov(x86::r11.r32(), 127), "mov clz64 zero_sentinel");
        ctx.Check(a.cmovz(d, x86::r11), "cmovz clz64");
        ctx.Check(a.xor_(d.r32(), 63), "xor clz64");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CLZ_W: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.caps.has_lzcnt) {
        ctx.Check(a.lzcnt(d.r32(), s.r32()), "lzcnt32");
      } else {
        // Branchless baseline AMD64: `bsr` sets ZF when `s32 == 0`; `63 ^ 31 == 32`.
        ctx.Check(a.bsr(d.r32(), s.r32()), "bsr clz32");
        ctx.Check(a.mov(x86::r11.r32(), 63), "mov clz32 zero_sentinel");
        ctx.Check(a.cmovz(d.r32(), x86::r11.r32()), "cmovz clz32");
        ctx.Check(a.xor_(d.r32(), 31), "xor clz32");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CTZ: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.caps.has_bmi1) {
        ctx.Check(a.tzcnt(d, s), "tzcnt64");
      } else {
        ctx.Check(a.bsf(d, s), "bsf ctz64");
        ctx.Check(a.mov(x86::r11.r32(), 64), "mov ctz64 zero");
        ctx.Check(a.cmovz(d, x86::r11), "cmovz ctz64");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CTZ_W: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.caps.has_bmi1) {
        ctx.Check(a.tzcnt(d.r32(), s.r32()), "tzcnt32");
      } else {
        ctx.Check(a.bsf(d.r32(), s.r32()), "bsf ctz32");
        ctx.Check(a.mov(x86::r11.r32(), 32), "mov ctz32 zero");
        ctx.Check(a.cmovz(d.r32(), x86::r11.r32()), "cmovz ctz32");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CPOP:
    case IrOp::CPOP_W:
      EmitX86Cpop(ctx, inst);
      return;

    case IrOp::REV8: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (d.id() != s.id()) {
        ctx.Check(a.mov(d, s), "mov rev8");
      }
      ctx.Check(a.bswap(d), "bswap rev8");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::ORC_B: {
      // Baseline SSE2 (mandatory on all x86_64): `pcmpeqb(x, 0)` maps zero bytes
      // to `0xFF` and non-zero bytes to `0x00`; inverting via `pxor` with all-1s
      // yields exact RV64 `orc.b` semantics in 6 instructions.
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.movq(x86::xmm0, s), "movq orcb in");
      ctx.Check(a.pxor(x86::xmm1, x86::xmm1), "pxor orcb zero");
      ctx.Check(a.pcmpeqb(x86::xmm0, x86::xmm1), "pcmpeqb orcb");
      ctx.Check(a.pcmpeqb(x86::xmm1, x86::xmm1), "pcmpeqb orcb ones");
      ctx.Check(a.pxor(x86::xmm0, x86::xmm1), "pxor orcb invert");
      ctx.Check(a.movq(d, x86::xmm0), "movq orcb out");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::CLMUL:
    case IrOp::CLMUL_H:
    case IrOp::CLMUL_R:
      EmitX86Clmul(ctx, inst);
      return;

    case IrOp::CZERO_EQZ:
    case IrOp::CZERO_NEZ: {
      // Branchless x86_64 lowering preserving EFLAGS across `mov`:
      // `test a2, a2` sets ZF before `d` is written (safe even when `d == a2`),
      // `mov d, a1` and `mov r11d, 0` preserve ZF, then `cmovz`/`cmovnz` selects 0.
      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.test(a2, a2), "test czero");
      if (d.id() != a1.id()) {
        ctx.Check(a.mov(d, a1), "mov czero lhs");
      }
      ctx.Check(a.mov(x86::r11d, 0), "mov czero zero");
      if (inst.op == IrOp::CZERO_EQZ) {
        ctx.Check(a.cmovz(d, x86::r11), "cmovz czero_eqz");
      } else {
        ctx.Check(a.cmovnz(d, x86::r11), "cmovnz czero_nez");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    default:
      return;
  }
}

// Lowers inline SoftTLB guest memory operations (`GUEST_LOAD`, `GUEST_STORE`,
// `CBO_ZERO`) and records their out-of-line slow-path stubs for emission at the
// tail of the Translation Block.
void EmitMemoryInst(EmitCtx& ctx, size_t idx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::GUEST_LOAD: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/false, slow_label);

      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
          ctx.Check(a.movsx(d, x86::byte_ptr(host_ptr)), "movsx load i8");
          break;
        case MemWidth::U8:
          ctx.Check(a.movzx(d.r32(), x86::byte_ptr(host_ptr)), "movzx load u8");
          break;
        case MemWidth::I16:
          ctx.Check(a.movsx(d, x86::word_ptr(host_ptr)), "movsx load i16");
          break;
        case MemWidth::U16:
          ctx.Check(a.movzx(d.r32(), x86::word_ptr(host_ptr)), "movzx load u16");
          break;
        case MemWidth::I32:
          ctx.Check(a.movsxd(d, x86::dword_ptr(host_ptr)), "movsxd load i32");
          break;
        case MemWidth::U32:
          ctx.Check(a.mov(d.r32(), x86::dword_ptr(host_ptr)), "mov load u32");
          break;
        case MemWidth::U64:
          ctx.Check(a.mov(d, x86::qword_ptr(host_ptr)), "mov load u64");
          break;
      }

      ctx.CommitDst(inst.dst, d);
      ctx.Check(a.bind(resume_label), "bind load_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::GUEST_STORE: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      // `host_ptr` is `r11`, leaving `r10` free to reload a spilled store value.
      const x86::Gpq val_reg = ctx.ReadTemp(inst.src2, x86::r10);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
        case MemWidth::U8:
          ctx.Check(a.mov(x86::byte_ptr(host_ptr), val_reg.r8()), "mov store u8");
          break;
        case MemWidth::I16:
        case MemWidth::U16:
          ctx.Check(a.mov(x86::word_ptr(host_ptr), val_reg.r16()), "mov store u16");
          break;
        case MemWidth::I32:
        case MemWidth::U32:
          ctx.Check(a.mov(x86::dword_ptr(host_ptr), val_reg.r32()), "mov store u32");
          break;
        case MemWidth::U64:
          ctx.Check(a.mov(x86::qword_ptr(host_ptr), val_reg), "mov store u64");
          break;
      }

      ctx.Check(a.bind(resume_label), "bind store_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::CBO_ZERO: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      // `EmitSoftTlbFastPath` returns `r11 = host_addend + (vaddr & ~63)`; clear
      // the 64-byte cache block with 4 baseline-SSE2 unaligned 16-byte stores.
      ctx.Check(a.pxor(x86::xmm0, x86::xmm0), "pxor cbo_zero");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 0), x86::xmm0), "movups cbo_zero 0");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 16), x86::xmm0), "movups cbo_zero 16");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 32), x86::xmm0), "movups cbo_zero 32");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 48), x86::xmm0), "movups cbo_zero 48");

      ctx.Check(a.bind(resume_label), "bind cbo_zero_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    default:
      return;
  }
}

// Lowers comparisons (`SET_COND`), intra-TB branches (`BRANCH_COND`), direct /
// indirect / trap TB exits, C-ABI helper calls (`CALL_HELPER`), and `FENCE`.
void EmitControlAndExitInst(EmitCtx& ctx, const IrInst& inst, FoldSlot fold) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::SET_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      x86::CondCode x86_cc = ToX86Cc(ctx, cc);

      if (fold == FoldSlot::SRC2) {
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        EmitCmpImm64(ctx, a1, ctx.folding.const_val[inst.src2]);
      } else if (fold == FoldSlot::SRC1) {
        const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r10);
        EmitCmpImm64(ctx, a2, ctx.folding.const_val[inst.src1]);
        x86_cc = SwapX86Cc(ctx, cc);
      } else {
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
        ctx.Check(a.cmp(a1, a2), "cmp set_cond");
      }

      // Neither `set<cc>`, `movzx`, nor `CommitDst` (`mov`) modifies EFLAGS,
      // so the comparison result stays live for a following `BRANCH_COND`.
      ctx.Check(a.set(x86_cc, d.r8()), "setcc");
      ctx.Check(a.movzx(d.r32(), d.r8()), "movzx setcc");
      ctx.CommitDst(inst.dst, d);
      ctx.live_flags = LiveFlags{inst.dst, x86_cc};
      return;
    }

    case IrOp::BRANCH_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const Label target_label = ctx.inst_labels[static_cast<size_t>(inst.imm)];

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const uint64_t imm_val = ctx.folding.const_val[imm_temp];

        // Fast path 1: `EQ`/`NE` against `0` reuses live EFLAGS from an earlier
        // `SET_COND` directly (zero `test`/`cmp`), or emits `test reg, reg`.
        if (imm_val == 0ULL && (cc == CondCode::EQ || cc == CondCode::NE)) {
          if (ctx.live_flags.temp != kInvalidTemp && ctx.live_flags.temp == var_temp) {
            const x86::CondCode br_cc =
                (cc == CondCode::NE) ? ctx.live_flags.cc : InvertX86Cc(ctx.live_flags.cc);
            ctx.Check(a.j(br_cc, target_label), "jcc live_flags");
            return;
          }

          const x86::Gpq reg = ctx.ReadTemp(var_temp, x86::r10);
          ctx.Check(a.test(reg, reg), "test br_cond");
          ctx.Check(a.j(cc == CondCode::EQ ? x86::CondCode::kE : x86::CondCode::kNE, target_label),
                    "jcc test_zero");
          return;
        }

        // Fast path 2: immediate `cmp reg, imm32` (or `test reg, reg`) + `j<cc>`.
        const x86::Gpq reg = ctx.ReadTemp(var_temp, x86::r10);
        EmitCmpImm64(ctx, reg, imm_val);
        const x86::CondCode x86_cc =
            (fold == FoldSlot::SRC2) ? ToX86Cc(ctx, cc) : SwapX86Cc(ctx, cc);
        ctx.Check(a.j(x86_cc, target_label), "jcc imm");
        return;
      }

      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      ctx.Check(a.cmp(a1, a2), "cmp br_cond");
      ctx.Check(a.j(ToX86Cc(ctx, cc), target_label), "jcc");
      return;
    }

    case IrOp::EXIT_DIRECT: {
      const uint8_t slot = inst.subop;
      const uint64_t start_page = ctx.block.start_pc & ~kPageMask;

      if (ctx.block.pcrel) {
        // In PC-relative blocks, `inst.imm` is the signed byte delta relative
        // to `pc_page_base`; same-page targets satisfy `(inst.imm & ~0xFFF) == 0`.
        const bool same_page = (inst.imm & ~kPageMask) == 0ULL;
        if (!same_page) {
          // Cross-page direct exits from a PC-relative TB cannot share a fixed
          // host `jmp rel32` patch slot across distinct ASLR mappings. Compute
          // target VA `pc_page_base + inst.imm` into `RAX` and probe `JumpCache`.
          EmitLoadPcRelAddr(ctx, x86::rax, inst.imm);
          EmitIndirectJumpCacheProbe(ctx, inst.insns_so_far);
          return;
        }
      }

      EmitConsumeBudget(ctx, inst.insns_so_far);

      // Restore the trampoline's default 512-byte stack frame before the
      // patchable `jmp rel32` so chained targets always enter with `rsp == rbp - 560`.
      if (ctx.UsesDynamicFrame()) {
        EmitRestoreDefaultSp(ctx);
      }

      ctx.direct_slot_used[slot] = true;
      ctx.direct_exit_targets[slot] = ctx.block.pcrel ? (start_page + inst.imm) : inst.imm;

      // Align `patch_addr + 1` (the 4-byte `disp32` operand of `0xE9 rel32`) to
      // a 4-byte boundary (TB entry is 16-byte aligned in `CodeCache::Emit`) so
      // `PatchDirectJump` / `UnpatchDirectJump` can update `disp32` atomically
      // across concurrent x86_64 cores via `CodeCache::PatchU32Atomic`.
      const size_t pad = (3U - (static_cast<size_t>(a.offset()) % 4U)) % 4U;
      for (size_t p = 0U; p < pad; ++p) {
        ctx.Check(a.nop(), "align jmp rel32 disp32");
      }

      // Force a strict 5-byte `0xE9 rel32` jump (`long_()`) so `PatchDirectJump`
      // can safely overwrite it in place without colliding with neighboring bytes.
      ctx.Check(a.bind(ctx.direct_patch_labels[slot]), "bind direct_patch");
      ctx.Check(a.long_().jmp(ctx.direct_stub_labels[slot]), "jmp rel32 direct_stub");
      return;
    }

    case IrOp::EXIT_INDIRECT: {
      const x86::Gpq target = ctx.ReadTemp(inst.src1, x86::rax);
      if (target.id() != kRaxId) {
        ctx.Check(a.mov(x86::rax, target), "mov indirect target");
      }
      EmitIndirectJumpCacheProbe(ctx, inst.insns_so_far);
      return;
    }

    case IrOp::EXIT_TRAP:
      // Unchainable trap terminator: retire any `insns_so_far` (matching
      // `RunIrBlock` for synthetic non-trapping stubs) and branch straight to
      // the shared trap exit stub without allocating a direct-chaining slot.
      EmitConsumeBudget(ctx, inst.insns_so_far);
      ctx.needs_trap_exit = true;
      ctx.Check(a.jmp(ctx.exit_trap_label), "jmp exit_trap");
      return;

    case IrOp::CALL_HELPER: {
      EmitMoveArgsToCAbi(ctx, inst.helper_args, inst.helper_argc);
      EmitHelperCallAndTrapCheck(ctx, inst.imm);
      if (inst.dst != kInvalidTemp) {
        ctx.CommitDst(inst.dst, x86::rax);
      }
      return;
    }

    case IrOp::FENCE:
      // Lower RISC-V `FENCE` to x86_64 full serializing load/store barrier (`mfence`).
      ctx.Check(a.mfence(), "mfence");
      return;

    default:
      return;
  }
}

// Top-level exhaustive domain router (no `default:` so `-Wswitch -Werror`
// enforces coverage of every `IrOp` enumerator at compile time).
void EmitInstBody(EmitCtx& ctx, size_t idx) {
  const IrInst& inst = ctx.block.insts[idx];
  const FoldSlot fold = ctx.folding.fold_slot[idx];

  switch (inst.op) {
    case IrOp::CONST_I64:
    case IrOp::MOV:
    case IrOp::READ_GPR:
    case IrOp::WRITE_GPR:
    case IrOp::READ_FPR:
    case IrOp::WRITE_FPR:
    case IrOp::READ_PC_PAGE_BASE:
      EmitStateAndMoveInst(ctx, inst);
      return;

    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::MUL_H:
    case IrOp::MUL_HU:
    case IrOp::MUL_HSU:
    case IrOp::DIV:
    case IrOp::DIV_U:
    case IrOp::REM:
    case IrOp::REM_U:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ROL:
    case IrOp::ROR:
    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W:
    case IrOp::DIV_W:
    case IrOp::DIV_UW:
    case IrOp::REM_W:
    case IrOp::REM_UW:
    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::ROL_W:
    case IrOp::ROR_W:
      EmitAluAndShiftInst(ctx, idx, inst, fold);
      return;

    case IrOp::SEXT8:
    case IrOp::SEXT16:
    case IrOp::ZEXT16:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::ANDN:
    case IrOp::ORN:
    case IrOp::XNOR:
    case IrOp::MIN:
    case IrOp::MIN_U:
    case IrOp::MAX:
    case IrOp::MAX_U:
    case IrOp::CLZ:
    case IrOp::CLZ_W:
    case IrOp::CTZ:
    case IrOp::CTZ_W:
    case IrOp::CPOP:
    case IrOp::CPOP_W:
    case IrOp::REV8:
    case IrOp::ORC_B:
    case IrOp::CLMUL:
    case IrOp::CLMUL_H:
    case IrOp::CLMUL_R:
    case IrOp::CZERO_EQZ:
    case IrOp::CZERO_NEZ:
      EmitBitmanipAndExtInst(ctx, inst);
      return;

    case IrOp::GUEST_LOAD:
    case IrOp::GUEST_STORE:
    case IrOp::CBO_ZERO:
      EmitMemoryInst(ctx, idx, inst);
      return;

    case IrOp::SET_COND:
    case IrOp::BRANCH_COND:
    case IrOp::EXIT_DIRECT:
    case IrOp::EXIT_INDIRECT:
    case IrOp::EXIT_TRAP:
    case IrOp::CALL_HELPER:
    case IrOp::FENCE:
      EmitControlAndExitInst(ctx, inst, fold);
      return;

    case IrOp::COUNT:
      return;
  }
}

}  // namespace

void EmitInst(EmitCtx& ctx, size_t idx) {
  const IrInst& inst = ctx.block.insts[idx];

  // Any incoming branch target merges control flow from another path whose
  // EFLAGS may differ, so bind its label and invalidate `live_flags`.
  if (ctx.folding.is_branch_target[idx] != 0U) {
    ctx.Check(ctx.a.bind(ctx.inst_labels[idx]), "bind inst_label");
    ctx.live_flags.Clear();
  }

  // Elided `CONST_I64` definitions, fused `SHL(x, 1..3)`, and pure dead
  // instructions emit zero machine instructions, leaving live EFLAGS untouched.
  if (inst.op == IrOp::CONST_I64 && inst.dst < ctx.folding.elided_temps.size() &&
      ctx.folding.elided_temps[inst.dst] != 0U) {
    return;
  }
  if (ctx.folding.elided_shl[idx] != 0U) {
    return;
  }
  if (inst.dst != kInvalidTemp && inst.op != IrOp::GUEST_LOAD && inst.op != IrOp::CALL_HELPER &&
      ctx.regalloc.locations[inst.dst].IsUnused()) {
    return;
  }

  EmitInstBody(ctx, idx);

  // Fail-safe EFLAGS tracking: `SET_COND` establishes fresh flags; every other
  // instruction clears `live_flags` automatically unless it is on the explicit
  // flag-preserving whitelist and does not redefine `live_flags.temp`.
  if (inst.op != IrOp::SET_COND) {
    if (!IrOpPreservesX86_64Flags(inst.op) ||
        (inst.dst != kInvalidTemp && inst.dst == ctx.live_flags.temp)) {
      ctx.live_flags.Clear();
    }
  }
}

}  // namespace prism::x86_64_detail
