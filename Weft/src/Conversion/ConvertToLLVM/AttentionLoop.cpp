// Late LLVM transforms for the wave64 attention pipeline. Match the actual
// dataflow after operand localization, never textual SSA names or block IDs.
#include "Conversion/ConvertToLLVM/AttentionLoop.h"
#include "LateIRPatterns.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/Local.h"
#include "Analysis/HardwareSpecification.h"
#include "Analysis/SchedulingBudget.h"

using namespace llvm;
using namespace llvm::PatternMatch;
namespace {
namespace ir = mlir::weft::detail;
using mlir::weft::AttentionLoopOptions;

bool identity(Instruction *i, StringRef constraint) {
  auto *a = ir::getInlineAsm(i);
  return a && a->hasSideEffects() && a->getAsmString().empty() &&
         a->getConstraintString() == constraint &&
         i->getMetadata(ir::RegisterLifetimesMarker);
}

// A rebased DMA uses a changing resource descriptor but can have a fixed
// per-lane offset. Look through our register-localization markers, including
// the thread ID inside the conditional next-iteration prefetch. Leave the
// guard, descriptor and DMA in place. O3 can then hoist the integer math.
Value *invariantDMABase(Loop &loop, CallInst &dma,
                        SmallPtrSetImpl<CallInst *> &markers) {
  Value *base = dma.getArgOperand(1);
  Value *step;
  // Keep the last tied operand so each cheap displacement stays local.
  // Without that boundary LICM can hoist the whole offset, so charge it.
  if (match(base, m_Add(m_Value(step), m_ConstantInt())) ||
      match(base, m_Or(m_Value(step), m_ConstantInt()))) {
    if (auto *anchor = dyn_cast<CallInst>(step); anchor && identity(anchor, "=v,0,i"))
      base = anchor->getArgOperand(0);
  }
  SmallPtrSet<Instruction *, 32> seen;
  SmallVector<CallInst *> local;
  auto invariant = [&](auto &self, Value *v) -> bool {
    if (loop.isLoopInvariant(v)) return true;
    auto *i = cast<Instruction>(v);
    if (!seen.insert(i).second) return true;
    if (seen.size() > 64 || !i->getType()->isIntegerTy()) return false;
    if (auto *call = dyn_cast<CallInst>(i)) {
      if (!call->getType()->isIntegerTy(32) || !call->doesNotAccessMemory() ||
          call->arg_empty() || call->getArgOperand(0)->getType() != call->getType())
        return false;
      auto *src = call->getArgOperand(0);
      if (!identity(call, "=v,0,i") &&
          !(identity(call, "=v,0") &&
            ir::isCallTo(dyn_cast<Instruction>(src), "llvm.amdgcn.workitem.id.x")))
        return false;
      local.push_back(call);
      return self(self, src);
    }
    // An XOR swizzle may become a select between two lane displacements.
    // The predicate and both arms must be invariant as well.
    return isa<BinaryOperator, CastInst, ICmpInst, SelectInst>(i) && ir::isPureInst(i) &&
           llvm::all_of(i->operand_values(), [&](Value *op) { return self(self, op); });
  };
  if (!invariant(invariant, base) || local.empty()) return nullptr;
  markers.insert(local.begin(), local.end());
  return base;
}

// The producer localizes DMA offset arithmetic by inserting tied identity
// calls. Keep the last identity for a cheap immediate OR and for the second
// LDS bank. Let LICM share the more expensive paths, including K read bases.
unsigned shareAddresses(Loop &loop, const HWSpecification &hw, bool matrixReads) {
  auto *pre = loop.getLoopPreheader();
  if (!pre) return 0;
  // The late IR no longer has retained_words. Count the actual loop-carried
  // payloads and distinct invariant MMA inputs still live across the backedge.
  SmallPtrSet<Value *, 32> persistent;
  for (auto &phi : loop.getHeader()->phis()) persistent.insert(&phi);
  const bool dma64 = hw.dataCopyInfo.getDMATransfer(8);
  const bool dma128 = hw.dataCopyInfo.getDMATransfer(16);
  SmallPtrSet<CallInst *, 32> dmaMarkers;
  SmallPtrSet<Value *, 16> dmaBases;
  SmallPtrSet<CallInst *, 32> isolatedMarkers;
  SmallPtrSet<Value *, 16> isolatedBases;
  SmallPtrSet<CallInst *, 32> remove;
  SmallPtrSet<CallInst *, 32> extraMatrixMarkers;
  SmallPtrSet<Value *, 32> seen;
  SmallPtrSet<Value *, 32> extraSeen;
  auto visitInto = [&](auto &self, Value *v, SmallPtrSetImpl<CallInst *> &out,
                       SmallPtrSetImpl<Value *> &visited) -> void {
    auto *i = dyn_cast<Instruction>(v);
    if (!i || !loop.contains(i) || !visited.insert(i).second) return;
    if (identity(i, "=v,0,i") && i->getType()->isIntegerTy(32)) {
      auto *call = cast<CallInst>(i);
      out.insert(call);
      self(self, call->getArgOperand(0), out, visited);
    } else if (isa<BinaryOperator, CastInst>(i)) {
      for (Value *input : i->operands()) self(self, input, out, visited);
    }
  };
  auto visit = [&](Value *v) { visitInto(visitInto, v, remove, seen); };
  for (auto *bb : loop.blocks()) {
    // A predicated prefix splits the final prefetch into one block per
    // packet. Budget these isolated issues after the straight-line groups
    // so they cannot displace address reuse throughout the steady state.
    bool isolated = dma128 && llvm::count_if(*bb, [](Instruction &i) {
      return ir::isDMA128(&i);
    }) == 1;
    for (auto &i : *bb) {
      if (auto *a = ir::getInlineAsm(&i); a &&
          mlir::weft::isRegisterMMA(a->getAsmString(), a->getConstraintString())) {
        for (auto &arg : cast<CallInst>(i).args())
          if (!isa<Constant>(arg.get()) && loop.isLoopInvariant(arg.get()))
            persistent.insert(arg.get());
      }
      if (dma128 && ir::isDMA128(&i)) {
        if (auto *base = invariantDMABase(loop, cast<CallInst>(i),
                                          isolated ? isolatedMarkers : dmaMarkers))
          (isolated ? isolatedBases : dmaBases).insert(base);
      } else if (dma64 && ir::dmaBytesPerLane(&i) == 8) {
        Value *offset = cast<CallInst>(i).getArgOperand(1);
        Value *step;
        if (match(offset, m_Or(m_Value(step), m_ConstantInt()))) {
          auto *anchor = dyn_cast<CallInst>(step);
          if (anchor && identity(anchor, "=v,0,i")) offset = anchor->getArgOperand(0);
        }
        visit(offset);
      } else if (matrixReads && ir::isCallTo(&i, ir::MatrixReadM32x16)) {
        auto *gep = dyn_cast<GetElementPtrInst>(cast<CallInst>(i).getArgOperand(0));
        if (gep && isa<GlobalVariable>(gep->getPointerOperand()) && gep->getNumIndices() == 1) {
          visit(gep->getOperand(1));
        } else if (gep) {
          // Also handle second-slot shared pointers (@shm_0 + 8192) and chained
          // GEPs rooted at a shared GlobalVariable so PV1/PV3 hoist just like PV0/PV2.
          Value *root = gep;
          SmallVector<Value *, 4> indices;
          while (auto *g = dyn_cast<GetElementPtrInst>(root)) {
            for (Value *idx : g->indices())
              if (!isa<Constant>(idx)) indices.push_back(idx);
            root = g->getPointerOperand();
          }
          if (isa<GlobalVariable>(root->stripInBoundsConstantOffsets())) {
            for (Value *idx : indices)
              visitInto(visitInto, idx, extraMatrixMarkers, extraSeen);
          }
        }
      }
    }
  }
  SmallVector<Instruction *> hoist;
  SmallVector<Instruction *> extraHoist;
  for (auto *bb : loop.blocks()) {
    for (auto &i : *bb) {
      if (!identity(&i, "=v,0")) continue;
      auto *id = dyn_cast<Instruction>(cast<CallInst>(i).getArgOperand(0));
      if (ir::isCallTo(id, "llvm.amdgcn.workitem.id.x") && loop.isLoopInvariant(id)) {
        if (bb == loop.getHeader()) hoist.push_back(&i);
        else extraHoist.push_back(&i);
      }
    }
  }
  // Charge each unlocked i32 address one additional word before allowing
  // LICM to share its computation. Keep the original localization as a unit
  // when the state budget is exhausted.
  uint64_t count = remove.size() + hoist.size();
  if (!count && dmaBases.empty() && isolatedBases.empty() &&
      extraMatrixMarkers.empty() && extraHoist.empty()) return 0;
  const auto &layout = pre->getModule()->getDataLayout();
  uint64_t persistentWords = 0;
  for (Value *v : persistent) {
    if (!v->getType()->isSized()) return 0;
    auto bits = layout.getTypeSizeInBits(v->getType());
    if (bits.isScalable()) return 0;
    persistentWords += llvm::divideCeil(bits.getFixedValue(), uint64_t(32));
  }
  uint64_t words = count + persistentWords;
  if (words > mlir::weft::scheduling::StateWords) return 0;
  // Charge distinct live bases, not the intermediate arithmetic that
  // disappears from the loop. Keep the existing LDS plan if space is tight.
  if (words + dmaBases.size() <= mlir::weft::scheduling::StateWords) {
    if (words + dmaBases.size() + isolatedBases.size() <= mlir::weft::scheduling::StateWords) {
      dmaBases.insert(isolatedBases.begin(), isolatedBases.end());
      dmaMarkers.insert(isolatedMarkers.begin(), isolatedMarkers.end());
    }
    count += dmaBases.size();
    remove.insert(dmaMarkers.begin(), dmaMarkers.end());
    llvm::erase_if(hoist, [&](Instruction *i) { return remove.contains(cast<CallInst>(i)); });
  }
  // Unlock second-slot matrix read addresses (e.g. PV1/PV3 at @shm_0 + 8192)
  // when persistent state leaves ample VGPR headroom: erasing duplicate
  // workitem.id.x identities lets LICM/CSE collapse all 16 second-slot reads
  // (PV1 and PV3) onto the same 8 shared LDS addresses.
  if ((!extraMatrixMarkers.empty() || !extraHoist.empty()) &&
      persistentWords + 16 <= mlir::weft::scheduling::StateWords) {
    for (auto *m : extraMatrixMarkers)
      if (remove.insert(m).second) ++count;
    for (auto *h : extraHoist)
      if (remove.insert(cast<CallInst>(h)).second) ++count;
  }
  for (auto *call : remove) {
    call->replaceAllUsesWith(call->getArgOperand(0));
    call->eraseFromParent();
  }
  for (auto *i : hoist) i->moveBefore(pre->getTerminator()->getIterator());
  return count;
}

// Preserve the current (possibly nonzero) base and tied destination. The
// unused immediate distinguishes the two copies even under memory(none) CSE.
unsigned initializeQK(Loop &loop) {
  SmallVector<CallInst *> initial;
  for (auto &i : *loop.getHeader()) {
    auto *a = ir::getInlineAsm(&i);
    if (!a || !mlir::weft::isRegisterMMA(a->getAsmString(), a->getConstraintString()) ||
        i.getType() != FixedVectorType::get(Type::getFloatTy(i.getContext()), 4) ||
        cast<CallInst>(i).arg_size() != 3) continue;
    auto *call = cast<CallInst>(&i);
    auto *s = dyn_cast<ShuffleVectorInst>(call->getArgOperand(2));
    if (!s || !llvm::all_of(s->getShuffleMask(), [](int n) { return n == 0; })) continue;
    auto *row = dyn_cast<ExtractValueInst>(s->getOperand(0));
    if (row && isa<PHINode>(row->getAggregateOperand()) &&
        row->getType() == FixedVectorType::get(Type::getFloatTy(i.getContext()), 1))
      initial.push_back(call);
  }
  if (initial.empty()) return 0;
  IRBuilder<> b(initial.front());
  auto *pair = FixedVectorType::get(b.getFloatTy(), 2);
  auto *ty = FunctionType::get(pair, {pair, b.getInt32Ty()}, false);
  auto *mov = InlineAsm::get(ty, "v_mov_b64_e32 $0, $1", "=&v,v,i", true);
  DenseMap<Value *, Value *> pairs;
  unsigned tag = 0;
  for (auto *call : initial) {
    b.SetInsertPoint(call);
    auto *row = cast<ShuffleVectorInst>(call->getArgOperand(2))->getOperand(0);
    Value *&src = pairs[row];
    if (!src) src = b.CreateShuffleVector(row, {0, 0}, "qk.base");
    auto copy = [&]() {
      auto *c = b.CreateCall(ty, mov, {src, b.getInt32(tag++)}, "qk.pair");
      c->setConvergent();
      c->setDoesNotThrow();
      c->setDoesNotAccessMemory();
      c->addFnAttr(Attribute::WillReturn);
      return c;
    };
    auto *lo = copy();
    auto *hi = copy();
    call->setArgOperand(2, b.CreateShuffleVector(lo, hi, {0, 1, 2, 3}, "qk.init"));
  }
  return initial.size();
}

bool sched(Instruction *i, unsigned mask) {
  return ir::isCallTo(i, "llvm.amdgcn.sched.barrier") &&
         match(cast<CallInst>(i)->getArgOperand(0), m_SpecificInt(mask));
}

// Interleave P packing with V0 readiness, V1 DMA, V0 matrix reads and PV0 MMACs.
// First try full-window k-slice pairing: pair row-half 0 (packs[k]) with row-half 1
// (packs[8+k]) and hoist wait/barrier/V1-DMA/reads[0] to the start of the packing
// window so all 64 exp2s overlap with PV0 and V1 DMA launches immediately.
// Fall back to back-half-only interleaving when row halves are not independent.
bool interleavePVPacks(BasicBlock &bb) {
  SmallVector<Instruction *> packs, reads, updates;
  Instruction *wait = nullptr;
  for (auto &i : bb) {
    if (sched(&i, 4)) packs.push_back(&i);
    if (auto sync = ir::matchSync(&i); sync && sync->wait && packs.size() == 16 && !wait)
      wait = sync->wait;
    if (wait && ir::isCallTo(&i, ir::MatrixReadM32x16)) reads.push_back(&i);
    if (auto *a = ir::getInlineAsm(&i); wait && a &&
        mlir::weft::isRegisterMMA(a->getAsmString(), a->getConstraintString()))
      updates.push_back(&i);
  }
  if (!wait || packs.size() != 16 || reads.size() < 8 || updates.size() < 28 ||
      packs.back()->getNextNode() != wait || !reads[7]->comesBefore(updates[0])) return false;

  auto isAllowedPackOp = [](Instruction *i) {
    if (ir::isPureInst(i) || sched(i, 4) || ir::isCallTo(i, "llvm.amdgcn.exp2.f32")) return true;
    auto *a = ir::getInlineAsm(i);
    if (!a) return false;
    if (a->getAsmString().empty() && a->getConstraintString() == "=v,0" &&
        cast<CallInst>(i)->doesNotAccessMemory()) return true;
    return a->getAsmString() == "v_cvt_pkrtz_f16_f32 $0, $1, $2" &&
           a->getConstraintString() == "=v,v,v" && !a->hasSideEffects();
  };

  // The original memory order is preserved only if no other access
  // separates the first eight reads from the first seven PV updates.
  for (auto *i = reads[0]; i != updates[27]; i = i->getNextNode()) {
    if (!i) return false;
    if (ir::isCallTo(i, ir::MatrixReadM32x16) || sched(i, 1030) ||
        ir::isPureInst(i) || llvm::is_contained(updates, i)) continue;
    return false;
  }

  // Attempt full-window k-slice pairing: [wait..reads[0]] -> (slice[0], slice[8])
  // -> (reads[1], updates[0..3], slice[1], slice[9]) -> ... -> (reads[7], updates[24..27], slice[7], slice[15]).
  // Every floating-point sum stays in its exact per-row order (slice[0..7] and slice[8..15]).
  // Locate the first instruction of slice 0: the first exp2 before packs[0],
  // plus its immediately preceding extractelement if present. Earlier ops in
  // the block (e.g., maxnum updates before delayMax moves them, or PHI
  // extractvalues) stay before the interleaved window.
  Instruction *firstPack = nullptr;
  for (auto *i = &*bb.getFirstNonPHIIt(); i && i != packs[0]; i = i->getNextNode()) {
    if (ir::isCallTo(i, "llvm.amdgcn.exp2.f32")) {
      firstPack = i;
      if (auto *prev = i->getPrevNode();
          prev && !isa<PHINode>(prev) && isa<ExtractElementInst>(prev) &&
          prev == i->getOperand(0))
        firstPack = prev;
      break;
    }
  }
  Instruction *spanEnd = updates[27]->getNextNode();
  if (firstPack && firstPack != packs[0] && sched(spanEnd, 1030)) {
    bool allPackOpsValid = true;
    for (auto *i = firstPack; i != wait; i = i->getNextNode()) {
      if (!isAllowedPackOp(i)) { allPackOpsValid = false; break; }
    }
    if (allPackOpsValid) {
      SmallVector<Instruction *> sliceStart(16), sliceEnd(16);
      sliceStart[0] = firstPack;
      sliceEnd[0] = packs[0];
      for (unsigned p = 1; p < 16; ++p) {
        sliceStart[p] = packs[p - 1]->getNextNode();
        sliceEnd[p] = packs[p];
      }
      SmallVector<Instruction *> proposed;
      SmallPtrSet<Instruction *, 32> seen;
      auto appendRange = [&](Instruction *s, Instruction *e) -> bool {
        if (!s || !e || (s != e && !s->comesBefore(e))) return false;
        for (auto *cur = s;; cur = cur->getNextNode()) {
          if (!cur || !seen.insert(cur).second) return false;
          proposed.push_back(cur);
          if (cur == e) return true;
        }
      };
      bool ok = true;
      Instruction *readStart = wait;
      Instruction *afterReads = reads[7]->getNextNode();
      if (afterReads && isa<BitCastInst>(afterReads)) afterReads = afterReads->getNextNode();
      for (unsigned k = 0; k < 8 && ok; ++k) {
        Instruction *readEnd = reads[k];
        if (readEnd->getNextNode() && isa<BitCastInst>(readEnd->getNextNode()))
          readEnd = readEnd->getNextNode();
        ok &= appendRange(readStart, readEnd);
        readStart = readEnd->getNextNode();
        if (k > 0) {
          Instruction *updBegin = k == 1 ? afterReads
                                         : updates[4 * k - 5]->getNextNode()->getNextNode();
          Instruction *updEnd = updates[4 * k - 1]->getNextNode();
          ok &= sched(updEnd, 1030) && appendRange(updBegin, updEnd);
        }
        ok &= appendRange(sliceStart[k], sliceEnd[k]);
        ok &= appendRange(sliceStart[8 + k], sliceEnd[8 + k]);
      }
      // Verify exact partition of [firstPack, spanEnd] and SSA dominance.
      unsigned originalCount = 0;
      for (auto *cur = firstPack;; cur = cur->getNextNode()) {
        ++originalCount;
        if (cur == spanEnd) break;
      }
      if (ok && proposed.size() == originalCount) {
        SmallPtrSet<Instruction *, 32> emitted;
        bool ssaValid = true;
        for (Instruction *inst : proposed) {
          for (Value *v : inst->operands()) {
            auto *def = dyn_cast<Instruction>(v);
            if (def && def->getParent() == &bb && !def->comesBefore(firstPack) &&
                !emitted.contains(def)) {
              ssaValid = false;
              break;
            }
          }
          if (!ssaValid) break;
          emitted.insert(inst);
        }
        if (ssaValid) {
          auto anchor = spanEnd->getNextNode()->getIterator();
          for (Instruction *inst : proposed) inst->moveBefore(anchor);
          return true;
        }
      }
    }
  }

  for (auto *i = packs[7]->getNextNode(); i != wait; i = i->getNextNode()) {
    if (!isAllowedPackOp(i)) return false;
  }
  // Plan first. Each operand must precede its destination or belong to a
  // previously scheduled slice. Reject a different fragment order atomically.
  SmallVector<std::pair<Instruction *, Instruction *>> moves;
  SmallPtrSet<Instruction *, 32> planned;
  auto stage = [&](Instruction *start, Instruction *end, Instruction *dest) {
    if (!start || !end || !dest || !dest->comesBefore(start) ||
        (start != end && !start->comesBefore(end))) return false;
    for (auto *i = start;; i = i->getNextNode()) {
      for (Value *v : i->operands()) {
        auto *def = dyn_cast<Instruction>(v);
        if (def && def->getParent() == &bb && !def->comesBefore(dest) &&
            !planned.contains(def)) return false;
      }
      if (!planned.insert(i).second) return false;
      moves.emplace_back(i, dest);
      if (i == end) return true;
    }
  };
  Instruction *start = wait;
  for (unsigned k = 0; k < 8; ++k) {
    auto *dest = packs[7+k]->getNextNode();
    auto *end = reads[k];
    if (k < 7 && isa<BitCastInst>(end->getNextNode())) end = end->getNextNode();
    if (!stage(start, end, dest)) return false;
    start = end->getNextNode();
    if (k) {
      auto *begin = k == 1 ? reads[7]->getNextNode() : updates[4*k-5]->getNextNode()->getNextNode();
      auto *last = updates[4*k-1]->getNextNode();
      if (!sched(last, 1030) || !stage(begin, last, dest)) return false;
    }
  }
  for (auto [i, dest] : moves) i->moveBefore(dest->getIterator());
  return true;
}

// Keep consecutive HCU matrix reads in consumption order so AMDGPU's scheduler
// cannot hoist later k-slices ahead of k=0 and turn lgkmcnt(7) into lgkmcnt(1).
// Mask 1030 (VALU|SALU|TRANS) blocks DS_READ/MATRIX reordering with zero ISA cost.
unsigned pinMatrixReadBurstOrder(BasicBlock &bb) {
  auto *schedFn = Intrinsic::getOrInsertDeclaration(
      bb.getModule(), Intrinsic::amdgcn_sched_barrier);
  auto *mask = ConstantInt::get(Type::getInt32Ty(bb.getContext()), 1030);
  unsigned pinned = 0;
  SmallVector<Instruction *, 8> burst;
  auto flush = [&]() {
    if (burst.size() >= 2) {
      for (unsigned k = 0; k + 1 < burst.size(); ++k) {
        auto *next = burst[k]->getNextNode();
        if (next && sched(next, 1030)) continue;
        IRBuilder<> b(next ? next->getIterator() : bb.getTerminator()->getIterator());
        auto *call = b.CreateCall(schedFn, {mask});
        call->setConvergent();
        call->setDoesNotThrow();
        ++pinned;
      }
    }
    burst.clear();
  };
  for (auto &i : llvm::make_early_inc_range(bb)) {
    if (ir::isCallTo(&i, ir::MatrixReadM32x16)) {
      burst.push_back(&i);
    } else if (!isa<BitCastInst, GetElementPtrInst, CastInst, BinaryOperator>(&i)) {
      flush();
    }
  }
  flush();
  return pinned;
}

bool maxnum(Value *v) {
  auto *c = dyn_cast<CallInst>(v);
  return c && c->getIntrinsicID() == Intrinsic::maxnum;
}

bool negInf(Value *v) {
  auto *c = dyn_cast_or_null<Constant>(v);
  if (!c) return false;
  if (v->getType()->isVectorTy()) c = c->getSplatValue();
  auto *fp = dyn_cast_or_null<ConstantFP>(c);
  return fp && fp->isInfinity() && fp->isNegative();
}

// Recognize the wave64 butterfly emitted by the lane shuffle lowering.
bool xorLane(Value *address, unsigned mask) {
  Value *lane, *sel, *peer, *limit;
  if (!match(address, m_Shl(m_Value(sel), m_SpecificInt(2))) ||
      !match(sel, m_Select(m_Value(), m_Value(peer), m_Value(lane))) ||
      !match(peer, m_Xor(m_Specific(lane), m_SpecificInt(mask)))) return false;
  auto *cmp = dyn_cast<ICmpInst>(cast<SelectInst>(sel)->getCondition());
  if (!cmp || cmp->getPredicate() != ICmpInst::ICMP_ULT || cmp->getOperand(0) != peer)
    return false;
  limit = cmp->getOperand(1);
  auto *hi = dyn_cast<CallInst>(lane);
  if (!ir::isCallTo(hi, "llvm.amdgcn.mbcnt.hi") || !match(hi->getArgOperand(0), m_AllOnes()))
    return false;
  auto *lo = dyn_cast<CallInst>(hi->getArgOperand(1));
  return ir::isCallTo(lo, "llvm.amdgcn.mbcnt.lo") &&
         match(lo->getArgOperand(0), m_AllOnes()) && match(lo->getArgOperand(1), m_Zero()) &&
         match(limit, m_And(m_Add(m_Specific(lane), m_SpecificInt(64)), m_SpecificInt(192)));
}

Instruction *matchRound(Instruction *root, unsigned mask) {
  if (!root || !maxnum(root)) return nullptr;
  auto *x = dyn_cast<Instruction>(root->getOperand(0));
  auto *bits = dyn_cast<BitCastInst>(root->getOperand(1));
  if (!x || !bits) return nullptr;
  Value *packed = bits->getOperand(0);
  for (unsigned row : {1u, 0u}) {
    auto *put = dyn_cast<InsertElementInst>(packed);
    if (!put || !match(put->getOperand(2), m_SpecificInt(row))) return nullptr;
    auto *ds = dyn_cast<CallInst>(put->getOperand(1));
    if (!ir::isCallTo(ds, "llvm.amdgcn.ds.bpermute") ||
        !xorLane(ds->getArgOperand(0), mask)) return nullptr;
    auto *get = dyn_cast<ExtractElementInst>(ds->getArgOperand(1));
    if (!get || !match(get->getIndexOperand(), m_SpecificInt(row)) ||
        !match(get->getVectorOperand(), m_BitCast(m_Specific(x)))) return nullptr;
    packed = put->getOperand(0);
  }
  return x;
}

// Only the empty/nonempty bit may escape. A caller that observes the
// numerical running max (e.g. LSE) must keep the eager reduction.
bool markerOnly(Value *v, SmallPtrSetImpl<Value *> &seen) {
  if (!seen.insert(v).second) return true;
  for (auto *u : v->users()) {
    if (seen.contains(u)) continue;
    if (auto *cmp = dyn_cast<FCmpInst>(u)) {
      if (cmp->getPredicate() != FCmpInst::FCMP_OEQ || !negInf(cmp->getOperand(1)))
        return false;
    } else if (isa<PHINode, InsertValueInst, ExtractValueInst, ExtractElementInst,
                   ShuffleVectorInst>(u)) {
      if (!markerOnly(u, seen)) return false;
    } else return false;
  }
  return true;
}

// Rebase on the first iteration or when any lane votes for it. The vote's
// bit pattern can change when testing local peaks, so only allow a zero test.
CallInst *rebaseVote(CondBrInst *br) {
  Value *first, *voted;
  if (!match(br->getCondition(), m_Or(m_Value(first), m_Value(voted)))) return nullptr;
  SmallPtrSet<Value *, 32> uniform;
  auto *any = dyn_cast<ICmpInst>(voted);
  if (!ir::isWorkgroupUniform(first, uniform) || !any ||
      any->getPredicate() != ICmpInst::ICMP_NE || !match(any->getOperand(1), m_Zero()))
    return nullptr;
  auto *vote = dyn_cast<CallInst>(any->getOperand(0));
  if (!ir::isCallTo(vote, "llvm.amdgcn.ballot.i64") || !vote->hasOneUse() ||
      vote->getParent() != br->getParent()) return nullptr;
  return vote;
}

// A complete noncausal tile has no empty-row test. The wave-wide OR of
// (max(row0, row1) > limit) is unchanged by either XOR max round. Keep the
// exact maxima for the rebase path, including the unconditional first tile.
bool delayScalarMax(Loop &loop) {
  auto *bb = loop.getHeader();
  auto *br = dyn_cast<CondBrInst>(bb->getTerminator());
  if (!br) return false;
  auto *slow = br->getSuccessor(0);
  if (!loop.contains(slow) || slow->getSinglePredecessor() != bb ||
      slow->getSingleSuccessor() != br->getSuccessor(1)) return false;
  auto *vote = rebaseVote(br);
  if (!vote) return false;
  auto *over = dyn_cast<FCmpInst>(vote->getArgOperand(0));
  if (!over || !over->hasOneUse() || over->getPredicate() != FCmpInst::FCMP_OGT ||
      !isa<ConstantFP>(over->getOperand(1))) return false;
  auto *both = dyn_cast<CallInst>(over->getOperand(0));
  if (!both || !maxnum(both) || !both->hasOneUse() || !both->getType()->isFloatTy() ||
      both->getParent() != bb) return false;

  SmallPtrSet<Instruction *, 16> moves;
  Instruction *local[2];
  for (unsigned j : {0u, 1u}) {
    auto *peak = dyn_cast<Instruction>(both->getArgOperand(j));
    if (!peak) return false;
    for (auto *u : peak->users()) {
      auto *use = dyn_cast<Instruction>(u);
      if (use != both && (!use || use->getParent() != slow || isa<PHINode>(use)))
        return false;
    }
    auto *root = peak;
    for (unsigned mask : {32u, 16u}) {
      if (!maxnum(root) || (root != peak && !root->hasNUses(2))) return false;
      auto *x = dyn_cast<Instruction>(root->getOperand(0));
      auto *bits = dyn_cast<BitCastInst>(root->getOperand(1));
      if (!x || !bits || !bits->hasOneUse()) return false;
      auto *ds = dyn_cast<CallInst>(bits->getOperand(0));
      if (!ir::isCallTo(ds, "llvm.amdgcn.ds.bpermute") || !ds->hasOneUse() ||
          !xorLane(ds->getArgOperand(0), mask)) return false;
      auto *src = dyn_cast<BitCastInst>(ds->getArgOperand(1));
      if (!src || !src->hasOneUse() || src->getOperand(0) != x) return false;
      Instruction *round[] = {src, ds, bits, root};
      for (auto *i : round)
        if (i->getParent() != bb || !moves.insert(i).second) return false;
      root = x;
    }
    if (!maxnum(root)) return false;
    local[j] = root;
  }
  // All intermediate users belong to the matched chains. Preserve their
  // relative order even when the two rows were interleaved by LLVM.
  for (unsigned j : {0u, 1u}) both->setArgOperand(j, local[j]);
  auto dest = slow->getFirstInsertionPt();
  for (auto &i : llvm::make_early_inc_range(*bb))
    if (moves.contains(&i)) i.moveBefore(dest);
  return true;
}

// For each row, the previous empty flag is identical on the four peers.
// Wave OR of (score > threshold || (empty && score != -inf)) is invariant
// under the XOR max rounds. A skipped round never changes the empty flag.
bool delayMax(Loop &loop, Instruction *local, Instruction *peak) {
  auto *bb = peak->getParent();
  auto *br = dyn_cast<CondBrInst>(bb->getTerminator());
  if (!br || !loop.contains(br->getSuccessor(0)) || local->getParent() != bb || !local->comesBefore(peak)) return false;
  auto *slow = br->getSuccessor(0);
  auto *fast = br->getSuccessor(1);
  auto *join = fast->getSingleSuccessor();
  if (!join || slow->getSingleSuccessor() != join ||
      slow->getSinglePredecessor() != bb || fast->getSinglePredecessor() != bb) return false;
  auto *vote = rebaseVote(br);
  if (!vote) return false;
  Value *over, *became;
  if (!match(vote->getArgOperand(0), m_Or(m_Value(over), m_Value(became)))) return false;
  auto *threshold = dyn_cast<FCmpInst>(over);
  auto *valid = dyn_cast<ICmpInst>(became);
  if (!threshold || threshold->getPredicate() != FCmpInst::FCMP_OGT ||
      !isa<ConstantFP>(threshold->getOperand(1)) || !maxnum(threshold->getOperand(0)) ||
      !valid || valid->getPredicate() != ICmpInst::ICMP_NE ||
      !match(valid->getOperand(1), m_Zero())) return false;
  Value *empty, *present;
  if (!match(valid->getOperand(0), m_BitCast(m_And(m_Value(empty), m_Value(present)))))
    return false;
  auto *prior = dyn_cast<FCmpInst>(empty);
  auto *now = dyn_cast<FCmpInst>(present);
  if (!prior || prior->getPredicate() != FCmpInst::FCMP_OEQ || !negInf(prior->getOperand(1)) ||
      !now || now->getPredicate() != FCmpInst::FCMP_ONE || !negInf(now->getOperand(1)) ||
      now->getOperand(0) != peak) return false;
  auto *old = dyn_cast<ShuffleVectorInst>(prior->getOperand(0));
  if (!old || old->getShuffleMask() != ArrayRef<int>({0, 1})) return false;

  auto *horizontal = cast<CallInst>(threshold->getOperand(0));
  SmallVector<Instruction *> tests{now};
  PHINode *merge[2] = {};
  CallInst *update[2] = {};
  ShuffleVectorInst *extract[2] = {};
  SmallPtrSet<Value *, 32> seen;
  for (unsigned j : {0u, 1u}) {
    auto *part = dyn_cast<ExtractElementInst>(horizontal->getArgOperand(j));
    if (!part || part->getVectorOperand() != peak ||
        !match(part->getIndexOperand(), m_SpecificInt(j))) return false;
    tests.push_back(part);
    for (auto &p : join->phis()) {
      if (p.getNumIncomingValues() != 2 || !p.hasOneUse()) continue;
      auto *f = dyn_cast<ShuffleVectorInst>(p.getIncomingValueForBlock(fast));
      auto *s = dyn_cast<ShuffleVectorInst>(p.getIncomingValueForBlock(slow));
      if (!f || !s || f->getOperand(0) != peak || s->getOperand(0) != peak ||
          f->getShuffleMask().size() != 1 || f->getMaskValue(0) != (int)j ||
          f->getShuffleMask() != s->getShuffleMask() || !f->hasOneUse()) continue;
      auto *m = dyn_cast<CallInst>(*p.user_begin());
      if (!m || !maxnum(m) || m->getArgOperand(0) != old->getOperand(j) ||
          m->getArgOperand(1) != &p) return false;
      extract[j] = f;
      merge[j] = &p;
      update[j] = m;
    }
    if (!merge[j]) return false;
  }
  if (peak->getNumUses() != 7) return false;
  // Both rows must be the very same loop-carried array, initially empty,
  // and fed back in order. Its actual f32 values may not escape to users.
  auto *state = dyn_cast<ExtractValueInst>(old->getOperand(0));
  auto *phi = state ? dyn_cast<PHINode>(state->getAggregateOperand()) : nullptr;
  if (!phi || phi->getParent() != loop.getHeader() || phi->getNumIncomingValues() != 2 ||
      !loop.getLoopPreheader() || !loop.getLoopLatch()) return false;
  auto *init = dyn_cast<Constant>(phi->getIncomingValueForBlock(loop.getLoopPreheader()));
  Value *next = phi->getIncomingValueForBlock(loop.getLoopLatch());
  for (unsigned j : {1u, 0u}) {
    auto *put = dyn_cast<InsertValueInst>(next);
    auto *row = dyn_cast<ExtractValueInst>(old->getOperand(j));
    if (!init || !negInf(init->getAggregateElement(j)) ||
        !put || put->getIndices() != ArrayRef<unsigned>(j) ||
        put->getInsertedValueOperand() != update[j] ||
        !row || row->getAggregateOperand() != phi ||
        row->getIndices() != ArrayRef<unsigned>(j)) return false;
    next = put->getAggregateOperand();
    seen.insert(update[j]);
  }
  for (auto *m : update) {
    seen.erase(m);
    if (!markerOnly(m, seen)) return false;
  }

  // Only relocate the pure two-round shuffle DAG. No outside user of an
  // intermediate may lose its dominating definition.
  SmallVector<Instruction *> sequence;
  for (auto *i = local->getNextNode();; i = i->getNextNode()) {
    if (!isa<BitCastInst, InsertElementInst, ExtractElementInst>(i) &&
        !maxnum(i) && !ir::isCallTo(i, "llvm.amdgcn.ds.bpermute")) return false;
    sequence.push_back(i);
    if (i == peak) break;
    for (auto *user : i->users()) {
      auto *u = dyn_cast<Instruction>(user);
      if (!u || u->getParent() != bb || peak->comesBefore(u)) return false;
    }
  }
  for (auto *test : tests) test->replaceUsesOfWith(peak, local);
  // Scalarize (<2 x i1> -> bitcast i2 -> icmp ne 0) into chained scalar ORs
  // directly into the ballot input: ((threshold || row0Became) || row1Became),
  // preventing SLPVectorizer from re-packing into <2 x i1> -> i2.
  if (auto *voteOr = dyn_cast<BinaryOperator>(vote->getArgOperand(0));
      voteOr && voteOr->getOpcode() == Instruction::Or) {
    IRBuilder<> vb(voteOr);
    Value *negInfVal = ConstantFP::getInfinity(vb.getFloatTy(), true);
    Value *acc = threshold;
    for (unsigned j : {0u, 1u}) {
      Value *oldRow = old->getOperand(j);
      if (auto *vty = dyn_cast<FixedVectorType>(oldRow->getType());
          vty && vty->getNumElements() == 1)
        oldRow = vb.CreateExtractElement(oldRow, uint64_t(0));
      Value *locRow = vb.CreateExtractElement(local, uint64_t(j));
      Value *rowBecame = vb.CreateAnd(
          vb.CreateFCmpOEQ(oldRow, negInfVal),
          vb.CreateFCmpONE(locRow, negInfVal));
      acc = vb.CreateOr(acc, rowBecame);
    }
    voteOr->replaceAllUsesWith(acc);
    RecursivelyDeleteTriviallyDeadInstructions(voteOr);
  }
  auto dest = slow->getFirstInsertionPt();
  for (auto *i : sequence) i->moveBefore(dest);
  for (unsigned j : {0u, 1u}) {
    auto *m = update[j];
    auto *p = merge[j];
    m->replaceAllUsesWith(p);
    m->setArgOperand(1, p->getIncomingValueForBlock(slow));
    m->moveBefore(slow->getTerminator()->getIterator());
    p->setIncomingValueForBlock(slow, m);
    p->setIncomingValueForBlock(fast, m->getArgOperand(0));
    extract[j]->eraseFromParent();
  }
  return true;
}

// Match the clipped inclusive row boundary emitted by causal mask lowering.
// A truncation is safe here only when start <= end < (start | 127).
// Both guards must refer to the same coordinates as the subtraction.
bool clippedRows(Value *rows) {
  auto *lower = dyn_cast<SelectInst>(rows);
  if (!lower || !match(lower->getTrueValue(), m_AllOnes())) return false;
  Value *candidate = lower->getFalseValue(), *clipped, *padding;
  if (match(candidate, m_SMin(m_Value(clipped), m_Value(padding)))) {
    // The peeled tile also clamps to validKeys - 1. Prove the new lower
    // bound before creating the NSW subtractions in foldMaskImmediates.
    auto *last = getSplatValue(padding);
    Value *count;
    if (!last || !match(last, m_Add(m_Value(count), m_AllOnes())) ||
        !computeKnownBits(count, lower->getDataLayout()).isNonNegative()) return false;
    candidate = clipped;
  }
  auto *upper = dyn_cast<SelectInst>(candidate);
  if (!upper || !match(upper->getFalseValue(), m_SpecificInt(127))) return false;
  if (!lower->getCondition()->getType()->isVectorTy() ||
      !upper->getCondition()->getType()->isVectorTy()) return false;
  Value *ends, *starts;
  if (!match(upper->getTrueValue(), m_Trunc(m_Sub(m_Value(ends), m_Value(starts)))))
    return false;
  unsigned width = cast<FixedVectorType>(rows->getType())->getNumElements();
  // SLP can either pack two scalar comparisons or compare the packed
  // coordinates. Check each lane against the exact bound in both forms.
  auto signedLess = [](Value *condition, unsigned i, Value *lhs) -> Value * {
    if (auto *cmp = dyn_cast<ICmpInst>(condition)) {
      if (cmp->getPredicate() == ICmpInst::ICMP_SLT &&
          findScalarElement(cmp->getOperand(0), i) == lhs)
        return findScalarElement(cmp->getOperand(1), i);
    } else if (auto *cmp = dyn_cast_or_null<ICmpInst>(findScalarElement(condition, i))) {
      if (cmp->getPredicate() == ICmpInst::ICMP_SLT && cmp->getOperand(0) == lhs)
        return cmp->getOperand(1);
    }
    return nullptr;
  };
  for (unsigned i = 0; i < width; ++i) {
    auto *end = findScalarElement(ends, i);
    auto *start = findScalarElement(starts, i);
    if (!end || !start || signedLess(lower->getCondition(), i, end) != start) return false;
    auto *hi = signedLess(upper->getCondition(), i, end);
    Value *base;
    if (!hi || !match(hi, m_Or(m_Value(base), m_SpecificInt(127)))) return false;
    if (base != start) {
      // InstCombine drops the rounding AND from (start | 127). Any
      // additional bits removed by that AND must already be known zero.
      uint64_t mask;
      if (!base->getType()->isIntegerTy(64) ||
          !match(start, m_And(m_Specific(base), m_ConstantInt(mask))) ||
          (computeKnownBits(base, lower->getDataLayout()).getMaxValue().getZExtValue() &
           ~(mask | 127ULL))) return false;
    }
  }
  return true;
}

// Follow one column through SLP's vector views. Collect constant ORs but
// keep the dynamic base intact. Reject poison lanes and unknown operations.
Value *columnBase(Value *v, unsigned lane, unsigned &offset, uint64_t &laneMask) {
  for (unsigned depth = 0; depth < 32; ++depth) {
    if (auto *s = dyn_cast<ShuffleVectorInst>(v)) {
      int idx = s->getMaskValue(lane);
      auto *ty = dyn_cast<FixedVectorType>(s->getOperand(0)->getType());
      if (idx < 0 || !ty) return nullptr;
      v = s->getOperand(unsigned(idx) / ty->getNumElements());
      lane = unsigned(idx) % ty->getNumElements();
    } else if (auto *ins = dyn_cast<InsertElementInst>(v)) {
      auto *idx = dyn_cast<ConstantInt>(ins->getOperand(2));
      if (!idx) return nullptr;
      v = ins->getOperand(idx->equalsInt(lane) ? 1 : 0);
    } else if (auto *trunc = dyn_cast<TruncInst>(v)) {
      v = trunc->getOperand(0);
    } else if (auto *call = dyn_cast<CallInst>(v); call && identity(call, "=v,0,i")) {
      v = call->getArgOperand(0);
    } else if (v->getType()->isVectorTy() && match(v, m_And(m_Value(), m_Constant()))) {
      // SLP can pack the same scalar AND with unmasked lanes.
      auto *op = cast<Operator>(v);
      auto *mask = dyn_cast_or_null<ConstantInt>(
          cast<Constant>(op->getOperand(1))->getAggregateElement(lane));
      if (!mask) return nullptr;
      laneMask &= mask->getValue().sextOrTrunc(64).getZExtValue();
      v = op->getOperand(0);
    } else if (match(v, m_Or(m_Value(), m_Constant()))) {
      auto *op = cast<Operator>(v);
      auto *c = cast<Constant>(op->getOperand(1));
      auto *bits = dyn_cast_or_null<ConstantInt>(
          c->getType()->isVectorTy() ? c->getAggregateElement(lane) : c);
      if (!bits || bits->getValue().ugt(127)) return nullptr;
      offset |= bits->getZExtValue() & laneMask;
      v = op->getOperand(0);
    } else {
      return v->getType()->isIntegerTy() ? v : nullptr;
    }
  }
  return nullptr;
}

// lshr(zext(tid), k) and zext(lshr(tid, k)) have identical low bits.
static bool sameColumnIndex(Value *a, Value *b) {
  if (a == b) return true;
  Value *x, *y;
  uint64_t i, j;
  return match(a, m_LShr(m_Value(x), m_ConstantInt(i))) &&
         match(b, m_LShr(m_Value(y), m_ConstantInt(j))) && i == j &&
         (match(x, m_ZExt(m_Specific(y))) || match(y, m_ZExt(m_Specific(x))));
}

// Compare (row - laneBase - half * 64) with a small immediate instead of
// keeping the column vector live. Derive both lane permutations from SSA.
bool foldMaskImmediates(ICmpInst &cmp) {
  if (cmp.getPredicate() != ICmpInst::ICMP_SLT && cmp.getPredicate() != ICmpInst::ICMP_SGT)
    return false;
  auto *rows = dyn_cast<ShuffleVectorInst>(cmp.getOperand(0));
  if (!rows || rows->getType() != FixedVectorType::get(Type::getInt32Ty(cmp.getContext()), 64))
    return false;
  auto *rowTy = dyn_cast<FixedVectorType>(rows->getOperand(0)->getType());
  if (!rowTy || rowTy->getNumElements() != 2 || !clippedRows(rows->getOperand(0))) return false;
  Value *cols = cmp.getOperand(1), *raw;
  unsigned first = 0;
  uint64_t firstMask = UINT64_MAX;
  auto *base = columnBase(cols, 0, first, firstMask);
  uint64_t bits;
  if (!base || !match(base, m_And(m_Value(raw), m_ConstantInt(bits))) ||
      bits >= 64 || (bits & firstMask) != bits)
    return false;
  auto possible = computeKnownBits(raw, cmp.getDataLayout()).getMaxValue().getLimitedValue();
  // With swizzled rows, PRE can merge the thread index from the full and
  // masked Q copy paths before the lane shift. Recover only bits proven
  // zero on every incoming edge when value tracking stops at that PHI.
  Value *index;
  uint64_t shift;
  if (match(raw, m_LShr(m_Value(index), m_ConstantInt(shift))) &&
      index->getType()->getIntegerBitWidth() <= 64 && shift < 64) {
    if (auto *phi = dyn_cast<PHINode>(index)) {
      uint64_t incomingBits = 0;
      for (Value *v : phi->incoming_values())
        incomingBits |= computeKnownBits(v, cmp.getDataLayout()).getMaxValue().getZExtValue();
      possible &= incomingBits >> shift;
    }
  }
  SmallVector<int> indices;
  SmallVector<uint32_t> offsets;
  unsigned width = rowTy->getNumElements();
  for (int row : rows->getShuffleMask()) {
    if (row < 0 || unsigned(row) >= width) return false;
    unsigned offset = 0;
    uint64_t laneMask = UINT64_MAX;
    auto *source = columnBase(cols, offsets.size(), offset, laneMask);
    if (!source) return false;
    uint64_t scalarMask;
    Value *unmasked;
    if (match(source, m_And(m_Value(unmasked), m_ConstantInt(scalarMask)))) {
      laneMask &= scalarMask;
      source = unmasked;
    }
    // SLP may omit the AND if the OR already sets all non-base bits.
    if (!sameColumnIndex(source, raw) || (bits & laneMask) != bits ||
        (possible & laneMask & ~(bits | offset))) return false;
    if (bits & offset) return false;
    indices.push_back(row + (offset >= 64 ? width : 0));
    offsets.push_back(offset % 64);
  }
  IRBuilder<> b(&cmp);
  auto *splat = b.CreateVectorSplat(width, b.CreateTruncOrBitCast(base, b.getInt32Ty()));
  auto *low = b.CreateNSWSub(rows->getOperand(0), splat, "mask.relative");
  auto *high = b.CreateNSWSub(low, ConstantVector::getSplat(
      rowTy->getElementCount(), b.getInt32(64)), "mask.relative.high");
  cmp.setOperand(0, b.CreateShuffleVector(low, high, indices));
  cmp.setOperand(1, ConstantDataVector::get(cmp.getContext(), offsets));
  return true;
}

bool isWave64Kernel(const Function &f) {
  StringRef features = f.getFnAttribute("target-features").getValueAsString();
  return f.getCallingConv() == CallingConv::AMDGPU_KERNEL &&
         !f.hasFnAttribute(Attribute::StrictFP) && !f.hasFnAttribute(Attribute::OptimizeNone) &&
         !features.contains("+wavefrontsize32") && !features.contains("-wavefrontsize64");
}

bool matchesTarget(const Function &f, const HWSpecification &hw) {
  StringRef cpu = f.getFnAttribute("target-cpu").getValueAsString();
  return hw.getWarpsize() == 64 && !hw.getLLVMArch().empty() &&
         (cpu.empty() || hw.getLLVMArch() == cpu);
}

struct AttentionLoopPass : OptionalPassInfoMixin<AttentionLoopPass> {
  AttentionLoopOptions options;
  explicit AttentionLoopPass(AttentionLoopOptions opts) : options(opts) {}

  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am) {
    if (!isWave64Kernel(f) || !f.hasFnAttribute("weft.softmax_fragments") ||
        f.hasFnAttribute("weft.attention_loop"))
      return PreservedAnalyses::all();
    using mlir::weft::WeftDType;
    const auto *hw = options.hardware;
    if (hw && !matchesTarget(f, *hw)) hw = nullptr;
    const bool matrixReads = hw && hw->supportsMatrixLoad(32, 16, WeftDType::f16);
    const bool mma = hw && hw->supportsMMA(16, 16, 16, WeftDType::f16, WeftDType::f32);
    const bool mov64 = mma && hw->supportsVMovB64() && !options.disableAccInitMov64;
    const bool interleave = mma && matrixReads && !options.disablePVPackInterleave &&
        f.getFnAttribute("weft.softmax_fragments").getValueAsString() == "fragment";
    unsigned addr = 0, init = 0, lazy = 0, pv = 0;
    for (auto *loop : am.getResult<LoopAnalysis>(f).getLoopsInPreorder()) {
      if (!loop->isInnermost()) continue;
      bool hasMMA = false;
      Instruction *local = nullptr, *peak = nullptr;
      for (auto *bb : loop->blocks()) {
        for (auto &i : *bb) {
          if (auto *a = ir::getInlineAsm(&i); a &&
              mlir::weft::isRegisterMMA(a->getAsmString(), a->getConstraintString()))
            hasMMA = true;
          if (!options.deferLaneMax || !maxnum(&i) ||
              i.getType() != FixedVectorType::get(Type::getFloatTy(f.getContext()), 2))
            continue;
          auto *x = matchRound(matchRound(&i, 32), 16);
          if (x && maxnum(x)) { local = x; peak = &i; }
        }
      }
      // Address sharing, accumulator init and PV scheduling have their own
      // proofs. Scalarized or disabled lazy rebasing must not suppress them.
      if (!hasMMA) continue;
      // Strip eligible address identities before matching the V read window.
      // With unpermuted V (layout 3.4), these can occur between matrix reads
      // and would otherwise look like unrelated side effects to the scheduler.
      if (hw && !options.disableAddressHoist && f.hasFnAttribute(ir::RegisterLifetimesMarker))
        addr += shareAddresses(*loop, *hw, matrixReads);
      if (interleave)
        for (auto *bb : loop->blocks()) pv += interleavePVPacks(*bb);
      if (matrixReads)
        for (auto *bb : loop->blocks()) pinMatrixReadBurstOrder(*bb);
      if (mov64) init += initializeQK(*loop);
      if (options.deferLaneMax)
        lazy += local ? delayMax(*loop, local, peak) : delayScalarMax(*loop);
    }
    errs() << "Attention loop: " << f.getName() << ": addresses=" << addr
           << " qk-init=" << init
           << " defer-max=" << lazy << " pv-packs=" << pv << '\n';
    if (!(addr || init || lazy || pv)) return PreservedAnalyses::all();
    f.addFnAttr("weft.attention_loop", "v1");
    return PreservedAnalyses::none();
  }
};
} // namespace

bool mlir::weft::optimizeAttentionLoops(llvm::Module &module, AttentionLoopOptions options) {
  llvm::FunctionAnalysisManager am;
  am.registerPass([] { return llvm::PassInstrumentationAnalysis(); });
  am.registerPass([] { return llvm::DominatorTreeAnalysis(); });
  am.registerPass([] { return llvm::LoopAnalysis(); });
  AttentionLoopPass pass(options);
  bool changed = false;
  for (auto &f : module)
    if (!f.isDeclaration()) changed |= !pass.run(f, am).areAllPreserved();
  return changed;
}

bool mlir::weft::foldRelativeMaskImmediates(llvm::Module &module,
                                            const HWSpecification &hardware) {
  if (!hardware.supportsInlineMaskOffsets()) return false;
  unsigned masks = 0;
  for (auto &f : module) {
    // The clipped bounds and column map are proven from SSA, independently
    // of whether the optional softmax fragment scheduler ran.
    if (f.isDeclaration() || !isWave64Kernel(f) || !matchesTarget(f, hardware)) continue;
    // A peeled partial tile is outside the KV loop after unrolling.
    for (auto &bb : f)
      for (auto &i : bb)
        if (auto *cmp = dyn_cast<ICmpInst>(&i)) masks += foldMaskImmediates(*cmp);
  }
  errs() << "Relative mask immediates: " << masks << " comparisons\n";
  return masks != 0;
}
