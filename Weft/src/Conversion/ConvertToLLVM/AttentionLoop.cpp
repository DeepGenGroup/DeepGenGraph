// Late LLVM transforms for the wave64 attention pipeline. Match the actual
// dataflow after operand localization, never textual SSA names or block IDs.
#include "Conversion/ConvertToLLVM/AttentionLoop.h"
#include "LateIRPatterns.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/Local.h"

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

// The producer localizes DMA offset arithmetic by inserting tied identity
// calls. Keep the last identity for a cheap immediate OR and for the second
// LDS bank. Let LICM share the more expensive paths, including K read bases.
unsigned shareAddresses(Loop &loop) {
  auto *pre = loop.getLoopPreheader();
  if (!pre) return 0;
  SmallPtrSet<CallInst *, 32> remove;
  SmallPtrSet<Value *, 32> seen;
  auto visit = [&](auto &self, Value *v) -> void {
    auto *i = dyn_cast<Instruction>(v);
    if (!i || !loop.contains(i) || !seen.insert(i).second) return;
    if (identity(i, "=v,0,i") && i->getType()->isIntegerTy(32)) {
      auto *call = cast<CallInst>(i);
      remove.insert(call);
      self(self, call->getArgOperand(0));
    } else if (isa<BinaryOperator, CastInst>(i)) {
      for (Value *input : i->operands()) self(self, input);
    }
  };
  for (auto *bb : loop.blocks()) {
    for (auto &i : *bb) {
      if (ir::dmaBytesPerLane(&i) == 8) {
        Value *offset = cast<CallInst>(i).getArgOperand(1);
        Value *step;
        if (match(offset, m_Or(m_Value(step), m_ConstantInt()))) {
          auto *anchor = dyn_cast<CallInst>(step);
          if (anchor && identity(anchor, "=v,0,i")) offset = anchor->getArgOperand(0);
        }
        visit(visit, offset);
      } else if (ir::isCallTo(&i, ir::MatrixReadM32x16)) {
        auto *gep = dyn_cast<GetElementPtrInst>(cast<CallInst>(i).getArgOperand(0));
        if (gep && isa<GlobalVariable>(gep->getPointerOperand()) && gep->getNumIndices() == 1)
          visit(visit, gep->getOperand(1));
      }
    }
  }
  for (auto *call : remove) {
    call->replaceAllUsesWith(call->getArgOperand(0));
    call->eraseFromParent();
  }
  unsigned count = remove.size();
  for (auto &i : make_early_inc_range(*loop.getHeader())) {
    if (!identity(&i, "=v,0")) continue;
    auto *id = dyn_cast<Instruction>(cast<CallInst>(i).getArgOperand(0));
    if (ir::isCallTo(id, "llvm.amdgcn.workitem.id.x") && loop.isLoopInvariant(id)) {
      i.moveBefore(pre->getTerminator()->getIterator());
      ++count;
    }
  }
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

// Move only across the register-only back half of P packing. Memory effects
// remain in exactly the same order. One V read leads each four-MMAC update.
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
  for (auto *i = packs[7]->getNextNode(); i != wait; i = i->getNextNode()) {
    if (ir::isPureInst(i) || sched(i, 4) || ir::isCallTo(i, "llvm.amdgcn.exp2.f32")) continue;
    auto *a = ir::getInlineAsm(i);
    if (!a) return false;
    if (a->getAsmString().empty() && a->getConstraintString() == "=v,0" &&
        cast<CallInst>(i)->doesNotAccessMemory()) continue;
    if (a->getAsmString() != "v_cvt_pkrtz_f16_f32 $0, $1, $2" ||
        a->getConstraintString() != "=v,v,v" || a->hasSideEffects()) return false;
  }
  // The original memory order is preserved only if no other access
  // separates the first eight reads from the first seven PV updates.
  for (auto *i = reads[0]; i != updates[27]; i = i->getNextNode()) {
    if (!i) return false;
    if (ir::isCallTo(i, ir::MatrixReadM32x16) || sched(i, 1030) ||
        ir::isPureInst(i) || llvm::is_contained(updates, i)) continue;
    return false;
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

// Trace the existing reduction through vector views, so the result is
// independent of the chain count or the permutation of the score fragment.
struct Row {
  Value *scores = nullptr;
  SmallVector<unsigned> indices;
  unsigned seeds = 0;

  bool collect(Value *v, unsigned lane, unsigned depth = 0) {
    if (depth > 64 || indices.size() + seeds > 32) return false;
    if (negInf(v)) { ++seeds; return true; }
    if (maxnum(v)) {
      auto *c = cast<CallInst>(v);
      return collect(c->getArgOperand(0), lane, depth+1) &&
             collect(c->getArgOperand(1), lane, depth+1);
    }
    if (auto *i = dyn_cast<InsertElementInst>(v)) {
      auto *idx = dyn_cast<ConstantInt>(i->getOperand(2));
      if (!idx) return false;
      return idx->equalsInt(lane) ? collect(i->getOperand(1), 0, depth+1)
                                  : collect(i->getOperand(0), lane, depth+1);
    }
    if (auto *e = dyn_cast<ExtractElementInst>(v)) {
      auto *idx = dyn_cast<ConstantInt>(e->getIndexOperand());
      return idx && idx->getLimitedValue() < 64 &&
             collect(e->getVectorOperand(), idx->getZExtValue(), depth+1);
    }
    if (auto *s = dyn_cast<ShuffleVectorInst>(v)) {
      int idx = s->getMaskValue(lane);
      auto *ty = dyn_cast<FixedVectorType>(s->getOperand(0)->getType());
      if (!ty || idx < 0) return false;
      unsigned width = ty->getNumElements();
      return collect(s->getOperand(idx / width), idx % width, depth+1);
    }
    if (v->getType() != FixedVectorType::get(Type::getFloatTy(v->getContext()), 64) ||
        (scores && scores != v)) return false;
    scores = v;
    indices.push_back(lane);
    return true;
  }

  Value *build(IRBuilder<> &b) {
    SmallVector<Value *> level;
    llvm::sort(indices);
    for (auto idx : indices)
      level.push_back(b.CreateExtractElement(scores, b.getInt64(idx)));
    level.push_back(ConstantFP::getInfinity(b.getFloatTy(), true));
    auto peak = [&](Value *x, Value *y) {
      return b.CreateBinaryIntrinsic(Intrinsic::maxnum, x, y);
    };
    // 33 -> 11 -> 5 -> 3 -> 1. Keep the original -inf seed for NaNs.
    while (level.size() > 1) {
      SmallVector<Value *> next;
      unsigned k = 0;
      for (; k+2 < level.size(); k+=3)
        next.push_back(peak(peak(level[k], level[k+1]), level[k+2]));
      next.append(level.begin()+k, level.end());
      level.swap(next);
    }
    return level.front();
  }
};

bool buildTree(Instruction *local) {
  Row rows[2];
  for (unsigned j : {0u, 1u})
    if (!rows[j].collect(local, j) || rows[j].indices.size() != 32 ||
        rows[j].seeds != 1) return false;
  IRBuilder<> b(local);
  auto *first = b.CreateInsertElement(PoisonValue::get(local->getType()),
                                      rows[0].build(b), b.getInt64(0));
  auto *result = b.CreateInsertElement(first, rows[1].build(b), b.getInt64(1), "row.max");
  local->replaceAllUsesWith(result);
  RecursivelyDeleteTriviallyDeadInstructions(local);
  return true;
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

  Value *first, *voted;
  if (!match(br->getCondition(), m_Or(m_Value(first), m_Value(voted)))) return false;
  SmallPtrSet<Value *, 32> uniform;
  auto *any = dyn_cast<ICmpInst>(voted);
  if (!ir::isWorkgroupUniform(first, uniform) || !any ||
      any->getPredicate() != ICmpInst::ICMP_NE || !match(any->getOperand(1), m_Zero()))
    return false;
  auto *vote = dyn_cast<CallInst>(any->getOperand(0));
  if (!ir::isCallTo(vote, "llvm.amdgcn.ballot.i64")) return false;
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
  auto *upper = dyn_cast<SelectInst>(lower->getFalseValue());
  if (!upper || !match(upper->getFalseValue(), m_SpecificInt(127))) return false;
  if (!lower->getCondition()->getType()->isVectorTy() ||
      !upper->getCondition()->getType()->isVectorTy()) return false;
  Value *ends, *starts;
  if (!match(upper->getTrueValue(), m_Trunc(m_Sub(m_Value(ends), m_Value(starts)))))
    return false;
  unsigned width = cast<FixedVectorType>(rows->getType())->getNumElements();
  for (unsigned i = 0; i < width; ++i) {
    auto *end = findScalarElement(ends, i);
    auto *start = findScalarElement(starts, i);
    auto *lo = dyn_cast_or_null<ICmpInst>(findScalarElement(lower->getCondition(), i));
    auto *hi = dyn_cast_or_null<ICmpInst>(findScalarElement(upper->getCondition(), i));
    if (!end || !start || !lo || !hi || lo->getPredicate() != ICmpInst::ICMP_SLT ||
        hi->getPredicate() != ICmpInst::ICMP_SLT || lo->getOperand(0) != end ||
        hi->getOperand(0) != end || lo->getOperand(1) != start ||
        !match(hi->getOperand(1), m_Or(m_Specific(start), m_SpecificInt(127))))
      return false;
  }
  return true;
}

// Follow one column through SLP's vector views. Collect constant ORs but
// keep the dynamic base intact. Reject poison lanes and unknown operations.
Value *columnBase(Value *v, unsigned lane, unsigned &offset) {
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
    } else if (match(v, m_Or(m_Value(), m_Constant()))) {
      auto *op = cast<Operator>(v);
      auto *c = cast<Constant>(op->getOperand(1));
      auto *bits = dyn_cast_or_null<ConstantInt>(
          c->getType()->isVectorTy() ? c->getAggregateElement(lane) : c);
      if (!bits || bits->getValue().ugt(127)) return nullptr;
      offset |= bits->getZExtValue();
      v = op->getOperand(0);
    } else {
      return v->getType()->isIntegerTy() ? v : nullptr;
    }
  }
  return nullptr;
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
  auto *base = columnBase(cols, 0, first);
  uint64_t bits;
  if (!base || !match(base, m_And(m_Value(raw), m_ConstantInt(bits))) || bits >= 64)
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
    auto *source = columnBase(cols, offsets.size(), offset);
    // SLP may omit the AND if the OR already sets all non-base bits.
    if (source != base && !(source == raw && !(possible & ~(bits | offset)))) return false;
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

bool isWave64Attention(const Function &f) {
  return f.getCallingConv() == CallingConv::AMDGPU_KERNEL &&
         !f.hasFnAttribute(Attribute::StrictFP) && f.hasFnAttribute("weft.softmax_fragments") &&
         !f.getFnAttribute("target-features").getValueAsString().contains("+wavefrontsize32");
}

struct AttentionLoopPass : OptionalPassInfoMixin<AttentionLoopPass> {
  AttentionLoopOptions options;
  explicit AttentionLoopPass(AttentionLoopOptions opts) : options(opts) {}

  PreservedAnalyses run(Function &f, FunctionAnalysisManager &am) {
    if (!isWave64Attention(f) || f.hasFnAttribute("weft.attention_loop"))
      return PreservedAnalyses::all();
    unsigned addr = 0, init = 0, tree = 0, lazy = 0, pv = 0;
    for (auto *loop : am.getResult<LoopAnalysis>(f).getLoopsInPreorder()) {
      if (!loop->isInnermost()) continue;
      Instruction *local = nullptr, *peak = nullptr;
      for (auto *bb : loop->blocks()) {
        for (auto &i : *bb) {
          if (!maxnum(&i) || i.getType() != FixedVectorType::get(Type::getFloatTy(f.getContext()), 2))
            continue;
          auto *x = matchRound(matchRound(&i, 32), 16);
          if (x && maxnum(x)) { local = x; peak = &i; }
        }
      }
      if (!local) continue;
      // Strip eligible address identities before matching the V read window.
      // With unpermuted V (layout 3.4), these can occur between matrix reads
      // and would otherwise look like unrelated side effects to the scheduler.
      if (options.selectiveAddressHoist) addr += shareAddresses(*loop);
      if (options.interleavePVPacks && f.getFnAttribute("weft.softmax_fragments").getValueAsString() == "fragment")
        for (auto *bb : loop->blocks()) pv += interleavePVPacks(*bb);
      if (options.qkInitMov64) init += initializeQK(*loop);
      if (options.deferLaneMax) lazy += delayMax(*loop, local, peak);
      if (options.localReduceTree == 3) tree += buildTree(local);
    }
    errs() << "Attention loop: " << f.getName() << ": addresses=" << addr
           << " qk-init=" << init << " max-tree=" << tree
           << " defer-max=" << lazy << " pv-packs=" << pv << '\n';
    if (!(addr || init || tree || lazy || pv)) return PreservedAnalyses::all();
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

bool mlir::weft::foldRelativeMaskImmediates(llvm::Module &module) {
  unsigned masks = 0;
  for (auto &f : module) {
    if (f.isDeclaration() || !isWave64Attention(f)) continue;
    DominatorTree dt(f);
    LoopInfo loops(dt);
    for (auto *loop : loops.getLoopsInPreorder()) {
      if (!loop->isInnermost()) continue;
      for (auto *bb : loop->blocks())
        for (auto &i : *bb)
          if (auto *cmp = dyn_cast<ICmpInst>(&i)) masks += foldMaskImmediates(*cmp);
    }
  }
  errs() << "Relative mask immediates: " << masks << " comparisons\n";
  return masks != 0;
}
