// Schedule LDS -> register reads while MMA operands still have fragment types.
// Physical read2 selection and compiler guards are materialized in ThreadIR.
#include "Conversion/WeftToBase/Passes.h"
#include "Conversion/FragmentLDSPrefetch.h"
#include "Conversion/ConvertToLLVM/RegisterMMAUtils.h"
#include "Conversion/VectorCanonicalization.h"
#include "Analysis/ScheduleAttrs.h"
#include "Analysis/SchedulingBudget.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <functional>

namespace mlir::weft {
namespace {
bool authored(Operation *op) {
  for (; op; op = op->getParentOp())
    if (hasPipelineScheduleAttr(op) || op->hasAttr("cpsat.preserve_schedule"))
      return true;
  return false;
}

bool sharedRead(Operation *op) {
  auto load = dyn_cast<LoadFragOp>(op);
  return load && cast<MemRefType>(load.getSource().getType()).getMemorySpaceAsInt() == 3;
}

bool candidate(LoadFragOp load) {
  return sharedRead(load) && !load.getResult().use_empty() &&
      llvm::all_of(load.getResult().getUses(), [&](OpOperand &use) {
        return isa<GemmFragOp>(use.getOwner()) && use.getOperandNumber() < 2 &&
               use.getOwner()->getBlock() == load->getBlock();
      });
}

bool localReduction(Operation *op) {
  if (auto reduce = dyn_cast<ReduceFragOp>(op))
    return reduce.getLaneExtent() == 1 && isMemoryEffectFree(op);
  return isa<arith::AddFOp, arith::MaxNumFOp, arith::MinNumFOp,
             arith::MaximumFOp, arith::MinimumFOp>(op);
}

// Hoist only checked address dependencies, never an FP producer, another load
// or a collective. A failed trial leaves both IR and its schedule untouched.
bool moveRead(LoadFragOp load, Operation *target) {
  llvm::SmallPtrSet<Operation *, 16> slice;
  SmallVector<Operation *> order;
  std::function<bool(Operation *)> collect = [&](Operation *op) {
    if (op->getBlock() != target->getBlock() || op->isBeforeInBlock(target)) return true;
    if (op == target) return false;
    if (!slice.insert(op).second) return true;
    if (op != load && (!isOrdinaryRegisterComputation(op) ||
        !llvm::all_of(op->getResultTypes(), [](Type t) {
          return t.isIndex() || isa<IntegerType, BaseMemRefType>(t);
        }))) return false;
    for (Value v : op->getOperands())
      if (auto *def = v.getDefiningOp())
        if (!collect(def)) return false;
    order.push_back(op);
    return true;
  };
  if (!collect(load)) return false;
  for (Operation *op : order) op->moveBefore(target);
  return true;
}

struct Stats { unsigned unrolled = 0, moved = 0, anchors = 0, reuseRegions = 0; };

// Finish the consumers of a shared B fragment together, before deciding how
// far ahead to issue its read. Row-major independent accumulators otherwise
// keep every B packet alive until the last row, regardless of prefetch distance.
// This runs before physical read2 pairs/guards exist. Only a straight-line,
// write-free fragment window is eligible; accumulator edges are never changed.
bool groupSharedB(SmallVectorImpl<Operation *> &region, Stats &stats) {
  if (region.empty() || region.size() > 4096) return false;
  llvm::SmallPtrSet<Operation *, 32> members(region.begin(), region.end());
  SmallVector<Operation *> mmas;
  DenseMap<Value, SmallVector<Operation *>> consumers;
  llvm::SmallPtrSet<Operation *, 32> packets;
  for (Operation *op : region) {
    if (auto mma = dyn_cast<GemmFragOp>(op)) {
      if (op->hasAttr(FragmentLDSAnchor) ||
          !isRegisterMMA(mma.getInstName(), mma.getInstConstraints())) return false;
      mmas.push_back(op);
      auto load = mma.getB().getDefiningOp<LoadFragOp>();
      if (!load || !members.contains(load) || !candidate(load) ||
          !llvm::all_of(load.getResult().getUses(), [&](OpOperand &use) {
            return use.getOperandNumber() == 1 && members.contains(use.getOwner());
          })) continue;
      consumers[mma.getB()].push_back(op);
      packets.insert(load);
    } else if (!sharedRead(op) && !isOrdinaryRegisterComputation(op)) {
      return false;
    }
  }
  if (mmas.size() > 256 || !llvm::any_of(consumers, [](auto &entry) {
        return entry.second.size() > 1;
      })) return false;

  SmallVector<Operation *> plan, mmaOrder;
  llvm::SmallPtrSet<Operation *, 32> emitted;
  // Plan each trial separately: an unavailable accumulator/address must not
  // partially move a read or pull in an unrelated MMA to make the trial work.
  auto emit = [&](Operation *root) {
    SmallVector<Operation *> pending;
    llvm::SmallPtrSet<Operation *, 32> seen;
    std::function<bool(Operation *)> collect = [&](Operation *op) {
      if (!members.contains(op) || emitted.contains(op)) return true;
      if (op != root && isa<GemmFragOp>(op)) return false;
      if (!seen.insert(op).second) return true;
      for (Value value : op->getOperands())
        if (Operation *def = value.getDefiningOp())
          if (!collect(def)) return false;
      pending.push_back(op);
      return true;
    };
    if (!collect(root)) return false;
    for (Operation *op : pending) {
      emitted.insert(op);
      plan.push_back(op);
      if (isa<GemmFragOp>(op)) mmaOrder.push_back(op);
    }
    return true;
  };
  for (Operation *mma : mmas) {
    if (emitted.contains(mma)) continue;
    if (!emit(mma)) return false;
    auto group = consumers.find(mma->getOperand(1));
    if (group == consumers.end()) continue;
    for (Operation *other : group->second)
      if (!emitted.contains(other)) emit(other);
  }
  if (llvm::equal(mmas, mmaOrder)) return false;
  for (Operation *op : region) if (!emit(op)) return false;
  if (plan.size() != region.size()) return false;

  // Do not trade one set of long-lived B values for another. Count all local
  // direct B packets, including packets with only one consumer.
  auto peakB = [&](ArrayRef<Operation *> order) {
    DenseMap<Value, unsigned> remaining;
    for (auto &entry : consumers) remaining[entry.first] = entry.second.size();
    uint64_t live = 0, peak = 0;
    for (Operation *op : order) {
      if (packets.contains(op)) live += scheduling::payloadWords(op->getResult(0).getType());
      peak = std::max(peak, live);
      if (isa<GemmFragOp>(op)) {
        Value b = op->getOperand(1);
        auto it = remaining.find(b);
        if (it != remaining.end() && --it->second == 0) live -= scheduling::payloadWords(b.getType());
      }
    }
    return peak;
  };
  if (peakB(plan) >= peakB(region)) return false;

  // Validate the complete SSA order before committing. External definitions
  // remain before the original window; no operation crosses its boundaries.
  DenseMap<Operation *, unsigned> positions;
  for (auto [i, op] : llvm::enumerate(plan)) positions[op] = i;
  for (Operation *op : plan)
    for (Value value : op->getOperands())
      if (Operation *def = value.getDefiningOp(); members.contains(def))
        if (positions[def] >= positions[op]) return false;
  Operation *end = region.back()->getNextNode();
  if (!end) return false;
  for (Operation *op : plan) op->moveBefore(end);
  region.assign(plan.begin(), plan.end());
  ++stats.reuseRegions;
  return true;
}

// Follow register dataflow, not textual stage numbers. An accumulator carried
// from a previous MMA epoch has already paid the startup cost. Packing and
// inserting fragments can hide that dependence at this level.
bool hasMMAProducer(Value value, Block *block,
                    llvm::function_ref<bool(Operation *)> accept) {
  SmallVector<Value> worklist{value};
  llvm::SmallPtrSet<Operation *, 32> seen;
  while (!worklist.empty() && seen.size() < 1024) {
    Operation *op = worklist.pop_back_val().getDefiningOp();
    if (!op || op->getBlock() != block || !seen.insert(op).second) continue;
    if (isa<GemmFragOp>(op)) {
      if (accept(op)) return true;
      continue;
    }
    if (!isOrdinaryRegisterComputation(op)) continue;
    llvm::append_range(worklist, op->getOperands());
  }
  return false;
}

void schedule(ArrayRef<Operation *> window, unsigned distance, Stats &stats,
              bool groupReuse) {
  SmallVector<Operation *> region(window.begin(), window.end());
  if (groupReuse) groupSharedB(region, stats);
  SmallVector<Operation *> mmas;
  SmallVector<LoadFragOp> loads;
  for (Operation *op : region) {
    if (isa<GemmFragOp>(op)) mmas.push_back(op);
    if (auto load = dyn_cast<LoadFragOp>(op); load && candidate(load)) loads.push_back(load);
  }
  if (mmas.empty()) return;
  bool startup = !hasMMAProducer(mmas.front()->getOperand(2),
      mmas.front()->getBlock(), [](Operation *) { return true; });
  for (auto load : loads) {
    auto first = llvm::find_if(mmas, [&](Operation *mma) {
      return mma->getOperand(0) == load.getResult() || mma->getOperand(1) == load.getResult();
    });
    unsigned consumer = first - mmas.begin();
    if (first == mmas.end() || consumer == 0) continue;
    unsigned start = consumer > distance ? consumer - distance : 0;
    // Bound only a fresh accumulation's startup. Applying this at every wait
    // drains the steady-state read window and repeats a one-pair lgkmcnt(0)
    // startup for every tile. Carried accumulators retain the full distance.
    if (startup && consumer > 1) start = std::max(1u, start);
    for (unsigned i = start; i < consumer; ++i) {
      Operation *anchor = mmas[i];
      bool moved = !load->isBeforeInBlock(anchor);
      if (moved && !moveRead(load, anchor)) continue;
      // Also protect overlap already exposed by the loop lookahead pass.
      if (!anchor->hasAttr(FragmentLDSAnchor)) {
        anchor->setAttr(FragmentLDSAnchor, UnitAttr::get(anchor->getContext()));
        ++stats.anchors;
      }
      stats.moved += moved;
      break;
    }
  }
}

// The wave64 latency-hiding target is eight independent MMAs. Estimate one
// new LDS operand per MMA (the other is often retained or shared). Use the
// tightest tile loop so the function-wide schedule also fits its busiest loop.
unsigned automaticDistance(func::FuncOp f) {
  unsigned distance = 8;
  bool found = false;
  f.walk([&](GemmFragOp mma) {
    found = true;
    unsigned free = scheduling::windowBudget(mma);
    unsigned words = free > scheduling::GlobalWords
        ? std::min(scheduling::LDSWords, free - scheduling::GlobalWords) : 0;
    for (Value operand : mma->getOperands().take_front(2)) {
      uint64_t width = scheduling::payloadWords(operand.getType());
      if (width) distance = std::min(distance, unsigned(words / width));
    }
  });
  return found ? distance : 0;
}

class PrefetchFragmentLDSPass
    : public PassWrapper<PrefetchFragmentLDSPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrefetchFragmentLDSPass)
  PrefetchFragmentLDSPass() = default;
  PrefetchFragmentLDSPass(const PrefetchFragmentLDSPass &other) : PassWrapper(other) {}
  PrefetchFragmentLDSPass(unsigned d, unsigned r) { distance = d; reductionDistance = r; }
  Option<unsigned> distance{*this, "distance", llvm::cl::init(0),
      llvm::cl::desc("Maximum independent MMAs ahead of the first consumer (0..8)")};
  Option<unsigned> reductionDistance{*this, "reduction-distance", llvm::cl::init(0),
      llvm::cl::desc("Read-ahead across lane-local reductions (0..8)")};
  StringRef getArgument() const final { return "weft-prefetch-fragment-lds"; }
  StringRef getDescription() const final { return "Overlap fragment LDS reads with independent register MMAs"; }
  void getDependentDialects(DialectRegistry &r) const final {
    r.insert<WeftDialect, affine::AffineDialect, arith::ArithDialect>();
  }
  void runOnOperation() final {
    auto f = getOperation();
    if (f.isExternal() || (!distance && !reductionDistance) || authored(f)) return;
    const bool automatic = distance == scheduling::Automatic;
    unsigned lead = automatic ? automaticDistance(f) : unsigned(distance);
    // Reductions need extra live inputs. Keep half the read-ahead window
    // across their dependency boundary, then clamp to the actual consumer.
    unsigned tail = automatic ? lead / 2 : unsigned(reductionDistance);
    if (lead > 8 || tail > 8) {
      f.emitError("fragment LDS prefetch distances must be 0..8");
      return signalPassFailure();
    }
    if (!lead && !tail) return;
    std::string config = std::to_string(lead) + ":" + std::to_string(tail);
    if (auto old = f->getAttrOfType<StringAttr>(FragmentLDSSchedule)) {
      if (old.getValue() != config) {
        f.emitError("conflicting fragment LDS prefetch distances"); signalPassFailure();
      }
      return;
    }
    Stats stats;
    bool groupReuse = true;
    for (StringRef name : {"strictfp", "llvm.strictfp", "optnone", "llvm.optnone",
                          "optimize_none", "llvm.optimize_none"})
      groupReuse &= !f->hasAttr(name);
    for (StringRef key : {"passthrough", "llvm.passthrough"})
      if (auto attrs = f->getAttrOfType<ArrayAttr>(key))
        for (Attribute attr : attrs) {
          if (auto pair = dyn_cast<ArrayAttr>(attr); pair && !pair.empty()) attr = pair[0];
          if (auto name = dyn_cast<StringAttr>(attr))
            groupReuse &= name.getValue() != "strictfp" && name.getValue() != "optnone";
        }
    // Expose only small MMA fragment loops, never the enclosing tile/DMA loop.
    // This is the unrolling otherwise performed after fragment lowering.
    SmallVector<affine::AffineForOp> loops;
    f.walk<WalkOrder::PostOrder>([&](affine::AffineForOp loop) {
      if (loop->hasAttr("weft.fragment_loop") && !authored(loop) &&
          loop.hasConstantBounds() &&
          loop.walk([](GemmFragOp) { return WalkResult::interrupt(); }).wasInterrupted())
        loops.push_back(loop);
    });
    uint64_t budget = 16384;
    for (auto loop : loops) {
      int64_t span;
      if (__builtin_sub_overflow(loop.getConstantUpperBound(), loop.getConstantLowerBound(), &span) || span <= 0)
        continue;
      uint64_t trips = (uint64_t(span) - 1) / loop.getStepAsInt() + 1;
      uint64_t size = 0, cost;
      loop.walk([&](Operation *) { ++size; });
      if (trips > 256 || __builtin_mul_overflow(size, trips - 1, &cost) || cost > budget) continue;
      if (succeeded(affine::loopUnrollFull(loop))) { budget -= cost; ++stats.unrolled; }
    }
    // Folding static fragment coordinates exposes real MMA uses and CSE
    // shares repeated reads before increasing their register live ranges.
    OpPassManager cleanup(func::FuncOp::getOperationName());
    cleanup.addPass(createVectorSafeCanonicalizerPass());
    cleanup.addPass(createCSEPass());
    if (failed(runPipeline(cleanup, f))) return signalPassFailure();

    auto runWindow = [&](unsigned d, bool reductions) {
      if (!d) return;
      f.walk([&](Block *block) {
        SmallVector<Operation *> region;
        bool hasReduction = false;
        auto flush = [&](Operation *boundary = nullptr) {
          unsigned effective = d;
          // The lane-local part of a fragment reduction is exposed only later
          // in ThreadIR. Reserve its shorter read-ahead window now; a second
          // scheduling sweep cannot undo reads already hoisted by distance.
          if (auto reduce = dyn_cast_or_null<ReduceFragOp>(boundary);
              reduce && (automatic || tail) && hasMMAProducer(
                  reduce->getOperand(0), block, [&](Operation *mma) {
                    return llvm::is_contained(region, mma);
                  }))
            effective = std::min(effective, tail);
          if (effective && (!reductions || hasReduction)) schedule(region, effective, stats, groupReuse);
          region.clear(); hasReduction = false;
        };
        for (Operation &op : *block) {
          bool local = localReduction(&op);
          bool allowed = !authored(&op) &&
              (sharedRead(&op) || isa<GemmFragOp>(&op) ||
               (local ? reductions : isOrdinaryRegisterComputation(&op)));
          if (allowed) { region.push_back(&op); hasReduction |= local; }
          else flush(&op);
        }
        flush();
      });
    };
    runWindow(lead, false);
    runWindow(tail, true);
    f->setAttr(FragmentLDSSchedule, StringAttr::get(f.getContext(), config));
    llvm::errs() << "Fragment LDS prefetch: distance=" << lead
                 << ", reduction-distance=" << tail
                 << ", unrolled=" << stats.unrolled << ", moved=" << stats.moved
                 << ", shared-b-regions=" << stats.reuseRegions
                 << ", anchors=" << stats.anchors << ", function=" << f.getName() << '\n';
  }
};
} // namespace
std::unique_ptr<Pass> createPrefetchFragmentLDSPass(unsigned distance, unsigned reductionDistance) {
  return std::make_unique<PrefetchFragmentLDSPass>(distance, reductionDistance);
}
} // namespace mlir::weft
