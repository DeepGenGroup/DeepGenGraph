// Storage versioning and optional loop prefetch share one validated plan.
#include "deepgengraph/Pipeline/LoopBufferPlan.h"
#include "deepgengraph/Pipeline/PipelineSchedule.h"
#include "deepgengraph/Analysis/LivelinessAnalyze.h"
#include "deepgengraph/Dialect/Frisk/IR/FriskDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include <limits>

namespace mlir::pipeline {
#define GEN_PASS_DEF_MULTIVERSIONBUFFER
#include "deepgengraph/Pipeline/Passes.h.inc"
}
using namespace mlir;

// These block-level computations read their operands and produce fresh logical
// tiles. Gemm's legacy unqualified MemWrite effect describes its result, not
// mutation of A/B. Do not extend this exception to arbitrary ComputedTile ops.
bool mlir::pipeline::readsPipelineOperands(Operation *op) {
  return isa<frisk::GemmOp, frisk::AddOp, frisk::SubOp, frisk::MaxOp, frisk::MulOp,
             frisk::DivOp, frisk::Exp2Op, frisk::CastOp,
             frisk::ReadMatrixFromShmOp>(op);
}

namespace {
/*
| 字段 | 含义 |
|---|---|
| `op` | 原始搬运操作，即 `CopyOp` 或 `AsyncCopyGmToShmOp` |
| `source` | 原始源数据视图，指向 global memory 中待搬运的 tile |
| `buffer` | 原始目标缓冲区，位于 shared memory |
| `alloc` | 创建 `buffer` 的 `AllocBufferOp`，后续以它为模板分配多个缓冲区 |
| `handles` | 用来访问这份目标数据的 SSA 值，包括 `buffer`，以及 `CopyOp` 返回的数据句柄（如果存在） |
| `slots` | 流水线改造后创建的多个 shared memory 缓冲区，数量为独立的 `slots`，供各轮循环交替使用 |
*/
struct Transfer {
  Operation *op;
  Value source, buffer;
  frisk::AllocBufferOp alloc;
  SmallVector<Value> handles;
  SmallVector<Value> slots;
};

class LoopBufferPlan {
public:
  LoopBufferPlan(affine::AffineForOp loop, int64_t slots, int64_t distance)
      : loop(loop), slots(slots), distance(distance) {}

  // Analysis is transactional: a rejected hint never leaves half a schedule.
  bool analyze();
  void build();
  void allocateVersions(OpBuilder &b);
  void buildVersionedLoop();
  void buildPrefetchLoop();
  void protectReaders(OpBuilder &b);
  StringRef reason = "unsupported loop";

private:
  bool reject(StringRef why) { reason = why; return false; }
  bool address(Value value);
  bool safeEffects(Operation *op);
  bool localDestination(Value value);
  Value bound(OpBuilder &b, bool lower);
  Value offset(OpBuilder &b, Value iv, int64_t tiles);
  SmallVector<Value> selectSlots(OpBuilder &b, Value ordinal, int64_t lead);
  SmallVector<Value> issue(OpBuilder &b, Value iv, ValueRange slots);

  affine::AffineForOp loop;
  int64_t slots, distance;
  SmallVector<Transfer> transfers;
  DenseSet<Operation *> producers, allocations, addresses, waits;
  DenseSet<Value> rotated;
};
// 检查预取源地址能否提前计算，并收集需要复制的地址计算操作到 addresses 集合。
bool LoopBufferPlan::address(Value value) {
  // loop 循环变量
  if (value == loop.getInductionVar())
    return true;
  // 属于loop的 blockArg
  if (auto arg = dyn_cast<BlockArgument>(value))
    return arg.getOwner() != loop.getBody();
  Operation *def = value.getDefiningOp();
  // 定义位置不在 loop里
  if (!loop->isAncestor(def))
    return true;
  if (def->getBlock() != loop.getBody() || def->getNumRegions() ||
      !isMemoryEffectFree(def) || !isSpeculatable(def))
    return false;
  if (addresses.contains(def))
    return true;
  for (Value operand : def->getOperands())
    if (!address(operand))
      return false;
  addresses.insert(def);
  return true;
}

bool LoopBufferPlan::localDestination(Value value) {
  if (!isa<BaseMemRefType>(value.getType()))
    return isa<VectorType>(value.getType());
  if (rotated.contains(value))
    return false;
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || type.getMemorySpaceAsInt() == 1)
    return false;
  // Private storage/results in this iteration cannot alias the global source.
  Operation *def = value.getDefiningOp();
  return def && loop->isAncestor(def) &&
         (isa<frisk::AllocBufferOp, memref::AllocOp, memref::AllocaOp>(def) ||
          pipeline::readsPipelineOperands(def) || isa<frisk::ZeroOp>(def));
}

bool LoopBufferPlan::safeEffects(Operation *op) {
  // A causal mask computes a fresh tile from its coordinate arguments. Keep
  // the region in the consumer iteration, and accept it only when every
  // nested operation is free of memory effects (including nested control
  // flow). An opaque or effectful mask body must still reject prefetching.
  if (isa<frisk::MaskOp>(op)) {
    for (Region &region : op->getRegions())
      if (region.walk([](Operation *nested) {
            return isMemoryEffectFree(nested) ? WalkResult::advance()
                                             : WalkResult::interrupt();
          }).wasInterrupted())
        return false;
    return true;
  }
  if (producers.contains(op) || waits.contains(op) ||
      isa<frisk::AllocBufferOp, frisk::ZeroOp>(op) || pipeline::readsPipelineOperands(op))
    return true;
  if (auto copy = dyn_cast<frisk::CopyOp>(op))
    return localDestination(copy.getDst());
  if (auto reduce = dyn_cast<frisk::ReduceOp>(op))
    return localDestination(reduce->getOperand(1));
  // Reject opaque/async regions. Ordinary structured control flow is executed
  // at the original iteration and recursively checked for global mutations.
  if (isa<scf::IfOp, scf::ForOp, affine::AffineIfOp, affine::AffineForOp>(op)) {
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &nested : block)
          if (!safeEffects(&nested))
            return false;
    return true;
  }
  if (op->getNumRegions())
    return false;
  if (isMemoryEffectFree(op))
    return true;
  auto effects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effects)
    return false;
  SmallVector<MemoryEffects::EffectInstance> instances;
  effects.getEffects(instances);
  for (auto &effect : instances) {
    if (isa<MemoryEffects::Read, MemoryEffects::Allocate>(effect.getEffect()))
      continue;
    if (!isa<MemoryEffects::Write>(effect.getEffect()) ||
        !effect.getValue() || !localDestination(effect.getValue()))
      return false;
  }
  return true;
}

// 对loop 分析，能否按 stages 做pipeline化
bool LoopBufferPlan::analyze() {
  // 递归向上查找，如果已有 pipeline.order 规划了，则直接拒绝
  for (Operation *parent = loop; parent && !isa<func::FuncOp>(parent);
       parent = parent->getParentOp())
    if (parent->hasAttr("pipeline.stage") || parent->hasAttr("pipeline.order") ||
        parent->hasAttr("pipeline.scheduled") ||
        parent->hasAttr(pipeline::bufferVersionedAttr))
      return reject("loop or ancestor already has an explicit pipeline schedule");
  // Require block-uniform bounds and enclosing control flow, since slot waits
  // are collective. Checking a body operation includes this loop's bounds.
  if (!frisk::isInBlockUniformControlFlow(loop.getBody()->getTerminator()))
    return reject("loop bounds/control flow are not proven block-uniform");
  if (slots < 1 || distance < 0 || slots <= distance)
    return reject("buffer slots must exceed prefetch distance to protect live versions");
  if (slots > 64 || distance > 63)
    return reject("more than 64 slots/stages exceeds the code-size budget");
  if (distance && loop.getStepAsInt() > std::numeric_limits<int64_t>::max() / distance)
    return reject("prefetch distance times loop step overflows");
  // 不支持 memref 作为 loop-carried
  for (Type type : loop.getResultTypes())
    if (isa<BaseMemRefType>(type))
      return reject("memref loop-carried aliases are not supported");

  for (Operation &op : loop.getBody()->without_terminator()) {
    Value source, destination;
    if (auto async = dyn_cast<frisk::AsyncCopyGmToShmOp>(op)) {
      source = async.getSrc();
      destination = async.getDst();
      if (async->hasAttr("frisk.source_map"))
        return reject("run automatic pipelining before physical packing");
    } else if (auto copy = dyn_cast<frisk::CopyOp>(op)) {
      source = copy.getSrc();
      destination = copy.getDst();
      auto map = copy.getOffsetMap();
      auto dst = dyn_cast<MemRefType>(destination.getType());
      bool whole = dst && map.getNumInputs() == 0 &&
          ((map.getNumResults() == 1 &&
            map.getResult(0) == getAffineConstantExpr(dst.getRank(), loop.getContext())) ||
           (map.getNumResults() == unsigned(dst.getRank()) &&
            llvm::all_of(map.getResults(), [](AffineExpr e) {
              auto c = dyn_cast<AffineConstantExpr>(e);
              return c && c.getValue() == 0;
            })));
      if (!whole)
        continue;
    } else {
      continue;
    }
    // 得到 copy asynccopy 的 src dst类型
    auto src = dyn_cast<MemRefType>(source.getType());
    auto dst = dyn_cast<MemRefType>(destination.getType());
    // 要求：src=global, dst=shm. src dst 形状必须一致，且静态形状。元素类型一致
    if (!src || !dst || src.getMemorySpaceAsInt() != 1 ||
        dst.getMemorySpaceAsInt() != 3 || !src.hasStaticShape() ||
        src.getShape() != dst.getShape() ||
        src.getElementType() != dst.getElementType())
      continue;
    // 寻找dst的 allocBufferOp，定义位置必须位于 loop内。且在 rotated 里无记录
    auto alloc = destination.getDefiningOp<frisk::AllocBufferOp>();
    if (!alloc || alloc->getBlock() != loop.getBody() ||
        !rotated.insert(destination).second)
      return reject("prefetch destination must have one writer and be allocated in the loop");
    // source的addr 必须可被计算
    // iv可以，但是loop-carried value不行。因为不可预测（依赖前一轮结果）
    if (distance && !address(source))
      return reject("prefetch address depends on a loop-carried value or non-speculatable operation");
    Transfer transfer{&op, source, destination, alloc, {destination}, {}};
    if (auto copy = dyn_cast<frisk::CopyOp>(op); copy && copy.hasValueResult()) {
      transfer.handles.push_back(copy.getValueResult());
      rotated.insert(copy.getValueResult());
    }
    transfers.push_back(std::move(transfer));
    producers.insert(&op);
    allocations.insert(alloc);
  }
  if (transfers.empty())
    return reject("no full-tile global-to-shared transfer with owned storage");

  for (auto &transfer : transfers) {
    SmallVector<Operation *> consumers;
    SmallVector<Operation *> ready;
    // 对每个数据的读取句柄（alias），收集 consumers
    for (Value handle : transfer.handles)
      for (OpOperand &use : handle.getUses()) {
        Operation *user = use.getOwner();
        if (user == transfer.op)
          continue;
        // Descriptor escapes and aliases require a more general lifetime
        // proof. Direct reads cover block GEMMs, arithmetic and scalar tests.
        bool read = pipeline::readsPipelineOperands(user) ||
                    isa<memref::LoadOp, affine::AffineLoadOp>(user) ||
                    (isa<frisk::CopyOp>(user) && use.getOperandNumber() == 0);
        if (!read || user->getBlock() != loop.getBody() ||
            !transfer.op->isBeforeInBlock(user))
          return reject("prefetch storage escapes, aliases, is mutated, or is read before its copy");
        consumers.push_back(user);
      }
    if (consumers.empty())
      return reject("prefetch storage has no direct consumer");
    // asyncCopy 返回一个异步token。需要 WaitBufferReadyOp 等待这个任务完成
    if (auto copy = dyn_cast<frisk::AsyncCopyGmToShmOp>(transfer.op)) {
      for (Operation *user : copy.getToken().getUsers()) {
        if (!isa<frisk::WaitBufferReadyOp>(user) || user->getBlock() != loop.getBody())
          return reject("async task escapes the iteration or has an unsupported consumer");
        waits.insert(user);
        ready.push_back(user);
      }
    }
    if (isa<frisk::AsyncCopyGmToShmOp>(transfer.op))
      for (Operation *consumer : consumers)
        if (!llvm::any_of(ready, [&](Operation *wait) {
              return transfer.op->isBeforeInBlock(wait) &&
                     wait->isBeforeInBlock(consumer);
            }))
          return reject("async consumer has no matching wait after its issue");
  }
  for (Operation &op : loop.getBody()->without_terminator())
    if (!safeEffects(&op))
      return reject("unknown effects, external writes, or unsupported synchronization in loop");
  return true;
}
// 创建一个loop lb ub的op
Value LoopBufferPlan::bound(OpBuilder &b, bool lower) {
  auto map = lower ? loop.getLowerBoundMap() : loop.getUpperBoundMap();
  auto operands = lower ? loop.getLowerBoundOperands() : loop.getUpperBoundOperands();
  if (map.getNumResults() == 1)
    return b.createOrFold<affine::AffineApplyOp>(loop.getLoc(), map, operands);
  if (lower)
    return b.create<affine::AffineMaxOp>(loop.getLoc(), map, operands);
  return b.create<affine::AffineMinOp>(loop.getLoc(), map, operands);
}

Value LoopBufferPlan::offset(OpBuilder &b, Value iv, int64_t tiles) {
  return b.createOrFold<affine::AffineApplyOp>(loop.getLoc(),
      AffineMap::get(1, 0, b.getAffineDimExpr(0) + tiles * loop.getStepAsInt()), iv);
}

SmallVector<Value> LoopBufferPlan::selectSlots(OpBuilder &b, Value ordinal,
                                            int64_t lead) {
  auto loc = loop.getLoc();
  Value count = b.create<arith::ConstantIndexOp>(loc, slots);
  Value slot = b.create<arith::RemUIOp>(loc, ordinal, count);
  if (lead) {
    Value ahead = b.create<arith::ConstantIndexOp>(loc, lead);
    slot = b.create<arith::AddIOp>(loc, slot, ahead);
    slot = b.create<arith::RemUIOp>(loc, slot, count);
  }
  SmallVector<Value> selected;
  for (auto &transfer : transfers)
    selected.push_back(transfer.slots.back());
  // All buffers use the same phase. Select descriptors, never duplicate GEMMs.
  for (int64_t i = slots - 2; i >= 0; --i) {
    Value index = b.create<arith::ConstantIndexOp>(loc, i);
    Value isSlot = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, slot, index);
    SmallVector<Type> types;
    for (Value value : selected)
      types.push_back(value.getType());
    auto choose = b.create<scf::IfOp>(loc, types, isSlot, true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&choose.getThenRegion().front());
      SmallVector<Value> values;
      for (auto &transfer : transfers)
        values.push_back(transfer.slots[i]);
      b.create<scf::YieldOp>(loc, values);
      b.setInsertionPointToStart(&choose.getElseRegion().front());
      b.create<scf::YieldOp>(loc, selected);
    }
    selected.assign(choose.getResults().begin(), choose.getResults().end());
  }
  return selected;
}

SmallVector<Value> LoopBufferPlan::issue(OpBuilder &b, Value iv, ValueRange slots) {
  SmallVector<Value> tasks;
  IRMapping mapping;
  mapping.map(loop.getInductionVar(), iv);
  for (Operation &op : loop.getBody()->without_terminator())
    if (addresses.contains(&op))
      b.clone(op, mapping);
  for (auto [i, transfer] : llvm::enumerate(transfers)) {
    Value source = mapping.lookupOrDefault(transfer.source);
    if (isa<frisk::AsyncCopyGmToShmOp>(transfer.op)) {
      mapping.map(transfer.buffer, slots[i]);
      tasks.push_back(b.clone(*transfer.op, mapping)->getResult(0));
    } else {
      auto type = cast<MemRefType>(source.getType());
      int64_t alignment = std::max<int64_t>(1, type.getElementTypeBitWidth() / 8);
      if (alignment & (alignment - 1))
        alignment = 1;
      if (auto attr = transfer.op->getAttrOfType<IntegerAttr>("alignment"))
        alignment = attr.getInt();
      tasks.push_back(b.create<frisk::AsyncCopyGmToShmOp>(
          transfer.op->getLoc(), source, slots[i], alignment).getToken());
    }
  }
  return tasks;
}

void LoopBufferPlan::allocateVersions(OpBuilder &b) {
  for (auto &transfer : transfers)
    for (int64_t i = 0; i < slots; ++i) {
      auto *alloc = b.clone(*transfer.alloc);
      alloc->setAttr("pipeline_slot", b.getI64IntegerAttr(i));
      transfer.slots.push_back(alloc->getResult(0));
    }
}

void LoopBufferPlan::protectReaders(OpBuilder &b) {
  // Both schedules retain collective reader release. Versioning alone does
  // not prove a barrier redundant; downstream lifetime analysis owns elision.
  b.create<frisk::SyncThreadsInBlockOp>(loop.getLoc());
}

void LoopBufferPlan::buildVersionedLoop() {
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  allocateVersions(b);
  Value lb = bound(b, true);
  b.setInsertionPointToStart(loop.getBody());
  Value delta = b.create<arith::SubIOp>(loc, loop.getInductionVar(), lb);
  Value step = b.create<arith::ConstantIndexOp>(loc, loop.getStepAsInt());
  Value ordinal = b.create<arith::DivUIOp>(loc, delta, step);
  auto current = selectSlots(b, ordinal, 0);
  for (auto [i, transfer] : llvm::enumerate(transfers)) {
    transfer.buffer.replaceAllUsesWith(current[i]);
    transfer.alloc.erase();
  }
  // Leave each original copy, copy-result alias and exact task wait in place.
  // The release also closes the final reader lifetime on loop exit.
  b.setInsertionPoint(loop.getBody()->getTerminator());
  protectReaders(b);
  loop->removeAttr(pipeline::loopPipelineHintAttr);
  loop->removeAttr(pipeline::loopBufferSlotsAttr);
  loop->setAttr(pipeline::bufferVersionedAttr, b.getUnitAttr());
  loop->setAttr("pipeline.slots", b.getI64IntegerAttr(slots));
  loop->setAttr("pipeline.prefetch_distance", b.getI64IntegerAttr(0));
}

void LoopBufferPlan::build() {
  if (!distance) buildVersionedLoop();
  else buildPrefetchLoop();
}

void LoopBufferPlan::buildPrefetchLoop() {
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  Value lb = bound(b, true), ub = bound(b, false);
  allocateVersions(b);
  // Guard every prologue tile, including tile zero: zero-trip loops issue no
  // DMA. Short and non-multiple trip counts need no special epilogue.
  Value nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lb, ub);
  Value extent = b.create<arith::SubIOp>(loc, ub, lb);
  auto taskType = frisk::friskAsyncTaskType::get(b.getContext());
  SmallVector<Type> taskTypes(transfers.size(), taskType);
  Value completed = b.create<frisk::AsyncTaskCompletedOp>(loc, taskType);
  SmallVector<Value> emptyTasks(transfers.size(), completed), initialTasks;
  for (int64_t i = 0; i < distance; ++i) {
    Value offsetDistance = b.create<arith::ConstantIndexOp>(loc, i * loop.getStepAsInt());
    Value enough = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, extent, offsetDistance);
    Value valid = b.create<arith::AndIOp>(loc, nonempty, enough);
    auto guard = b.create<scf::IfOp>(loc, taskTypes, valid, true);
    {
      OpBuilder::InsertionGuard insertion(b);
      b.setInsertionPointToStart(&guard.getThenRegion().front());
      Value iv = offset(b, lb, i);
      SmallVector<Value> slots;
      for (auto &transfer : transfers) slots.push_back(transfer.slots[i]);
      b.create<scf::YieldOp>(loc, issue(b, iv, slots));
      b.setInsertionPointToStart(&guard.getElseRegion().front());
      b.create<scf::YieldOp>(loc, emptyTasks);
    }
    llvm::append_range(initialTasks, guard.getResults());
  }
  unsigned originalCarriers = loop.getNumIterOperands();
  SmallVector<Value> inits(loop.getInits());
  llvm::append_range(inits, initialTasks);
  auto steady = b.create<affine::AffineForOp>(loc,
      loop.getLowerBoundOperands(), loop.getLowerBoundMap(),
      loop.getUpperBoundOperands(), loop.getUpperBoundMap(),
      loop.getStepAsInt(), inits);
  for (NamedAttribute attr : loop->getDiscardableAttrs())
    if (attr.getName() != pipeline::loopPipelineHintAttr &&
        attr.getName() != pipeline::loopBufferSlotsAttr)
      steady->setAttr(attr.getName(), attr.getValue());
  steady->setAttr("pipeline.scheduled", b.getUnitAttr());
  steady->setAttr("pipeline.num_stages", b.getI64IntegerAttr(distance + 1));
  steady->setAttr("pipeline.slots", b.getI64IntegerAttr(slots));
  steady->setAttr("pipeline.prefetch_distance", b.getI64IntegerAttr(distance));
  b.setInsertionPointToStart(steady.getBody());
  Value iv = steady.getInductionVar();
  // The unsigned difference is valid even for an interval spanning zero with
  // a distance larger than INT64_MAX. Do not overflow a speculative future IV
  // while testing whether the last few tiles exist.
  Value delta = b.create<arith::SubIOp>(loc, iv, lb);
  Value step = b.create<arith::ConstantIndexOp>(loc, loop.getStepAsInt());
  Value ordinal = b.create<arith::DivUIOp>(loc, delta, step);
  auto current = selectSlots(b, ordinal, 0);
  // Wait BEFORE issuing the future tile: backends may implement readiness as
  // wait-all. Moving these waits after the issue would serialize the prefetch.
  auto taskQueue = steady.getRegionIterArgs().drop_front(originalCarriers);
  for (Value task : taskQueue.take_front(transfers.size()))
    b.create<frisk::WaitBufferReadyOp>(loc, task);
  // Release all previous-iteration readers before reusing their slot. This is
  // explicit even on backends where readiness also includes a block barrier.
  protectReaders(b);
  Value remaining = b.create<arith::SubIOp>(loc, ub, iv);
  Value offsetDistance = b.create<arith::ConstantIndexOp>(loc, distance * loop.getStepAsInt());
  Value valid = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, remaining, offsetDistance);
  auto guard = b.create<scf::IfOp>(loc, taskTypes, valid, true);
  {
    OpBuilder::InsertionGuard insertion(b);
    b.setInsertionPointToStart(&guard.getThenRegion().front());
    Value futureIv = offset(b, iv, distance);
    auto future = selectSlots(b, ordinal, distance);
    b.create<scf::YieldOp>(loc, issue(b, futureIv, future));
    b.setInsertionPointToStart(&guard.getElseRegion().front());
    b.create<scf::YieldOp>(loc, emptyTasks);
  }
  IRMapping mapping;
  mapping.map(loop.getInductionVar(), iv);
  mapping.map(loop.getRegionIterArgs(), steady.getRegionIterArgs().take_front(originalCarriers));
  for (auto [i, transfer] : llvm::enumerate(transfers))
    for (Value handle : transfer.handles)
      mapping.map(handle, current[i]);
  for (Operation &op : loop.getBody()->without_terminator())
    if (!producers.contains(&op) && !allocations.contains(&op) && !waits.contains(&op))
      b.clone(op, mapping);
  SmallVector<Value> results;
  for (Value value : loop.getBody()->getTerminator()->getOperands())
    results.push_back(mapping.lookupOrDefault(value));
  llvm::append_range(results, taskQueue.drop_front(transfers.size()));
  llvm::append_range(results, guard.getResults());
  // The no-iter-args builder supplies an empty terminator.
  if (!steady.getBody()->empty() &&
      steady.getBody()->back().hasTrait<OpTrait::IsTerminator>())
    steady.getBody()->back().erase();
  b.setInsertionPointToEnd(steady.getBody());
  b.create<affine::AffineYieldOp>(loc, results);
  // Keep completion explicit for every FIFO slot, including a prologue task
  // carried through a zero/short loop. Bounds guards normally leave completed
  // tasks here, but storage liveness must not depend on recognizing that guard
  // arithmetic. Draining the exact exit tokens closes the structured task-flow
  // proof and permits storage reuse before/after the entire pipeline region.
  b.setInsertionPointAfter(steady);
  for (Value task : steady.getResults().drop_front(originalCarriers))
    b.create<frisk::WaitBufferReadyOp>(loc, task);
  loop.replaceAllUsesWith(steady.getResults().take_front(originalCarriers));
  loop.erase();
}

} // namespace

LogicalResult mlir::pipeline::applyLoopBufferPlans(
    func::FuncOp function, const LoopBufferOptions &options) {
  if (options.slots < 0 || options.prefetchDistance < -1)
    return function.emitError("buffer-slots must be nonnegative and prefetch-distance must be at least -1");
  struct Candidate { Operation *op; int64_t slots, distance; };
  SmallVector<Candidate> candidates;
  bool invalid = false;
  function.walk<WalkOrder::PostOrder>([&](Operation *op) {
    auto hint = op->getAttr(loopPipelineHintAttr);
    auto storage = op->getAttr(loopBufferSlotsAttr);
    if (!hint && !storage) return;
    auto positive = [&](Attribute attr, StringRef name, int64_t &value,
                        bool allowUnit) {
      if (allowUnit && isa<UnitAttr>(attr)) { value = 2; return true; }
      auto integer = dyn_cast<IntegerAttr>(attr);
      if (!integer || integer.getValue().getBitWidth() > 64 ||
          integer.getValue().isNegative() || integer.getValue().isZero()) {
        op->emitError() << name << " must be a positive integer"
                        << (allowUnit ? " (or a unit attribute for 2)" : "");
        invalid = true;
        return false;
      }
      value = integer.getInt();
      // An unsigned i64 whose high bit is set cannot be represented here.
      if (value <= 0) {
        op->emitError() << name << " exceeds the signed 64-bit range";
        invalid = true;
        return false;
      }
      return true;
    };
    int64_t stages = 1, slots = 1;
    if (hint && !positive(hint, loopPipelineHintAttr, stages, true)) return;
    slots = stages;
    if (storage && !positive(storage, loopBufferSlotsAttr, slots, false)) return;
    if (stages == 1 && !storage) return; // Legacy hint=1 remains disabled.
    if (options.slots) slots = options.slots;
    int64_t distance = options.prefetchDistance < 0
                           ? stages - 1 : options.prefetchDistance;
    candidates.push_back({op, slots, distance});
  });
  if (invalid) return failure();
  for (auto candidate : candidates) {
    auto loop = dyn_cast<affine::AffineForOp>(candidate.op);
    if (!loop) {
      candidate.op->emitRemark("automatic pipeline skipped: requires a Frisk Base affine.for");
      continue;
    }
    LoopBufferPlan plan(loop, candidate.slots, candidate.distance);
    if (!plan.analyze()) {
      loop.emitRemark() << "automatic pipeline skipped: " << plan.reason;
      continue;
    }
    plan.build();
  }
  return success();
}

namespace {
struct MultiVersionBufferPass
    : pipeline::impl::MultiVersionBufferBase<MultiVersionBufferPass> {
  void runOnOperation() override {
    if (failed(pipeline::applyLoopBufferPlans(getOperation(), {slots, 0})))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> mlir::pipeline::createMultiVersionBufferPass() {
  return std::make_unique<MultiVersionBufferPass>();
}
