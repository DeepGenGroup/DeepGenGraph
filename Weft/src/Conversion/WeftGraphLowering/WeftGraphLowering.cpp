#include "Conversion/WeftGraphLowering/Passes.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "Dialect/WeftGraph/IR/WeftGraphOps.h"
#include "Pipeline/SharedPipelinePlan.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace fg = mlir::weftgraph;
namespace {

bool isTile(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && isa<FloatType>(tensor.getElementType());
}
Type controlType(Type type) {
  if (isTile(type)) {
    auto tensor = cast<RankedTensorType>(type);
    return VectorType::get(tensor.getShape(), tensor.getElementType());
  }
  return type;
}
MemRefType memoryType(Type type, unsigned space = 0) {
  auto shaped = cast<ShapedType>(type);
  return MemRefType::get(shaped.getShape(), shaped.getElementType(), MemRefLayoutAttrInterface{},
      space ? IntegerAttr::get(IntegerType::get(type.getContext(), 64), space)
            : Attribute{});
}

// Rebuild regions in SSA order. Only structural boundaries use vectors; graph
// tile results select their own storage. No unrealized casts or mutable loop
// argument copies are needed (including for swapped loop-carried values).
class GraphLowering {
  OpBuilder b;
  IRMapping mapping;

  Value mapped(Value v) { return mapping.lookupOrDefault(v); }
  Value convert(Value value, Type type, Location loc) {
    if (value.getType() == type) return value;
    if (isa<VectorType>(type) && value.getDefiningOp<weft::ZeroOp>())
      return b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
    return b.create<weft::CastOp>(loc, type, value);
  }
  bool needsShared(Value v) {
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if ((isa<fg::GemmOp, fg::MatmulOp>(user) && use.getOperandNumber() < 2) ||
          isa<fg::ReduceOp>(user) ||
          (isa<fg::OnlineSoftmaxOp>(user) && use.getOperandNumber() == 0) ||
          (isa<fg::StoreOp>(user) && use.getOperandNumber() == 0))
        return true;
    }
    return false;
  }
  MemRefType resultType(Value v) {
    return memoryType(v.getType(), needsShared(v) ? 3 : 0);
  }
  Value alloc(Location loc, Type type, int64_t alignment = 16) {
    auto mem = cast<MemRefType>(type);
    return b.create<weft::AllocBufferOp>(loc, mem.getShape(),
        mem.getElementType(), alignment, mem.getMemorySpaceAsInt());
  }
  Operation *make(Location loc, StringRef name, TypeRange types,
                  ValueRange operands, ArrayRef<NamedAttribute> attrs = {}) {
    OperationState state(loc, name);
    state.addOperands(operands);
    state.addTypes(types);
    state.addAttributes(attrs);
    return b.create(state);
  }
  Value compute(Location loc, StringRef name, Type type, ValueRange operands,
                StringRef role = {}) {
    auto *op = make(loc, name, type, operands);
    if (!role.empty()) {
      op->setAttr("weft.online_softmax", b.getStringAttr("exp2-v1"));
      op->setAttr("weft.softmax_role", b.getStringAttr(role));
    }
    return op->getResult(0);
  }
  Value reduce(Location loc, Value src, Type type, StringRef kind, int64_t axis) {
    src = convert(src, memoryType(src.getType(), 3), loc);
    Value dst = alloc(loc, memoryType(type, 3));
    auto op = b.create<weft::ReduceOp>(loc, src, dst, kind, axis);
    if (kind == "max") op->setAttr("weft.nan_propagate", b.getUnitAttr());
    return dst;
  }
  Operation *copy(Location loc, Value src, Value dst, ValueRange offsets = {},
            Value mask = {}, Value other = {}) {
    SmallVector<Value> operands{src, dst};
    llvm::append_range(operands, offsets);
    if (mask) operands.push_back(mask);
    if (other) operands.push_back(other);
    auto map = offsets.empty()
        ? AffineMap::getConstantMap(cast<ShapedType>(dst.getType()).getRank(), b.getContext())
        : b.getMultiDimIdentityMap(offsets.size());
    return make(loc, "weft.copy", {}, operands, {
        b.getNamedAttr("offset_map", AffineMapAttr::get(map)),
        b.getNamedAttr("operandSegmentSizes", b.getDenseI32ArrayAttr(
            {1, 1, int32_t(offsets.size()), int32_t(bool(mask)), int32_t(bool(other))}))});
  }

  LogicalResult lowerGraph(Operation &op) {
    auto loc = op.getLoc();
    SmallVector<Value> args;
    for (Value v : op.getOperands()) args.push_back(mapped(v));
    SmallVector<Value> results;
    if (auto full = dyn_cast<fg::FullOp>(op)) {
      auto type = resultType(full.getResult());
      Attribute constant;
      if (matchPattern(args[0], m_Constant(&constant)) && isa<FloatAttr>(constant)) {
        auto f = cast<FloatAttr>(constant).getValue();
        if (f.isZero() && !f.isNegative())
          results.push_back(b.create<weft::ZeroOp>(loc, type));
        else {
          auto vec = cast<VectorType>(controlType(full.getType()));
          results.push_back(b.create<arith::ConstantOp>(loc, vec,
              DenseElementsAttr::get(vec, constant)));
        }
      } else {
        // A uniform mask is a scalar splat without floating-point arithmetic
        // (zero + x would incorrectly change negative zero).
        Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
        auto mask = b.create<weft::MaskOp>(loc, type, ValueRange{zero, zero},
            b.getDenseI64ArrayAttr(type.getShape()), TypeAttr::get(type.getElementType()));
        auto *body = new Block;
        mask.getRegion().push_back(body);
        body->addArguments({b.getIndexType(), b.getIndexType()}, {loc, loc});
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToEnd(body);
        b.create<weft::MaskYieldOp>(loc, args[0]);
        results.push_back(mask.getResult());
      }
    } else if (auto registers = dyn_cast<fg::ToRegisterOp>(op)) {
      results.push_back(convert(args[0], controlType(registers.getType()), loc));
    } else if (auto castOp = dyn_cast<fg::CastOp>(op)) {
      Type type = isTile(castOp.getType()) ? Type(resultType(castOp.getResult())) : castOp.getType();
      results.push_back(convert(args[0], type, loc));
    } else if (isa<fg::AddOp, fg::SubOp, fg::MulOp, fg::DivOp, fg::MaxOp, fg::Exp2Op, fg::Log2Op, fg::RsqrtOp>(op)) {
      // The BlockIR scalar constraint is f16/f32. Other floating scalars become
      // splat vectors, which retain the graph's element type.
      for (Value &arg : args)
        if (auto f = dyn_cast<FloatType>(arg.getType()); f && !f.isF16() && !f.isF32())
          arg = b.create<vector::BroadcastOp>(loc, VectorType::get({1, 1}, f), arg);
      std::string name = "weft." + op.getName().stripDialect().str();
      Value v = compute(loc, name, resultType(op.getResult(0)), args);
      if (isa<fg::MaxOp>(op)) v.getDefiningOp()->setAttr("weft.nan_propagate", b.getUnitAttr());
      results.push_back(v);
    } else if (auto r = dyn_cast<fg::ReduceOp>(op)) {
      results.push_back(reduce(loc, args[0], r.getType(), r.getKind(), r.getAxis()));
    } else if (isa<fg::GemmOp, fg::MatmulOp>(op)) {
      Type type = memoryType(op.getResult(0).getType());
      args[0] = convert(args[0], memoryType(args[0].getType(), 3), loc);
      args[1] = convert(args[1], memoryType(args[1].getType(), 3), loc);
      if (args.size() == 2) args.push_back(b.create<weft::ZeroOp>(loc, type));
      else args[2] = convert(args[2], type, loc);
      bool transA = false, transB = false;
      if (auto g = dyn_cast<fg::GemmOp>(op)) { transA = g.getTransA(); transB = g.getTransB(); }
      results.push_back(b.create<weft::GemmOp>(loc, type, args[0], args[1], args[2], transA, transB));
    } else if (auto softmax = dyn_cast<fg::OnlineSoftmaxOp>(op)) {
      Type scores = memoryType(op.getResult(0).getType());
      Type row = memoryType(op.getResult(1).getType());
      Type output = memoryType(op.getResult(3).getType());
      Value peak = reduce(loc, args[0], row, "max", 1);
      Value nextMax = compute(loc, "weft.max", memoryType(row, 3), {peak, args[2]}, "running_max");
      nextMax.getDefiningOp()->setAttr("weft.nan_propagate", b.getUnitAttr());
      Value shifted = compute(loc, "weft.sub", scores, {args[0], nextMax}, "score_shift");
      Value delta = compute(loc, "weft.sub", row, {args[2], nextMax}, "rescale_exponent");
      Value alpha = compute(loc, "weft.exp2", row, delta, "rescale");
      Value scaledSum = compute(loc, "weft.mul", row, {args[1], alpha}, "scale_sum");
      Value weights = compute(loc, "weft.exp2", scores, shifted, "weights");
      Value sum = reduce(loc, weights, row, "add", 1);
      Value nextSum = compute(loc, "weft.add", memoryType(row, 3), {sum, scaledSum});
      Value scaledAcc = compute(loc, "weft.mul", output, {args[3], alpha}, "scale_output");
      results = {weights, nextSum, nextMax, scaledAcc};
    } else if (isa<fg::MemMaskOp>(op)) {
      results.push_back(make(loc, "weft.mem_mask", op.getResultTypes(), args)->getResult(0));
    } else if (auto mask = dyn_cast<fg::MaskOp>(op)) {
      auto type = memoryType(mask.getType());
      auto lowered = b.create<weft::MaskOp>(loc, type, args,
          b.getDenseI64ArrayAttr(type.getShape()), TypeAttr::get(type.getElementType()));
      if (failed(lowerRegion(mask.getBody(), lowered.getRegion()))) return failure();
      results.push_back(lowered.getResult());
    } else if (isa<fg::MaskYieldOp>(op)) {
      b.create<weft::MaskYieldOp>(loc, args);
    } else if (auto load = dyn_cast<fg::LoadOp>(op)) {
      auto sourceType = cast<MemRefType>(args[0].getType());
      if (load.getMask() && sourceType.getMemorySpaceAsInt() != 1)
        return op.emitOpError("masked shared-buffer IO is not supported by BlockIR copy");
      auto type = memoryType(load.getType(), 3);
      Value dst = alloc(loc, type);
      SmallVector<Value> starts;
      for (Value v : load.getStarts()) starts.push_back(mapped(v));
      Value view = b.create<weft::BufferViewOp>(loc, args[0], starts,
          b.getMultiDimIdentityMap(starts.size()), type.getShape());
      auto *transfer = copy(loc, view, dst, {}, load.getMask() ? mapped(load.getMask()) : Value{},
                            load.getOther() ? mapped(load.getOther()) : Value{});
      if (auto attr = op.getAttr(pipeline::staticPipelineAttr))
        transfer->setAttr(pipeline::staticPipelineAttr, attr);
      // Snapshot the mutable staging allocation before subsequent buffer writes.
      results.push_back(dst);
    } else if (auto store = dyn_cast<fg::StoreOp>(op)) {
      if (store.getMask() && cast<MemRefType>(args[1].getType()).getMemorySpaceAsInt() != 1)
        return op.emitOpError("masked shared-buffer IO is not supported by BlockIR copy");
      Value src = convert(args[0], memoryType(args[0].getType(), 3), loc);
      SmallVector<Value> starts;
      for (Value v : store.getStarts()) starts.push_back(mapped(v));
      copy(loc, src, args[1], starts, store.getMask() ? mapped(store.getMask()) : Value{});
    } else if (auto allocation = dyn_cast<fg::AllocShmOp>(op)) {
      results.push_back(alloc(loc, allocation.getType(), allocation.getAlignment()));
    } else {
      return op.emitOpError("has no Weft BlockIR lowering");
    }
    for (auto [old, value] : llvm::zip(op.getResults(), results)) mapping.map(old, value);
    return success();
  }

public:
  explicit GraphLowering(MLIRContext *ctx) : b(ctx) {}
  LogicalResult lowerRegion(Region &from, Region &to) {
    OpBuilder::InsertionGuard guard(b);
    // Map all block arguments before walking operations (also supports branches).
    for (Block &block : from) {
      auto *next = new Block;
      to.push_back(next);
      mapping.map(&block, next);
      for (BlockArgument arg : block.getArguments())
        mapping.map(arg, next->addArgument(controlType(arg.getType()), arg.getLoc()));
    }
    for (Block &block : from) {
      b.setInsertionPointToEnd(mapping.lookup(&block));
      for (Operation &op : block) {
        if (op.getName().getDialectNamespace() == "weftgraph") {
          if (failed(lowerGraph(op))) return failure();
          continue;
        }
        // Only these containers have a defined tile boundary convention.
        bool hasTile = llvm::any_of(op.getOperandTypes(), isTile) ||
                       llvm::any_of(op.getResultTypes(), isTile);
        if (hasTile && !isa<affine::AffineForOp, affine::AffineYieldOp,
                           scf::ForOp, scf::IfOp, scf::YieldOp,
                           func::ReturnOp, func::CallOp>(op))
          return op.emitOpError("unsupported operation consuming/producing graph tiles");
        SmallVector<Value> operands;
        for (Value v : op.getOperands())
          operands.push_back(isTile(v.getType()) ? convert(mapped(v), controlType(v.getType()), op.getLoc()) : mapped(v));
        Operation *next = b.cloneWithoutRegions(op, mapping);
        next->setOperands(operands);
        for (auto [old, value] : llvm::zip(op.getResults(), next->getResults())) {
          value.setType(controlType(old.getType()));
          mapping.map(old, value);
        }
        if (isa<affine::AffineForOp>(op))
          next->setAttr("local_yield_transformed", b.getBoolAttr(true));
        for (auto [old, region] : llvm::zip(op.getRegions(), next->getRegions()))
          if (failed(lowerRegion(old, region))) return failure();
      }
    }
    return success();
  }
};

struct LowerWeftGraphPass : PassWrapper<LowerWeftGraphPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerWeftGraphPass)
  StringRef getArgument() const final { return "lower-weft-graph"; }
  StringRef getDescription() const final { return "Lower WeftGraph tiles to Weft BlockIR"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<weft::WeftDialect, fg::WeftGraphDialect, arith::ArithDialect,
        affine::AffineDialect, func::FuncDialect, gpu::GPUDialect,
        scf::SCFDialect, vector::VectorDialect>();
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Transactional: a diagnostic must not leave half-converted function bodies.
    OwningOpRef<ModuleOp> converted(cast<ModuleOp>(module->clone()));
    for (auto function : converted->getOps<func::FuncOp>()) {
      SmallVector<Type> inputs, outputs;
      for (Type t : function.getArgumentTypes()) inputs.push_back(controlType(t));
      for (Type t : function.getResultTypes()) outputs.push_back(controlType(t));
      Region body;
      GraphLowering lowering(&getContext());
      if (failed(lowering.lowerRegion(function.getBody(), body))) return signalPassFailure();
      function.getBody().takeBody(body);
      function.setType(FunctionType::get(&getContext(), inputs, outputs));
      // Static launch dimensions are useful range facts; dynamic grid entries
      // remain symbolic and must never be replaced by a guessed upper bound.
      auto block = function->getAttrOfType<DenseI64ArrayAttr>("weftgraph.block");
      auto grid = function->getAttrOfType<ArrayAttr>("weftgraph.grid");
      int64_t threadExtents[3] = {};
      bool hasThreadId[3] = {};
      for (unsigned axis = 0; axis < 3; ++axis)
        if (block && axis < block.size()) threadExtents[axis] = block[axis];
      // Older GraphIR specifies only a one-dimensional thread count.
      if (!block)
        if (auto threads = function->getAttrOfType<IntegerAttr>("thread_num"))
          threadExtents[0] = threads.getInt();
      function.walk([&](Operation *op) {
        std::optional<unsigned> axis;
        int64_t extent = 0;
        if (auto id = dyn_cast<gpu::ThreadIdOp>(op)) {
          axis = unsigned(id.getDimension());
          hasThreadId[*axis] = true;
          extent = threadExtents[*axis];
        } else if (auto id = dyn_cast<gpu::BlockIdOp>(op)) {
          axis = unsigned(id.getDimension());
          if (grid && *axis < grid.size())
            if (auto text = dyn_cast<StringAttr>(grid[*axis]))
              if (text.getValue().getAsInteger(10, extent)) extent = 0;
        }
        if (extent > 0) op->setAttr("range", IntegerAttr::get(IndexType::get(&getContext()), extent));
      });
      // Graph kernels need not explicitly use thread IDs. Materialize missing
      // launch dimensions at function entry for downstream BlockIR lowering.
      if (!function.isExternal()) {
        OpBuilder builder(&function.getBody().front(), function.getBody().front().begin());
        for (unsigned axis = 0; axis < 3; ++axis) {
          if (hasThreadId[axis] || threadExtents[axis] <= 0) continue;
          auto id = builder.create<gpu::ThreadIdOp>(function.getLoc(), gpu::Dimension(axis));
          id->setAttr("range", builder.getIndexAttr(threadExtents[axis]));
        }
      }
    }
    bool illegal = false;
    converted->walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "weftgraph") {
        op->emitError("graph operation outside a supported function body"); illegal = true;
      }
    });
    if (illegal || failed(verify(*converted))) return signalPassFailure();
    module.getBodyRegion().takeBody(converted->getBodyRegion());
  }
};
} // namespace

std::unique_ptr<Pass> mlir::weft::createLowerWeftGraphPass() {
  return std::make_unique<LowerWeftGraphPass>();
}
void mlir::weft::registerWeftGraphLoweringPasses() {
  PassRegistration<LowerWeftGraphPass>();
}
