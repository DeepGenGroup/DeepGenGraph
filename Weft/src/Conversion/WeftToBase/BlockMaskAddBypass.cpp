// Specialize whole logical score tiles after lazy softmax rebasing, before
// layout planning. The QK computation remains outside the conditional.
#include "CausalMaskLowering.h"
#include "Conversion/WeftToBase/Passes.h"
#include "Conversion/MaskAddBypass.h"
#include "Dialect/Weft/IR/WeftDialect.h"

namespace mlir::weft {
namespace {
class BlockMaskAddBypassPass
    : public PassWrapper<BlockMaskAddBypassPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BlockMaskAddBypassPass)
  explicit BlockMaskAddBypassPass(bool requireFiniteScores = false)
      : requireFiniteScores(requireFiniteScores) {}
  BlockMaskAddBypassPass(const BlockMaskAddBypassPass &other)
      : PassWrapper(other), requireFiniteScores(other.requireFiniteScores) {}
  bool requireFiniteScores;
  Option<std::string> mode{*this, "mode", llvm::cl::init("approx"),
      llvm::cl::desc("off or approx; permits signed-zero differences in mask additions")};
  StringRef getArgument() const final { return "weft-block-mask-add-bypass"; }
  StringRef getDescription() const final {
    return "Bypass whole-tile zero-mask additions before block layout planning";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<WeftDialect, arith::ArithDialect, scf::SCFDialect>();
  }
  void runOnOperation() override {
    auto function = getOperation();
    if (mode != "off" && mode != "approx") {
      function.emitError("mask-add-bypass must be off or approx");
      return signalPassFailure();
    }
    if (mode == "off" || mask_add_bypass::isProtected(function)) return;
    if (requireFiniteScores && !function->hasAttrOfType<UnitAttr>("weft.finite_scores")) return;
    SmallVector<MaskOp> masks;
    function.walk([&](MaskOp mask) { masks.push_back(mask); });
    unsigned groups = 0;
    int64_t additions = 0;
    for (auto mask : masks) {
      if (mask->hasAttr("weft.mask_clear_tile_excluded") || !mask->hasOneUse()) continue;
      auto add = dyn_cast<AddOp>(*mask->getUsers().begin());
      if (!add || mask->getNextNode() != add.getOperation()) continue;
      auto tile = dyn_cast<MemRefType>(mask.getType());
      auto result = dyn_cast<MemRefType>(add.getType());
      if (!tile || !tile.hasStaticShape() || tile.getRank() != 2 ||
          !isa<FloatType>(tile.getElementType()) || !result ||
          result.getShape() != tile.getShape() ||
          result.getElementType() != tile.getElementType() ||
          result.getLayout() != tile.getLayout()) continue;
      Value score = add.getLhs() == mask.getResult() ? add.getRhs() : add.getLhs();
      auto shape = dyn_cast<ShapedType>(score.getType());
      if (!shape || !shape.hasStaticShape() || shape.getShape() != tile.getShape() ||
          shape.getElementType() != tile.getElementType() ||
          !(isa<MemRefType>(shape) ||
            (isa<VectorType>(shape) && !cast<VectorType>(shape).isScalable()))) continue;
      // Returning a physical memref would expose its alias instead of the
      // add's fresh value. Leave mutable storage reads to the SSA fallback.
      if (isa<MemRefType>(shape)) {
        Operation *producer = score.getDefiningOp();
        if (!producer || !producer->hasTrait<ComputedTile>()) continue;
      }
      auto triangle = causal_mask::match(&mask.getRegion().front(), /*allowPadding=*/true);
      if (!triangle) continue;
      auto constant = triangle->clear.getDefiningOp<arith::ConstantOp>();
      auto clear = constant ? dyn_cast<FloatAttr>(constant.getValue()) : FloatAttr{};
      if (!clear || !clear.getValue().isZero() || clear.getValue().isNegative()) continue;
      if (!llvm::all_of(mask.getStarts(), [](Value v) {
            return getControlUniformity(v) == ControlUniformity::Workgroup;
          })) continue;
      if (triangle->keyLimit &&
          getControlUniformity(triangle->keyLimit) != ControlUniformity::Workgroup) continue;
      if (triangle->runtimeOffset &&
          getControlUniformity(triangle->runtimeOffset) != ControlUniformity::Workgroup) continue;
      OpBuilder b(mask);
      auto loc = mask.getLoc();
      Value complete = causal_mask::buildClearTileCondition(
          b, loc, tile, mask.getStarts(), *triangle);
      if (!complete) continue;
      if (triangle->keyLimit) {
        Value last = b.create<arith::AddIOp>(loc, mask.getStarts()[1],
            b.create<arith::ConstantIndexOp>(loc, tile.getDimSize(1) - 1));
        Value validKeys = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                               last, triangle->keyLimit);
        // Padding uses unsigned coordinates even for a signed triangle. A
        // signed-monotone interval [-1, BN-2] wraps in the unsigned domain;
        // its last key alone cannot prove that every key is below the limit.
        Value noWrap = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge,
                                             last, mask.getStarts()[1]);
        validKeys = b.create<arith::AndIOp>(loc, validKeys, noWrap);
        complete = b.create<arith::AndIOp>(loc, complete, validKeys);
      }
      auto branch = b.create<scf::IfOp>(loc, TypeRange{result}, complete, true);
      branch->setAttr("weft.block_tile_if", b.getUnitAttr());
      branch->setAttr("weft.uniform_mask", b.getUnitAttr());
      branch->setAttr("weft.mask_add_bypass", b.getUnitAttr());
      branch->setAttr("weft.block_uniform", b.getBoolAttr(true));
      add.getResult().replaceAllUsesWith(branch.getResult(0));
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      // A shared annotation on the consumer is not a physical allocation.
      // The normal tile bridges preserve score ownership on both arms.
      Value bypass = score;
      if (score.getType() != result) bypass = b.create<CastOp>(loc, result, score);
      b.create<scf::YieldOp>(loc, bypass);
      auto &masked = branch.getElseRegion().front();
      mask->moveBefore(&masked, masked.end());
      add->moveBefore(&masked, masked.end());
      mask->setAttr("weft.mask_clear_tile_excluded", b.getUnitAttr());
      b.setInsertionPointAfter(add);
      b.create<scf::YieldOp>(loc, add.getResult());
      ++groups;
      additions += tile.getNumElements();
    }
    llvm::errs() << "MaskAddBypassBlock: " << function.getSymName() << ": "
                 << groups << " groups, " << additions
                 << " additions bypassed (approx)\n";
  }
};
} // namespace
std::unique_ptr<Pass> createBlockMaskAddBypassPass(bool requireFiniteScores) {
  return std::make_unique<BlockMaskAddBypassPass>(requireFiniteScores);
}
} // namespace mlir::weft
