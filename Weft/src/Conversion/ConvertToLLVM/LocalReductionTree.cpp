// Rebuild register-local extrema after vector lowering. No kernel names,
// loop shape, cross-lane shuffle or softmax annotations are required.
#include "Conversion/ConvertToLLVM/LocalReduction.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/Local.h"

using namespace llvm;
namespace {
using mlir::weft::ReductionTreeMode;

// Bound the walk even for shared DAGs and deeply nested vector views.
constexpr unsigned MaxInputs = 128;
struct Row {
  Value *source = nullptr;
  ConstantFP *seed = nullptr;
  SmallVector<unsigned> indices;
  unsigned visited = 0;

  bool collect(Value *v, unsigned lane, Intrinsic::ID op, unsigned depth = 0) {
    if (depth > 128 || ++visited > 2048) return false;
    auto *type = dyn_cast<FixedVectorType>(v->getType());
    if (type && lane >= type->getNumElements()) return false;
    if (auto *c = dyn_cast<Constant>(v)) {
      auto *fp = dyn_cast_or_null<ConstantFP>(type ? c->getSplatValue() : c);
      if (!fp || seed || !fp->isInfinity() ||
          fp->isNegative() != (op == Intrinsic::maxnum)) return false;
      seed = fp;
      return true;
    }
    if (auto *call = dyn_cast<IntrinsicInst>(v); call && call->getIntrinsicID() == op) {
      return !call->hasOperandBundles() &&
             collect(call->getArgOperand(0), lane, op, depth + 1) &&
             collect(call->getArgOperand(1), lane, op, depth + 1);
    }
    if (auto *i = dyn_cast<InsertElementInst>(v)) {
      auto *idx = dyn_cast<ConstantInt>(i->getOperand(2));
      if (!idx || !type || idx->getLimitedValue() >= type->getNumElements()) return false;
      return idx->equalsInt(lane) ? collect(i->getOperand(1), 0, op, depth + 1)
                                  : collect(i->getOperand(0), lane, op, depth + 1);
    }
    if (auto *e = dyn_cast<ExtractElementInst>(v)) {
      auto *idx = dyn_cast<ConstantInt>(e->getIndexOperand());
      auto *vec = dyn_cast<FixedVectorType>(e->getVectorOperandType());
      return vec && idx && idx->getLimitedValue() < vec->getNumElements() &&
             collect(e->getVectorOperand(), idx->getZExtValue(), op, depth + 1);
    }
    if (auto *s = dyn_cast<ShuffleVectorInst>(v)) {
      auto *input = dyn_cast<FixedVectorType>(s->getOperand(0)->getType());
      if (!type || !input || s->getMaskValue(lane) < 0) return false;
      unsigned idx = s->getMaskValue(lane), width = input->getNumElements();
      return collect(s->getOperand(idx / width), idx % width, op, depth + 1);
    }
    if (!type || (source && source != v) || indices.size() == MaxInputs) return false;
    source = v;
    indices.push_back(lane);
    return true;
  }

  Value *build(IRBuilder<> &b, Intrinsic::ID op) {
    SmallVector<Value *> level;
    llvm::sort(indices);
    for (auto index : indices)
      level.push_back(b.CreateExtractElement(source, b.getInt64(index)));
    // Retain the identity even for all-NaN rows.
    level.push_back(seed);
    auto combine = [&](Value *a, Value *c) { return b.CreateBinaryIntrinsic(op, a, c); };
    while (level.size() > 2) {
      SmallVector<Value *> next;
      unsigned k = 0;
      for (; k + 2 < level.size(); k += 3)
        next.push_back(combine(combine(level[k], level[k + 1]), level[k + 2]));
      next.append(level.begin() + k, level.end());
      level.swap(next);
    }
    return level.size() == 2 ? combine(level[0], level[1]) : level[0];
  }
};

bool rewrite(IntrinsicInst *root, ReductionTreeMode mode) {
  auto *type = dyn_cast<FixedVectorType>(root->getType());
  if (!type && !root->getType()->isFloatTy()) return false;
  unsigned count = type ? type->getNumElements() : 1;
  if (count > 16 || root->use_empty()) return false;
  auto op = root->getIntrinsicID();
  SmallVector<Row, 2> rows(count);
  // Keep short reductions as emitted. Avoid scalarizing very wide tiles.
  unsigned total = 0;
  for (unsigned lane = 0; lane < count; ++lane) {
    Row &row = rows[lane];
    if (!row.collect(root, lane, op) || !row.seed ||
        row.indices.size() < (mode == ReductionTreeMode::Automatic ? 16u : 3u))
      return false;
    total += row.indices.size();
    if (total > MaxInputs) return false;
  }
  IRBuilder<> b(root);
  Value *result = PoisonValue::get(root->getType());
  for (unsigned lane = 0; lane < count; ++lane) {
    Value *value = rows[lane].build(b, op);
    result = type ? b.CreateInsertElement(result, value, b.getInt64(lane),
                                           op == Intrinsic::maxnum ? "row.max" : "row.min")
                  : value;
  }
  root->replaceAllUsesWith(result);
  RecursivelyDeleteTriviallyDeadInstructions(root);
  return true;
}
} // namespace

bool mlir::weft::optimizeLocalReductionTrees(Module &module, ReductionTreeMode mode) {
  if (mode == ReductionTreeMode::Off) return false;
  bool changed = false;
  for (Function &f : module) {
    if (f.isDeclaration() || f.hasFnAttribute(Attribute::StrictFP) ||
        f.hasFnAttribute(Attribute::OptimizeNone)) continue;
    SmallVector<WeakVH> candidates;
    for (auto &bb : f)
      for (auto &i : bb) {
        auto *call = dyn_cast<IntrinsicInst>(&i);
        if (call && call->getType()->getScalarType()->isFloatTy() &&
            (call->getIntrinsicID() == Intrinsic::maxnum ||
             call->getIntrinsicID() == Intrinsic::minnum))
          candidates.emplace_back(call);
      }
    unsigned maxima = 0, minima = 0;
    for (auto &handle : llvm::reverse(candidates)) {
      auto *root = dyn_cast_or_null<IntrinsicInst>(handle);
      if (!root) continue;
      bool maximum = root->getIntrinsicID() == Intrinsic::maxnum;
      if (rewrite(root, mode)) ++(maximum ? maxima : minima);
    }
    if (maxima || minima) {
      changed = true;
      errs() << "Local reduction trees: " << f.getName() << ": max-tree=" << maxima
             << " min-tree=" << minima << '\n';
    }
  }
  return changed;
}
