// ===========================================================================
// Pass: optimizeRegisterLifetimes   优化汇总.py 第 23 项，LLVM 阶段
//
// 作用：缩短值在寄存器里的存活时间，降低 VGPR 压力。实际包含 4 个相互独立的优化：
//   线程号范围由 GPU→ROCDL lowering 从 thread_num 传递，不在这里重新推导。
//   simplifyThreadExpressions   枚举所有线程号，把长的地址表达式换成等价的“掩码 + 移位”。
//   scheduleMathConsumers       把数学结果的消费者紧贴生产者，尽早 fptrunc 打包成 half。
//   AddressRematerializer       就地重建线程相关地址，纯计算分支汇合时复用支配块的缓存。
//   compactIntegerComparisons   常量 mask 在各个 add 处重算；64-bit 比较拆成共享高位 + 局部低位。
//
// 执行顺序（文件末尾的 optimizeRegisterLifetimes）：
//   simplifyThreadExpressions -> InstCombine -> OptimizeRegisterLifetimesPass
//   （math + address）-> DCE -> compactIntegerComparisons
//
// marker：函数属性 weft.register_lifetimes，防止重复运行。
// ===========================================================================
#include "Conversion/ConvertToLLVM/OptimizeRegisterLifetimes.h"
#include "Conversion/ConvertToLLVM/AsyncDMA.h"
#include "Conversion/ConvertToLLVM/LLVMExportUtils.h"
#include "LateIRPatterns.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/LoopInfo.h"
#include <map>
#include <functional>
#include <tuple>
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Utils/Local.h"

namespace mlir::weft {
namespace {
constexpr llvm::StringLiteral marker = detail::RegisterLifetimesMarker;

bool isAMDGPU(const llvm::Function &function) {
  const auto &triple = function.getParent()->getTargetTriple();
  return triple.isAMDGPU() || (triple.str().empty() &&
      function.getCallingConv() == llvm::CallingConv::AMDGPU_KERNEL);
}

bool isThreadID(llvm::Value *value) {
  auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(value);
  if (!call) return false;
  switch (call->getIntrinsicID()) {
  case llvm::Intrinsic::amdgcn_workitem_id_x:
  case llvm::Intrinsic::amdgcn_workitem_id_y:
  case llvm::Intrinsic::amdgcn_workitem_id_z: return true;
  default: return false;
  }
}

// Dynamic full/tail diamonds can each materialize the same hardware ID.
// Their join then hides thread-only address arithmetic behind a PHI. A kernel's
// required launch dimensions prove a single entry read and its full-axis range
// valid on every path. Do not hoist a branch-local range assumption.
unsigned canonicalizeThreadIDs(llvm::Function &function) {
  if (function.getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL) return 0;
  auto *dimensions = function.getMetadata("reqd_work_group_size");
  if (!dimensions || dimensions->getNumOperands() != 3) return 0;
  unsigned changed = 0;
  for (unsigned axis = 0; axis < 3; ++axis) {
    auto *constant = llvm::mdconst::dyn_extract<llvm::ConstantInt>(dimensions->getOperand(axis));
    if (!constant || constant->isZero() || constant->getValue().ugt(1024)) continue;
    auto intrinsic = axis == 0 ? llvm::Intrinsic::amdgcn_workitem_id_x
                   : axis == 1 ? llvm::Intrinsic::amdgcn_workitem_id_y
                               : llvm::Intrinsic::amdgcn_workitem_id_z;
    llvm::SmallVector<llvm::IntrinsicInst *> ids;
    for (auto &inst : llvm::instructions(function))
      if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst);
          call && call->getIntrinsicID() == intrinsic && !call->getNumOperandBundles())
        ids.push_back(call);
    if (ids.size() < 2) continue;
    llvm::IRBuilder<> builder(&*function.getEntryBlock().getFirstInsertionPt());
    auto *id = builder.CreateCall(ids.front()->getCalledFunction(), {}, "thread.id");
    id->setMetadata(llvm::LLVMContext::MD_range,
        llvm::MDBuilder(function.getContext()).createRange(
            llvm::APInt(32, 0), llvm::APInt(32, constant->getZExtValue())));
    for (auto *old : ids) {
      old->replaceAllUsesWith(id);
      old->eraseFromParent();
      ++changed;
    }
  }
  return changed;
}

// Integer/pointer expressions only. Loads, PHIs, calls, divisions and shifts
// retain their existing control dependencies: divisions/shifts are cloned only
// where the original already dominated the memory operation, never speculated.
bool isAddressExpression(llvm::Value *value) {
  auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
  if (!inst || (!inst->getType()->isIntegerTy() && !inst->getType()->isPointerTy()))
    return false;
  return llvm::isa<llvm::BinaryOperator, llvm::CastInst, llvm::ICmpInst,
                   llvm::SelectInst, llvm::GetElementPtrInst>(inst);
}

// Affine layout inverses often become long signed floor-divide chains. For a
// bounded workitem axis, prove a cheaper integer expression over its COMPLETE
// domain. This is not sampling: every legal ID is checked, including irregular
// workgroup sizes. Unknown inputs, poison, multiple axes and non-linear bit
// functions fall back. Never enumerate a kernel's data or specialize its shape.
// 对每个线程号指令，枚举 [0, count) 上所有依赖它的整数表达式的值，再找更便宜的等价表达式。
// 是对完整定义域的枚举证明，不是采样。
unsigned simplifyThreadExpressions(llvm::Function &function) {
  // Table：表达式在每个线程号上的取值。
  // tables：值 -> Table，线程号自己是恒等表。
  // candidates：能完整求值的指令，顺序是定义顺序。
  using Table = llvm::SmallVector<llvm::APInt>;
  unsigned changed = 0;
  llvm::SmallVector<llvm::IntrinsicInst *> ids;
  for (auto &inst : llvm::instructions(function))
    if (isThreadID(&inst)) ids.push_back(llvm::cast<llvm::IntrinsicInst>(&inst));
  for (auto *id : ids) {
    auto range = llvm::computeConstantRange(
        id, false, llvm::SimplifyQuery(function.getDataLayout()));
    if (!range.getUnsignedMin().isZero() || range.isFullSet() ||
        range.getUnsignedMax().uge(1024)) continue;
    unsigned count = range.getUnsignedMax().getZExtValue() + 1;
    llvm::DenseMap<llvm::Value *, Table> tables;
    for (unsigned t = 0; t < count; ++t) tables[id].emplace_back(32, t);
    llvm::SmallVector<llvm::Instruction *> candidates;
    for (auto &inst : llvm::instructions(function)) {
      if (!isAddressExpression(&inst) || !inst.getType()->isIntegerTy() ||
          inst.getType()->getIntegerBitWidth() > 64) continue;
      bool dependent = false, known = true;
      for (auto *operand : inst.operand_values()) {
        dependent |= tables.contains(operand);
        known &= tables.contains(operand) || llvm::isa<llvm::ConstantInt>(operand);
      }
      if (!known || !dependent) continue;
      Table values;
      for (unsigned t = 0; t < count; ++t) {
        llvm::SmallVector<llvm::Constant *> operands;
        for (auto *operand : inst.operand_values())
          operands.push_back(tables.contains(operand)
              ? llvm::ConstantInt::get(function.getContext(), tables[operand][t])
              : llvm::cast<llvm::ConstantInt>(operand));
        auto *folded = llvm::dyn_cast_or_null<llvm::ConstantInt>(
            llvm::ConstantFoldInstOperands(&inst, operands, function.getDataLayout()));
        if (!folded) break;
        values.push_back(folded->getValue());
      }
      if (values.size() != count) continue;
      tables[&inst] = std::move(values);
      candidates.push_back(&inst);
    }
    // Replace largest expressions first; their now-dead subexpressions need
    // no replacement. Constants are also useful for removing signed corrections.
    // 从大表达式往小处理。全部相同的直接替换成常量；否则尝试下面的按位线性形式。
    for (auto *inst : llvm::reverse(candidates)) {
      if (inst->use_empty()) continue;
      const auto &values = tables[inst];
      auto base = values[0];
      if (llvm::all_of(values, [&](const auto &v) { return v == base; })) {
        inst->replaceAllUsesWith(llvm::ConstantInt::get(inst->getType(), base));
        ++changed;
        continue;
      }
      unsigned bits = base.getBitWidth();
      if (bits < 32) continue;
      // coefficients[bit] = f(1 << bit) - f(0)。
      // linear 证明 f(t) = f(0) + sum(coefficients[bit] for t 的每个置位 bit)。
      llvm::SmallVector<llvm::APInt> coefficients;
      bool linear = true;
      for (unsigned bit = 0; (1u << bit) < count; ++bit)
        coefficients.push_back(values[1u << bit] - base);
      for (unsigned t = 0; t < count && linear; ++t) {
        auto predicted = base;
        for (unsigned bit = 0; bit < coefficients.size(); ++bit)
          if (t & (1u << bit)) predicted += coefficients[bit];
        linear &= predicted == values[t];
      }
      if (!linear) continue;
      // Merge bits that share a shift into one mask/shift operation. Reject
      // arbitrary multipliers rather than trading one expensive DAG for another.
      // groups[(移位量, 是否为负)] = 线程号的掩码位。
      // 每组生成一次 (tid & mask) << shift。系数不是 2 的幂时放弃，不用乘法。
      std::map<std::pair<int, bool>, uint32_t> groups;
      for (unsigned bit = 0; bit < coefficients.size(); ++bit) {
        auto coefficient = coefficients[bit];
        if (coefficient.isZero()) continue;
        bool negative = coefficient.isNegative();
        if (negative) coefficient = -coefficient;
        if (!coefficient.isPowerOf2()) { linear = false; break; }
        groups[{int(coefficient.logBase2()) - int(bit), negative}] |= 1u << bit;
      }
      if (!linear) continue;
      // nodes：原表达式 DAG 的规模。estimated：新表达式的估计规模。不明显更小时放弃替换。
      llvm::SmallPtrSet<llvm::Value *, 32> nodes;
      llvm::SmallVector<llvm::Value *> work{inst};
      while (!work.empty()) {
        auto *v = work.pop_back_val();
        if (v == id || !tables.contains(v) || !nodes.insert(v).second) continue;
        for (auto *operand : llvm::cast<llvm::Instruction>(v)->operand_values())
          work.push_back(operand);
      }
      unsigned estimated = 1;
      for (const auto &[key, mask] : groups)
        estimated += 2 + (key.first != 0);
      if (nodes.size() <= estimated + 1) continue;
      // width：优先用 32-bit 计算（更省寄存器），但系数放不下时保持原宽度。
      bool unsigned32 = llvm::all_of(values, [](const auto &v) { return v.isIntN(32); });
      bool signed32 = llvm::all_of(values, [](const auto &v) { return v.isSignedIntN(32); });
      unsigned width = unsigned32 || signed32 ? 32 : bits;
      // A high bit cannot be shifted in a narrower temporary. Keep its original
      // width even if cancellation makes the final value fit in 32 bits.
      for (const auto &coefficient : coefficients)
        if (!coefficient.isZero() &&
            (coefficient.isNegative() ? -coefficient : coefficient).getActiveBits() > width)
          width = bits;
      llvm::IRBuilder<> b(inst);
      b.SetCurrentDebugLocation(inst->getDebugLoc());
      auto *type = b.getIntNTy(width);
      llvm::Value *tid = b.CreateZExtOrTrunc(id, type);
      llvm::Value *value = llvm::ConstantInt::get(type, base.zextOrTrunc(width));
      for (const auto &[key, mask] : groups) {
        auto *part = b.CreateAnd(tid, llvm::ConstantInt::get(type, mask));
        if (key.first > 0) part = b.CreateShl(part, key.first);
        if (key.first < 0) part = b.CreateLShr(part, -key.first);
        value = key.second ? b.CreateSub(value, part) : b.CreateAdd(value, part);
      }
      value = unsigned32 ? b.CreateZExtOrTrunc(value, inst->getType(), "index.compact")
                         : b.CreateSExtOrTrunc(value, inst->getType(), "index.compact");
      inst->replaceAllUsesWith(value);
      ++changed;
    }
  }
  return changed;
}

// 产生数学结果的指令：exp/log/sqrt 类。
// isMathConsumer：可以安全前移的消费者（fptrunc、向量拼装、浮点算术）。
bool isMathProducer(llvm::Instruction &inst) {
  auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
  if (!call || call->getNumOperandBundles() || !call->getCalledFunction()) return false;
  auto *fn = call->getCalledFunction();
  // OCML math has no errno/observable FP environment. Do not infer purity for
  // arbitrary external calls. No change to its implementation or FP accuracy.
  if (fn->getName() == "__ocml_exp2_f32")
    return call->arg_size() == 1 && call->getType()->isFloatTy() &&
           call->getArgOperand(0)->getType()->isFloatTy();
  if (!fn->isIntrinsic()) return false;
  switch (fn->getIntrinsicID()) {
  case llvm::Intrinsic::exp:
  case llvm::Intrinsic::exp2:
  case llvm::Intrinsic::log:
  case llvm::Intrinsic::log2:
  case llvm::Intrinsic::sqrt:
  case llvm::Intrinsic::amdgcn_exp2: return true;
  default: return false;
  }
}

bool isMathConsumer(llvm::Instruction *inst) {
  // Never move loads, calls (including convergent shuffles), constrained FP,
  // PHIs or stores. Ordinary FP instructions retain their exact operand order.
  return llvm::isa<llvm::FPTruncInst, llvm::FPExtInst, llvm::ExtractElementInst,
                   llvm::InsertElementInst, llvm::ShuffleVectorInst,
                   llvm::ExtractValueInst, llvm::InsertValueInst>(inst) ||
         (llvm::isa<llvm::BinaryOperator>(inst) && inst->getType()->isFPOrFPVectorTy());
}

bool canMaterialize(llvm::Type *type, const llvm::DataLayout &layout) {
  if (!type->isIntOrIntVectorTy() && !type->isFPOrFPVectorTy()) return false;
  auto bits = layout.getTypeSizeInBits(type);
  return !bits.isScalable() && (bits == 16 || bits == 32 || bits == 64 || bits == 128);
}

// 生成一个空 inline asm：约束 "=v,0" 把值强制放进 VGPR，不产生任何指令。
// 作用是“钉住”值的生成位置，阻止 LLVM 把计算沉到或提到别处。
//   discriminator  非 0 时增加一个无用的立即数，避免相同的 asm 被 CSE 合并。
//   marker         标记这是本 Pass 生成的。
// 线程号的 identity 还要带上 !range，否则隐藏 intrinsic 后除法优化会失效。
llvm::CallInst *materialize(llvm::Value *value, llvm::Instruction *before,
                            llvm::StringRef name, unsigned discriminator = 0) {
  llvm::IRBuilder<> b(before);
  b.SetCurrentDebugLocation(before->getDebugLoc());
  llvm::SmallVector<llvm::Type *> types{value->getType()};
  llvm::SmallVector<llvm::Value *> args{value};
  if (discriminator) {
    types.push_back(b.getInt32Ty());
    args.push_back(b.getInt32(discriminator));
  }
  auto *type = llvm::FunctionType::get(value->getType(), types, false);
  auto *assembly = llvm::InlineAsm::get(type, "", discriminator ? "=v,0,i" : "=v,0", true);
  auto *call = b.CreateCall(type, assembly, args, name);
  call->setDoesNotAccessMemory();
  call->setDoesNotThrow();
  call->addFnAttr(llvm::Attribute::WillReturn);
  call->addFnAttr(llvm::Attribute::Convergent);
  call->setMetadata(marker, llvm::MDNode::get(before->getContext(), {}));
  if (isThreadID(value)) {
    auto range = llvm::computeConstantRange(
        value, false, llvm::SimplifyQuery(before->getDataLayout()));
    // Preserve the range exported by GPU lowering on this new SSA value;
    // hiding the intrinsic must not discard its known thread bounds.
    if (!range.isFullSet() && !range.isEmptySet())
      call->setMetadata(llvm::LLVMContext::MD_range,
          llvm::MDBuilder(before->getContext()).createRange(range.getLower(), range.getUpper()));
  }
  return call;
}

// Strip only operations that provably leave the upper word unchanged. Unlike
// add/sub, low-word OR/XOR cannot carry into it. This is independent of tensor
// shapes, launch dimensions, and the interpretation of the comparison.
// 去掉只改低 32 位的 or/xor 常量，返回高 32 位相同的根。add/sub 可能进位，不能去。
llvm::Value *upperWordRoot(llvm::Value *value) {
  for (unsigned depth = 0; depth < 8; ++depth) {
    auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (!binary || (binary->getOpcode() != llvm::Instruction::Or &&
                    binary->getOpcode() != llvm::Instruction::Xor)) break;
    auto *constant = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
    if (!constant || constant->getValue().getActiveBits() > 32) break;
    value = binary->getOperand(0);
  }
  return value;
}

// 值是否依赖线程号（在 VGPR 里）。纯标量的比较没有优化价值。
bool hasVectorInput(llvm::Value *value, llvm::SmallPtrSetImpl<llvm::Value *> &seen) {
  if (!seen.insert(value).second) return false;
  if (isThreadID(value)) return true;
  // Device-function arguments use the vector ABI unless explicitly inreg;
  // kernel arguments and workgroup IDs are uniform. Do not force scalar-only
  // index predicates into VGPRs. Unknown calls/loads conservatively opt out.
  if (auto *arg = llvm::dyn_cast<llvm::Argument>(value))
    return arg->getParent()->getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL &&
           !arg->hasAttribute(llvm::Attribute::InReg);
  auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
  if (!inst || !llvm::isa<llvm::BinaryOperator, llvm::CastInst,
                          llvm::SelectInst, llvm::PHINode>(inst)) return false;
  if (seen.size() > 96) return false;
  for (auto *operand : inst->operand_values())
    if (hasVectorInput(operand, seen)) return true;
  return false;
}

// A shared constant-valued mask can keep one float per score column live
// across an entire MMA group. Rebuild its comparison AND select at each add,
// before compactIntegerComparisons installs the low-word lifetime anchors.
// Moving only the select would merely replace the float with a long-lived
// predicate; running after compaction would leave its anchored indices early.
// Keep the original fadd (including its FP flags): +0, infinities and NaNs
// retain their exact original semantics. No loads, calls or FP work are cloned.
unsigned localizeConstantMasks(llvm::SmallVectorImpl<llvm::ICmpInst *> &comparisons) {
  llvm::SmallVector<llvm::ICmpInst *> localized;
  unsigned changed = 0;
  for (auto *compare : comparisons) {
    auto *mask = compare->hasOneUse()
        ? llvm::dyn_cast<llvm::SelectInst>(*compare->user_begin()) : nullptr;
    if (!mask || mask->getCondition() != compare ||
        mask->getParent() != compare->getParent() ||
        !mask->getType()->isFloatTy() ||
        !llvm::isa<llvm::ConstantFP>(mask->getTrueValue()) ||
        !llvm::isa<llvm::ConstantFP>(mask->getFalseValue()) ||
        mask->use_empty() || mask->getNumUses() > 8) {
      localized.push_back(compare);
      continue;
    }
    llvm::SmallVector<llvm::Instruction *> users;
    bool legal = true;
    for (auto *user : mask->users()) {
      auto *add = llvm::dyn_cast<llvm::BinaryOperator>(user);
      if (!add || add->getOpcode() != llvm::Instruction::FAdd ||
          add->getParent() != mask->getParent() ||
          (add->getOperand(0) == mask && add->getOperand(1) == mask)) {
        legal = false;
        break;
      }
      users.push_back(add);
    }
    if (!legal || (users.size() == 1 && mask->getNextNode() == users.front() &&
                   compare->getNextNode() == mask)) {
      localized.push_back(compare);
      continue;
    }
    llvm::sort(users, [](auto *a, auto *b) { return a->comesBefore(b); });
    for (auto *user : users) {
      auto *localCompare = llvm::cast<llvm::ICmpInst>(compare->clone());
      localCompare->insertBefore(user->getIterator());
      auto *localMask = llvm::cast<llvm::SelectInst>(mask->clone());
      localMask->setCondition(localCompare);
      localMask->insertBefore(user->getIterator());
      user->replaceUsesOfWith(mask, localMask);
      localized.push_back(localCompare);
    }
    mask->eraseFromParent();
    compare->eraseFromParent();
    ++changed;
  }
  llvm::sort(localized, [](auto *a, auto *b) { return a->comesBefore(b); });
  comparisons.assign(localized.begin(), localized.end());
  return changed;
}

// Integer predicates often compare a collection of low-word offsets against
// the same bounds. Keeping all their i64 operands alive costs two VGPRs per
// element. Compare the shared upper words once, and construct each low word
// next to its comparison. The lexicographic decomposition is exact even for
// negative values, index wraparound and inputs larger than 2^32; no truncation
// of a pointer/index range is assumed. Signed predicates use SIGNED high-word
// and UNSIGNED low-word comparisons.
// 把一批 icmp i64 改写成：
//   equal = high(lhs) == high(rhs)                   只算一次
//   different = high(lhs) <pred> high(rhs)            只算一次
//   每条比较: select(equal, low(l) <unsigned pred> low(r), different)
// 这样 i64 操作数不用一直占两个 VGPR。按字典序分解，负数和回绕也成立。
unsigned compactIntegerComparisons(llvm::Function &function) {
  constexpr llvm::StringLiteral comparisonMarker = "weft.register_comparisons";
  if (function.hasFnAttribute(comparisonMarker)) return 0;
  unsigned changed = 0, materializationID = 0, localizedMasks = 0;
  for (llvm::BasicBlock &block : function) {
    // Key：(谓词, lhs 根, rhs 根)，相同的比较分为一组。
    // groups：每组的比较指令。
    // order：保留出现顺序，让输出不受指针地址影响。
    using Key = std::tuple<unsigned, llvm::Value *, llvm::Value *>;
    std::map<Key, llvm::SmallVector<llvm::ICmpInst *>> groups;
    llvm::SmallVector<Key> order;
    for (llvm::Instruction &inst : block) {
      auto *compare = llvm::dyn_cast<llvm::ICmpInst>(&inst);
      if (!compare || !compare->getOperand(0)->getType()->isIntegerTy(64)) continue;
      auto *lhs = upperWordRoot(compare->getOperand(0));
      auto *rhs = upperWordRoot(compare->getOperand(1));
      Key key{compare->getPredicate(), lhs, rhs};
      auto [entry, inserted] = groups.try_emplace(key);
      if (inserted) order.push_back(key);
      entry->second.push_back(compare);
    }
    // Keep emitted names/discriminators independent of Value* allocation order.
    for (auto &key : order) {
      auto &comparisons = groups.at(key);
      // Amortize the high-word predicates. A single comparison or repeated
      // comparisons of identical values do not justify decomposition.
      // variants：组内实际不同的操作数。至少 4 条比较、3 个变体时才有收益。
      llvm::SmallPtrSet<llvm::Value *, 32> variants;
      auto [predicate, lhs, rhs] = key;
      for (auto *compare : comparisons)
        for (auto *operand : compare->operand_values())
          if (operand != lhs && operand != rhs) variants.insert(operand);
      if (comparisons.size() < 4 || variants.size() < 3) continue;
      llvm::SmallPtrSet<llvm::Value *, 32> seen;
      if (!llvm::any_of(variants, [&](llvm::Value *value) {
            seen.clear();
            return hasVectorInput(value, seen);
          })) continue;
      localizedMasks += localizeConstantMasks(comparisons);
      auto pred = static_cast<llvm::CmpInst::Predicate>(predicate);
      llvm::IRBuilder<> b(comparisons.front());
      b.SetCurrentDebugLocation(comparisons.front()->getDebugLoc());
      auto high = [&](llvm::Value *value) {
        return b.CreateTrunc(b.CreateLShr(value, 32), b.getInt32Ty(), "compare.high");
      };
      llvm::Value *highL = high(lhs), *highR = high(rhs);
      llvm::Value *equal = b.CreateICmpEQ(highL, highR, "compare.high.equal");
      llvm::Value *different = nullptr;
      if (!llvm::CmpInst::isEquality(pred))
        different = b.CreateICmp(llvm::CmpInst::getStrictPredicate(pred),
                                highL, highR, "compare.high.order");
      llvm::Value *lowL = b.CreateTrunc(lhs, b.getInt32Ty(), "compare.low.base");
      llvm::Value *lowR = b.CreateTrunc(rhs, b.getInt32Ty(), "compare.low.base");
      for (auto *compare : comparisons) {
        b.SetInsertPoint(compare);
        b.SetCurrentDebugLocation(compare->getDebugLoc());
        // 在比较点按 or/xor 路径重建低 32 位。base 用 materialize 钉住，避免 InstCombine 合回去。
        auto low = [&](llvm::Value *value, llvm::Value *root, llvm::Value *base) {
          llvm::SmallVector<llvm::BinaryOperator *> path;
          while (value != root) {
            auto *binary = llvm::cast<llvm::BinaryOperator>(value);
            path.push_back(binary);
            value = binary->getOperand(0);
          }
          if (path.empty()) return base;
          // Identical memory(none) inline asms can be CSE'd even with
          // sideeffect. The unused immediate distinguishes these boundaries
          // without emitting an instruction or using an extra register.
          llvm::Value *result = materialize(base, compare, "compare.local.base",
                                             ++materializationID);
          for (auto *binary : llvm::reverse(path)) {
            auto *constant = llvm::cast<llvm::ConstantInt>(binary->getOperand(1));
            result = b.CreateBinOp(binary->getOpcode(), result,
                b.getInt32(constant->getValue().getZExtValue()), "compare.local");
          }
          return result;
        };
        auto *left = low(compare->getOperand(0), lhs, lowL);
        auto *right = low(compare->getOperand(1), rhs, lowR);
        auto lowPred = llvm::ICmpInst::getUnsignedPredicate(pred);
        auto *lower = b.CreateICmp(lowPred, left, right, "compare.low");
        llvm::Value *result;
        if (pred == llvm::CmpInst::ICMP_EQ)
          result = b.CreateAnd(equal, lower, "compare.result");
        else if (pred == llvm::CmpInst::ICMP_NE)
          result = b.CreateOr(b.CreateNot(equal), lower, "compare.result");
        else
          result = b.CreateSelect(equal, lower, different, "compare.result");
        compare->replaceAllUsesWith(result);
        compare->eraseFromParent();
        ++changed;
      }
    }
  }
  function.addFnAttr(comparisonMarker, "1");
  if (changed)
    llvm::errs() << "Compact integer comparisons: " << function.getName()
                 << ": " << changed << " shared-high-word predicates, "
                 << localizedMasks << " localized constant masks\n";
  return changed;
}

// consumers：同一基本块内，由数学结果传递出去的消费者集合。
// ordered：按原始顺序排列的 consumers。
// 每个消费者移到它最晚操作数的后面；遇到 fptrunc 就用 materialize 把两侧钉住。
unsigned scheduleMathConsumers(llvm::Function &function) {
  unsigned packed = 0;
  const auto &layout = function.getDataLayout();
  for (llvm::BasicBlock &block : function) {
    llvm::SmallPtrSet<llvm::Instruction *, 32> consumers;
    llvm::SmallVector<llvm::Instruction *> work;
    for (llvm::Instruction &inst : block)
      if (isMathProducer(inst)) work.push_back(&inst);
    while (!work.empty()) {
      auto *producer = work.pop_back_val();
      for (llvm::User *user : producer->users()) {
        auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
        if (inst && inst->getParent() == &block && isMathConsumer(inst) &&
            consumers.insert(inst).second) work.push_back(inst);
      }
    }
    llvm::SmallVector<llvm::Instruction *> ordered;
    for (llvm::Instruction &inst : block)
      if (consumers.contains(&inst)) ordered.push_back(&inst);
    for (llvm::Instruction *inst : ordered) {
      llvm::Instruction *latest = nullptr;
      for (llvm::Value *operand : inst->operands())
        if (auto *definition = llvm::dyn_cast<llvm::Instruction>(operand))
          if (definition->getParent() == &block && !llvm::isa<llvm::PHINode>(definition) &&
              (!latest || latest->comesBefore(definition))) latest = definition;
      // ThreadIR has already interleaved softmax producers and FP32 sums with
      // PV. Preserve that order; still materialize conversion boundaries for
      // the existing packing and register-pressure contracts.
      if (!function.hasFnAttribute("weft.softmax_fragments") &&
          latest && latest->getNextNode() != inst)
        inst->moveBefore(block, std::next(latest->getIterator()));
      auto *narrow = llvm::dyn_cast<llvm::FPTruncInst>(inst);
      if (!narrow || !canMaterialize(narrow->getOperand(0)->getType(), layout) ||
          !canMaterialize(narrow->getType(), layout)) continue;
      // Force the full-precision result once, instead of keeping the math
      // library's correction operands alive for a later mixed-precision FMA.
      auto *input = materialize(narrow->getOperand(0), narrow, "math.result");
      narrow->setOperand(0, input);
      auto *output = materialize(narrow, narrow->getNextNode(), "math.packed");
      narrow->replaceUsesWithIf(output, [&](llvm::Use &use) { return use.getUser() != output; });
      ++packed;
    }
  }
  return packed;
}

// 把依赖线程号的地址表达式在每个基本块内重建，这样长的地址 DAG 不会跨循环占用寄存器。
//   divergent  值 -> 是否依赖线程号的缓存。
//   local      本区域内已重建的值；允许跨过纯计算的可选分支。
//   retained   不重建、继续共享的昂贵基址（含除法）。
//   clones     克隆的指令数，只用于日志。
class AddressRematerializer {
  llvm::DenseMap<llvm::Value *, bool> divergent;
  llvm::DenseMap<llvm::Value *, llvm::Value *> local;
  llvm::SmallPtrSet<llvm::Value *, 8> retained;
  unsigned &clones;
  bool boundedWindows;
  unsigned materializationID = 0;
  // Bound code growth for arbitrary generated expressions. The limit applies
  // to newly cloned nodes, sharing expressions already rebuilt in this block.
  // 重建新增的节点不超过 96 个。已经重建或保留的值不计入。
  bool affordable(llvm::Value *root) {
    llvm::SmallPtrSet<llvm::Value *, 32> seen;
    llvm::SmallVector<llvm::Value *> work{root};
    unsigned cost = 0;
    while (!work.empty()) {
      auto *value = work.pop_back_val();
      if (local.contains(value) || retained.contains(value) ||
          !dependsOnThread(value) || !seen.insert(value).second)
        continue;
      if (++cost > 96) return false;
      if (!isThreadID(value))
        for (llvm::Value *operand : llvm::cast<llvm::Instruction>(value)->operands())
          work.push_back(operand);
    }
    return true;
  }
  bool dependsOnThread(llvm::Value *value, unsigned depth = 0) {
    if (isThreadID(value)) return true;
    if (auto found = divergent.find(value); found != divergent.end()) return found->second;
    if (depth > 96 || !isAddressExpression(value)) return false;
    bool result = false;
    for (llvm::Value *operand : llvm::cast<llvm::Instruction>(value)->operands())
      result |= dependsOnThread(operand, depth + 1);
    divergent[value] = result;
    return result;
  }
  // 递归克隆到 before 之前。retained 和线程号本身用 materialize 钉在本块。
  llvm::Value *rebuild(llvm::Value *value, llvm::Instruction *before) {
    if (!dependsOnThread(value)) return value;
    if (auto found = local.find(value); found != local.end()) return found->second;
    if (retained.contains(value))
      return local[value] = materialize(value, before, "address.base",
                                       boundedWindows ? ++materializationID : 0);
    if (isThreadID(value))
      return local[value] = materialize(value, before, "address.thread",
                                       boundedWindows ? ++materializationID : 0);
    auto *copy = llvm::cast<llvm::Instruction>(value)->clone();
    for (llvm::Use &operand : copy->operands()) operand.set(rebuild(operand.get(), before));
    copy->insertBefore(before->getIterator());
    copy->setName("address.local");
    ++clones;
    return local[value] = copy;
  }
public:
  explicit AddressRematerializer(unsigned &clones, bool boundedWindows = false)
      : clones(clones), boundedWindows(boundedWindows) {}
  // 选择保留的基址：入口块里被循环内地址用到的除法/取模。
  // savings[expr] 按循环深度加权：2^depth * 位宽。按收益排序，最多保留 8 个寄存器字。
  void chooseSharedBases(llvm::Function &function, llvm::LoopInfo &loops) {
    llvm::DenseMap<llvm::Instruction *, unsigned> savings;
    for (auto &block : function) {
      unsigned depth = loops.getLoopDepth(&block);
      if (!depth) continue;
      for (auto &inst : block) {
        llvm::Value *pointer = nullptr;
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) pointer = load->getPointerOperand();
        if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) pointer = store->getPointerOperand();
        if (!pointer) continue;
        llvm::SmallPtrSet<llvm::Value *, 32> seen;
        llvm::SmallVector<llvm::Value *> work{pointer};
        while (!work.empty() && seen.size() < 256) {
          auto *value = work.pop_back_val();
          if (!dependsOnThread(value) || !seen.insert(value).second || isThreadID(value)) continue;
          auto *expression = llvm::cast<llvm::Instruction>(value);
          if (expression->getParent() == &function.getEntryBlock() &&
              (expression->getOpcode() == llvm::Instruction::SDiv ||
               expression->getOpcode() == llvm::Instruction::SRem ||
               expression->getOpcode() == llvm::Instruction::UDiv ||
               expression->getOpcode() == llvm::Instruction::URem))
            savings[expression] += (1u << std::min(depth, 8u)) *
                expression->getType()->getIntegerBitWidth();
          for (auto *operand : expression->operand_values()) work.push_back(operand);
        }
      }
    }
    llvm::SmallVector<llvm::Instruction *> ranked;
    for (auto &inst : function.getEntryBlock()) if (savings.contains(&inst)) ranked.push_back(&inst);
    llvm::stable_sort(ranked, [&](auto *a, auto *b) { return savings[a] > savings[b]; });
    unsigned words = 0;
    // A bounded frontier of expensive shared offsets, never an unbounded set
    // of final pointers. It trades at most eight register words for avoiding
    // repeated division DAGs in nested loops; cheap offsets still rematerialize.
    for (auto *inst : ranked) {
      unsigned size = (inst->getType()->getIntegerBitWidth() + 31) / 32;
      if (words + size > 8) continue;
      retained.insert(inst);
      words += size;
    }
    llvm::errs() << "Address shared bases: " << retained.size() << " (" << words << " register words)\n";
  }
  // 先记下要处理的访问，再逐个重建地址操作数。包括 GM/LDS 的 load/store、DMA 源地址、readfirstlane
  // 的输入和矩阵读指针。只重建地址，不移动访问本身。
  void runBlock(llvm::BasicBlock &block) {
    // Snapshot accesses before inserting instructions. Share nearby addresses
    // within a block or across a proven pure diamond, never across a loop
    // backedge. Uniform base pointers and loop PHIs remain shared.
    // accesses：(指令, 地址操作数下标)。
    llvm::SmallVector<std::pair<llvm::Instruction *, unsigned>> accesses;
    for (llvm::Instruction &inst : block) {
      if (llvm::isa<llvm::LoadInst, llvm::StoreInst>(inst)) {
        unsigned operand = llvm::isa<llvm::LoadInst>(inst) ? 0 : 1;
        auto *type = llvm::cast<llvm::PointerType>(inst.getOperand(operand)->getType());
        if (type->getAddressSpace() == 1 || type->getAddressSpace() == 3)
          accesses.push_back({&inst, operand});
      } else if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        // DMA source addresses are memory operands too. Its LDS wave base is
        // passed through readfirstlane: rebuild that call's integer input in
        // place, never clone/move the convergent call or the DMA itself.
        if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
          if (intrinsic->getIntrinsicID() == llvm::Intrinsic::amdgcn_global_load_async_lds ||
              intrinsic->getIntrinsicID() == llvm::Intrinsic::amdgcn_readfirstlane)
            accesses.push_back({&inst, 0});
        // HCU matrix reads have no upstream intrinsic ID, even though their
        // reserved LLVM names can still satisfy isa<IntrinsicInst>. Match the
        // ABI independently. Only rebuild the pointer, never the collective.
        auto *callee = call->getCalledFunction();
        if (callee && call->arg_size() == 2 &&
            (callee->getName() == detail::MatrixReadM32x16 ||
             callee->getName() == detail::MatrixReadM32x8) &&
            call->getArgOperand(0)->getType()->isPointerTy() &&
            call->getArgOperand(0)->getType()->getPointerAddressSpace() == 3)
          accesses.push_back({&inst, 0});
      }
    }
    unsigned windowAccesses = 0;
    for (auto [inst, operand] : accesses) {
      // A fully unrolled CP-SAT block may contain hundreds of LDS accesses.
      // Do not retain every reconstructed address until its final distant use.
      // Anchors keep these bounded, pure expression windows local in LLVM.
      if (boundedWindows && windowAccesses++ % 8 == 0)
        local.clear();
      if (!affordable(inst->getOperand(operand))) continue;
      inst->setOperand(operand, rebuild(inst->getOperand(operand), inst));
    }
  }

  void run(llvm::Function &function) {
    // ThreadIR can introduce a pure optional rescale before address lowering.
    // A per-BB cache would recompute the same DMA/LDS address DAG at its join,
    // including on the hot path that skips the rescale. The shared-memory
    // planner also introduces a conditional next-K DMA before lifetime
    // optimization. Its join must reuse the preceding PV address expressions:
    // a DMA changes memory, not an already computed SSA address. Keep only
    // values from the dominating header, never values from the optional path
    // or loaded data. Memory accesses and convergent calls stay in place.
    llvm::DenseMap<llvm::BasicBlock *, llvm::BasicBlock *> joins;
    llvm::SmallPtrSet<llvm::BasicBlock *, 8> heads;
    bool plannedK = function.hasFnAttribute("weft.cross_bn_k0");
    auto asyncIssue = [](llvm::CallBase *call) {
      if (!call || call->hasOperandBundles() || !call->getType()->isVoidTy()) return false;
      // The issue marker closes the group without waiting or changing EXEC.
      if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
        if (intrinsic->getIntrinsicID() == llvm::Intrinsic::amdgcn_asyncmark)
          return call->arg_empty();
      if (call->arg_size() != 5) return false;
      auto *callee = call->getCalledFunction();
      if (!callee || !callee->isDeclaration()) return false;
      bool known = callee->getName() == PlannedAsyncDMA;
      if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
        known |= intrinsic->getIntrinsicID() == llvm::Intrinsic::amdgcn_global_load_async_lds;
      if (!known) return false;
      auto *src = llvm::dyn_cast<llvm::PointerType>(call->getArgOperand(0)->getType());
      auto *dst = llvm::dyn_cast<llvm::PointerType>(call->getArgOperand(1)->getType());
      auto *bytes = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
      return src && dst && src->getAddressSpace() == 1 && dst->getAddressSpace() == 3 &&
             bytes && bytes->getType()->isIntegerTy(32) &&
             (bytes->equalsInt(4) || bytes->equalsInt(8) || bytes->equalsInt(16)) &&
             call->getArgOperand(3)->getType()->isIntegerTy(32) &&
             call->getArgOperand(4)->getType()->isIntegerTy(32);
    };
    auto pureExit = [&](llvm::BasicBlock *block, bool allowDMA = false) -> llvm::UncondBrInst * {
      auto *exit = llvm::dyn_cast<llvm::UncondBrInst>(block->getTerminator());
      if (!exit) return nullptr;
      for (auto &inst : *block) {
        if (&inst == exit) continue;
        auto *call = llvm::dyn_cast<llvm::CallBase>(&inst);
        if (allowDMA && asyncIssue(call)) continue;
        if (inst.mayReadOrWriteMemory() || inst.mayHaveSideEffects() ||
            (call && call->isConvergent())) return nullptr;
      }
      return exit;
    };
    auto remember = [&](llvm::BasicBlock *head, llvm::BasicBlock *join) {
      // SCF lowering can retain a pure yield block between the PHIs and the
      // continuation. Follow only single-predecessor, effect-free forwarding.
      llvm::SmallPtrSet<llvm::BasicBlock *, 8> seen;
      while (join != head && seen.insert(join).second) {
        joins[join] = head;
        auto *exit = pureExit(join);
        if (!exit || exit->getSuccessor()->getSinglePredecessor() != join) break;
        join = exit->getSuccessor();
      }
      heads.insert(head);
    };
    for (auto &head : function) {
      auto *branch = llvm::dyn_cast<llvm::CondBrInst>(head.getTerminator());
      if (!branch) continue;
      for (unsigned side = 0; side != 2; ++side) {
        auto *body = branch->getSuccessor(side);
        auto *join = branch->getSuccessor(1 - side);
        if (body == join || join == &head || body == &head ||
            body->getSinglePredecessor() != &head)
          continue;
        auto *exit = pureExit(body, plannedK);
        if (!exit) continue;
        if (exit->getSuccessor() == join && llvm::pred_size(join) == 2) {
          remember(&head, join);
        } else if (join->getSinglePredecessor() == &head) {
          auto *otherExit = pureExit(join, plannedK);
          auto *merge = exit->getSuccessor();
          if (otherExit && otherExit->getSuccessor() == merge &&
              merge != &head && llvm::pred_size(merge) == 2)
            remember(&head, merge);
        }
      }
    }
    using Cache = llvm::DenseMap<llvm::Value *, llvm::Value *>;
    llvm::DenseMap<llvm::BasicBlock *, Cache> saved;
    // RPO guarantees each dominating header is processed before its join,
    // regardless of the textual order of blocks in the input LLVM IR.
    for (auto *block : llvm::ReversePostOrderTraversal<llvm::Function *>(&function)) {
      local.clear();
      if (auto it = joins.find(block); it != joins.end())
        local = saved.lookup(it->second);
      runBlock(*block);
      if (heads.contains(block)) saved[block] = local;
    }
  }
};

// Targetless O3 creates vector<i32> comparison thresholds and hoists the
// offsets introduced by buffer DMA export. Neither exists in this form when
// the early address / scalar-i64 comparison optimizations run. Retain a small
// scalar frontier, not every final threshold or DMA offset, across the loop.
// The empty tied-register identities pin the frontier at the consumer; cloning
// only the final OR would let backend LICM immediately undo the transformation.
class LateOperandPlan {
  llvm::SmallVector<llvm::Instruction *> order;
  llvm::SmallPtrSet<llvm::Value *, 32> seen;
  llvm::SmallPtrSet<llvm::Value *, 8> bases;

  bool collect(llvm::Value *value) {
    if (llvm::isa<llvm::Constant>(value)) return true;
    if (!seen.insert(value).second) return true;
    if (seen.size() > 96) return false;
    auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
    bool clone = false;
    if (auto *binary = llvm::dyn_cast_or_null<llvm::BinaryOperator>(inst)) {
      // Exact integer operations only. Keep the original poison/overflow flags;
      // no reassociation, narrowing, speculative loads or address-range changes.
      unsigned op = binary->getOpcode();
      clone = op == llvm::Instruction::Or || op == llvm::Instruction::Xor ||
          (llvm::isa<llvm::Constant>(binary->getOperand(1)) &&
           (op == llvm::Instruction::Add || op == llvm::Instruction::Shl));
    }
    if (inst && inst->getType()->isVectorTy()) {
      auto *type = llvm::dyn_cast<llvm::FixedVectorType>(inst->getType());
      if (!type || !type->getElementType()->isIntegerTy(32) ||
          type->getNumElements() > 128) return false;
      clone |= llvm::isa<llvm::InsertElementInst, llvm::ShuffleVectorInst>(inst);
      if (auto *insert = llvm::dyn_cast<llvm::InsertElementInst>(inst))
        if (!llvm::isa<llvm::ConstantInt>(insert->getOperand(2))) return false;
    }
    if (clone) {
      for (llvm::Value *operand : inst->operand_values())
        if (!collect(operand)) return false;
      order.push_back(inst);
      return true;
    }
    // Unknown vector values, PHIs, loads and calls cannot become a retained
    // vector frontier. A scalar frontier must already exist and be divergent.
    llvm::SmallPtrSet<llvm::Value *, 32> inputs;
    if (!value->getType()->isIntegerTy(32) || !hasVectorInput(value, inputs))
      return false;
    bases.insert(value);
    return bases.size() <= 4;
  }
public:
  llvm::Value *rebuild(llvm::Value *value, llvm::Instruction *use, unsigned &id,
                       llvm::DenseMap<llvm::Value *, llvm::Value *> &copies) {
    auto *root = llvm::dyn_cast<llvm::Instruction>(value);
    if (!root || root->getParent() == use->getParent() || !collect(value) ||
        order.empty() || bases.empty()) return nullptr;
    // Validation is complete before inserting anything. Operand definitions
    // dominated the old use, so their copies are never speculated onto a path.
    for (auto *inst : order) {
      if (copies.contains(inst)) continue;
      auto *copy = inst->clone();
      for (llvm::Use &operand : copy->operands()) {
        auto *old = operand.get();
        if (llvm::isa<llvm::Constant>(old)) continue;
        auto found = copies.find(old);
        if (found == copies.end()) {
          assert(bases.contains(old));
          found = copies.insert({old, materialize(old, use,
              "operand.local.base", ++id)}).first;
        }
        operand.set(found->second);
      }
      copy->insertBefore(use->getIterator());
      copy->setName("operand.local");
      copies[inst] = copy;
    }
    return copies.lookup(value);
  }
};

// ISel can combine (base + C) << 1 into v_lshl_add_u32. Its non-inline
// literal then needs a VGPR, which machine LICM keeps across the whole loop.
// Separate the cheap operations at DMA uses so constants stay in the two-input
// instruction encodings. Do not move the DMA, change arithmetic, or pin data.
unsigned separateDMAArithmetic(llvm::Instruction *dma, unsigned &id) {
  llvm::SmallPtrSet<llvm::Instruction *, 16> seen;
  unsigned count = 0;
  auto eligible = [&](llvm::Value *value) {
    auto *op = llvm::dyn_cast<llvm::BinaryOperator>(value);
    return op && op->getType()->isIntegerTy(32) &&
        op->getParent() == dma->getParent() &&
        (op->getOpcode() == llvm::Instruction::Or ||
         op->getOpcode() == llvm::Instruction::Xor ||
         op->getOpcode() == llvm::Instruction::Add ||
         op->getOpcode() == llvm::Instruction::Shl);
  };
  std::function<void(llvm::Value *)> visit = [&](llvm::Value *value) {
    if (!eligible(value) || seen.size() >= 16) return;
    auto *inst = llvm::cast<llvm::Instruction>(value);
    if (!seen.insert(inst).second) return;
    for (llvm::Use &operand : inst->operands()) {
      auto *child = operand.get();
      if (!eligible(child)) continue;
      visit(child);
      // The K swizzle joins lane bits with a small inline OR constant.
      // Allow that pair to combine, retaining the boundary before scaling.
      auto *inner = llvm::cast<llvm::Instruction>(child);
      if (inst->getOpcode() == llvm::Instruction::Or &&
          !llvm::isa<llvm::Constant>(inst->getOperand(1)) &&
          inner->getOpcode() == llvm::Instruction::Or) {
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(
                inner->getOperand(1));
            c && c->getValue().ule(64)) continue;
      }
      operand.set(materialize(child, inst, "dma.local.step", ++id));
      ++count;
    }
  };
  visit(dma->getOperand(1));
  return count;
}

// Consecutive HCU reads use the same lane index, with a different column
// offset per packet. Keep one byte base for at most one eight-packet group.
// A store, wait, MMA or even an unrelated arithmetic instruction ends it.
struct MatrixReadGroup {
  llvm::Value *lane = nullptr;
  llvm::Value *bytes = nullptr;
  llvm::Instruction *last = nullptr;
  unsigned size = 0;

  llvm::Value *address(llvm::CallInst *read, llvm::GetElementPtrInst *gep,
                       llvm::Value *base, llvm::ArrayRef<llvm::Instruction *> suffix,
                       unsigned &id) {
    auto *ext = llvm::dyn_cast<llvm::ZExtInst>(gep->getOperand(1));
    if (!ext || !ext->getType()->isIntegerTy(64) ||
        gep->getSourceElementType() != llvm::ArrayType::get(
            llvm::Type::getInt8Ty(read->getContext()), 2) ||
        gep->getNoWrapFlags() != llvm::GEPNoWrapFlags::none())
      return nullptr;
    // 2 * zext(base | C) == zext((base << 1) | (C << 1)) only
    // when neither input can lose its high bit in the i32 shift.
    uint64_t offset = 0;
    if (ext->getOperand(0) != base) {
      auto *op = llvm::dyn_cast<llvm::PossiblyDisjointInst>(ext->getOperand(0));
      if (!op || !op->isDisjoint() || op->getOperand(0) != base) return nullptr;
      auto *c = llvm::dyn_cast<llvm::ConstantInt>(op->getOperand(1));
      if (!c || c->isNegative()) return nullptr;
      offset = c->getZExtValue() * 2;
    }
    llvm::IRBuilder<> builder(read);
    auto *prev = read->getPrevNode();
    // The first use can still have its original OR/zext/GEP between reads.
    while (prev && (llvm::isa<llvm::BitCastInst>(prev) ||
                    llvm::is_contained(suffix, prev)))
      prev = prev->getPrevNode();
    if (!last || prev != last || lane != base || size == 8) {
      if (!llvm::isKnownNonNegative(base, llvm::SimplifyQuery(read->getDataLayout())))
        return nullptr;
      lane = base;
      bytes = materialize(builder.CreateShl(base, 1), read, "matrix.local.base", ++id);
      size = 0;
    }
    last = read;
    ++size;
    auto *index = offset ? builder.CreateOr(bytes, offset) : bytes;
    return builder.CreateGEP(builder.getInt8Ty(), gep->getPointerOperand(),
                             builder.CreateZExt(index, builder.getInt64Ty()), "matrix.local");
  }
};

// HCU matrix reads do not have the ordinary LDS load's constant-offset folding.
// O3 shares their final addresses between distant PV groups. Rebuild only the
// constant index suffix, keeping the common i32 lane index across those groups.
bool localizeMatrixAddress(llvm::CallInst *read, unsigned &id, MatrixReadGroup &group) {
  auto *callee = read->getCalledFunction();
  if (!callee || callee->getName() != "llvm.hcu.ds.read.m32x16.b16.v4i32.p3" ||
      read->arg_size() != 2 || !read->getArgOperand(1)->getType()->isIntegerTy(32) ||
      read->getType() != llvm::FixedVectorType::get(
          llvm::Type::getInt32Ty(read->getContext()), 4)) return false;
  auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(read->getArgOperand(0));
  if (!gep || gep->getPointerAddressSpace() != 3 || gep->getNumIndices() != 1 ||
      !llvm::isa<llvm::Constant>(gep->getPointerOperand())) return false;
  llvm::SmallVector<llvm::Instruction *> suffix{gep};
  llvm::Value *base = gep->getOperand(1);
  if (auto *extend = llvm::dyn_cast<llvm::ZExtInst>(base)) {
    suffix.push_back(extend);
    base = extend->getOperand(0);
  }
  if (!base->getType()->isIntegerTy(32)) return false;
  while (auto *op = llvm::dyn_cast<llvm::BinaryOperator>(base)) {
    if (!llvm::isa<llvm::ConstantInt>(op->getOperand(1)) ||
        (op->getOpcode() != llvm::Instruction::Or &&
         op->getOpcode() != llvm::Instruction::Xor &&
         op->getOpcode() != llvm::Instruction::Add)) break;
    if (suffix.size() >= 8) return false;
    suffix.push_back(op);
    base = op->getOperand(0);
  }
  if (!llvm::isa<llvm::BinaryOperator, llvm::PHINode, llvm::Argument>(base))
    return false;
  if (auto *address = group.address(read, gep, base, suffix, id)) {
    read->setArgOperand(0, address);
    llvm::RecursivelyDeleteTriviallyDeadInstructions(gep);
    return true;
  }
  llvm::Value *local = materialize(base, read, "matrix.local.base", ++id);
  llvm::Value *old = base;
  for (auto *inst : llvm::reverse(suffix)) {
    auto *copy = inst->clone();
    for (llvm::Use &operand : copy->operands())
      if (operand.get() == old) operand.set(local);
    copy->insertBefore(read->getIterator());
    copy->setName("matrix.local");
    old = inst;
    local = copy;
    // A scaled GEP can otherwise fuse this constant suffix into a VOP3 and
    // recreate a long-lived literal VGPR, just like the DMA address path.
    if (llvm::isa<llvm::BinaryOperator>(copy))
      local = materialize(copy, read, "matrix.local.index", ++id);
  }
  read->setArgOperand(0, local);
  llvm::RecursivelyDeleteTriviallyDeadInstructions(gep);
  return true;
}
} // namespace

void localizeLateRegisterOperands(llvm::Module &module, bool preserveSchedule) {
  if (preserveSchedule) return;
  constexpr llvm::StringLiteral lateMarker = "weft.register_late_operands";
  for (llvm::Function &function : module) {
    if (function.isDeclaration() || !isAMDGPU(function) ||
        !function.hasFnAttribute(marker) ||
        function.getFnAttribute(lateMarker).getValueAsString() == "2" ||
        function.hasFnAttribute(llvm::Attribute::StrictFP) ||
        function.hasFnAttribute(llvm::Attribute::OptimizeNone)) continue;
    unsigned comparisons = 0, offsets = 0, id = 10000;
    bool alreadyLocalized = function.hasFnAttribute(lateMarker);
    for (llvm::BasicBlock &block : function) {
      llvm::SmallVector<llvm::Instruction *> uses;
      for (llvm::Instruction &inst : block)
        if (!alreadyLocalized &&
            (llvm::isa<llvm::ICmpInst>(inst) || detail::dmaBytesPerLane(&inst)))
          uses.push_back(&inst);
      llvm::Instruction *previous = nullptr;
      llvm::DenseMap<llvm::Value *, llvm::Value *> adjacent;
      unsigned dmaRun = 0;
      for (auto *use : uses) {
        unsigned count = llvm::isa<llvm::ICmpInst>(use) ? 2 : 1;
        // Share exact SSA subexpressions only within a short uninterrupted
        // burst of DMA issues. Keep comparison rematerialization independent.
        if (!previous || previous->getNextNode() != use || dmaRun == 4 ||
            (dmaRun != 0) != (count == 1)) {
          adjacent.clear();
          dmaRun = 0;
        }
        if (count == 1) ++dmaRun;
        for (unsigned i = 0; i < count; ++i) {
          unsigned index = count == 2 ? i : 1;
          auto *old = use->getOperand(index);
          auto *type = llvm::dyn_cast<llvm::FixedVectorType>(old->getType());
          if (count == 2 && (!type || type->getNumElements() < 4 ||
                            !type->getElementType()->isIntegerTy(32))) continue;
          auto *local = adjacent.lookup(old);
          if (!local) {
            llvm::DenseMap<llvm::Value *, llvm::Value *> isolated;
            local = LateOperandPlan().rebuild(old, use, id, count == 1 ? adjacent : isolated);
          }
          if (!local) continue;
          adjacent[old] = local;
          use->setOperand(index, local);
          ++(count == 2 ? comparisons : offsets);
          llvm::RecursivelyDeleteTriviallyDeadInstructions(old);
        }
        previous = use;
      }
    }
    unsigned dmaSteps = 0, matrixAddresses = 0;
    llvm::SmallVector<llvm::CallInst *> calls;
    for (auto &inst : llvm::instructions(function))
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) calls.push_back(call);
    MatrixReadGroup group;
    for (auto *call : calls) {
      if (detail::dmaBytesPerLane(call)) dmaSteps += separateDMAArithmetic(call, id);
      else if (localizeMatrixAddress(call, id, group)) ++matrixAddresses;
    }
    function.addFnAttr(lateMarker, "2");
    llvm::errs() << "Late register operands: " << function.getName() << ": "
                 << comparisons << " threshold operands, " << offsets
                 << " DMA offsets localized, " << dmaSteps
                 << " DMA arithmetic boundaries, " << matrixAddresses
                 << " matrix addresses localized\n";
  }
}

llvm::PreservedAnalyses OptimizeRegisterLifetimesPass::run(
    llvm::Function &function, llvm::FunctionAnalysisManager &analyses) {
  if (function.isDeclaration() || function.hasFnAttribute(llvm::Attribute::StrictFP) ||
      function.hasFnAttribute(marker) || !isAMDGPU(function))
    return llvm::PreservedAnalyses::all();
  unsigned packed = scheduleMathConsumers(function), clones = 0;
  AddressRematerializer addresses(clones);
  addresses.chooseSharedBases(function, analyses.getResult<llvm::LoopAnalysis>(function));
  addresses.run(function);
  function.addFnAttr(marker, "1");
  llvm::errs() << "OptimizeRegisterLifetimes: " << function.getName() << ": "
               << clones << " local address expressions, " << packed << " early math packs\n";
  auto preserved = llvm::PreservedAnalyses::none();
  preserved.preserveSet<llvm::CFGAnalyses>();
  return preserved;
}

void optimizeRegisterLifetimes(llvm::Module &module, bool preserveSchedule) {
  llvm::FunctionAnalysisManager analyses;
  llvm::ModuleAnalysisManager modules;
  llvm::LoopAnalysisManager loops;
  llvm::CGSCCAnalysisManager cgscc;
  llvm::PassBuilder pb;
  pb.registerModuleAnalyses(modules);
  pb.registerLoopAnalyses(loops);
  pb.registerCGSCCAnalyses(cgscc);
  pb.registerFunctionAnalyses(analyses);
  pb.crossRegisterProxies(loops, analyses, cgscc, modules);
  llvm::FunctionPassManager pipeline;
  pipeline.addPass(llvm::InstCombinePass());
  pipeline.addPass(OptimizeRegisterLifetimesPass());
  pipeline.addPass(llvm::DCEPass());
  for (llvm::Function &function : module) {
    if (function.isDeclaration() ||
        function.hasFnAttribute(llvm::Attribute::StrictFP) ||
        function.hasFnAttribute(llvm::Attribute::OptimizeNone) || !isAMDGPU(function)) continue;
    if (preserveSchedule && function.hasFnAttribute(marker)) continue;
    if (!function.hasFnAttribute(marker)) {
      if (!preserveSchedule) {
        // Group thread-only terms before enumerating their complete domain.
        // InstCombine can interleave a dynamic row origin with a layout's
        // inverse permutation, hiding the cheap local index behind that
        // unknown origin. Reassociation exposes the local sum without making
        // assumptions about sequence lengths or narrowing global addresses.
        // Run before lifetime anchors, and leave explicit schedules alone.
        llvm::ReassociatePass().run(function, analyses);
        analyses.invalidate(function, llvm::PreservedAnalyses::none());
        unsigned ids = canonicalizeThreadIDs(function);
        if (ids) {
          analyses.invalidate(function, llvm::PreservedAnalyses::none());
          llvm::InstCombinePass().run(function, analyses);
          llvm::errs() << "Canonical thread IDs: " << ids << " branch-local reads merged\n";
        }
      }
      unsigned simplified = simplifyThreadExpressions(function);
      llvm::errs() << "Compact thread indices: " << simplified << " proven replacements\n";
      if (preserveSchedule) {
        unsigned clones = 0;
        AddressRematerializer addresses(clones, true);
        addresses.chooseSharedBases(function, analyses.getResult<llvm::LoopAnalysis>(function));
        addresses.run(function);
        function.addFnAttr(marker, "1");
        analyses.invalidate(function, llvm::PreservedAnalyses::none());
        llvm::DCEPass().run(function, analyses);
        llvm::errs() << "OptimizeRegisterLifetimes (preserve schedule): "
                     << function.getName() << ": " << clones
                     << " local address expressions, no math rescheduling\n";
        continue;
      }
      pipeline.run(function, analyses);
    }
    if (compactIntegerComparisons(function)) {
      analyses.invalidate(function, llvm::PreservedAnalyses::none());
      llvm::DCEPass().run(function, analyses);
    }
  }
}
} // namespace mlir::weft
