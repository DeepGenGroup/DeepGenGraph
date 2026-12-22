#include "Common.h"
#include "Conversion/ConvertToLLVM/LLVMExportUtils.h"
#include "Conversion/ConvertToLLVM/AsyncDMA.h"
#include "LateIRPatterns.h"
#include "Conversion/ConvertToLLVM/RegisterMMAUtils.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/ADT/MapVector.h"
#undef TID
#include <cassert>
#include <functional>
#include <cctype>
#include <dlfcn.h>
#include <filesystem>
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"
#include <optional>
#include <regex>
#include <string>
#include <sstream>
#include <fstream>
#include <initializer_list>
#include <climits>
#include <cfloat>
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::weft{
using namespace llvm;

// SLP packs all/any predicates into tiny integers. On wave64 this turns
// naturally scalar lane masks into per-lane cndmask/shift/or work. Recover the
// original comparisons, including shuffles of signed/unsigned bounds checks.
// Keep poison shuffle lanes and arbitrary bit masks on the generic path.
static bool collectGuardComparisons(
    llvm::Value *value, unsigned lane,
    SmallVectorImpl<std::pair<CmpInst *, unsigned>> &comparisons,
    unsigned depth = 0) {
  if (depth > 16) return false;
  if (auto *shuffle = dyn_cast<ShuffleVectorInst>(value)) {
    int index = shuffle->getMaskValue(lane);
    if (index < 0) return false;
    unsigned width = cast<llvm::FixedVectorType>(shuffle->getOperand(0)->getType())
                         ->getNumElements();
    return collectGuardComparisons(shuffle->getOperand(index >= int(width)),
                                   index % width, comparisons, depth + 1);
  }
  auto *compare = dyn_cast<CmpInst>(value);
  if (!compare || (!isa<ICmpInst>(compare) &&
      compare->getPredicate() != CmpInst::FCMP_ORD &&
      compare->getPredicate() != CmpInst::FCMP_UNO)) return false;
  comparisons.emplace_back(compare, lane);
  return true;
}

void scalarizeVectorGuards(llvm::Module &module) {
  unsigned nanGroups = 0, integerGroups = 0;
  for (Function &function : module) {
    if (function.hasFnAttribute(llvm::Attribute::OptimizeNone) ||
        function.hasFnAttribute(llvm::Attribute::StrictFP)) continue;
    for (BasicBlock &block : function)
      for (Instruction &inst : make_early_inc_range(block)) {
        auto *test = dyn_cast<ICmpInst>(&inst);
        if (!test || !test->isEquality()) continue;
        auto *pack = dyn_cast<BitCastInst>(test->getOperand(0));
        auto *constant = dyn_cast<ConstantInt>(test->getOperand(1));
        if (!pack || !pack->hasOneUse() || !constant ||
            (!constant->isZero() && !constant->isMinusOne())) continue;
        auto *type = dyn_cast<llvm::FixedVectorType>(pack->getSrcTy());
        if (!type || !type->getElementType()->isIntegerTy(1) ||
            type->getNumElements() < 2 || type->getNumElements() > 64) continue;
        SmallVector<std::pair<CmpInst *, unsigned>> comparisons;
        bool supported = true;
        for (unsigned i = 0; i < type->getNumElements(); ++i)
          supported &= collectGuardComparisons(pack->getOperand(0), i, comparisons);
        if (!supported) continue;
        // bitcast(vXi1) == 0 is !any(v); == -1 is all(v). With only
        // these two constants the result is independent of bit endianness.
        IRBuilder<> builder(test);
        builder.SetCurrentDebugLocation(test->getDebugLoc());
        bool all = constant->isMinusOne(), integer = false;
        llvm::Value *reduced = builder.getInt1(all);
        for (auto [compare, lane] : comparisons) {
          llvm::Value *lhs = builder.CreateExtractElement(compare->getOperand(0), lane);
          llvm::Value *rhs = builder.CreateExtractElement(compare->getOperand(1), lane);
          llvm::Value *pair = builder.CreateCmp(compare->getPredicate(), lhs, rhs,
                                              "guard.pair");
          integer |= isa<ICmpInst>(compare);
          reduced = all ? builder.CreateAnd(reduced, pair, "guard.all")
                        : builder.CreateOr(reduced, pair, "guard.any");
        }
        if ((test->getPredicate() == CmpInst::ICMP_EQ) != all)
          reduced = builder.CreateNot(reduced, "guard.test");
        test->replaceAllUsesWith(reduced);
        test->eraseFromParent();
        RecursivelyDeleteTriviallyDeadInstructions(pack);
        ++(integer ? integerGroups : nanGroups);
      }
  }
  if (nanGroups) llvm::errs() << "Scalar NaN guards: " << nanGroups << " groups\n";
  if (integerGroups) llvm::errs() << "Scalar integer guards: " << integerGroups << " groups\n";
}

void canonicalizeLLVMExport(llvm::Module &module) {
  LoopAnalysisManager loops;
  FunctionAnalysisManager functions;
  CGSCCAnalysisManager cgscc;
  llvm::ModuleAnalysisManager modules;
  PassBuilder builder;
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(cgscc);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, cgscc, modules);
  FunctionPassManager pipeline;
  pipeline.addPass(EarlyCSEPass());
  pipeline.addPass(InstCombinePass());
  pipeline.addPass(EarlyCSEPass());
  for (auto &function : module)
    if (!function.isDeclaration()) pipeline.run(function, functions);
}

namespace {
bool containsSharedPointer(llvm::Type *type) {
  if (auto *pointer = dyn_cast<PointerType>(type))
    return pointer->getAddressSpace() == 3;
  if (auto *structure = dyn_cast<StructType>(type))
    return llvm::any_of(structure->elements(), containsSharedPointer);
  if (auto *array = dyn_cast<ArrayType>(type))
    return containsSharedPointer(array->getElementType());
  return false;
}

unsigned aggregateSize(llvm::Type *type) {
  if (auto *structure = dyn_cast<StructType>(type))
    return structure->getNumElements();
  return cast<ArrayType>(type)->getNumElements();
}

llvm::Type *aggregateElement(llvm::Type *type, unsigned index) {
  if (auto *structure = dyn_cast<StructType>(type))
    return structure->getElementType(index);
  return cast<ArrayType>(type)->getElementType();
}

llvm::Value *splitDescriptorSelect(llvm::IRBuilder<> &builder,
                                   llvm::Value *condition, llvm::Value *lhs,
                                   llvm::Value *rhs) {
  llvm::Type *type = lhs->getType();
  if (!type->isAggregateType())
    return builder.CreateSelect(condition, lhs, rhs, "lds.select");
  llvm::Value *result = PoisonValue::get(type);
  for (unsigned i = 0, e = aggregateSize(type); i != e; ++i) {
    llvm::Value *selected = splitDescriptorSelect(
        builder, condition, builder.CreateExtractValue(lhs, {i}),
        builder.CreateExtractValue(rhs, {i}));
    result = builder.CreateInsertValue(result, selected, {i});
  }
  return result;
}

llvm::Value *splitDescriptorPhi(PHINode *phi, llvm::Type *type,
                                SmallVector<unsigned> &indices,
                                llvm::IRBuilder<> &builder) {
  if (type->isAggregateType()) {
    llvm::Value *result = PoisonValue::get(type);
    for (unsigned i = 0, e = aggregateSize(type); i != e; ++i) {
      indices.push_back(i);
      llvm::Value *field = splitDescriptorPhi(
          phi, aggregateElement(type, i), indices, builder);
      indices.pop_back();
      result = builder.CreateInsertValue(result, field, {i});
    }
    return result;
  }
  auto *field = PHINode::Create(type, phi->getNumIncomingValues(), "lds.phi",
                                phi->getIterator());
  field->setDebugLoc(phi->getDebugLoc());
  for (unsigned i = 0, e = phi->getNumIncomingValues(); i != e; ++i) {
    BasicBlock *predecessor = phi->getIncomingBlock(i);
    llvm::IRBuilder<> edge(predecessor->getTerminator());
    edge.SetCurrentDebugLocation(phi->getDebugLoc());
    field->addIncoming(edge.CreateExtractValue(phi->getIncomingValue(i), indices),
                       predecessor);
  }
  return field;
}
} // namespace

void prepareLLVMExportContracts(llvm::Module &module) {
  auto *half4 = llvm::FixedVectorType::get(llvm::Type::getHalfTy(module.getContext()), 4);
  auto *float4 = llvm::FixedVectorType::get(llvm::Type::getFloatTy(module.getContext()), 4);
  for (llvm::Function &function : module)
    for (llvm::BasicBlock &block : function)
      for (llvm::Instruction &inst : block) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call || call->getNumOperandBundles())
          continue;
        auto *assembly = llvm::dyn_cast<llvm::InlineAsm>(call->getCalledOperand());
        // MLIR inline_asm exports convergence, but has no memory-effects or
        // willreturn properties. Complete the contract of register identities
        // emitted by convert_pack lowering. This performs no conversion,
        // rounding selection or softmax matching; empty tied-register asm is
        // intrinsically memory-free. Keep its side effect as a lifetime anchor.
        if (assembly && !assembly->isAlignStack() && !assembly->canThrow() &&
            assembly->hasSideEffects() && assembly->getAsmString().empty() &&
            assembly->getConstraintString() == "=v,0" && call->arg_size() == 1 &&
            call->getType() == call->getArgOperand(0)->getType() &&
            (call->getType() == float4 || call->getType() == half4)) {
          call->setMemoryEffects(llvm::MemoryEffects::none());
          call->setDoesNotThrow();
          call->addFnAttr(llvm::Attribute::WillReturn);
          call->addFnAttr(llvm::Attribute::Convergent);
          call->setMetadata(detail::RegisterLifetimesMarker,
                            llvm::MDNode::get(module.getContext(), {}));
          continue;
        }
        if (call->arg_size() != 3) continue;
        if (!assembly || assembly->isAlignStack() || assembly->canThrow() ||
            !isRegisterMMA(assembly->getAsmString(), assembly->getConstraintString()) ||
            call->getType() != float4 || call->getArgOperand(0)->getType() != half4 ||
            call->getArgOperand(1)->getType() != half4 ||
            call->getArgOperand(2)->getType() != float4)
          continue;
        // The complete register result is represented by the output and tied
        // accumulator constraints. NOP padding does not add an observable
        // effect. Match HCU's IntrConvergent/IntrNoMem/IntrWillReturn contract,
        // while keeping the hardware spacing inside the same asm expression.
        bool scheduled = call->getMetadata("weft.scheduled_mma") != nullptr;
        if (assembly->hasSideEffects() != scheduled)
          call->setCalledOperand(llvm::InlineAsm::get(
              assembly->getFunctionType(), assembly->getAsmString(),
              assembly->getConstraintString(), /*hasSideEffects=*/scheduled,
              /*isAlignStack=*/false, assembly->getDialect(), /*canThrow=*/false));
        call->setMemoryEffects(scheduled
            ? llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef)
            : llvm::MemoryEffects::none());
        call->setDoesNotThrow();
        call->addFnAttr(llvm::Attribute::WillReturn);
        // Preserve cross-lane convergence; do not add speculatable/nosync.
        call->addFnAttr(llvm::Attribute::Convergent);
      }
}

void prepareRegisterMMAForLLVM(llvm::Module &module) {
  prepareLLVMExportContracts(module);
}

void protectAsyncDMASourceAddresses(llvm::Module &module) {
  // The global_load_* lds immediate applies to BOTH global and LDS addresses.
  // Source-only constant-offset folding in affected backends leaves M0
  // uncompensated. Pin the final source, rather than an intermediate base.
  // The tied empty asm preserves all pointer bits and keeps the DMA visible
  // to the backend's memory/synchronization analysis.
  for (llvm::Function &function : module)
    for (llvm::BasicBlock &block : function)
      for (llvm::Instruction &inst : block) {
        auto *dma = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!dma || !dma->getCalledFunction() ||
            (dma->getCalledFunction()->getName() != "llvm.amdgcn.global.load.async.lds" &&
             dma->getCalledFunction()->getName() != detail::HCUGlobalLoad128))
          continue;
        llvm::Value *source = dma->getArgOperand(0);
        // Recognize the structural identity as well as our own exports, so
        // importing a previously guarded diagnostic does not add another one.
        if (auto *pointer = llvm::dyn_cast<llvm::IntToPtrInst>(source))
          if (auto *call = llvm::dyn_cast<llvm::CallInst>(pointer->getOperand(0)))
            if (auto *assembly = llvm::dyn_cast<llvm::InlineAsm>(call->getCalledOperand());
                assembly && assembly->hasSideEffects() &&
                assembly->getAsmString().empty() &&
                assembly->getConstraintString() == "=v,0" &&
                call->getType()->isIntegerTy(64) && call->arg_size() == 1)
              continue;
        llvm::IRBuilder<> builder(dma);
        builder.SetCurrentDebugLocation(dma->getDebugLoc());
        auto *type = builder.getInt64Ty();
        auto *bits = builder.CreatePtrToInt(source, type, "dma.source.bits");
        auto *signature = llvm::FunctionType::get(type, {type}, false);
        auto *identity = llvm::InlineAsm::get(signature, "", "=v,0", true);
        auto *guard = builder.CreateCall(signature, identity, {bits}, "dma.source.opaque");
        guard->setDoesNotAccessMemory();
        guard->setDoesNotThrow();
        guard->addFnAttr(llvm::Attribute::Convergent);
        dma->setArgOperand(0, builder.CreateIntToPtr(guard, source->getType(), "dma.source.ptr"));
      }
}

void lowerWideAsyncDMAToHCU(llvm::Module &module) {
  if (auto *planned = module.getFunction(PlannedAsyncDMA); planned && !planned->use_empty())
    llvm::report_fatal_error("planned 8B DMA requires buffer-asm export");
  auto *generic = module.getFunction("llvm.amdgcn.global.load.async.lds");
  if (!generic) return;
  SmallVector<llvm::CallInst *> wide;
  for (llvm::User *user : generic->users())
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(user))
      if (auto *bytes = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
          bytes && bytes->equalsInt(16))
        wide.push_back(call);
  if (wide.empty()) return;
  // IntrinsicsHCU.td / HCUGlobalLoadLDS: (global AS1, LDS AS3,
  // imm offset, aux/cpol, bps). Width is encoded in the intrinsic name.
  // bps=0 selects the ordinary M0-based, non-swizzled LDS packet layout.
  auto hcu = module.getOrInsertFunction(detail::HCUGlobalLoad128,
                                       generic->getFunctionType());
  auto *declaration = llvm::cast<llvm::Function>(hcu.getCallee());
  declaration->addFnAttr(llvm::Attribute::Convergent);
  declaration->addFnAttr(llvm::Attribute::NoUnwind);
  declaration->addFnAttr(llvm::Attribute::WillReturn);
  for (auto *call : wide) {
    llvm::Value *offset = call->getArgOperand(3);
    llvm::Value *aux = call->getArgOperand(4);
    call->setCalledFunction(hcu);
    // Do not inherit upstream intrinsic memory attributes: HCU performs a
    // global read AND an LDS write, even in an upstream-only verifier build.
    call->setAttributes(llvm::AttributeList{});
    call->addFnAttr(llvm::Attribute::Convergent);
    call->setArgOperand(2, offset);
    call->setArgOperand(3, aux);
    call->setArgOperand(4, llvm::ConstantInt::get(offset->getType(), 0));
  }
  if (generic->use_empty()) generic->eraseFromParent();
}

namespace {
// Full-tile legality has already been proved before DMA lowering. The buffer
// descriptor need only cover this packet window, not the entire allocation.
// Keep the allocation/loop offset in a uniform 64-bit base and prove the
// remaining per-thread GEP suffix fits in 32 bits. Unknown cases retain the
// original capacity guard and synchronous fallback.
bool uniformDMAValue(llvm::Value *value, llvm::LoopInfo &loops,
                     llvm::SmallPtrSetImpl<llvm::Value *> &seen) {
  if (llvm::isa<llvm::Constant, llvm::Argument>(value)) return true;
  if (!seen.insert(value).second) return true;
  auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
  if (!inst) return false;
  if (auto *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
    auto *loop = loops.getLoopFor(phi->getParent());
    if (!loop || loop->getHeader() != phi->getParent() ||
        phi->getNumIncomingValues() != 2) return false;
    unsigned back = loop->contains(phi->getIncomingBlock(0)) ? 0 : 1;
    if (!loop->contains(phi->getIncomingBlock(back)) ||
        loop->contains(phi->getIncomingBlock(1 - back))) return false;
    auto *next = llvm::dyn_cast<llvm::BinaryOperator>(phi->getIncomingValue(back));
    // Only a constant-step induction, not a data-dependent reduction/merge.
    if (!next || next->getOpcode() != llvm::Instruction::Add ||
        next->getOperand(0) != phi ||
        !llvm::isa<llvm::ConstantInt>(next->getOperand(1))) return false;
    return uniformDMAValue(phi->getIncomingValue(1 - back), loops, seen);
  }
  if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
    switch (call->getIntrinsicID()) {
    case llvm::Intrinsic::amdgcn_workgroup_id_x:
    case llvm::Intrinsic::amdgcn_workgroup_id_y:
    case llvm::Intrinsic::amdgcn_workgroup_id_z: return true;
    case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
    case llvm::Intrinsic::umin: case llvm::Intrinsic::umax: break;
    default: return false;
    }
  } else if (!llvm::isa<llvm::BinaryOperator, llvm::CastInst, llvm::ICmpInst,
                        llvm::SelectInst, llvm::GetElementPtrInst, llvm::FreezeInst>(inst))
    return false;
  return llvm::all_of(inst->operand_values(), [&](llvm::Value *operand) {
    return uniformDMAValue(operand, loops, seen);
  });
}

// Correlated swizzles (x - (x & mask), signed floor-divide expansions)
// defeat interval bounds even after thread-index simplification. Evaluate the
// COMPLETE required 1D workgroup domain, never sample runtime shape values.
using OffsetTerm = std::pair<llvm::Value *, llvm::APInt>;
std::optional<std::pair<llvm::APInt, llvm::APInt>>
threadOffsetBounds(llvm::ArrayRef<OffsetTerm> terms, const llvm::DataLayout &layout,
                   uint64_t displacement = 0) {
  auto *instruction = llvm::dyn_cast<llvm::Instruction>(terms.front().first);
  if (!instruction) return {};
  unsigned bits = terms.front().second.getBitWidth();
  auto *dimensions = instruction->getFunction()->getMetadata("reqd_work_group_size");
  if (!dimensions || dimensions->getNumOperands() != 3) return {};
  unsigned threads = 0;
  for (unsigned axis = 0; axis < 3; ++axis) {
    auto *n = llvm::mdconst::dyn_extract<llvm::ConstantInt>(dimensions->getOperand(axis));
    if (!n || n->isZero() || n->getValue().ugt(1024) || (axis && !n->isOne())) return {};
    if (!axis) threads = n->getZExtValue();
  }
  std::optional<std::pair<llvm::APInt, llvm::APInt>> bounds;
  for (unsigned thread = 0; thread < threads; ++thread) {
    llvm::DenseMap<llvm::Value *, llvm::ConstantInt *> cache;
    std::function<llvm::ConstantInt *(llvm::Value *)> evaluate = [&](llvm::Value *v) -> llvm::ConstantInt * {
      if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(v)) return constant;
      if (auto it = cache.find(v); it != cache.end()) return it->second;
      if (cache.size() >= 256) return nullptr;
      cache[v] = nullptr; // Cyclic PHIs and unknown inputs are not a proof.
      auto *op = llvm::dyn_cast<llvm::Instruction>(v);
      if (!op || !op->getType()->isIntegerTy()) return nullptr;
      if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(op)) {
        auto id = call->getIntrinsicID();
        if (id == llvm::Intrinsic::amdgcn_workitem_id_x ||
            id == llvm::Intrinsic::amdgcn_workitem_id_y || id == llvm::Intrinsic::amdgcn_workitem_id_z)
          return cache[v] = llvm::ConstantInt::get(llvm::cast<llvm::IntegerType>(op->getType()),
              id == llvm::Intrinsic::amdgcn_workitem_id_x ? thread : 0);
        return nullptr;
      }
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(op)) {
        auto *assembly = llvm::dyn_cast<llvm::InlineAsm>(call->getCalledOperand());
        if (assembly && assembly->getAsmString().empty() && call->arg_size() == 1 &&
            assembly->getConstraintString() == "=v,0")
          return cache[v] = evaluate(call->getArgOperand(0));
        return nullptr;
      }
      if (auto *phi = llvm::dyn_cast<llvm::PHINode>(op)) {
        llvm::ConstantInt *common = nullptr;
        for (auto &incoming : phi->incoming_values()) {
          auto *value = evaluate(incoming);
          if (!value || (common && common->getValue() != value->getValue())) return nullptr;
          common = value;
        }
        return cache[v] = common;
      }
      if (!llvm::isa<llvm::BinaryOperator, llvm::CastInst, llvm::ICmpInst, llvm::SelectInst>(op))
        return nullptr;
      llvm::SmallVector<llvm::Constant *> operands;
      for (auto *operand : op->operand_values()) {
        auto *value = evaluate(operand);
        if (!value) return nullptr;
        operands.push_back(value);
      }
      return cache[v] = llvm::dyn_cast_or_null<llvm::ConstantInt>(
          llvm::ConstantFoldInstOperands(op, operands, layout));
    };
    llvm::APInt point(bits, displacement);
    for (auto &[operand, scale] : terms) {
      auto *value = evaluate(operand);
      if (!value) return {};
      point += value->getValue().sextOrTrunc(bits) * scale;
    }
    if (!bounds) bounds = std::make_pair(point, point);
    else {
      if (point.slt(bounds->first)) bounds->first = point;
      if (point.sgt(bounds->second)) bounds->second = point;
    }
  }
  return bounds;
}

std::optional<std::pair<llvm::APInt, llvm::APInt>>
threadOffsetBounds(llvm::Value *index, const llvm::DataLayout &layout) {
  if (!index->getType()->isIntegerTy()) return {};
  return threadOffsetBounds({{index, llvm::APInt(index->getType()->getIntegerBitWidth(), 1)}},
                            layout);
}

struct DMAWindow {
  llvm::Value *base;
  llvm::Value *offset;
  uint32_t capacity;
  llvm::Value *pitchFits = nullptr;
};

std::optional<DMAWindow>
boundedDMAWindow(llvm::Value *source, unsigned width, llvm::LoopInfo &loops,
                 const llvm::DataLayout &layout, llvm::IRBuilder<> &builder,
                 bool allowDynamicPitch) {
  llvm::Value *base = source;
  uint64_t maximum = 0, constantOffset = 0;
  llvm::Argument *pitch = nullptr;
  uint64_t pitchCoefficient = 0;
  llvm::SmallVector<OffsetTerm> uniformTerms, localTerms;
  bool needJointBounds = false;
  auto uniform = [&](llvm::Value *v) {
    llvm::SmallPtrSet<llvm::Value *, 32> seen;
    return uniformDMAValue(v, loops, seen);
  };
  std::function<bool(llvm::Value *, llvm::APInt, unsigned)> collect =
      [&](llvm::Value *index, llvm::APInt scale, unsigned depth) {
    if (depth > 32) return false;
    // Small packet constants belong in the bounded offset, not in a new
    // 64-bit descriptor base for every packet. Large/negative constants stay
    // in the uniform base, preserving the original full-width addressing.
    if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(index);
        constant && !constant->getValue().isNegative() && !scale.isNegative()) {
      auto product = constant->getValue().zextOrTrunc(128) * scale.zext(128);
      if (product.ule(UINT32_MAX - maximum - width)) {
        maximum += product.getZExtValue();
        constantOffset += product.getZExtValue();
        return true;
      }
    }
    // Only split 64-bit additions: distributing through a narrow index's
    // sign extension would change wrapping/sign semantics. All arithmetic
    // here is modulo the pointer index width, just like the original GEP.
    if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(index);
        add && add->getType()->isIntegerTy(64) &&
        (add->getOpcode() == llvm::Instruction::Add ||
         (add->getOpcode() == llvm::Instruction::Or &&
          llvm::cast<llvm::PossiblyDisjointInst>(add)->isDisjoint())))
      return collect(add->getOperand(0), scale, depth + 1) &&
             collect(add->getOperand(1), scale, depth + 1);
    // Element-size scaling may wrap an already merged uniform/lane sum.
    if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(index);
        binary && binary->getType()->isIntegerTy(64)) {
      auto *factor = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
      if (factor && binary->getOpcode() == llvm::Instruction::Mul)
        return collect(binary->getOperand(0), scale * factor->getValue(), depth + 1);
      if (factor && binary->getOpcode() == llvm::Instruction::Shl &&
          factor->getValue().ult(64))
        return collect(binary->getOperand(0), scale.shl(factor->getZExtValue()), depth + 1);
    }
    if (uniform(index)) {
      uniformTerms.emplace_back(index, scale);
      return true;
    }
    // Split a row-major packet address into a uniform tile base and
    // row(thread) * pitch + column(thread). Only the pitch is dynamic.
    // Keep the product in the local expression so the original GEP's
    // modulo-64 arithmetic is preserved when narrowed to 32 bits.
    if (auto *mul = llvm::dyn_cast<llvm::BinaryOperator>(index);
        allowDynamicPitch && mul && mul->getOpcode() == llvm::Instruction::Mul &&
        mul->getType()->isIntegerTy(64) && !scale.isNegative()) {
      for (unsigned side : {0u, 1u}) {
        auto *arg = llvm::dyn_cast<llvm::Argument>(mul->getOperand(side));
        if (!arg || (pitch && pitch != arg)) continue;
        auto rows = threadOffsetBounds(mul->getOperand(1 - side), layout);
        if (!rows || rows->first.isNegative()) continue;
        auto coefficient = rows->second.zext(128) * scale.zext(128);
        if (coefficient.isZero() || coefficient.ugt(UINT32_MAX - pitchCoefficient))
          continue;
        pitch = arg;
        pitchCoefficient += coefficient.getZExtValue();
        localTerms.emplace_back(index, scale);
        return true;
      }
    }
    auto range = llvm::computeConstantRangeIncludingKnownBits(
        index, true, llvm::SimplifyQuery(layout));
    llvm::APInt low = range.getSignedMin(), high = range.getSignedMax();
    if (range.isFullSet() || low.isNegative()) {
      auto exact = threadOffsetBounds(index, layout);
      if (!exact) return false;
      low = exact->first; high = exact->second;
    }
    localTerms.emplace_back(index, scale);
    if (low.isNegative() || scale.isNegative()) {
      needJointBounds = true;
      return true;
    }
    llvm::APInt product = high.zextOrTrunc(128) * scale.zext(128);
    if (product.ugt(UINT32_MAX - maximum - width)) return false;
    maximum += product.getZExtValue();
    return true;
  };
  for (unsigned depth = 0; depth < 32; ++depth) {
    // Also inspect uniform GEPs: their indices may contain per-packet
    // constants (including disjoint ORs) that should share the tile base.
    if (!llvm::isa<llvm::GEPOperator>(base) && uniform(base)) {
      // Reassociation can separate a negative swizzle correction from the
      // positive lane offset and round displacement across GEPs. Prove their
      // sum for every thread before truncation. Exclude run-time pitches.
      if (needJointBounds) {
        if (pitch) return {};
        auto bounds = threadOffsetBounds(localTerms, layout, constantOffset);
        if (!bounds || bounds->first.isNegative() ||
            bounds->second.ugt(UINT32_MAX - width)) return {};
        maximum = bounds->second.getZExtValue();
      }
      llvm::Value *offset = builder.getInt64(0);
      for (auto &[index, scale] : uniformTerms) {
        auto *term = builder.CreateSExtOrTrunc(index, builder.getInt64Ty());
        offset = builder.CreateAdd(offset, builder.CreateMul(term,
            llvm::ConstantInt::get(builder.getContext(), scale)));
      }
      base = builder.CreateGEP(builder.getInt8Ty(), base, offset, "dma.window.base");
      // Keep the proven decomposition instead of reconstructing the local
      // offset as ptrtoint(source)-ptrtoint(base). After LLVM reassociation,
      // scaled/disjoint-OR source expressions can hide the cancellation of
      // the loop IV and tensor strides. That leaves add/sub pairs and extra
      // inductions in every DMA packet in the hot loop.
      llvm::Value *local = builder.getInt32(constantOffset);
      for (auto &[index, scale] : localTerms) {
        auto *term = builder.CreateSExtOrTrunc(index, builder.getInt32Ty());
        local = builder.CreateAdd(local, builder.CreateMul(term,
            builder.getInt32(scale.getZExtValue())), "dma.window.offset");
      }
      if (pitch) {
        // Do not multiply an unchecked pitch. The unsigned bound excludes
        // negative strides and reserves room for every byte of the last
        // packet. Emit outside all loops so CSE can share the condition
        // across the prologue and the steady state.
        uint64_t limit = (UINT32_MAX - maximum - width) / pitchCoefficient;
        llvm::IRBuilder<> entry(&*pitch->getParent()->getEntryBlock().getFirstInsertionPt());
        auto *fits = entry.CreateICmpULE(pitch, entry.getInt64(limit), "dma.pitch.fits");
        return DMAWindow{base, local, UINT32_MAX, fits};
      }
      // A common power-of-two capacity lets packets in the same logical tile
      // share a descriptor. Only actual requested packets need be in bounds.
      uint64_t capacity = llvm::PowerOf2Ceil(maximum + width);
      return DMAWindow{base, local,
          uint32_t(std::min<uint64_t>(capacity, UINT32_MAX))};
    }
    auto *gep = llvm::dyn_cast<llvm::GEPOperator>(base);
    if (!gep || layout.getIndexTypeSizeInBits(gep->getType()) != 64) return {};
    llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variables;
    llvm::APInt constant(64, 0);
    if (!gep->collectOffset(layout, 64, variables, constant) || constant.isNegative()) return {};
    uint64_t next = constant.getZExtValue();
    if (next > UINT32_MAX - maximum - width) return {};
    maximum += next;
    constantOffset += next;
    for (auto &[index, scale] : variables)
      if (!collect(index, scale, 0)) return {};
    base = gep->getPointerOperand();
  }
  return {};
}
} // namespace

void lowerWideAsyncDMAToBufferAsm(llvm::Module &module,
    const StaticDMAInputSizes &staticSourceBytes,
    bool reuseLeaderRead, llvm::ArrayRef<uint64_t> dynamicBytesPerSeq) {
  auto *generic = module.getFunction("llvm.amdgcn.global.load.async.lds");
  auto *planned = module.getFunction(PlannedAsyncDMA);
  if (!generic && !planned) return;
  if (staticSourceBytes.empty() && dynamicBytesPerSeq.size() != 3)
    llvm::report_fatal_error("buffer DMA requires static bounds or dynamic Q/K/V byte factors");
  SmallVector<llvm::CallInst *> copies;
  for (auto *function : {generic, planned}) {
    if (!function) continue;
    for (llvm::User *user : function->users())
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(user)) copies.push_back(call);
  }
  unsigned rebased = 0, guarded = 0, pitchGuards = 0;
  SmallVector<llvm::Function *> functions;
  for (auto *call : copies) {
    auto *width = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
    if (call->getCalledFunction() == planned && (!width || !width->equalsInt(8)))
      llvm::report_fatal_error("invalid width in planned buffer DMA emission bridge");
    // Automatic selection may mix direct dword and dwordx4 packets. Keep
    // narrow calls on the supported intrinsic path; a function containing
    // wide asm uses drain-all VM waits for both kinds of transfer below.
    if (width && width->equalsInt(4)) continue;
    auto *offset = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(3));
    auto *aux = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(4));
    auto *source = call->getArgOperand(0);
    auto *base = llvm::dyn_cast<llvm::Argument>(llvm::getUnderlyingObject(source, 32));
    if (!width || (!width->equalsInt(8) && !width->equalsInt(16)) || !offset || !offset->isZero() ||
        !aux || !aux->isZero() || !base ||
        call->getFunction()->getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL)
      llvm::report_fatal_error("buffer asm requires 8B or 16B/zero-control DMA from a kernel tensor argument");
    unsigned arg = base->getArgNo();
    if (!llvm::is_contained(functions, call->getFunction())) functions.push_back(call->getFunction());
    llvm::IRBuilder<> b(call);
    b.SetCurrentDebugLocation(call->getDebugLoc());
    auto *i32 = b.getInt32Ty();
    auto *v4i32 = llvm::FixedVectorType::get(i32, 4);
    std::optional<DMAWindow> window;
    // The window proof uses the GEP itself and does not depend on the
    // six-argument attention ABI. A generic dynamic buffer (zero size entry)
    // can also use a 64-bit tile base and bounded 32-bit packet offsets.
    uint64_t staticBytes = 0;
    if (dynamicBytesPerSeq.empty()) {
      auto bounds = staticSourceBytes.find(base->getParent()->getName());
      if (bounds == staticSourceBytes.end() || arg >= bounds->second.size())
        llvm::report_fatal_error("buffer asm requires a source argument bounds entry");
      staticBytes = bounds->second[arg];
    }
    if (!staticBytes) {
      llvm::DominatorTree dominators(*call->getFunction());
      llvm::LoopInfo loops(dominators);
      window = boundedDMAWindow(source, width->getZExtValue(), loops, module.getDataLayout(),
                                b, dynamicBytesPerSeq.empty());
      window ? ++rebased : ++guarded;
      if (window && window->pitchFits) ++pitchGuards;
    }
    auto *baseBits = b.CreatePtrToInt(window ? window->base : base, b.getInt64Ty());
    auto *byteOffset = window ? window->offset : b.CreateTrunc(
        b.CreateSub(b.CreatePtrToInt(source, b.getInt64Ty()), baseBits),
        i32, "dma.buffer.offset");
    llvm::Value *rsrc = llvm::PoisonValue::get(v4i32);
    rsrc = b.CreateInsertElement(rsrc, b.CreateTrunc(baseBits, i32), uint64_t(0));
    rsrc = b.CreateInsertElement(rsrc, b.CreateTrunc(b.CreateLShr(baseBits, 32), i32), 1);

    llvm::Value *byteRange = nullptr;
    bool guardedPointerRange = false;
    if (window) {
      byteRange = b.getInt32(window->capacity);
    } else if (!dynamicBytesPerSeq.empty()) {
      auto *function = call->getFunction();
      if (arg >= 3 || function->arg_size() != 6 ||
          !function->getArg(4)->getType()->isIntegerTy(64) ||
          !function->getArg(5)->getType()->isIntegerTy(64))
        llvm::report_fatal_error("dynamic buffer DMA requires the Q/K/V/O,qLen,kvLen ABI");
      auto *bytes = b.CreateMul(function->getArg(arg == 0 ? 4 : 5),
                                b.getInt64(dynamicBytesPerSeq[arg]));
      byteRange = b.CreateTrunc(bytes, i32, "dma.buffer.bytes");
    } else {
      // A zero entry denotes an allocation whose extent/layout is not static.
      // The tile copy already proves source validity. Use a raw byte window,
      // checking every packet's 64-bit displacement before truncating it for
      // the descriptor. This also supports ordinary dynamic kernel signatures
      // without interpreting their scalar arguments as attention lengths.
      guardedPointerRange = !staticBytes;
      byteRange = b.getInt32(guardedPointerRange ? UINT32_MAX : staticBytes);
    }
    rsrc = b.CreateInsertElement(rsrc, byteRange, 2);
    // CK's gfx9 raw byte-addressed buffer descriptor: stride=0, no swizzle.
    rsrc = b.CreateInsertElement(rsrc, b.getInt32(0x00020000), 3, "dma.buffer.rsrc");
    auto *readFirst = llvm::Intrinsic::getOrInsertDeclaration(&module,
        llvm::Intrinsic::amdgcn_readfirstlane, {i32});
    llvm::Value *lds = nullptr;
    // InstCombine has widened the pointer's integer to inttoptr(zext(read)).
    if (auto *pointer = llvm::dyn_cast<llvm::IntToPtrInst>(call->getArgOperand(1)); pointer && reuseLeaderRead) {
      llvm::Value *integer = pointer->getOperand(0);
      if (auto *widened = llvm::dyn_cast<llvm::ZExtInst>(integer)) integer = widened->getOperand(0);
      if (auto *read = llvm::dyn_cast<llvm::CallInst>(integer); read && read->getCalledFunction() == readFirst)
        lds = read;
    }
    if (!lds)
      lds = b.CreateCall(readFirst, {b.CreatePtrToInt(call->getArgOperand(1), i32)}, "dma.buffer.lds");
    if ((window && window->pitchFits) || guardedPointerRange ||
        (!window && !dynamicBytesPerSeq.empty())) {
      llvm::Value *fits;
      if (window && window->pitchFits) {
        fits = window->pitchFits;
      } else if (guardedPointerRange) {
        auto *displacement = b.CreateSub(b.CreatePtrToInt(source, b.getInt64Ty()), baseBits);
        auto *packetFits = b.CreateICmpULE(displacement,
            b.getInt64(UINT32_MAX - width->getZExtValue()));
        auto *ballot = llvm::Intrinsic::getOrInsertDeclaration(
            &module, llvm::Intrinsic::amdgcn_ballot, {b.getInt64Ty()});
        // Keep the branch wave-uniform, including waves crossing the 4GiB
        // boundary. The synchronous fallback retains the full source pointer.
        fits = b.CreateICmpEQ(b.CreateCall(ballot, {packetFits}),
            b.CreateCall(ballot, {b.getTrue()}), "dma.buffer.fits");
      } else {
        fits = b.CreateICmpULE(call->getFunction()->getArg(arg == 0 ? 4 : 5),
            b.getInt64(UINT32_MAX / dynamicBytesPerSeq[arg]), "dma.buffer.fits");
      }
      llvm::Instruction *yes, *no;
      llvm::SplitBlockAndInsertIfThenElse(fits, call, &yes, &no);
      // Capacity is an export detail, independent of the logical full-tile
      // proof. Keep it out of BlockIR so K/V scheduling sees unconditional
      // full copies. Huge allocations use full-width synchronous loads with
      // the original 64-bit pointer, followed by the same publication wait.
      llvm::IRBuilder<> fallback(no);
      auto *lo = llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::amdgcn_mbcnt_lo);
      auto *hi = llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::amdgcn_mbcnt_hi);
      auto *lane = fallback.CreateCall(hi, {fallback.getInt32(-1),
          fallback.CreateCall(lo, {fallback.getInt32(-1), fallback.getInt32(0)})});
      unsigned bytes = width->getZExtValue();
      auto *packetType = llvm::FixedVectorType::get(fallback.getHalfTy(), bytes / 2);
      auto *packet = fallback.CreateAlignedLoad(packetType, source, llvm::Align(bytes));
      auto *address = fallback.CreateAdd(lds, fallback.CreateMul(lane, fallback.getInt32(bytes)));
      auto *destination = fallback.CreateIntToPtr(address, call->getArgOperand(1)->getType());
      fallback.CreateAlignedStore(packet, destination, llvm::Align(bytes));
      b.SetInsertPoint(yes);
    }
    // M0 is an explicit output (its post-asm value is the LDS base), not an
    // opaque reserved-register clobber. The unused result still describes the
    // register definition to codegen and avoids the reserved clobber warning.
    auto *type = llvm::FunctionType::get(i32, {i32, i32, v4i32}, false);
    auto *assembly = llvm::InlineAsm::get(type,
        width->equalsInt(8) ? detail::DMA64Asm : detail::DMA128Asm,
        detail::DMAConstraints, true);
    auto *issue = b.CreateCall(type, assembly, {lds, byteOffset, rsrc});
    issue->addFnAttr(llvm::Attribute::Convergent);
    issue->setDoesNotThrow();
    call->eraseFromParent();
  }
  if (rebased || guarded)
    llvm::errs() << "Dynamic DMA windows: rebased=" << rebased << ", capacity-guarded=" << guarded
                 << ", pitch-guarded=" << pitchGuards << "\n";
  // Inline asm is opaque to asyncmark bookkeeping. This path only accepts
  // drain-all waits, and emits an explicit hardware wait before publication.
  for (auto *function : functions) {
    SmallVector<llvm::CallInst *> markers;
    for (auto &block : *function)
      for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
          if (auto *callee = call->getCalledFunction(); callee &&
              (callee->getName() == "llvm.amdgcn.asyncmark" ||
               callee->getName() == "llvm.amdgcn.wait.asyncmark")) markers.push_back(call);
    for (auto *call : markers) {
      if (call->arg_size()) {
        auto *count = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
        if (!count || !count->isZero()) llvm::report_fatal_error("asm128 requires wait.asyncmark(0)");
        llvm::IRBuilder<> b(call);
        b.SetCurrentDebugLocation(call->getDebugLoc());
        auto *type = llvm::FunctionType::get(b.getVoidTy(), false);
        auto *wait = b.CreateCall(type, llvm::InlineAsm::get(type,
            detail::WaitAsm, detail::WaitConstraints, true));
        wait->addFnAttr(llvm::Attribute::Convergent);
        wait->setDoesNotThrow();
      }
      call->eraseFromParent();
    }
  }
  if (generic && generic->use_empty()) generic->eraseFromParent();
  if (planned && planned->use_empty()) planned->eraseFromParent();
}

void splitFullWaveAsyncDMAToDwords(llvm::Module &module) {
  if (auto *planned = module.getFunction(PlannedAsyncDMA); planned && !planned->use_empty())
    llvm::report_fatal_error("planned 8B DMA requires buffer-asm export");
  auto *generic = module.getFunction("llvm.amdgcn.global.load.async.lds");
  if (!generic) return;
  SmallVector<llvm::CallInst *> wide;
  for (llvm::User *user : generic->users())
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(user))
      if (auto *bytes = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2));
          bytes && bytes->equalsInt(16))
        wide.push_back(call);
  if (wide.empty()) return;
  auto *loCount = llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::amdgcn_mbcnt_lo);
  auto *hiCount = llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::amdgcn_mbcnt_hi);
  auto *permute = llvm::Intrinsic::getOrInsertDeclaration(&module, llvm::Intrinsic::amdgcn_ds_bpermute);
  for (auto *call : wide) {
    // The generated attention copies have zero immediate offset. Fold any
    // source displacement into the address before using this transformation.
    auto *offset = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(3));
    if (!offset || !offset->isZero())
      llvm::report_fatal_error("split DMA requires zero immediate offset");
    llvm::IRBuilder<> b(call);
    b.SetCurrentDebugLocation(call->getDebugLoc());
    auto *lowLane = b.CreateCall(loCount, {b.getInt32(-1), b.getInt32(0)});
    auto *lane = b.CreateCall(hiCount, {b.getInt32(-1), lowLane}, "dma.lane");
    auto *bits = b.CreatePtrToInt(call->getArgOperand(0), b.getInt64Ty());
    auto *low = b.CreateTrunc(bits, b.getInt32Ty());
    auto *high = b.CreateTrunc(b.CreateLShr(bits, 32), b.getInt32Ty());
    auto *word = b.CreateShl(b.CreateAnd(lane, b.getInt32(3)), 2);
    for (unsigned part = 0; part < 4; ++part) {
      // Original destination = base + 16*sourceLane + 4*word.
      // Instruction part stores at base + 256*part + 4*lane, hence
      // sourceLane = 16*part + lane/4, word = lane%4.
      auto *index = b.CreateAdd(b.CreateAnd(lane, b.getInt32(60)), b.getInt32(64 * part));
      auto *srcLow = b.CreateCall(permute, {index, low});
      auto *srcHigh = b.CreateCall(permute, {index, high});
      auto *address = b.CreateOr(b.CreateZExt(srcLow, b.getInt64Ty()),
          b.CreateShl(b.CreateZExt(srcHigh, b.getInt64Ty()), 32));
      address = b.CreateAdd(address, b.CreateZExt(word, b.getInt64Ty()));
      auto *src = b.CreateIntToPtr(address, call->getArgOperand(0)->getType());
      auto *dst = b.CreateGEP(b.getInt8Ty(), call->getArgOperand(1), b.getInt32(part * 256));
      b.CreateCall(generic, {src, dst, b.getInt32(4), b.getInt32(0), call->getArgOperand(4)});
    }
    call->eraseFromParent();
  }
  // Guard the final shuffled source plus subword offset, not just the original
  // wide pointer. Otherwise backend offset folding can shift LDS as well.
  protectAsyncDMASourceAddresses(module);
}

void prepareSharedMemoryForLegacyLLVM(llvm::Module &module) {
  SmallVector<Instruction *> joins;
  for (Function &function : module)
    for (BasicBlock &block : function)
      for (Instruction &inst : block)
        if (isa<SelectInst, PHINode>(inst) && inst.getType()->isAggregateType() &&
            containsSharedPointer(inst.getType()))
          joins.push_back(&inst);
  for (Instruction *join : joins) {
    llvm::IRBuilder<> builder(join);
    builder.SetCurrentDebugLocation(join->getDebugLoc());
    llvm::Value *replacement;
    if (auto *select = dyn_cast<SelectInst>(join)) {
      replacement = splitDescriptorSelect(builder, select->getCondition(),
                                           select->getTrueValue(), select->getFalseValue());
    } else {
      auto *phi = cast<PHINode>(join);
      // An invoke result is only available on its normal edge; splitting that
      // edge needs an EH-aware transform. Weft emits ordinary branch edges.
      if (!llvm::all_of(phi->blocks(), [](BasicBlock *block) {
            return isa<UncondBrInst, CondBrInst, SwitchInst>(block->getTerminator());
          }))
        continue;
      builder.SetInsertPoint(phi->getParent(), phi->getParent()->getFirstInsertionPt());
      SmallVector<unsigned> indices;
      replacement = splitDescriptorPhi(phi, phi->getType(), indices, builder);
    }
    join->replaceAllUsesWith(replacement);
    join->eraseFromParent();
  }
  SmallVector<Constant *> sharedGlobals;
  for (GlobalVariable &global : module.globals())
    if (global.getAddressSpace() == 3)
      sharedGlobals.push_back(&global);
  convertUsersOfConstantsToInstructions(sharedGlobals);
}

static void replaceAll(std::string &text, StringRef from, StringRef to) {
  size_t pos = 0;
  while ((pos = text.find(from.str(), pos)) != std::string::npos) {
    text.replace(pos, from.size(), to.str());
    pos += to.size();
  }
}

void legalizeLLVMTextForLLVM22(std::string &text) {
  // LLVM 24 prints decimal literals rounded at the declared precision, plus
  // f0x/inf/nan spellings. LLVM 22 requires exact hexadecimal constants.
  // Track the last scalar FP type on each line, including vector element
  // types, since binary instructions do not repeat the second operand's type.
  // Skip strings/comments so assembly, names and debug info remain unchanged.
  static const std::regex literal(
      R"re(("(?:[^"\\]|\\.)*"|;[^\n]*|\n)|\b(half|bfloat|float|double)\b|(f0x[0-9A-Fa-f]+|[+-]?(?:[0-9]+\.[0-9]*(?:[eE][+-]?[0-9]+)?|inf|qnan|s?nan\(0x[0-9A-Fa-f]+\))))re");
  llvm::LLVMContext context;
  llvm::Module module("llvm22-float-constants", context);
  std::string result;
  std::string type;
  size_t position = 0;
  for (std::sregex_iterator it(text.begin(), text.end(), literal), end;
       it != end; ++it) {
    const auto &match = *it;
    if (match[1].matched) {
      if (match.str() == "\n")
        type.clear();
      continue;
    }
    auto isNameChar = [](unsigned char c) {
      return std::isalnum(c) || c == '_' || c == '.' || c == '$' ||
             c == '-' || c == '%' || c == '@' || c == '!';
    };
    size_t begin = match.position(), tokenEnd = begin + match.length();
    if ((begin && isNameChar(text[begin - 1])) ||
        (tokenEnd < text.size() && isNameChar(text[tokenEnd])))
      continue;
    if (match[2].matched) {
      type = match.str();
      continue;
    }
    if (type.empty())
      continue;
    llvm::SMDiagnostic diagnostic;
    auto *constant = llvm::dyn_cast_or_null<llvm::ConstantFP>(
        llvm::parseConstantValue(type + " " + match.str(), diagnostic, module));
    if (!constant)
      continue;
    llvm::APFloat value = constant->getValueAPF();
    llvm::APInt bits = value.bitcastToAPInt();
    if (type == "float") {
      if (value.isNaN()) {
        // APFloat::convert quiets signaling NaNs. Widen the encoding directly
        // so the sign, signaling bit and payload survive the textual roundtrip.
        uint64_t raw = bits.getZExtValue();
        bits = llvm::APInt(64, ((raw & 0x80000000ULL) << 32) |
                                  0x7ff0000000000000ULL |
                                  ((raw & 0x007fffffULL) << 29));
      } else {
        bool losesInfo;
        value.convert(llvm::APFloat::IEEEdouble(),
                      llvm::APFloat::rmNearestTiesToEven, &losesInfo);
        bits = value.bitcastToAPInt();
      }
    }
    llvm::SmallString<32> hex;
    bits.toStringUnsigned(hex, 16);
    result.append(text, position, match.position() - position);
    result += "0x";
    if (type == "half") result += 'H';
    if (type == "bfloat") result += 'R';
    result.append((bits.getBitWidth() + 3) / 4 - hex.size(), '0');
    result.append(hex.data(), hex.size());
    position = match.position() + match.length();
  }
  result.append(text, position, std::string::npos);
  text = std::move(result);
}

void legalizeLLVMTextForLegacyLLVM(std::string &text) {
  // Keep these ordered mappings in sync with legalizeLLVMText.py. Preserve
  // representable memory effects before applying the historical fallback.
  static const std::pair<std::regex, const char *> mappings[] = {
      {std::regex(R"(memory\(none\))"), "readnone"},
      {std::regex(R"(memory\(read\))"), "readonly"},
      {std::regex(R"(memory\(write\))"), "writeonly"},
      {std::regex(R"(memory\(argmem:\s*readwrite\))"), "argmemonly"},
      {std::regex(R"(memory\(argmem:\s*read\))"), "argmemonly readonly"},
      {std::regex(R"(memory\(argmem:\s*write\))"), "argmemonly writeonly"},
      {std::regex(R"(memory\(inaccessiblemem:\s*readwrite\))"), "inaccessiblememonly"},
      {std::regex(R"(memory\(inaccessiblemem:\s*read\))"), "inaccessiblememonly readonly"},
      {std::regex(R"(memory\(inaccessiblemem:\s*write\))"), "inaccessiblememonly writeonly"},
      {std::regex(R"(memory\(argmem:\s*readwrite,\s*inaccessiblemem:\s*readwrite\))"),
       "inaccessiblemem_or_argmemonly"},
  };
  for (const auto &[pattern, replacement] : mappings)
    text = std::regex_replace(text, pattern, replacement);

  // Keep the textual IR parseable by older llvm-link builds used downstream.
  // Shared-memory views can fold into constant-expression GEPs. Older parsers
  // accept inbounds, but not the newer GEP nuw/nusw flags. Drop only GEP flags;
  // integer arithmetic no-wrap flags and the address calculation stay intact.
  replaceAll(text, "getelementptr inbounds nuw ", "getelementptr inbounds ");
  replaceAll(text, "getelementptr nusw ", "getelementptr ");
  replaceAll(text, "getelementptr nuw ", "getelementptr ");
  // InstCombine after MMAC fusion may infer disjoint OR operands. The flag
  // is newer than LLVM 15; dropping the promise preserves the OR result.
  replaceAll(text, "or disjoint ", "or ");
  replaceAll(text, "zext nneg ", "zext ");
  replaceAll(text, "icmp samesign ", "icmp ");
  replaceAll(text, " captures(none)", "");
  replaceAll(text, " memory(none)", " readnone");
  replaceAll(text, " memory(argmem: read)", "");
  replaceAll(text, " memory(argmem: write)", "");
  replaceAll(text, " memory(argmem: readwrite)", "");
}

static void printLLVM22CompatibleIR(Module &module, raw_ostream &os) {
  scalarizeVectorGuards(module);
  protectAsyncDMASourceAddresses(module);
  lowerWideAsyncDMAToHCU(module);
  std::string text;
  raw_string_ostream buffer(text);
  module.print(buffer, nullptr);
  buffer.flush();
  legalizeLLVMTextForLLVM22(text);

  os << text;
}

static std::optional<OptimizationLevel> mapToLevel(unsigned optLevel) {
  switch (optLevel) {
  case 0:
    return OptimizationLevel::O0;
  case 1:
    return OptimizationLevel::O1;
  case 2:
    return OptimizationLevel::O2;
  case 3:
    return OptimizationLevel::O3;
  }
  return std::nullopt;
}

static std::function<Error(Module *)> makeOptimizingPipeline(unsigned optLevel, TargetMachine *targetMachine) {
  return [optLevel, targetMachine](Module *m) -> Error {
    std::optional<OptimizationLevel> ol = mapToLevel(optLevel);
    if (!ol) {
      assert(false);
    }
    LoopAnalysisManager lam;
    FunctionAnalysisManager fam;
    CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;

    PipelineTuningOptions tuningOptions;
    tuningOptions.LoopUnrolling = true;
    tuningOptions.LoopInterleaving = true;
    tuningOptions.LoopVectorization = true;
    tuningOptions.SLPVectorization = true;

    PassBuilder pb(targetMachine, tuningOptions);

    // std::string pluginFile = KernelCodeGen::tools::getenv("AMDGCN_INSTRUMENTATION_LIB");
    // if (!pluginFile.empty()) {
    //     llvm::errs() << "Adding AMDGCN instrumentation pass to pipeline" << "\n";
    //     auto passPlugin = llvm::PassPlugin::Load(pluginFile);
    //     if (!passPlugin) {
    //             llvm::Error Err = passPlugin.takeError();
    //             llvm::errs() << "ERROR: " << Err << "\n";
    //             consumeError(std::move(Err));
    //     }
    //     passPlugin->registerPassBuilderCallbacks(pb);
    // }

    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    ModulePassManager mpm;
    pb.registerVectorizerStartEPCallback(
        [&](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel level) {
          fpm.addPass(InstCombinePass());
        });
    mpm.addPass(pb.buildPerModuleDefaultPipeline(*ol));
    mpm.run(*m, mam);
    return Error::success();
  };
}

std::string translateMLIRToLLVMIR(mlir::ModuleOp module, Target target, const int wavesPerEU) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::DLTIDialect, mlir::func::FuncDialect>();
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  registerNVVMDialectTranslation(registry);
  registerROCDLDialectTranslation(registry);
  registerWeftLLVMTranslation(registry);
  module.getContext()->appendDialectRegistry(registry);

  llvm::LLVMContext llvmContext;
  std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext);

  if (!llvmModule) {
    llvm::errs() << "Failed to emit LLVM IR\n";
    return "";
  }
  
//   auto externLibs = getExternLibs(module);
//   for (auto &lib : externLibs) {
//     if (linkExternLib(*llvmModule, lib.first, lib.second, target))
//       return nullptr;
//   }

  // Weft translation has already completed MMA and lifetime-anchor contracts.
  auto optPipeline = makeOptimizingPipeline(/*optLevel=*/3, /*targetMachine=*/nullptr);
  if (auto err = optPipeline(llvmModule.get())) {
    llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
    return "";
  }  
  std::string str;
  llvm::raw_string_ostream os(str);
  printLLVM22CompatibleIR(*llvmModule, os);
  os.flush();
  return str;
}


std::string translate(mlir::ModuleOp& mod, mlir::weft::Target target) {
#if 1
  if (target == mlir::weft::Target::ROCm) {
    const int wavesPerEU = 0;
    return translateMLIRToLLVMIR(mod, target, wavesPerEU);
  }
  if(target == mlir::weft::Target::CUDA){
    return translateMLIRToLLVMIR(mod, target, /*wavesPerEU=*/0);
  }
  return "-";
#endif

#if 0  // 外部导入 mlir llvm
  mlir::MLIRContext testContext;
  testContext.loadDialect<
    func::FuncDialect,memref::MemRefDialect,scf::SCFDialect,gpu::GPUDialect, NVVM::NVVMDialect, 
    arith::ArithDialect,cf::ControlFlowDialect,LLVM::LLVMDialect,ROCDL::ROCDLDialect
  >();
  const char* llvmdialectfileName = "/home/xiebaokang/projects/mymlir/DeepGen/_tmp/our.mlir";
  auto temp = mlir::parseSourceFile<ModuleOp>(llvmdialectfileName,&testContext);
  auto testmod = temp.get();
  std::string llvmIR = std::move(translateMLIRToLLVMIR(testmod, target, 0));
  llvm::outs() << "======================llvm ir\n" << llvmIR << "\n";
  // const int capability = 80;
  // const int version = 81;
  // auto paths = generatePTXAndCubinFromLLIRFile(llvmIR, capability, version);
  // return paths.second;
#endif

#if 0  // 外部导入 llvm ir
  std::ifstream ifs("/home/xiebaokang/projects/mymlir/DeepGen/_tmp/our.llvm");
  std::stringstream buffer;
  if(ifs.is_open()){
    buffer << ifs.rdbuf();
    ifs.close();
  }
  auto llvmIR = buffer.str();
  // llvm::outs() << "======================llvm ir\n" << llvmIR << "\n";
  const int capability = 80;
  const int version = 81;
  auto paths = generatePTXAndCubinFromLLIRFile(llvmIR, capability, version);
  return paths.second;
#endif

}

} // namespace mlir::weft
