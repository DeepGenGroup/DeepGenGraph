// Include LLVM codegen headers before LowerInfo.h's legacy TID macro.
#include "llvm/Passes/PassBuilder.h"
#include "Conversion/ConvertToLLVM/AttentionLoop.h"
#include "Conversion/ConvertToLLVM/LocalReduction.h"
#include "Conversion/ConvertToLLVM/CanonicalizeThreadLDSAddresses.h"
#include "Conversion/ConvertToLLVM/ThreadLazySoftmaxBase.h"
#include "Conversion/ConvertToLLVM/SoftmaxCvtPack.h"
#include "Conversion/ConvertToLLVM/PrefetchNextK.h"
#include "Conversion/ConvertToLLVM/ScheduleSoftmaxFragments.h"
#include "Conversion/ConvertToLLVM/PrefetchPairedLDS.h"
#include "Conversion/VectorCanonicalization.h"
#include "Analysis/SchedulingBudget.h"
#include "Conversion/FragmentLDSPrefetch.h"
#include "Common.h"
#include "Conversion/WeftGraphLowering/Passes.h"
#include "Dialect/WeftGraph/IR/WeftGraphOps.h"
#include "Conversion/ConvertToLLVM/LLVMExportUtils.h"
#include "Conversion/ConvertToLLVM/ThreadReductions.h"
#include "Conversion/ConvertToLLVM/PVInterleaveOptions.h"
#include "Dialect/Deepgengraph/IR/DeepgengraphDialect.h"
#include "Dialect/DeepgengraphTriton/IR/DeepgengraphTritonDialect.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "Dialect/Weft/Transforms/Passes.h"
#include "Dialect/Weft/Utils/Utils.h"
#include "Pipeline/PipelineSchedule.h"
#include "Pipeline/SharedMemoryBudget.h"
#include "Pipeline/FragmentScheduling.h"
#include "Pipeline/ScheduleJSON.h"
#include "mlir/Analysis/FlatLinearValueConstraints.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <memory>
#include <vector>

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Conversion/TensorToLinalg/TensorToLinalgPass.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/InitAllExtensions.h"

#include "mlir/InitAllDialects.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include <cassert>
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/InitAllPasses.h"

#include "Analysis/ThreadAnalysis.h"
#include "Analysis/RegisterPressure.h"
#include "Conversion/WeftToBase/Passes.h"
#include "Analysis/LowerInfo.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "Conversion/ConvertToLLVM/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"       // 包含 translateModuleToLLVMIR
#include "mlir/Transforms/Passes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>

using namespace mlir;

namespace {

// The pipeline has already assigned lifetimes, slots and offsets. Only replace
// physical allocations here, never reconstruct storage from logical tiles.
static bool exportSharedMemory(llvm::Module &module, bool dynamic) {
  auto &ctx = module.getContext();
  auto &layout = module.getDataLayout();
  auto *i8 = llvm::Type::getInt8Ty(ctx);
  auto *i32 = llvm::Type::getInt32Ty(ctx);
  SmallVector<std::pair<llvm::GlobalVariable *, uint64_t>> buffers;
  llvm::Align baseAlign(16);
  uint64_t bytes = 0;
  for (auto &global : module.globals()) {
    if (global.getAddressSpace() != 3 || global.isDeclaration() ||
        !global.getName().starts_with("shm_"))
      continue;
    auto *type = global.getValueType();
    auto alignment = global.getAlign().value_or(layout.getABITypeAlign(type));
    baseAlign = std::max(baseAlign, alignment);
    bytes = llvm::alignTo(bytes, alignment);
    auto size = layout.getTypeAllocSize(type);
    if (size.isScalable() || bytes > UINT32_MAX ||
        size.getFixedValue() > UINT32_MAX - bytes) {
      llvm::errs() << "Invalid shared memory size for " << global.getName() << "\n";
      return false;
    }
    buffers.emplace_back(&global, bytes);
    bytes += size.getFixedValue();
  }

  if (dynamic && bytes) {
    // All extern .shared symbols alias the same per-block base on NVPTX.
    // Give unpooled buffers distinct, aligned slices of that single allocation.
    auto *base = new llvm::GlobalVariable(
        module, llvm::ArrayType::get(i8, 0), false,
        llvm::GlobalValue::ExternalLinkage, nullptr, "__weft_dynamic_shared",
        nullptr, llvm::GlobalVariable::NotThreadLocal, 3);
    base->setAlignment(baseAlign);
    for (auto [buffer, offset] : buffers) {
      auto *ptr = llvm::ConstantExpr::getGetElementPtr(
          i8, base, llvm::ConstantInt::get(i32, offset));
      buffer->replaceAllUsesWith(ptr);
      buffer->eraseFromParent();
    }
    // A detached cubin must be launchable without its build directory.
    new llvm::GlobalVariable(
        module, i32, true, llvm::GlobalValue::ExternalLinkage,
        llvm::ConstantInt::get(i32, bytes), "__weft_dynamic_shared_bytes",
        nullptr, llvm::GlobalVariable::NotThreadLocal, 4);
  }

  auto integer = [&](uint64_t n) {
    return llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, n));
  };
  module.getOrInsertNamedMetadata("weft.shared_memory")->addOperand(
      llvm::MDNode::get(ctx, {integer(dynamic ? 0 : bytes),
                              integer(dynamic ? bytes : 0)}));
  return true;
}

LogicalResult annotateAttentionSeqLenPipeline(ModuleOp module) {
  auto attention = module.lookupSymbol<func::FuncOp>("Attn_p2");
  if (!attention)
    return success();

  // Only the attention tile loop: two accumulators (O and rowsum), two
  // GEMMs (QK and PV), and a mask indexed by this loop's seqLen IV.
  SmallVector<affine::AffineForOp> candidates;
  attention.walk([&](affine::AffineForOp loop) {
    if (loop.getNumIterOperands() != 2)
      return;
    unsigned gemms = 0;
    bool hasSeqLenMask = false;
    for (Operation &op : loop.getBody()->without_terminator()) {
      gemms += isa<weft::GemmOp>(op);
      if (isa<weft::MaskOp>(op))
        hasSeqLenMask |=
            llvm::is_contained(op.getOperands(), loop.getInductionVar());
    }
    if (gemms == 2 && hasSeqLenMask)
      candidates.push_back(loop);
  });
  if (candidates.empty())
    return success();
  if (candidates.size() != 1)
    return attention.emitError("expected exactly one attention seqLen loop");
  auto loop = candidates.front();
  // Keep an explicitly supplied scheme (including the reference fixture).
  if (loop->hasAttr("pipeline.stage") || loop->hasAttr("pipeline.order") ||
      loop->hasAttr("pipeline.scheduled"))
    return success();

  // Manual scheme for test_input.mlir after createConvertWeftToBasePass.
  // Check the op sequence so a lowering change cannot silently shift entries.
  const StringRef expectedOps[] = {
      "weft.buffer_view", "weft.copy", "weft.buffer_view", "weft.copy",
      "weft.gemm", "weft.mask", "weft.add", "weft.exp2",
      "weft.alloc_buffer", "weft.reduce", "weft.add", "weft.cast",
      "weft.gemm", "weft.add", "weft.copy", "weft.copy"};
  SmallVector<Operation *> bodyOps;
  for (Operation &op : loop.getBody()->without_terminator())
    bodyOps.push_back(&op);
  if (bodyOps.size() != std::size(expectedOps))
    return loop.emitError()
           << "manual attention pipeline expects " << std::size(expectedOps)
           << " ops before materialising P, got " << bodyOps.size()
           << "; update the pipeline.stage/order arrays for this IR";
  for (auto [index, op] : llvm::enumerate(bodyOps))
    if (op->getName().getStringRef() != expectedOps[index])
      return op->emitError()
             << "manual attention pipeline expected " << expectedOps[index]
             << " at body index " << index;

  // P crosses stage 1 -> 2. The scheduler can rotate explicit alloc_buffer
  // storage only; copy performs the same f32 -> f16 conversion as this cast.
  Operation *pCast = bodyOps[11];
  auto pType = cast<MemRefType>(pCast->getResult(0).getType());
  OpBuilder builder(pCast);
  auto pBuffer = builder.create<weft::AllocBufferOp>(
      pCast->getLoc(), pType.getShape(), pType.getElementType(), 16,
      int64_t(weft::attr::MemorySpace::Shared));
  builder.create<weft::CopyOp>(pCast->getLoc(), pCast->getOperand(0),
                                pBuffer.getResult());
  pCast->getResult(0).replaceAllUsesWith(pBuffer.getResult());
  pCast->erase();

  // One entry per top-level op, excluding affine.yield (17 entries).
  // Body indices: K[0:2], V[2:4], QK[4], softmax/P[5:13],
  //               PV + O accumulation[13:16], rowsum writeback[16].
  // Same schedule as attn_p2_pipeline_scheme.mlir: K(i+2), V/QK(i+1),
  // PV(i), softmax/P(i+1), rowsum(i+1); K/V/P each use two slots.
  loop->setAttr("pipeline.stage", builder.getDenseI64ArrayAttr(
      {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1}));
  loop->setAttr("pipeline.order", builder.getDenseI64ArrayAttr(
      {0, 0, 1, 1, 2, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 5}));
  return success();
}

bool isUnknownLocation(Location loc) { return isa<UnknownLoc>(loc); }

bool isCandidateOperationLine(llvm::StringRef line) {
  llvm::StringRef trimmed = line.trim();
  if (trimmed.empty() || trimmed.starts_with("//") || trimmed.starts_with("#") ||
      trimmed.starts_with("^") || trimmed.starts_with("}"))
    return false;

  if (trimmed.starts_with("module") || trimmed.starts_with("func.func") ||
      trimmed.starts_with("return") || trimmed.starts_with("scf.yield") ||
      trimmed.starts_with("scf.if") || trimmed.starts_with("scf.for") ||
      trimmed.starts_with("deepgengraph.") ||
      trimmed.starts_with("deepgengraph_") || trimmed.starts_with("arith."))
    return true;

  return trimmed.contains(" = ");
}

SmallVector<Location> collectSourceOperationLocations(StringRef filename,
                                                      MLIRContext *ctx) {
  SmallVector<Location> locs;
  auto fileOrErr = llvm::MemoryBuffer::getFile(filename);
  if (!fileOrErr) {
    llvm::errs() << "warning: failed to read source for debug locations: "
                 << filename << "\n";
    return locs;
  }

  llvm::StringRef buffer = (*fileOrErr)->getBuffer();
  size_t start = 0;
  unsigned lineNo = 1;
  while (start <= buffer.size()) {
    size_t end = buffer.find('\n', start);
    llvm::StringRef line =
        buffer.slice(start, end == llvm::StringRef::npos ? buffer.size() : end);
    if (isCandidateOperationLine(line)) {
      size_t col = line.find_first_not_of(" \t");
      locs.push_back(FileLineColLoc::get(
          ctx, filename, lineNo,
          static_cast<unsigned>(col == llvm::StringRef::npos ? 1 : col + 1)));
    }
    if (end == llvm::StringRef::npos)
      break;
    start = end + 1;
    ++lineNo;
  }
  return locs;
}

void setUnknownBlockArgLocs(Operation *op, Location loc) {
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (BlockArgument arg : block.getArguments()) {
        if (isUnknownLocation(arg.getLoc()))
          arg.setLoc(loc);
      }
    }
  }
}

void attachSourceLocationsFromText(ModuleOp module, StringRef filename) {
  SmallVector<Location> sourceLocs =
      collectSourceOperationLocations(filename, module.getContext());
  if (sourceLocs.empty())
    return;

  unsigned locIndex = 0;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    Location sourceLoc =
        sourceLocs[std::min<unsigned>(locIndex, sourceLocs.size() - 1)];
    if (isUnknownLocation(op->getLoc()))
      op->setLoc(sourceLoc);
    setUnknownBlockArgLocs(op, sourceLoc);
    ++locIndex;
  });
}

void fillUnknownLocationsFromParents(Operation *op, Location inheritedLoc) {
  Location currentLoc = op->getLoc();
  if (isUnknownLocation(currentLoc)) {
    op->setLoc(inheritedLoc);
    currentLoc = inheritedLoc;
  }
  setUnknownBlockArgLocs(op, currentLoc);

  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nestedOp : block)
        fillUnknownLocationsFromParents(&nestedOp, currentLoc);
    }
  }
}

FileLineColLoc findFileLineColLoc(Location loc) {
  if (auto fileLoc = dyn_cast<FileLineColLoc>(loc))
    return fileLoc;
  if (auto nameLoc = dyn_cast<NameLoc>(loc))
    return findFileLineColLoc(nameLoc.getChildLoc());
  if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
    for (Location nestedLoc : fusedLoc.getLocations()) {
      if (auto fileLoc = findFileLineColLoc(nestedLoc))
        return fileLoc;
    }
  }
  if (auto callLoc = dyn_cast<CallSiteLoc>(loc)) {
    if (auto fileLoc = findFileLineColLoc(callLoc.getCaller()))
      return fileLoc;
    return findFileLineColLoc(callLoc.getCallee());
  }
  if (auto opaqueLoc = dyn_cast<OpaqueLoc>(loc))
    return findFileLineColLoc(opaqueLoc.getFallbackLocation());
  return {};
}

FileLineColLoc findFileLineColLoc(Operation *op) {
  if (auto fileLoc = findFileLineColLoc(op->getLoc()))
    return fileLoc;
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nestedOp : block) {
        if (auto fileLoc = findFileLineColLoc(&nestedOp))
          return fileLoc;
      }
    }
  }
  return {};
}

void attachLLVMDebugScopes(ModuleOp module, StringRef inputFilename) {
  MLIRContext *ctx = module.getContext();
  Builder builder(ctx);
  llvm::SmallString<128> directory;
  llvm::SmallString<64> basename;
  llvm::sys::path::append(directory, llvm::sys::path::parent_path(inputFilename));
  llvm::sys::path::append(basename, llvm::sys::path::filename(inputFilename));
  if (directory.empty())
    directory = ".";

  auto diFile = LLVM::DIFileAttr::get(ctx, basename.str(), directory.str());
  auto compileUnit = LLVM::DICompileUnitAttr::get(
      DistinctAttr::create(UnitAttr::get(ctx)), llvm::dwarf::DW_LANG_C,
      diFile, builder.getStringAttr("DeepGenGraph MLIR"), false,
      LLVM::DIEmissionKind::LineTablesOnly, /*isDebugInfoForProfiling=*/false,
      LLVM::DINameTableKind::Default);
  auto subroutineType =
      LLVM::DISubroutineTypeAttr::get(ctx, ArrayRef<LLVM::DITypeAttr>{});

  module.walk([&](LLVM::LLVMFuncOp func) {
    if (func.getBody().empty())
      return;

    if (func.getLoc()->findInstanceOf<FusedLocWith<LLVM::DISubprogramAttr>>())
      return;

    FileLineColLoc fileLoc = findFileLineColLoc(func.getOperation());
    Location funcLoc = fileLoc ? Location(fileLoc) : func.getLoc();
    unsigned line = fileLoc ? fileLoc.getLine() : 1;
    auto name = builder.getStringAttr(func.getName());
    auto subprogram = LLVM::DISubprogramAttr::get(
        ctx, DistinctAttr::create(UnitAttr::get(ctx)), compileUnit, diFile,
        name, name, diFile, line, line, LLVM::DISubprogramFlags::Definition,
        subroutineType, {}, {});
    func->setLoc(FusedLoc::get(ctx, {funcLoc}, subprogram));
  });

  module.walk([&](LLVM::LLVMFuncOp func) {
    auto fusedSubprogram =
        func.getLoc()->findInstanceOf<FusedLocWith<LLVM::DISubprogramAttr>>();
    if (!fusedSubprogram)
      return;

    auto subprogram = fusedSubprogram.getMetadata();
    func.walk([&](Operation *op) {
      if (op == func.getOperation())
        return;

      FileLineColLoc fileLoc = findFileLineColLoc(op->getLoc());
      if (!fileLoc)
        return;

      StringRef locFilename = fileLoc.getFilename().getValue();
      if (locFilename == inputFilename)
        return;

      auto opDiFile = LLVM::DIFileAttr::get(
          ctx, llvm::sys::path::filename(locFilename),
          llvm::sys::path::parent_path(locFilename));
      auto lexicalBlock = LLVM::DILexicalBlockFileAttr::get(
          ctx, subprogram, opDiFile, /*discriminator=*/0);
      op->setLoc(FusedLoc::get(ctx, {op->getLoc()}, lexicalBlock));
    });
  });
}

// Some project passes predate the weft- prefix. Match their pipeline arguments
// too, without dumping generic MLIR cleanups such as CSE and canonicalize.
bool isWeftPass(Pass *pass) {
  static constexpr StringLiteral legacyPasses[] = {
      "deepgengraph-simplify", "add-kernel-arg-info", "add-tensor-memspace",
      "add-memspace", "normalize-attention-k-layout", "fuse-fragment-accumulator",
      "convert-fragment-to-thread", "finalize-thread-tiling", "thread-ir-legalize",
      "ir-deep-optimize"};
  StringRef arg = pass->getArgument();
  return arg.contains("weft") || llvm::is_contained(legacyPasses, arg);
}

struct WeftIRPrinterConfig final : PassManager::IRPrinterConfig {
  WeftIRPrinterConfig() : IRPrinterConfig(/*printModuleScope=*/true) {}

  void printAfterIfEnabled(Pass *pass, Operation *, PrintCallbackFn print) override {
    if (!isWeftPass(pass))
      return;
    // stderr is unbuffered. Emit each MLIR dump in one write while keeping
    // its order relative to diagnostics from the next pass.
    llvm::buffer_ostream buffer(llvm::errs());
    print(buffer);
  }
};

// LLVM IR dumping is independent of the MLIR pass instrumentation.
void dumpLLVMPass(llvm::Module &module, bool enabled, llvm::StringRef name) {
  if (!enabled) return;
  llvm::outs() << "\n---- after llvm " << name << " -----\n";
  module.print(llvm::outs(), /*AssemblyAnnotationWriter=*/nullptr);
  llvm::outs().flush();
}

std::pair<uint32_t, StringRef> getStaticDMAInputSize(Type input) {
  auto shaped = dyn_cast<ShapedType>(input);
  if (!shaped || !shaped.hasStaticShape() || !shaped.getElementType().isF16())
    return {0, "asm128 requires statically bounded FP16 inputs"};
  uint64_t bytes = 2;
  for (int64_t extent : shaped.getShape()) {
    if (extent <= 0 || uint64_t(extent) > UINT32_MAX / bytes)
      return {0, "asm128 requires nonempty FP16 inputs smaller than 4GiB"};
    bytes *= extent;
  }
  if (auto memref = dyn_cast<MemRefType>(input); memref && !memref.getLayout().isIdentity()) {
    // A dense permutation at offset zero covers exactly the allocation.
    constexpr llvm::StringLiteral invalidLayout = "asm128 requires dense input allocation bounds";
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(memref.getStridesAndOffset(strides, offset)) || offset != 0)
      return {0, invalidLayout};
    SmallVector<std::pair<int64_t, int64_t>> dimensions;
    for (auto [stride, size] : llvm::zip(strides, memref.getShape()))
      if (size > 1) dimensions.emplace_back(stride, size);
    llvm::sort(dimensions);
    uint64_t expectedStride = 1;
    for (auto [stride, size] : dimensions) {
      if (stride <= 0 || uint64_t(stride) != expectedStride)
        return {0, invalidLayout};
      expectedStride *= size;
    }
  }
  return {static_cast<uint32_t>(bytes), {}};
}

LogicalResult validateStaticDMAInputs(ArrayRef<Type> inputs) {
  if (inputs.size() < 3) {
    llvm::errs() << "asm128 requires statically bounded attention inputs\n";
    return failure();
  }
  for (Type input : inputs.take_front(3)) {
    auto [bytes, diagnostic] = getStaticDMAInputSize(input);
    if (!bytes) {
      llvm::errs() << diagnostic << '\n';
      return failure();
    }
  }
  return success();
}

void runExportO3(llvm::Module &module) {
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager cgscc;
  llvm::ModuleAnalysisManager modules;
  // opt's default<O3> alias enables both vectorizers; the library's
  // PipelineTuningOptions defaults leave SLP disabled.
  llvm::PipelineTuningOptions tuning;
  tuning.LoopVectorization = true;
  tuning.SLPVectorization = true;
  llvm::PassBuilder builder(nullptr, tuning);
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(cgscc);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, cgscc, modules);
  auto pipeline = builder.buildPerModuleDefaultPipeline(
      llvm::OptimizationLevel::O3);
  pipeline.run(module, modules);
}

bool printLLVM22CompatibleIR(llvm::Module &module, llvm::raw_ostream &os,
                             bool splitPackedDMA,
                             const weft::StaticDMAInputSizes &asmSourceBytes,
                             weft::AttentionLoopOptions attentionLoop,
                             weft::ReductionTreeMode reductionTree,
                             bool cleanupLate,
                             bool canonicalizeExport = false,
                             bool reuseLeaderRead = false,
                             bool dumpPasses = false,
                             bool optimizeLLVM = true,
                             bool preserveSchedule = false,
                             llvm::ArrayRef<uint64_t> dynamicDMABytesPerSeq = {}) {
  // Dynamic descriptor proofs need the same canonical integer/GEP form as
  // late export cleanup. In particular V's affine inverse still contains
  // redundant casts/selects after address rematerialization. Normalize before
  // choosing a capacity fallback, while keeping explicit schedules untouched.
  bool dynamicDMA = !dynamicDMABytesPerSeq.empty() ||
      llvm::any_of(asmSourceBytes, [&](const auto &entry) {
        auto *fn = module.getFunction(entry.getKey());
        if (!fn) return false;
        for (auto &arg : fn->args())
          if (arg.getType()->isPointerTy() && arg.getArgNo() < entry.getValue().size() &&
              !entry.getValue()[arg.getArgNo()]) return true;
        return false;
      });
  if (dynamicDMA && canonicalizeExport && !preserveSchedule)
    mlir::weft::canonicalizeLLVMExport(module);
  if (!asmSourceBytes.empty() || !dynamicDMABytesPerSeq.empty())
    mlir::weft::lowerWideAsyncDMAToBufferAsm(module, asmSourceBytes, reuseLeaderRead,
                                           dynamicDMABytesPerSeq);
  else if (splitPackedDMA)
    mlir::weft::splitFullWaveAsyncDMAToDwords(module);
  mlir::weft::protectAsyncDMASourceAddresses(module);
  if (!splitPackedDMA && asmSourceBytes.empty() && dynamicDMABytesPerSeq.empty())
    mlir::weft::lowerWideAsyncDMAToHCU(module);
  dumpLLVMPass(module, dumpPasses, "lowerAsyncDMA");

  // Lifetime optimization exposes thread bounds and folds LDS leader guards.
  // After all late rewrites, merge the now-constant branches and clean up
  // register expressions. Accumulator fusion is complete in block IR.
  if (cleanupLate)
    mlir::weft::cleanupLLVMInstructions(module, /*simplifyCFG=*/true);
  dumpLLVMPass(module, dumpPasses, "cleanupLLVMInstructions.late");

  // PV, paired LDS and softmax schedules are complete in ThreadIR.
  // DMA lowering still creates duplicate descriptors. Retain the generic
  // cleanup formerly bundled with the LLVM LDS scheduler so cross-BN K0 sees
  // a common resource; this performs no scheduling or pairing.
  if (canonicalizeExport && !preserveSchedule) mlir::weft::canonicalizeLLVMExport(module);
  dumpLLVMPass(module, dumpPasses, "canonicalizeLLVMExport");
  if (!preserveSchedule) mlir::weft::anchorNextKSums(module);
  dumpLLVMPass(module, dumpPasses, "anchorNextKSums");

  // Match the standalone pre-link opt -passes='default<O3>' stage. Keep
  // TargetMachine unset: target-specific optimization and device-library
  // linking still belong to GenHsaco.sh. Run after every custom LLVM rewrite.
  if (llvm::verifyModule(module, &llvm::errs())) {
    llvm::errs() << "Invalid LLVM IR before export optimization\n";
    return false;
  }
  llvm::LLVMContext optimizationContext;
  std::unique_ptr<llvm::Module> optimizedModule;
  llvm::Module *exportModule = &module;
  if (optimizeLLVM) {
    // Reproduce opt's reader boundary too: it upgrades intrinsic attributes
    // and resets value-name uniquing/use ordering left by earlier rewrites.
    std::string input;
    llvm::raw_string_ostream inputStream(input);
    module.print(inputStream, nullptr);
    inputStream.flush();
    mlir::weft::legalizeLLVMTextForLLVM22(input);
    llvm::SMDiagnostic diagnostic;
    optimizedModule = llvm::parseIR(
        llvm::MemoryBufferRef(input, module.getModuleIdentifier()), diagnostic,
        optimizationContext);
    if (!optimizedModule) {
      diagnostic.print("MyTest LLVM export", llvm::errs());
      return false;
    }
    exportModule = optimizedModule.get();
    if (llvm::verifyModule(*exportModule, &llvm::errs())) {
      llvm::errs() << "Invalid LLVM IR after export roundtrip\n";
      return false;
    }
    runExportO3(*exportModule);
    if (llvm::verifyModule(*exportModule, &llvm::errs())) {
      llvm::errs() << "Invalid LLVM IR after export optimization\n";
      return false;
    }
    dumpLLVMPass(*exportModule, dumpPasses, "default<O3>");
  }
  llvm::errs() << "LLVM export optimization: "
               << (optimizeLLVM ? "default<O3>" : "disabled") << '\n';

  mlir::weft::scalarizeVectorGuards(*exportModule);
  mlir::weft::localizeLateRegisterOperands(*exportModule, preserveSchedule);
  if (llvm::verifyModule(*exportModule, &llvm::errs())) return false;
  dumpLLVMPass(*exportModule, dumpPasses, "scalarizeVectorGuards");

  // Final address identities and packed fragment order are visible only after
  // late operand localization. Re-run LICM/CSE only when a rewrite matched.
  bool changed = false;
  if (optimizeLLVM && !preserveSchedule) {
    if (attentionLoop.hasLoopRewrites())
      changed = weft::optimizeAttentionLoops(*exportModule, attentionLoop);
    // Rebuild local extrema after any cross-lane motion, before the shared O3.
    if (reductionTree != weft::ReductionTreeMode::Off)
      changed |= weft::optimizeLocalReductionTrees(*exportModule, reductionTree);
  }
  if (changed) {
    if (llvm::verifyModule(*exportModule, &llvm::errs())) return false;
    dumpLLVMPass(*exportModule, dumpPasses, "attentionLoop");
    runExportO3(*exportModule);
    if (llvm::verifyModule(*exportModule, &llvm::errs())) return false;
    dumpLLVMPass(*exportModule, dumpPasses, "attentionLoopO3");
  }

  // Fold after address LICM so the mask splat does not move ahead of the
  // hoisted LDS bases. O3 merges the two predicates' common row arithmetic.
  if (optimizeLLVM && !preserveSchedule && attentionLoop.hardware &&
      !attentionLoop.disableRelativeMaskImmediates &&
      weft::foldRelativeMaskImmediates(*exportModule, *attentionLoop.hardware)) {
    if (llvm::verifyModule(*exportModule, &llvm::errs())) return false;
    dumpLLVMPass(*exportModule, dumpPasses, "relativeMaskImmediates");
    runExportO3(*exportModule);
    if (llvm::verifyModule(*exportModule, &llvm::errs())) return false;
    dumpLLVMPass(*exportModule, dumpPasses, "relativeMaskImmediatesO3");
  }

  std::string text;
  llvm::raw_string_ostream buffer(text);
  exportModule->print(buffer, /*AssemblyAnnotationWriter=*/nullptr);
  buffer.flush();

  mlir::weft::legalizeLLVMTextForLLVM22(text);

  os << text;
  return true;
}

} // namespace

void weft::AppendNameToLoc(mlir::Operation* targetOp){
  // 假设 op 是已有的 Operation*，newOpName 是你要追加的信息
  auto origLoc = targetOp->getLoc();
  mlir::MLIRContext *ctx = targetOp->getContext();
  llvm::StringRef extraInfo = targetOp->getName().getStringRef();
  mlir::Location newLoc = origLoc; // 默认降级为原 Loc

  // 1. 匹配并提取 FileLineColLoc
  if (auto fileLoc = llvm::dyn_cast<mlir::FileLineColLoc>(origLoc)) {
    // 获取原 fileName 字符串
    llvm::StringRef origFileName = fileLoc.getFilename().getValue();
    // 拼接新的 fileName
    std::string newFileName = (origFileName + "_" + extraInfo).str();
    // 2. 重新构建包含新 fileName 的 FileLineColLoc
    newLoc = mlir::FileLineColLoc::get(
        mlir::StringAttr::get(ctx, newFileName),
        fileLoc.getLine(),
        fileLoc.getColumn()
    );
  }
  targetOp->setLoc(newLoc);
}

int readDeepgenGraphIRAndConvertToWeftPipeline(int argc, char ** argv) {

  StringRef inputIR = "weft.graph_ir";
  bool inputIRSpecified = false;
  bool emitBlockIR = false;
  std::string hwKind = HW_KIND_DCU;
  std::string hwVersion = HW_VERSION_DCU_BW1000;
  bool targetSpecified = false;
  std::optional<bool> dynamicShm;
  pipeline::ScheduleJSONOptions cpsat;
  bool cpsatStopAfter = false;
  // Named tuning options do not shift the historical positional interface.
  std::string swizzleOptions, workgroupOptions;
  bool canonicalizeLDS = false;
  weft::SoftmaxFragmentMode softmaxFragments = weft::SoftmaxFragmentMode::Off;
  unsigned matrixWidth = weft::scheduling::Automatic;
  weft::MMAChainScheduleOptions mmaSchedule;
  bool pipelineOptimize = true;
  int64_t autoPipelineSlots = 0, autoPipelineDistance = -1;
  // Compatibility spelling only. Translate into generic early constraints;
  // there is no LLVM-level K DMA transformation.
  StringRef legacyDMAMode = "128";
  unsigned legacyDMAArgument = 1;
  std::string sharedCopyConstraints;
  // Legacy debug overrides form a pair. Supplying either leaves the other
  // at zero, preserving single-distance experiments.
  bool explicitLDS = false;
  unsigned kLDSPrefetch = 0;
  unsigned kTailPrefetch = 0;
  weft::AttentionLoopOptions attentionLoop;
  bool allowLaneMaxDeferral = true;
  auto reductionTree = weft::ReductionTreeMode::Automatic;
  bool explicitLazyBase = false, lazySoftmaxBase = false;
  bool softmaxCvtPack = false;
  float lazyBaseThreshold = 0.0f;
  bool hoistLDSBases = true, hoistLaneShuffles = true;
  bool dumpWeftPasses = false;
  bool dumpLLVMPasses = false;
  bool optimizeLLVM = true;
  StringRef llvmCleanup = "both";
  bool analyzeRegisterPressure = false;
  bool simplifyLoopControl = true;
  StringRef maskAddBypass = "off";
  StringRef causalMask = "auto";
  StringRef localReduce = "off";
  weft::LocalReductionOptions localReductionOptions;
  llvm::StringRef deferLaneSum = "off";
  weft::DeferLaneSumOptions deferLaneSumOptions;
  unsigned retainFragmentWords = weft::scheduling::Automatic;
  SmallVector<StringRef, 8> ablationGroups;
  auto isAblated = [&](StringRef group) {
    return llvm::is_contained(ablationGroups, group);
  };
  // Named aliases share the legacy validation/defaults without filling omitted
  // arguments: absence of --threads must still preserve input thread attributes.
  const char *argumentNames[] = {nullptr,
      "input", "pipeline", "output", "reorder", "pack-shared", "wmma-layout", "math", "threads", "block-warps", "register-lifetimes", "uniform-masks", "prefetch-packets", "fuse-mask-add", "lds-reuse-words", "dma-pack", "dma-export", "qk-tile", "vo-tile"};
  const char *arguments[19] = {};
  SmallVector<char *> positional{argv[0]};
  for (int i = 1; i < argc; ++i) {
    StringRef option(argv[i]);
    bool namedArgument = false;
    if (option.starts_with("--")) {
      auto named = option.drop_front(2).split('=');
      for (unsigned index = 1; index < 19; ++index) {
        if (named.first != argumentNames[index]) continue;
        if (named.second.empty()) {
          llvm::errs() << "use --" << named.first << "=VALUE (nonempty value required)\n";
          return 1;
        }
        if (arguments[index]) {
          llvm::errs() << "duplicate option --" << named.first << "\n";
          return 1;
        }
        arguments[index] = named.second.data();
        namedArgument = true;
        break;
      }
    }
    if (namedArgument) continue;
    if (option.consume_front("--ablate=")) {
      if (isAblated(option)) {
        llvm::errs() << "duplicate option --ablate\n";
        return 1;
      }
      if (option != "block-compute" && option != "block-scheduling" &&
          option != "block-layout" && option != "block-memory" &&
          option != "fragment-scheduling" && option != "fragment-compute" &&
          option != "global-prefetch" && option != "fragment-retention" &&
          option != "lds-prefetch" && option != "address-hoist" &&
          option != "acc-init-mov64" && option != "pv-pack-interleave" &&
          option != "relative-mask-immediates" && option != "causal-mask" &&
          option != "thread-scheduling" && option != "thread-compute") {
        llvm::errs() << "unknown ablation group: " << option << '\n';
        return 1;
      }
      ablationGroups.push_back(option);
      continue;
    }
    if (option.split('=').first == "--input_ir" ||
        option.split('=').first == "--input-ir") {
      if (inputIRSpecified) {
        llvm::errs() << "duplicate option --input_ir\n";
        return 1;
      }
      inputIR = option.split('=').second;
      if (inputIR != "weft.graph_ir" && inputIR != "weft.block_ir") {
        llvm::errs() << "use --input_ir=weft.graph_ir|weft.block_ir "
                        "(default: weft.graph_ir)\n";
        return 1;
      }
      inputIRSpecified = true;
      continue;
    }
    if (option.consume_front("--target=")) {
      if (option == "dcu" || option == "dcu:bw1000" || option == "bw1000" ||
          option == "rocm" || option == "gfx936") {
        hwKind = HW_KIND_DCU;
        hwVersion = HW_VERSION_DCU_BW1000;
      } else if (option == "nvidia" || option == "nvidia:a100" || option == "a100" ||
                 option == "nv-a100" || option == "nvidia-a100" || option == "cuda" ||
                 option == "sm_80" || option == "sm_90") {
        hwKind = HW_KIND_NVIDIA;
        hwVersion = HW_VERSION_NV_A100;
      } else {
        llvm::errs() << "unknown --target: " << option
                     << " (expected dcu:bw1000 or nvidia:a100)\n";
        return 1;
      }
      targetSpecified = true;
      continue;
    }
    if (option.consume_front("--dynamic-shm=")) {
      if (option != "0" && option != "1") {
        llvm::errs() << "use --dynamic-shm=0|1\n";
        return 1;
      }
      dynamicShm = option == "1";
      continue;
    }
    if (option.consume_front("--emit=")) {
      if (option != "block-ir" && option != "llvm") {
        llvm::errs() << "use --emit=block-ir|llvm (default: llvm)\n";
        return 1;
      }
      emitBlockIR = option == "block-ir";
      continue;
    }
    if (option.consume_front("--llvm-cleanup=")) {
      if (option != "both" && option != "early" && option != "late" && option != "none") {
        llvm::errs() << "use --llvm-cleanup=both|early|late|none (default: both)\n";
        return 1;
      }
      llvmCleanup = option;
      continue;
    }
    if (option.consume_front("--llvm-opt=")) {
      if (option != "0" && option != "3") {
        llvm::errs() << "use --llvm-opt=0|3 (default: 3; 0 disables export optimization)\n";
        return 1;
      }
      optimizeLLVM = option == "3";
      continue;
    }
    if (option.consume_front("--analyze-register-pressure=")) {
      if (option != "0" && option != "1") {
        llvm::errs() << "use --analyze-register-pressure=0|1\n"; return 1;
      }
      analyzeRegisterPressure = option == "1";
      continue;
    }
    if (option.consume_front("--cpsat-export=")) { cpsat.exportPath = option.str(); continue; }
    if (option.consume_front("--cpsat-import=")) { cpsat.importPath = option.str(); continue; }
    if (option.consume_front("--cpsat-baseline=")) { cpsat.baselinePath = option.str(); continue; }
    if (option.consume_front("--cpsat-loop=")) { cpsat.loopSelector = option.str(); continue; }
    if (option.consume_front("--cpsat-unroll-max-trip-count=")) {
      if (option.getAsInteger(10, cpsat.unrollMaxTripCount)) return 1;
      continue;
    }
    if (option.consume_front("--cpsat-unroll-max-expanded-ops=")) {
      if (option.getAsInteger(10, cpsat.unrollMaxExpandedOps)) return 1;
      continue;
    }
    if (option.consume_front("--cpsat-dump-ir=")) { cpsat.dumpIRPath = option.str(); continue; }
    if (option.consume_front("--cpsat-stop-after=")) {
      if (option != "0" && option != "1") { llvm::errs() << "use --cpsat-stop-after=0|1\n"; return 1; }
      cpsatStopAfter = option == "1"; continue;
    }
    if (option.starts_with("--cpsat-")) { llvm::errs() << "unknown CP-SAT option: " << option << '\n'; return 1; }
    auto [key, value] = option.split('=');
    if (key == "--local-reduce-tree") {
      if (value != "0" && value != "3") {
        llvm::errs() << "use --local-reduce-tree=0|3\n";
        return 1;
      }
      reductionTree = value == "3" ? weft::ReductionTreeMode::Ternary
                                   : weft::ReductionTreeMode::Off;
      continue;
    }
    if (key == "--defer-lane-max" || key == "--relative-mask-immediates") {
      if (value != "0" && value != "1") {
        llvm::errs() << key << " must be 0 or 1\n";
        return 1;
      }
      if (key == "--defer-lane-max") allowLaneMaxDeferral = value == "1";
      else attentionLoop.disableRelativeMaskImmediates = value == "0";
      continue;
    }
    bool consumed = false;
    if (option.consume_front("--auto-pipeline-slots=")) {
      if (option.getAsInteger(10, autoPipelineSlots) || autoPipelineSlots < 0) {
        llvm::errs() << "use --auto-pipeline-slots=N (0 uses loop annotations)\n";
        return 1;
      }
      continue;
    }
    if (option.consume_front("--auto-pipeline-distance=")) {
      if (option.getAsInteger(10, autoPipelineDistance) || autoPipelineDistance < -1) {
        llvm::errs() << "use --auto-pipeline-distance=N (-1 uses hints, 0 only versions buffers)\n";
        return 1;
      }
      continue;
    }
    if (option.consume_front("--causal-mask=")) {
      if (option != "auto" && option != "off" && option != "i32" && option != "finite") {
        llvm::errs() << "use --causal-mask=auto|off|i32|finite (finite assumes finite scores and ignores signed zero)\n";
        return 1;
      }
      causalMask = option;
      continue;
    }
    if (!weft::parseSoftmaxFragmentOption(option, softmaxFragments, consumed)) {
      llvm::errs() << "use --softmax-fragments=off|fragment|pv\n"; return 1;
    }
    if (consumed) continue;
    if (!weft::parsePairedLDSOption(option, kLDSPrefetch, consumed)) {
      llvm::errs() << "use --k-lds-prefetch=0..8\n"; return 1;
    }
    if (consumed) { explicitLDS = true; continue; }
    if (!weft::parsePairedLDSTailOption(option, kTailPrefetch, consumed)) {
      llvm::errs() << "use --k-tail-prefetch=0..8\n"; return 1;
    }
    if (consumed) { explicitLDS = true; continue; }
    if (key == "--pipeline-optimize") {
      if (value != "0" && value != "1" && value != "false" && value != "true") {
        llvm::errs() << "use --pipeline-optimize=true|false|1|0 (default true)\n";
        return 1;
      }
      pipelineOptimize = value == "1" || value == "true";
      continue;
    }
    if (!weft::parseLazySoftmaxBaseOption(option, lazySoftmaxBase, lazyBaseThreshold, consumed)) {
      llvm::errs() << "use --lazy-softmax-base=off|<threshold in (0,15]>\n"; return 1;
    }
    if (consumed) { explicitLazyBase = true; continue; }
    if (!weft::parseSoftmaxCvtPackOption(option, softmaxCvtPack, consumed)) {
      llvm::errs() << "use --rounding=rne|rtz (default: rne)\n"; return 1;
    }
    if (consumed) continue;
    if (option.consume_front("--shared-copy-constraints=")) {
      if (!sharedCopyConstraints.empty()) sharedCopyConstraints += ",";
      sharedCopyConstraints += option.str();
      continue;
    }
    if (option.consume_front("--k-dma-arg=")) {
      if (option.getAsInteger(10, legacyDMAArgument)) return 1;
      continue;
    }
    if (option.consume_front("--k-dma=")) {
      if (option != "128" && option != "64" && option != "64-swizzle") {
        llvm::errs() << "use --k-dma=128|64|64-swizzle\n"; return 1;
      }
      legacyDMAMode = option;
      continue;
    }
    if (!weft::parseMMAChainScheduleOption(option, mmaSchedule, consumed)) {
      llvm::errs() << "invalid MMA schedule option: " << option
                   << " (qk-interleave=0|1|2|4, guard-group=-1|0..32, qk-prefetch-words>=0)\n";
      return 1;
    }
    if (consumed) continue;
    if (!weft::parsePVInterleaveOption(option, matrixWidth, consumed)) {
      llvm::errs() << "use --pv-interleave=0|1|2|4 (0=off, 1=guarded serial)\n";
      return 1;
    }
    if (consumed) continue;
    if (!weft::parseDeferLaneSumOption(option, deferLaneSum, deferLaneSumOptions, consumed)) {
      llvm::errs() << "invalid defer-lane-sum option: " << option << "\n";
      return 1;
    }
    if (consumed) continue;
    if (!weft::parseLocalReductionOption(option, localReduce, localReductionOptions, consumed)) {
      llvm::errs() << "invalid local-reduce option: " << option << "\n";
      return 1;
    }
    if (consumed) continue;
    if (option.consume_front("--mask-add-bypass=")) {
      if (option != "off" && option != "approx") {
        llvm::errs() << "mask-add-bypass must be off or approx; legal mode has been removed\n";
        return 1;
      }
      maskAddBypass = option;
    } else if (option.starts_with("--mask-add-bypass")) {
      llvm::errs() << "use --mask-add-bypass=off|approx\n";
      return 1;
    } else if (option.consume_front("--retain-fragment-words=")) {
      if (option.getAsInteger(10, retainFragmentWords)) {
        llvm::errs() << "retain-fragment-words must be a nonnegative integer\n";
        return 1;
      }
    } else if (option.starts_with("--retain-fragment")) {
      llvm::errs() << "use --retain-fragment-words=N (0 disables)\n";
      return 1;
    } else if (option.starts_with("--swizzle-")) {
      auto pair = option.drop_front(2).split('=');
      if (pair.second.empty() || !llvm::is_contained(
          {StringRef("swizzle-q"), StringRef("swizzle-k"), StringRef("swizzle-v"),
           StringRef("swizzle-q-arg"), StringRef("swizzle-k-arg"), StringRef("swizzle-v-arg")}, pair.first)) {
        llvm::errs() << "unknown or missing swizzle option: " << option << "\n";
        return 1;
      }
      if (!pair.first.ends_with("-arg") && pair.second != "off" && pair.second != "0")
        canonicalizeLDS = true;
      swizzleOptions += " " + pair.first.str() + "=" + pair.second.str();
    } else if (option.consume_front("--workgroup-")) {
      auto pair = option.split('=');
      if (pair.second.empty() || !llvm::is_contained(
          {StringRef("group-size"), StringRef("reverse"), StringRef("query-axis"), StringRef("head-axis"), StringRef("flatten-batch")}, pair.first)) {
        llvm::errs() << "unknown or missing workgroup option: " << option << "\n";
        return 1;
      }
      workgroupOptions += " " + pair.first.str() + "=" + pair.second.str();
    } else if (option.starts_with("--simplify-loop-control=") ||
        option.starts_with("--coalesce-waits=")) {
      auto pair = option.split('=');
      if (pair.second != "0" && pair.second != "1") {
        llvm::errs() << pair.first << " must be 0 or 1\n";
        return 1;
      }
      // Historical build.json files may contain --coalesce-waits=0/1.
      // Local duplicate cleanup is unconditional, even for those builds.
      if (pair.first == "--simplify-loop-control")
        simplifyLoopControl = pair.second == "1";
    } else if (option.starts_with("--hoist-lds-bases=") ||
               option.starts_with("--hoist-lane-shuffles=")) {
      auto [name, value] = option.split('=');
      if (value != "0" && value != "1") {
        llvm::errs() << name << " must be 0 or 1\n";
        return 1;
      }
      (name == "--hoist-lds-bases" ? hoistLDSBases : hoistLaneShuffles) =
          value == "1";
    } else if (option.starts_with("--dump-weft-passes=") ||
               option.starts_with("--dump-llvm-passes=")) {
      auto [name, value] = option.split('=');
      if (value != "0" && value != "1") {
        llvm::errs() << name << " must be 0 or 1\n";
        return 1;
      }
      (name == "--dump-weft-passes" ? dumpWeftPasses : dumpLLVMPasses) =
          value == "1";
    } else if (option.starts_with("--")) {
      llvm::errs() << "unknown option: " << option << "\n";
      return 1;
    } else {
      positional.push_back(argv[i]);
    }
  }
  if (positional.size() > 19) {
    llvm::errs() << "expected an input and at most 17 positional tuning arguments\n";
    return 1;
  }
  // Preserve the historical <input> <output.ll> shorthand. Positional
  // arguments retain their original indices when mixed with named options.
  bool outputShorthand = positional.size() == 3 &&
      StringRef(positional[2]) != "0" && StringRef(positional[2]) != "1";
  for (unsigned index = 1; index < positional.size(); ++index) {
    unsigned slot = outputShorthand && index == 2 ? 3 : index;
    if (arguments[slot]) {
      llvm::errs() << "--" << argumentNames[slot]
                   << " also supplied positionally\n";
      return 1;
    }
    arguments[slot] = positional[index];
  }
  auto hasArgument = [&](unsigned index) { return arguments[index] != nullptr; };
  if (!hasArgument(1)) {
    llvm::errs() << "expected input.mlir or --input=PATH\n";
    return 1;
  }
  if (hasArgument(2) && StringRef(arguments[2]) != "0" &&
      StringRef(arguments[2]) != "1") {
    llvm::errs() << "pipeline must be 0 or 1\n";
    return 1;
  }
  if (!targetSpecified) {
    if (const char *envArch = std::getenv("GPU_ARCH")) {
      StringRef arch(envArch);
      if (arch.starts_with("sm_")) {
        hwKind = HW_KIND_NVIDIA;
        hwVersion = HW_VERSION_NV_A100;
      }
    }
  }
  setActiveHWTarget(hwKind, hwVersion);
  const bool isCudaTarget = hwKind == HW_KIND_NVIDIA;
  if (dynamicShm.value_or(false) && !isCudaTarget) {
    llvm::errs() << "--dynamic-shm=1 requires an NVIDIA target\n";
    return 1;
  }
  const weft::Target codegenTarget = isCudaTarget ? weft::Target::CUDA : weft::Target::ROCm;
  const unsigned warpSize = isCudaTarget ? 32 : 64;

  const char *copyModeEnv = std::getenv("WEFT_GM_TO_SHM_MODE");
  // CP-SAT needs explicit block-level DMA tasks, before fragment lowering.
  // An explicitly selected legacy/sync mode still retains its own semantics.
  StringRef copyMode = copyModeEnv ? copyModeEnv : (cpsat.enabled() ? "async" : "legacy");
  StringRef dmaPackMode = hasArgument(15) ? arguments[15] : "legacy";
  // gfx936's DTK rejects the wide HCU global-load intrinsic. Packed DMA
  // uses the hardware-validated buffer inline asm unless explicitly overridden.
  // NVIDIA CUDA lowers cp.async directly via NVVM ops.
  StringRef dmaExport = hasArgument(16) ? arguments[16]
                                : (isCudaTarget ? "nvvm"
                                                : (copyMode == "async" || copyMode == "hybrid" ? "asm128" : "split32"));
  if (dmaExport != "split32" && dmaExport != "hcu128" && dmaExport != "asm128" && dmaExport != "nvvm") {
    llvm::errs() << "DMA export must be split32, hcu128, asm128, or nvvm\n";
    return 1;
  }
  if (dmaPackMode != "legacy" && dmaPackMode != "useKPack" && dmaPackMode != "noKPack") {
    llvm::errs() << "DMA pack mode must be legacy, useKPack, or noKPack\n";
    return 1;
  }
  if (dmaPackMode != "legacy" && copyMode != "async") {
    llvm::errs() << "DMA pack modes require WEFT_GM_TO_SHM_MODE=async\n";
    return 1;
  }
  if (copyMode != "legacy" && copyMode != "async" && copyMode != "sync" &&
      copyMode != "hybrid") {
    llvm::errs() << "WEFT_GM_TO_SHM_MODE must be legacy, async, sync, or hybrid\n";
    return 1;
  }
  const bool ablateBlockMemory = isAblated("block-memory");
  const bool blockScheduling = !ablateBlockMemory && !isAblated("block-scheduling");
  const bool blockCompute = !isAblated("block-compute");
  const bool fragmentSchedulingEnabled = !isAblated("fragment-scheduling");
  const bool threadScheduling = !isAblated("thread-scheduling");
  const bool threadCompute = !isAblated("thread-compute");
  if (ablateBlockMemory) {
    if (dmaPackMode != "legacy") {
      llvm::errs() << "block-memory ablation requires --dma-pack=legacy\n";
      return 1;
    }
    copyMode = "sync";
  }
  if (!fragmentSchedulingEnabled || isAblated("lds-prefetch") || cpsat.enabled())
    kLDSPrefetch = kTailPrefetch = 0;
  else if (!explicitLDS)
    kLDSPrefetch = weft::scheduling::Automatic;
  if (isAblated("fragment-retention") ||
      (retainFragmentWords == weft::scheduling::Automatic &&
       (!fragmentSchedulingEnabled || cpsat.enabled())))
    retainFragmentWords = 0;
  int64_t qkTile = 0, voTile = 0;
  if ((hasArgument(17) && (StringRef(arguments[17]).getAsInteger(10, qkTile) || qkTile < 0)) ||
      (hasArgument(18) && (StringRef(arguments[18]).getAsInteger(10, voTile) || voTile < 0))) {
    llvm::errs() << "QK/VO tile must be nonnegative; 0 selects the independent automatic default\n";
    return 1;
  }
  bool isPipelineSched = blockScheduling && hasArgument(2) && StringRef(arguments[2]) == "1";
  if ((cpsat.enabled() && isPipelineSched) || (cpsatStopAfter && !cpsat.enabled())) {
    llvm::errs() << "CP-SAT requires --pipeline=0; stop-after needs export/import/baseline\n";
    return 1;
  }
  const char *outputPath = hasArgument(3) ? arguments[3] : "finalLLVMText.ll";
  bool reorderEnabled = !hasArgument(4) || StringRef(arguments[4]) == "1";
  bool packSharedEnabled = !isAblated("block-layout") &&
      (!hasArgument(5) || StringRef(arguments[5]) == "1");
  if (isCudaTarget && packSharedEnabled) {
    canonicalizeLDS = true;
    if (StringRef(swizzleOptions).find("swizzle-v=") == StringRef::npos)
      swizzleOptions = " swizzle-v=auto" + swizzleOptions;
  }
  StringRef wmmaLayout = hasArgument(6) ? arguments[6] : "shuffle";
  StringRef mathMode = hasArgument(7) ? arguments[7] : "strict";
  if (isAblated("causal-mask")) causalMask = "off";
  if (!localReductionOptions.valid()) {
    llvm::errs() << "local-reduce requires chains=2..16, min-inputs>=2*chains and <=2048\n";
    return 1;
  }
  if (deferLaneSum != "off") {
    // A contradictory explicit CLI contract is an error, never an override.
    if (deferLaneSumOptions.waveSize && deferLaneSumOptions.waveSize != warpSize) {
      llvm::errs() << "this lowering pipeline requires defer-lane-sum-wave-size=" << warpSize << "\n";
      return 1;
    }
    deferLaneSumOptions.waveSize = warpSize;
  }
  if (deferLaneSum == "approx" && mathMode != "approx") {
    llvm::errs() << "defer-lane-sum=approx requires math=approx\n";
    return 1;
  }
  if (localReduce == "approx" && mathMode != "approx") {
    llvm::errs() << "local-reduce=approx requires math=approx; use legal for strict math\n";
    return 1;
  }
  if (maskAddBypass == "approx" && mathMode != "approx") {
    llvm::errs() << "mask-add-bypass=approx requires math=approx; use off for strict math\n";
    return 1;
  }
  bool optimizeLifetimes = !hasArgument(10) || StringRef(arguments[10]) == "1";
  // The mask matcher proves a clear tile. Skipping the floating-point add
  // remains a separate approximate rewrite. Preserve explicit CP-SAT plans.
  bool uniformMasks = hasArgument(11) ? StringRef(arguments[11]) == "1" : !cpsat.enabled();
  bool prefetchPackets = !isAblated("global-prefetch") &&
      (!hasArgument(12) || StringRef(arguments[12]) == "1");
  bool fuseMaskAdd = !hasArgument(13) || StringRef(arguments[13]) == "1";
  unsigned ldsReuseWords = 0;
  if (hasArgument(14) && StringRef(arguments[14]).getAsInteger(10, ldsReuseWords)) {
    llvm::errs() << "lds-reuse-words must be a nonnegative number of 32-bit words/thread\n";
    return 1;
  }
  if (hasArgument(13) && StringRef(arguments[13]) != "0" && StringRef(arguments[13]) != "1") {
    llvm::errs() << "fuse-mask-add must be 0 or 1\n";
    return 1;
  }
  if (hasArgument(12) && StringRef(arguments[12]) != "0" && StringRef(arguments[12]) != "1") {
    llvm::errs() << "prefetch-packets must be 0 or 1\n";
    return 1;
  }
  if (hasArgument(11) && StringRef(arguments[11]) != "0" && StringRef(arguments[11]) != "1") {
    llvm::errs() << "uniform-masks must be 0 or 1\n";
    return 1;
  }
  if (hasArgument(10) && StringRef(arguments[10]) != "0" && StringRef(arguments[10]) != "1") {
    llvm::errs() << "register-lifetimes must be 0 or 1\n";
    return 1;
  }
  unsigned threads = 128;
  if (hasArgument(8) && (StringRef(arguments[8]).getAsInteger(10, threads) ||
                  threads == 0 || threads > 1024 || threads % warpSize)) {
    llvm::errs() << "threads must be a multiple of " << warpSize << " in [" << warpSize << ",1024]\n";
    return 1;
  }
  SmallVector<int64_t> blockWarps;
  if (hasArgument(9)) {
    auto axes = StringRef(arguments[9]).split(',');
    unsigned m = 0, n = 0;
    bool validWarps = !axes.first.getAsInteger(10, m) && !axes.second.getAsInteger(10, n) &&
                      m && n && m <= 16 && n <= 16 &&
                      (m * n == threads / warpSize ||
                       (isCudaTarget && m * n * 2 == threads / warpSize));
    if (!validWarps) {
      llvm::errs() << "block-warps must be M,N with M*N = threads/" << warpSize << "\n";
      return 1;
    }
    blockWarps = {int64_t(m), int64_t(n)};
  }
  weft::GetKernelConfig()->num_threads = threads;
  if (mathMode != "strict" && mathMode != "mmac" && mathMode != "approx" &&
      mathMode != "mmac-exp2" && mathMode != "mmac-recip") {
    llvm::errs() << "math mode must be strict, mmac, mmac-exp2, mmac-recip, or approx\n";
    return 1;
  }
  if (wmmaLayout == "3.1") wmmaLayout = "shared";
  if (wmmaLayout == "3.2") wmmaLayout = "shuffle";
  if (wmmaLayout == "3.3") wmmaLayout = "b-permute";
  if (wmmaLayout == "3.4") wmmaLayout = "inner-inst-b-permute";
  if (wmmaLayout != "shared" && wmmaLayout != "shuffle" && wmmaLayout != "b-permute" &&
      wmmaLayout != "inner-inst-b-permute") {
    llvm::errs() << "WMMA layout must be 3.1/shared, 3.2/shuffle, 3.3/b-permute, or 3.4/inner-inst-b-permute\n";
    return 1;
  }
  if (hasArgument(5) && StringRef(arguments[5]) != "0" && StringRef(arguments[5]) != "1") {
    llvm::errs() << "pack-shared must be 0 or 1\n";
    return 1;
  }
  if (hasArgument(4) && StringRef(arguments[4]) != "0" && StringRef(arguments[4]) != "1") {
    llvm::errs() << "reorder must be 0 or 1\n";
    return 1;
  }

  mlir::DialectRegistry registry;
  mlir::registerAllExtensions(registry);
  mlir::registerAllDialects(registry);
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerNVVMDialectTranslation(registry);
  mlir::registerROCDLDialectTranslation(registry);
  mlir::weft::registerWeftLLVMTranslation(registry);
  // Fragment tiling uses shared layout state across functions. Module-scope
  // IR printing also requires serial execution of nested function passes.
  auto ctx = std::make_unique<MLIRContext>(registry, MLIRContext::Threading::DISABLED);

  // 首先，注册需要的 dialect
  ctx->loadDialect<
    func::FuncDialect, 
    arith::ArithDialect,
    tensor::TensorDialect,
    linalg::LinalgDialect,
    memref::MemRefDialect,
    scf::SCFDialect,
    affine::AffineDialect,
    math::MathDialect,
    deepgengraph::DeepgengraphDialect,
    deepgengraph::triton::DeepgengraphTritonDialect,
    weft::WeftDialect,
    weftgraph::WeftGraphDialect,
    LLVM::LLVMDialect,
    vector::VectorDialect
    >();

  
  // 读入文件
  auto src = parseSourceFile<ModuleOp>(arguments[1], ctx.get());
  if (!src) {
    llvm::errs() << "Failed to parse input MLIR file: " << arguments[1] << "\n";
    return 1;
  }
  attachSourceLocationsFromText(*src, arguments[1]);
  Operation *attention = src->lookupSymbol<func::FuncOp>("Attn_p2").getOperation();
  if (!attention)
    attention = src->lookupSymbol<deepgengraph::KernelOp>("Attn_p2").getOperation();
  SmallVector<uint64_t> dynamicDMABytesPerSeq;
  // DSL kernels carry their own validated bare-pointer signature. Dynamic
  // allocations use packet-address guards at buffer-DMA export; they do not
  // need the legacy attention Q/K/V/O,qLen,kvLen ABI.
  bool hasKernelSignature = llvm::any_of(src->getOps<func::FuncOp>(),
      [](func::FuncOp function) { return function->hasAttr("weft.kernel_signature"); });
  auto function = src->lookupSymbol<func::FuncOp>("Attn");
  if (!function) function = src->lookupSymbol<func::FuncOp>("Attn_p2");
  bool dynamicABI = function && function->hasAttr("weft.seq_len_args");
  if (!isCudaTarget && dmaExport == "asm128" && (!hasKernelSignature || dynamicABI)) {
    auto boundsOwner = dyn_cast_or_null<FunctionOpInterface>(
        !dynamicABI && attention ? attention : function.getOperation());
    if (!boundsOwner || boundsOwner.getNumArguments() < 3) {
      llvm::errs() << "asm128 requires statically bounded attention inputs\n";
      return 1;
    }
    if (dynamicABI) {
      // Detailed shape/stride/binding checks run in materializeDynamicAttentionABI.
      // Mark guarded copy specialization before promotion can introduce DMA.
      function->setAttr("weft.dynamic_buffer_dma", UnitAttr::get(ctx.get()));
      for (Type arg : boundsOwner.getArgumentTypes().take_front(3)) {
        auto tensor = dyn_cast<ShapedType>(arg);
        if (!tensor || !tensor.hasRank() || tensor.getNumDynamicDims() != 1 ||
            !tensor.getElementType().isF16()) return 1;
        uint64_t factor = 2;
        for (int64_t extent : tensor.getShape()) {
          if (ShapedType::isDynamic(extent)) continue;
          if (extent <= 0 || uint64_t(extent) > UINT32_MAX / factor) {
            llvm::errs() << "dynamic asm128 static byte factor exceeds descriptor capacity\n";
            return 1;
          }
          factor *= extent;
        }
        dynamicDMABytesPerSeq.push_back(factor);
      }
    } else if (failed(validateStaticDMAInputs(boundsOwner.getArgumentTypes()))) {
      return 1;
    }
  }
  // BK is a lowering hint; tensor attention always retains full-D values and
  // a single QK/softmax recurrence. Capture hints before kernel conversion.
  DenseI64ArrayAttr attentionTiles;
  Attribute qkPipelineHint;
  Attribute qkSimplifyLoop;
  if (attention) {
    attentionTiles = attention->getAttrOfType<DenseI64ArrayAttr>("weft.attention_tiles");
    qkPipelineHint = attention->getAttr("weft.qk_pipeline_hint");
    qkSimplifyLoop = attention->getAttr("weft.qk_simplify_loop");
  }
  if (attentionTiles && attentionTiles.size() != 2) {
    llvm::errs() << "attention tiles require two QK/VO hints\n";
    return 1;
  }
  analyze::PointerTracer::getPointerInfo(*src);
  auto pm = PassManager::on<ModuleOp>(ctx.get());
  if (dumpWeftPasses)
    pm.enableIRPrinting(std::make_unique<WeftIRPrinterConfig>());

  // Run a batch only when the driver needs its resulting IR. Build the next
  // batch while the previous passes are still alive: MLIR caches initialization
  // by pass address, so clearing first can skip initialization on a retry.
  OpPassManager passes(ModuleOp::getOperationName());
  auto runPending = [&]() -> LogicalResult {
    if (passes.empty())
      return success();
    OpPassManager &active = pm;
    std::swap(active, passes);
    passes.clear();
    return pm.run(*src);
  };

  bool hasWeftGraph = false;
  src->walk([&](Operation *op) {
    hasWeftGraph |= op->getName().getDialectNamespace() == "weftgraph";
  });
  if (inputIR == "weft.block_ir" && hasWeftGraph) {
    llvm::errs() << "WeftGraph operations require --input_ir=weft.graph_ir\n";
    return 1;
  }
  bool hasLegacyGraph = !src->getOps<deepgengraph::KernelOp>().empty();
  if (hasWeftGraph && hasLegacyGraph) {
    llvm::errs() << "Mixed WeftGraph and legacy Deepgengraph kernels are unsupported\n";
    return 1;
  }
  bool newGraphInput = inputIR == "weft.graph_ir" && !hasLegacyGraph;
  if (newGraphInput) {
    passes.addPass(mlir::createCSEPass());
    passes.addPass(weft::createLowerWeftGraphPass());
  } else if (inputIR == "weft.graph_ir") {
    passes.addNestedPass<deepgengraph::KernelOp>(weft::createDeepgenGraphSimplifyPass());
    passes.addPass(weft::createAddKernelargPermuteInfoPass());
    passes.addNestedPass<deepgengraph::KernelOp>(weft::createConvertScfForOpPass());
    passes.addNestedPass<deepgengraph::KernelOp>(weft::createMemspaceAnalyzePass());
    passes.addPass(weft::createConvertKernelOpToWeftPass());
    passes.addNestedPass<weft::KernelOp>(weft::createConvertMemAndCalcOpPass());
    passes.addPass(mlir::createReconcileUnrealizedCastsPass());
    passes.addNestedPass<weft::KernelOp>(weft::createWeftFuseBlockOpsPass());
    passes.addPass(weft::createConvertWeftToBasePass());
  }

  if (failed(runPending()))
    return 1;

  // Graph argument layouts are materialized during graph-to-block lowering.
  if (!isCudaTarget && dmaExport == "asm128" && dynamicDMABytesPerSeq.empty() && inputIR == "weft.graph_ir") {
    auto kernel = src->lookupSymbol<func::FuncOp>("Attn_p2");
    if (kernel && failed(validateStaticDMAInputs(kernel.getArgumentTypes())))
      return 1;
  }

  // Apply explicit overrides at the common block-IR entry point. Otherwise
  // preserve the thread/layout attributes already present in block input.
  src->walk([&](func::FuncOp function) {
    if (!function->hasAttr("thread_num")) return;
    OpBuilder builder(function);
    if (hasArgument(8)) {
      function->setAttr("thread_num", builder.getI32IntegerAttr(threads));
      function.walk([&](gpu::ThreadIdOp id) {
        if (id.getDimension() == gpu::Dimension::x)
          id->setAttr("range", builder.getIndexAttr(threads));
      });
    }
    if (!blockWarps.empty())
      function->setAttr("weft.block_warps", builder.getDenseI64ArrayAttr(blockWarps));
    if (attentionTiles)
      function->setAttr("weft.attention_tiles", attentionTiles);
    if (qkPipelineHint)
      function->setAttr("weft.qk_pipeline_hint", qkPipelineHint);
    if (qkSimplifyLoop)
      function->setAttr("weft.qk_simplify_loop", qkSimplifyLoop);
  });
  if (emitBlockIR) {
    std::error_code error;
    llvm::raw_fd_ostream out(outputPath, error);
    if (error) {
      llvm::errs() << "Cannot write BlockIR: " << error.message() << "\n";
      return 1;
    }
    src->print(out);
    out << "\n";
    out.close();
    return out.has_error() ? 1 : 0;
  }
  // IO specialization may erase the logical Q views even for early reorder.
  // Capture the original axes once, including for shared-memory budget retries.
  std::function<std::unique_ptr<Pass>()> makeWorkgroupReorder;
  if (!isAblated("block-scheduling") && !workgroupOptions.empty())
    makeWorkgroupReorder = weft::prepareWorkgroupReorder(*src);

  // weft.block_ir 的切入点

  // Fuse the full-width PV recurrence before output tiling interleaves each
  // GEMM with the next V slice's allocation/copy. The tiler then slices the
  // explicit accumulator together with V/O; no fusion needs to cross writes.
  auto fuseBlockAccumulators = [&]() -> LogicalResult {
    if (!blockCompute) return success();
    auto pass = weft::createWeftOpFusePass();
    if (failed(pass->initializeOptions(
            std::string("allow-reassociation=") +
                (mathMode != "strict" ? "true" : "false"),
            [](const llvm::Twine &m) { llvm::errs() << m << '\n'; return failure(); })))
      return failure();
    passes.addNestedPass<func::FuncOp>(std::move(pass));
    return success();
  };
  if (failed(fuseBlockAccumulators())) return 1;

  // Tile before layout/DMA planning so allocation sizes and all their producer
  // accesses describe the selected physical staging granularity. CLI axes
  // override hints independently. useKPack coarsens only unspecified axes.
  if (dmaPackMode == "useKPack") {
    auto *hw = GetActiveHWSpecification(ctx.get());
    auto *dma = hw->dataCopyInfo.getMaxDMATransfer();
    int64_t fragmentBytes = 0;
    for (const auto &mma : hw->gemmInfo.validInsts)
      if (mma.asm_str.find("16x16x16_f16") != std::string::npos)
        fragmentBytes = mma.desc_a.thread_creg[0] * mma.desc_a.thread_creg[1] * 2;
    if (!dma || !fragmentBytes || dma->bytesPerLane % fragmentBytes) {
      llvm::errs() << "no full-width FP16 DMA/MMAC kpack ratio\n";
      return 1;
    }
    int64_t factor = dma->bytesPerLane / fragmentBytes;
    auto attention = src->lookupSymbol<func::FuncOp>("Attn_p2");
    if (!attention || (attention.getNumArguments() != 4 &&
                      attention.getNumArguments() != 6)) return 1;
    auto outputType = dyn_cast<MemRefType>(attention.getArgument(3).getType());
    if (!outputType || outputType.getRank() != 4 || outputType.isDynamicDim(3)) return 1;
    int64_t d = outputType.getDimSize(3);
    auto coarsen = [&](int64_t hint) {
      // Invalid hints reach the pass validator unchanged; saturating them at
      // D would silently turn an invalid request into a different tile.
      if (hint <= 0 || hint % 16 || d % hint) return hint;
      return hint <= d / factor ? hint * factor : d;
    };
    if (!qkTile) qkTile = coarsen(attentionTiles ? attentionTiles[0] : 16);
    if (!voTile) voTile = coarsen(attentionTiles ? attentionTiles[1] : 16);
  }
  auto attentionTiling = weft::createTileAttentionPass();
  if (failed(attentionTiling->initializeOptions(
          "qk-tile=" + std::to_string(qkTile) + " vo-tile=" + std::to_string(voTile) +
          " allow-reassociation=" + (mathMode != "strict" ? "true" : "false"),
          [](const llvm::Twine &m) { llvm::errs() << m << '\n'; return failure(); })))
    return 1;
  passes.addNestedPass<func::FuncOp>(std::move(attentionTiling));
  if (isPipelineSched &&
      (failed(runPending()) || failed(annotateAttentionSeqLenPipeline(*src))))
    return 1;

  // Retain a second attempt for opportunities exposed by block tiling.
  if (failed(fuseBlockAccumulators())) return 1;

  // Only full approximate math opts into automatic rebasing. Preserve the
  // historical explicit threshold override for other non-strict modes.
  if (blockCompute && !cpsat.enabled() && mathMode != "strict" &&
      (explicitLazyBase ? lazySoftmaxBase : mathMode == "approx")) {
    passes.addNestedPass<func::FuncOp>(explicitLazyBase
        ? weft::createBlockLazySoftmaxBasePass(lazyBaseThreshold)
        : weft::createBlockLazySoftmaxBasePass());
  }

  // Lazy rebasing must see the original QK + mask epilogue first. Keep the
  // existing uniform/fusion switches; later stages cover unmatched patterns.
  if (blockCompute && maskAddBypass == "approx" && uniformMasks &&
      (fuseMaskAdd || causalMask == "finite" || causalMask == "auto")) {
    passes.addNestedPass<func::FuncOp>(weft::createBlockMaskAddBypassPass(
        /*requireFiniteScores=*/!fuseMaskAdd && causalMask == "auto"));
  }

  // Resolve complete IO tiles and isolate checked tails while launch/loop
  // bounds are still explicit, before any DMA storage or scheduling plan.
  // Peel after lazy rebasing: the tail must carry the same O/l/m state and
  // retain the rebasing decisions of the original recurrence.
  if (!cpsat.enabled() && !isPipelineSched)
    passes.addNestedPass<func::FuncOp>(weft::createPeelMaskedLoopTailsPass());

  // The budget rollback snapshot must include the peeled loops.
  if (failed(runPending()))
    return 1;

  // Preserve logical block-id bounds through invariant input retention and
  // bounded affine simplification. Partial dispatch groups introduce min/div/
  // rem expressions that obscure these bounds. Explicit schedules retain their
  // original pass order, including CP-SAT's stop-after/export path.
  bool deferWorkgroupReorder = retainFragmentWords && !cpsat.enabled() && !isPipelineSched;
  auto reorderWorkgroups = [&]() -> LogicalResult {
    if (!makeWorkgroupReorder) return success();
    auto reorder = makeWorkgroupReorder();
    if (failed(reorder->initializeOptions(workgroupOptions, [&](const llvm::Twine &m) {
          llvm::errs() << m << '\n'; return failure(); }))) return failure();
    passes.addNestedPass<func::FuncOp>(std::move(reorder));
    return success();
  };

  // Snapshot the peeled loops before IO specialization clones hinted loops.
  // On retry the hints are stripped from that snapshot, so the entire path
  // from IO guards through physical LDS reuse matches an unhinted compilation.
  auto lowerSharedCandidate = [&](bool allowOptionalSchedules) -> LogicalResult {
    auto specializeIO = weft::createSpecializeBlockIOPass();
    if (failed(specializeIO->initializeOptions(
            std::string("bypass-zero-score-add=") +
                (blockCompute && maskAddBypass == "approx" ? "true" : "false"),
            [](const llvm::Twine &m) { llvm::errs() << m << '\n'; return failure(); })))
      return failure();
    passes.addNestedPass<func::FuncOp>(std::move(specializeIO));

    if (!deferWorkgroupReorder && failed(reorderWorkgroups())) return failure();
    // Block input types already define the launch ABI, including K's logical
    // transpose; frontend layout/permutation metadata is not needed there.
    // Only older graph fixtures leave launch storage unspecified.
    if (inputIR == "weft.graph_ir" && !newGraphInput) {
      if (failed(runPending())) return failure();
      auto kernel = src->lookupSymbol<func::FuncOp>("Attn_p2");
      if (!kernel || !kernel->hasAttr("weft.arg_layouts"))
        passes.addPass(weft::createNormalizeAttentionKLayoutPass());
    }
    if (copyMode != "legacy")
      passes.addNestedPass<func::FuncOp>(weft::createPromoteGlobalToSharedAsyncPass());

    // Stream scheduling is independent of loop hints and manual schedules.
    // Use the same policy for storage, issue planning and physical validation.
    const bool planStreams = pipelineOptimize && blockScheduling &&
                             allowOptionalSchedules && !cpsat.enabled();
    const std::string streamOptions = planStreams
        ? "double-buffer=true cross-iteration=true"
        : "double-buffer=false cross-iteration=false";
    if (!cpsat.enabled()) {
      if (planStreams) {
        passes.addNestedPass<func::FuncOp>(mlir::pipeline::createPreparePipelinePass());
      }
      // Full-tile IO guards for invariant operands belong in the preheader.
      // Expose their register-valued computations before planning K/V streams.
      if (retainFragmentWords && !isPipelineSched)
        passes.addNestedPass<func::FuncOp>(
            weft::createHoistInvariantBlockInputsPass(retainFragmentWords));
    }
    if (allowOptionalSchedules && !cpsat.enabled() && blockScheduling) {
      auto storage = mlir::pipeline::createMultiVersionBufferPass();
      if (failed(storage->initializeOptions(
              std::string("slots=") + std::to_string(autoPipelineSlots) +
                  " " + streamOptions,
              [](const llvm::Twine &message) { llvm::errs() << message << '\n'; return failure(); })))
        return failure();
      passes.addNestedPass<func::FuncOp>(std::move(storage));
      auto autoPipeline = mlir::pipeline::createAutoPipelinePass();
      if (failed(autoPipeline->initializeOptions(
              streamOptions + " prefetch-distance=" + std::to_string(autoPipelineDistance),
              [](const llvm::Twine &message) { llvm::errs() << message << '\n'; return failure(); })))
        return failure();
      passes.addNestedPass<func::FuncOp>(std::move(autoPipeline));
    }

    if (!ablateBlockMemory)
      passes.addNestedPass<func::FuncOp>(weft::createPromoteGemmMatrixLoadsPass(wmmaLayout.str()));
    passes.addPass(mlir::createCSEPass());

    // 软流水 / software pipelining：把带 `pipeline.stage`/`pipeline.order` 的
    // affine.for 重写成 prologue / steady / epilogue 三级流水（FA3 风格）。
    // 没有标注的循环原样保留：pass 直接返回，不动 IR。
    if (isPipelineSched) {
      passes.addNestedPass<func::FuncOp>(mlir::pipeline::createPipelineSchedulePass());
    }

    if (copyMode == "sync")
      passes.addNestedPass<func::FuncOp>(weft::createLowerWeftAsyncToSyncPass());
    auto tiling = mlir::weft::createConvertWeftBaseToFragmentIRPass();
    std::string tilingOptions = std::string("pack-shared-operands=") +
        (packSharedEnabled ? "true" : "false") + " wmma-layout=" + wmmaLayout.str();
    if (ablateBlockMemory) tilingOptions += " matrix-loads=false";
    tilingOptions += std::string(" uniform-masks=") + (uniformMasks ? "true" : "false");
    tilingOptions += std::string(" fuse-mask-add=") + (fuseMaskAdd ? "true" : "false");
    tilingOptions += " causal-mask=" + causalMask.str();
    if (mathMode == "approx") tilingOptions += " ignore-mask-signed-zeros=true";
    tilingOptions += std::string(" async-direct-only=") + (copyMode == "hybrid" ? "true" : "false");
    tilingOptions += " dma-pack-mode=" + dmaPackMode.str() + swizzleOptions;
    tilingOptions += (dmaExport == "asm128" || isCudaTarget)
                         ? " dma-export-widths=4,8,16"
                         : " dma-export-widths=4,16";
    std::string candidateCopyConstraints = sharedCopyConstraints;
    if (legacyDMAMode != "128") {
      if (!candidateCopyConstraints.empty()) candidateCopyConstraints += ",";
      candidateCopyConstraints += std::to_string(legacyDMAArgument) + ":8";
      if (legacyDMAMode == "64-swizzle") candidateCopyConstraints += ":9:3";
    }
    if (!candidateCopyConstraints.empty())
      tilingOptions += " shared-copy-constraints=" + candidateCopyConstraints;
    if (failed(tiling->initializeOptions(
            tilingOptions,
            [&](const llvm::Twine &message) {
              llvm::errs() << message << '\n';
              return failure();
            })))
      return failure();
    passes.addNestedPass<func::FuncOp>(std::move(tiling));

    // Optimize typed fragment SSA before materializing register vectors/accesses.
    passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    // Explicit GEMM accumulators already seed MMA. Retain this optimization
    // for remaining GEMM + Add (strict sums or block-level fusion fallbacks).
    if (!isAblated("fragment-compute"))
      passes.addNestedPass<func::FuncOp>(weft::createFuseFragmentAccumulatorPass());
    weft::FragmentSchedulingOptions fragmentScheduling;
    fragmentScheduling.heuristicScheduling = !cpsat.enabled() && fragmentSchedulingEnabled;
    fragmentScheduling.simplifyLoopControl = simplifyLoopControl && fragmentSchedulingEnabled;
    fragmentScheduling.retainFragmentWords = retainFragmentWords;
    fragmentScheduling.ldsPrefetchDistance = kLDSPrefetch;
    fragmentScheduling.ldsReductionPrefetchDistance = kTailPrefetch;
    fragmentScheduling.deferLaneSum = fragmentSchedulingEnabled && deferLaneSum == "approx";
    fragmentScheduling.waveSize = deferLaneSumOptions.waveSize;
    weft::buildFragmentSchedulingPipeline(passes, fragmentScheduling);

    // Schedule against fragment SHM reads/writes and task completion before
    // lowering. Final packing/scheduling below recomputes physical lifetimes.
    if (cpsat.enabled()) {
      if (failed(runPending())) return failure();
      cpsat.fragmentIR = true;
      cpsat.unrollAll = true;
      src->walk([](func::FuncOp f) {
        f->setAttr("cpsat.preserve_schedule", UnitAttr::get(f.getContext()));
      });
      llvm::errs() << "CP-SAT owns Fragment scheduling: legacy reorder/prefetch/"
                      "double-buffer/cross-iteration and LLVM scheduling disabled\n";
      if (failed(pipeline::processScheduleJSON(*src, cpsat))) return failure();
      if (cpsatStopAfter) return success();
    }
    passes.addNestedPass<func::FuncOp>(weft::createAnalyzeShmLivenessPass());
    if (analyzeRegisterPressure)
      passes.addNestedPass<func::FuncOp>(weft::createAnalyzeRegisterPressurePass("fragment"));
    passes.addNestedPass<func::FuncOp>(mlir::weft::createConvertFragmentToThreadIRPass());
    passes.addNestedPass<func::FuncOp>(mlir::weft::createFinalizeThreadTilingPass());
    passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    passes.addPass(mlir::createCSEPass());

    auto sharedExecution = weft::createLowerWeftFragmentsPass();
    if (failed(sharedExecution->initializeOptions(
            streamOptions + " reschedule-async-copies=" +
                (fragmentSchedulingEnabled ? "true" : "false"),
            [](const llvm::Twine &message) { llvm::errs() << message << '\n'; return failure(); })))
      return failure();
    passes.addNestedPass<func::FuncOp>(std::move(sharedExecution));
    return runPending();
  };
  if (cpsat.enabled()) {
    if (failed(lowerSharedCandidate(true))) return 1;
    if (cpsatStopAfter) return 0;
  } else if (failed(pipeline::runWithSharedMemoryBudget(src, lowerSharedCandidate))) {
    return 1;
  }
  // Preserve fragment scheduling opportunities, then hoist invariant storage
  // and address calculations after physical storage planning and unrolling.
  // Use generic LICM instead of AffineLICM: upstream AffineLICM checks only
  // direct operands of region-bearing ops (such as scf.if) and can hoist an
  // scf.if with a loop-invariant condition out of an affine.for even when its
  // nested region captures the outer loop IV.
  passes.addNestedPass<func::FuncOp>(mlir::bufferization::createBufferLoopHoistingPass());
  passes.addNestedPass<func::FuncOp>(mlir::createLoopInvariantCodeMotionPass());
  passes.addNestedPass<func::FuncOp>(mlir::affine::createAffineLoopNormalizePass(true));
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  passes.addPass(mlir::createCSEPass());

  passes.addPass(weft::createThreadLevelIRLegalizePass());
  passes.addPass(mlir::createLoopInvariantCodeMotionPass());
  passes.addPass(mlir::createCSEPass());
  // legalize 后， affineLoop ir形式优化
  passes.addNestedPass<func::FuncOp>(mlir::affine::createAffineLoopNormalizePass(true));
  passes.addPass(mlir::createCSEPass());
  // in loop alloc 操作提升
  passes.addNestedPass<func::FuncOp>(mlir::bufferization::createBufferLoopHoistingPass());
  passes.addNestedPass<func::FuncOp>(mlir::bufferization::createBufferHoistingPass());
  passes.addPass(mlir::bufferization::createBufferDeallocationSimplificationPass());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  
  if (!cpsat.enabled()) passes.addNestedPass<func::FuncOp>(mlir::affine::createLoopFusionPass());
  passes.addPass(mlir::createCSEPass());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  
  passes.addPass(mlir::createCSEPass());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  passes.addNestedPass<func::FuncOp>(mlir::affine::createAffineScalarReplacementPass());
  auto optimize = weft::createIRDeepOptimizePass();
  if (failed(optimize->initializeOptions(
          threadScheduling && reorderEnabled && !cpsat.enabled() ? "reorder-after-unroll=true"
                                                               : "reorder-after-unroll=false",
          [](const llvm::Twine &message) { llvm::errs() << message << "\n"; return failure(); })))
    return 1;
  passes.addNestedPass<func::FuncOp>(std::move(optimize));

  passes.addNestedPass<func::FuncOp>(mlir::affine::createAffineLoopNormalizePass(true));
  passes.addNestedPass<func::FuncOp>(mlir::createMem2Reg());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());

  // Loops are final and normalized here. Run before lowering so that the now
  // loop-invariant applies are hoisted by secondLowering's LICM.
  passes.addNestedPass<func::FuncOp>(weft::createSimplifyBoundedAffinePass());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  passes.addPass(mlir::createCSEPass());

  if (deferWorkgroupReorder && failed(reorderWorkgroups())) return 1;
  // Physical storage, slots and unrolling are final. Keep proven address anchors
  // and alignment in ThreadIR until their mechanical LLVM conversion.
  bool ranLDSAddressProof = false;
  auto canonicalizeLDSAddresses = [&]() -> LogicalResult {
    // A bounded anchor search or intervening cleanup can leave work for a
    // later sweep. Inspect the current IR at each consumer before skipping it.
    if (ranLDSAddressProof) {
      if (failed(runPending())) return failure();
      if (!weft::hasThreadLDSAddressCandidates(src->getOperation()))
        return success();
    }
    passes.addNestedPass<func::FuncOp>(weft::createCanonicalizeThreadLDSAddressesPass());
    ranLDSAddressProof = true;
    return success();
  };
  if (canonicalizeLDS) {
    if (failed(canonicalizeLDSAddresses())) return 1;
    passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    passes.addPass(mlir::createCSEPass());
  }

  // Register vectors and repeated denominators are exposed after unrolling.
  // Perform approximate division here, before any LLVM dialect conversion.
  if (threadCompute && (mathMode == "approx" || mathMode == "mmac-recip")) {
    passes.addNestedPass<func::FuncOp>(weft::createApproximateThreadMathPass());
    passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    passes.addPass(mlir::createCSEPass());
  }

  // Static vector lanes and register SSA are exposed; keep mask branches
  // structured and finish bypass before any LLVM dialect conversion.
  if (maskAddBypass == "approx") {
    passes.addNestedPass<func::FuncOp>(weft::createThreadMaskAddBypassPass());
    passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    passes.addPass(mlir::createCSEPass());
  }

  // f32 lane-sum deferral already changed the fragment graph before scheduling.
  // Keep the thread legal (i32) adapter for compatibility with integer inputs.
  if (threadCompute && !cpsat.enabled() && (localReduce != "off" || deferLaneSum == "legal")) {
    passes.addNestedPass<func::FuncOp>(weft::createThreadReductionsPass(
        localReduce != "off" ? std::optional{localReductionOptions} : std::nullopt,
        deferLaneSum == "legal" ? std::optional{deferLaneSumOptions} : std::nullopt));
    if (deferLaneSum == "legal") {
      passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
      passes.addPass(mlir::createCSEPass());
    }
  }

  // Ordinary global packets and exp2 are explicit after unrolling/reductions.
  // Finish their local read-ahead before fixing LDS/MMA/softmax schedules.
  if (threadScheduling && !cpsat.enabled() && prefetchPackets) {
    passes.addNestedPass<func::FuncOp>(weft::createThreadPrefetchGlobalPacketsPass(
        hasArgument(12) ? weft::scheduling::GlobalWords : weft::scheduling::Automatic));
  }

  // FragmentIR owns LDS read-ahead. Finish the physical pairs and protect its
  // MMA anchors before later ThreadIR compute schedules can rearrange them.
  bool hasLDSSchedule = !isCudaTarget && (kLDSPrefetch || kTailPrefetch) &&
      llvm::any_of(src->getOps<func::FuncOp>(), [](func::FuncOp f) {
        return f->hasAttr(weft::FragmentLDSSchedule);
      });
  if (hasLDSSchedule) {
    if (failed(canonicalizeLDSAddresses())) return 1;
    passes.addPass(weft::createThreadPrefetchPairedLDSPass(
        weft::PairedLDSPrefetchOptions{0, "fragment"}));
  }
  if (!isCudaTarget && threadScheduling && !cpsat.enabled()) {
    passes.addPass(weft::createThreadScheduleLDSMMAPass());
  }
  if (!isCudaTarget && threadScheduling && !cpsat.enabled() && matrixWidth) {
    passes.addPass(weft::createThreadInterleaveMMAChainsPass(
        {matrixWidth, mmaSchedule.pvGuardGroup, "matrix", "none"}));
  }

  if (!isCudaTarget && threadScheduling && mmaSchedule.qkWidth) {
    // Required even when the optional standalone canonicalizer was disabled.
    if (failed(canonicalizeLDSAddresses())) return 1;
  }
  // Run after optional LDS dedup/pairing and before softmax schedules introduce
  // guards. QK respects existing pair/guard boundaries and never crosses DMA.
  if (!isCudaTarget && threadScheduling && !cpsat.enabled() && mmaSchedule.qkWidth) {
    passes.addPass(weft::createThreadInterleaveMMAChainsPass({mmaSchedule.qkWidth,
        mmaSchedule.qkGuardGroup, "lds", "bounded", mmaSchedule.qkPrefetchWords}));
  }
  if (!isCudaTarget && threadScheduling && !cpsat.enabled() && (softmaxFragments != weft::SoftmaxFragmentMode::Off)) {
    passes.addPass(weft::createThreadScheduleSoftmaxFragmentsPass(softmaxFragments));
  }

  if (threadCompute && !cpsat.enabled()) {
    passes.addNestedPass<func::FuncOp>(weft::createThreadElideBackedgeBarrierPass());
    passes.addNestedPass<func::FuncOp>(weft::createThreadGateInactiveWarpsPass());
  }

  // Storage planning and scheduling are complete. Expose wave setup before
  // firstLowering destroys affine loops; preserve all other high-level ops.
  passes.addPass(weft::createLowerWeftAsyncCopyPass(copyMode != "sync"));
  if (!isCudaTarget)
    passes.addPass(weft::createLowerGPUShuffleToROCDLPass());
  passes.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  bool waveCSEChanged;
  if (failed(runPending()) || failed(weft::runCSE(*src, waveCSEChanged)))
    return 1;
  if (!isCudaTarget && (hoistLDSBases || hoistLaneShuffles)) {
    passes.addPass(weft::createHoistWaveInvariantsPass(hoistLDSBases, hoistLaneShuffles));
    if (failed(runPending()) || failed(weft::runCSE(*src, waveCSEChanged)))
      return 1;
  }
  // Lazy rebasing already changed the fragment graph before scheduling.
  // Select the RTZ narrowing edge after every ThreadIR schedule and rebase.
  // Target lowering materializes convert_pack and its lifetime boundaries.
  if (!isCudaTarget && softmaxCvtPack) {
    passes.addPass(weft::createThreadSoftmaxCvtPackPass(
        true, mathMode == "approx" || mathMode == "mmac-exp2"));
  }
  if (failed(runPending())) return 1;

  // Bare-pointer lowering preserves the function symbol and argument order.
  // Keep an entry per actual allocation, including kernels besides Attn_p2.
  weft::StaticDMAInputSizes asmSourceBytes;
  if (!isCudaTarget && dmaExport == "asm128" && dynamicDMABytesPerSeq.empty()) {
    for (auto kernel : src->getOps<func::FuncOp>()) {
      auto &sizes = asmSourceBytes[kernel.getSymName()];
      for (Type type : kernel.getArgumentTypes())
        sizes.push_back(getStaticDMAInputSize(type).first);
    }
  }
  mlir::ModuleOp mod = *src;
  if (analyzeRegisterPressure)
    passes.addNestedPass<func::FuncOp>(weft::createAnalyzeRegisterPressurePass("thread"));
  // Erasing a dead user can make its producer dead for the next CSE sweep.
  const bool runInitialCSE = waveCSEChanged || (!isCudaTarget && softmaxCvtPack);
  weft::buildFirstLoweringPipeline(passes, runInitialCSE);
  // The second lowering materializes the ABI from the first stage's IR.
  if (failed(runPending()) ||
      failed(weft::buildSecondLoweringPipeline(
          passes, mod, codegenTarget,
          mathMode == "approx" || mathMode == "mmac-exp2")) ||
      failed(runPending()))
    return 1;
  fillUnknownLocationsFromParents(mod.getOperation(), mod.getLoc());
  attachLLVMDebugScopes(mod, arguments[1]);
  

  // ------- convert to llvmir text
  //  创建真正的 LLVM 上下文
  llvm::LLVMContext llvmContext;

  // 3. 将 MLIR ModuleOp 转换为 llvm::Module
  std::unique_ptr<llvm::Module> llvmModule =
      mlir::translateModuleToLLVMIR(mod, llvmContext, arguments[1]);

  if (!llvmModule) {
    llvm::errs() << "Failed to translate MLIR ModuleOp to LLVM IR.\n";
    return 1;
  }
  llvmModule->setSourceFileName(arguments[1]);
  dumpLLVMPass(*llvmModule, dumpLLVMPasses, "translateToLLVM");

  if (isCudaTarget) {
    llvmModule->setTargetTriple(llvm::Triple("nvptx64-nvidia-cuda"));
    llvmModule->setDataLayout(
        "e-p:64:64:64-p3:32:32:32-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-"
        "i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-"
        "v64:64:64-v128:128:128-n16:32:64");
    if (!exportSharedMemory(*llvmModule, dynamicShm.value_or(true)))
      return 1;
    if (llvm::verifyModule(*llvmModule, &llvm::errs())) {
      llvm::errs() << "Invalid NVPTX LLVM IR after translation\n";
      return 1;
    }
    if (optimizeLLVM && !cpsat.enabled()) {
      runExportO3(*llvmModule);
      if (llvm::verifyModule(*llvmModule, &llvm::errs())) {
        llvm::errs() << "Invalid NVPTX LLVM IR after export O3\n";
        return 1;
      }
      dumpLLVMPass(*llvmModule, dumpLLVMPasses, "default<O3>");
    }
    std::error_code ec;
    llvm::raw_fd_ostream os(outputPath, ec);
    if (ec) {
      llvm::errs() << "Failed to open LLVM IR output " << outputPath << ": "
                   << ec.message() << "\n";
      return 1;
    }
    llvmModule->print(os, /*AssemblyAnnotationWriter=*/nullptr);
    os.close();
    if (os.has_error()) {
      llvm::errs() << "Failed to write LLVM IR output " << outputPath << "\n";
      os.clear_error();
      return 1;
    }
    llvm::outs() << "[d] llvmIR has been output to: " << outputPath << "\n";
    llvm::outs().flush();
    return 0;
  }
  if (!exportSharedMemory(*llvmModule, false))
    return 1;
  // Registered translation already supplies MMA and convert_pack anchor
  // contracts, including strict math and cleanup-disabled configurations.
  if (!cpsat.enabled() && mathMode != "strict" && (llvmCleanup == "both" || llvmCleanup == "early"))
    weft::cleanupLLVMInstructions(*llvmModule);
  dumpLLVMPass(*llvmModule, dumpLLVMPasses, "cleanupLLVMInstructions.early");
  // Global packet prefetch is complete in ThreadIR; preserve that schedule.
  // Cross-iteration control flow already exists. Protect denominator inputs
  // before LLVM lifetime optimization can sink their additions across it.
  if (!cpsat.enabled()) weft::anchorNextKSums(*llvmModule);
  if (optimizeLifetimes)
    weft::optimizeRegisterLifetimes(*llvmModule, cpsat.enabled());
  dumpLLVMPass(*llvmModule, dumpLLVMPasses, "optimizeRegisterLifetimes");
  if (!cpsat.enabled() && ldsReuseWords)
    weft::reuseLDSFragments(*llvmModule, ldsReuseWords);

  // LDS address canonicalization is complete in ThreadIR.

  // 4. 将 llvm::Module 打印为文本
  std::string llvmIrStr;
  std::error_code ec;
  
  llvm::raw_fd_ostream os(outputPath, ec);
  if (ec) {
    llvm::errs() << "Failed to open LLVM IR output " << outputPath << ": "
                 << ec.message() << "\n";
    return 1;
  }
  // Automatically widened packets and explicit packed modes both preserve
  // complete wave64 packets. Narrow/partial-wave DMA remains unchanged.
  // Approximate attention only. Explicit schedules and strict math stay intact.
  if (mathMode != "approx") {
    reductionTree = weft::ReductionTreeMode::Off;
    attentionLoop = {};
  } else if (optimizeLLVM && !cpsat.enabled()) {
    // The current lowering targets BW1000. Never assume its late ISA
    // features when a different codegen architecture was requested.
    const auto *hw = GetHWSpecification(HW_KIND_DCU, HW_VERSION_DCU_BW1000, ctx.get());
    const char *arch = std::getenv("GPU_ARCH");
    if (!arch || hw->getLLVMArch() == arch)
      attentionLoop.hardware = hw;
    // delayMax verifies the vote, empty-row state and every use of the peak.
    attentionLoop.deferLaneMax = allowLaneMaxDeferral;
    attentionLoop.disableAddressHoist = isAblated("address-hoist");
    attentionLoop.disableAccInitMov64 = isAblated("acc-init-mov64");
    attentionLoop.disablePVPackInterleave = isAblated("pv-pack-interleave");
    attentionLoop.disableRelativeMaskImmediates |= isAblated("relative-mask-immediates");
  }
  bool exported = printLLVM22CompatibleIR(*llvmModule, os,
      dmaExport == "split32", asmSourceBytes, attentionLoop, reductionTree, /*cleanupLate=*/!cpsat.enabled() && mathMode != "strict" &&
          (llvmCleanup == "both" || llvmCleanup == "late"), hasLDSSchedule && kLDSPrefetch != 0,
      hoistLDSBases, dumpLLVMPasses, optimizeLLVM && !cpsat.enabled(), cpsat.enabled(),
      dynamicDMABytesPerSeq);
  os.close();
  if (os.has_error()) {
    llvm::errs() << "Failed to write LLVM IR output " << outputPath << "\n";
    os.clear_error();
    return 1;
  }
  if (!exported)
    return 1;
  llvm::outs() << "[d] llvmIR has been output to: " << outputPath << "\n";
  llvm::outs().flush();
  return 0;
}


int main(int argc, char** argv) {
  bool help = argc == 2 && StringRef(argv[1]) == "--help";
  if (argc < 2 || help) {
    llvm::errs() << "IR dumps (default off): --dump-weft-passes=0|1 "
                    "(MLIR after Weft passes, stderr), --dump-llvm-passes=0|1\n";
    llvm::errs() << "Output stage: --emit=block-ir|llvm (default: llvm)\n";
    llvm::errs() << "Input IR: --input_ir=weft.graph_ir|weft.block_ir "
                    "(default: weft.graph_ir; alias: --input-ir)\n";
    llvm::errs() << "Ablation (repeat for distinct groups): --ablate=block-compute|block-scheduling|"
                    "block-layout|block-memory|fragment-scheduling|fragment-compute|thread-scheduling|thread-compute|"
                    "global-prefetch|fragment-retention|lds-prefetch|address-hoist|acc-init-mov64|pv-pack-interleave|"
                    "causal-mask|relative-mask-immediates\n";
    llvm::errs() << "MMA scheduling: --qk-interleave=0|1|2|4 (default 0), "
                 << "--pv-guard-group=-1|0..32 (default -1), "
                 << "--qk-guard-group=-1|0..32 (default 2), "
                 << "--qk-prefetch-words=N (default 32 words/thread)\n";
    llvm::errs() << "usage: " << argv[0] << " <input.mlir> [pipeline:0|1] [output.ll] [reorder:0|1] [pack-shared:0|1] [wmma-layout:3.1|3.2|3.3|3.4] [math:strict|mmac|mmac-exp2|mmac-recip|approx] [threads:128] [block-warps:M,N] [register-lifetimes:1] [legacy-slot-11] [legacy-slot-12] [fuse-mask-add:1] [lds-reuse-words:0] [dma-pack:legacy|useKPack|noKPack] [dma-export:split32|hcu128|asm128] [qk-tile:0=auto] [vo-tile:0=auto] [--llvm-opt=0|3 (default:3)] [--llvm-cleanup=both|early|late|none (default:both; strict skips cleanup)] [--pipeline-optimize=true|false|1|0 (default true)] [--auto-pipeline-slots=0] [--auto-pipeline-distance=-1] [--shared-copy-constraints=arg:bytes[:src:dst],...] [--k-dma=128|64|64-swizzle] [--k-dma-arg=1] [--causal-mask=auto|off|i32|finite] [--hoist-lds-bases=1] [--hoist-lane-shuffles=1] [--simplify-loop-control=1] [--swizzle-q/k/v=auto|off|on|src:dst] [--swizzle-q/k/v-arg=N] [--workgroup-group-size=0] [--workgroup-reverse=false]\n";
    llvm::errs() << "Shared memory: --dynamic-shm=0|1 (default NVIDIA 1, DCU 0)\n";
    llvm::errs() << "Attention options (default 0): --workgroup-flatten-batch=0|1\n";
    llvm::errs() << "Softmax FP16 conversion: --rounding=rne|rtz (default: rne, rtz requires --math=approx or mmac-exp2)\n";
    llvm::errs() << "Mask defaults: --causal-mask=auto --relative-mask-immediates=0|1 (default 1, target checked)\n";
    llvm::errs() << "Named aliases (use --name=value; legacy positional arguments remain supported):\n  --input=VALUE\n  --pipeline=VALUE\n  --output=VALUE\n  --reorder=VALUE\n  --pack-shared=VALUE\n  --wmma-layout=VALUE\n  --math=VALUE\n  --threads=VALUE\n  --block-warps=VALUE\n  --register-lifetimes=VALUE\n  --fuse-mask-add=VALUE\n  --lds-reuse-words=VALUE\n  --dma-pack=VALUE\n  --dma-export=VALUE\n  --qk-tile=VALUE\n  --vo-tile=VALUE\nNamed and positional values for the same argument cannot be combined.\n";
    return help ? 0 : 1;
  }
  return readDeepgenGraphIRAndConvertToWeftPipeline(argc, argv);

  // testLinalgCopy();
  // return 0;
}
