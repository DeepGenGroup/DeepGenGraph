#include "Conversion/ConvertToLLVM/SoftmaxCvtPack.h"
#include "Conversion/ConvertToLLVM/PrefetchNextK.h"
#include "Conversion/ConvertToLLVM/ScheduleSoftmaxFragments.h"
#include "Conversion/ConvertToLLVM/PrefetchPairedLDS.h"
#include "Conversion/ConvertToLLVM/LLVMExportUtils.h"
#include "Conversion/ConvertToLLVM/LocalReduction.h"
#include "Conversion/ConvertToLLVM/DeferLaneSum.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

// Compatibility for old .ll experiments only. Production exp2 selection happens
// in MLIR lowering, before translation to LLVM IR.
static void replaceLegacyExp2(llvm::Module &module) {
  for (llvm::Function &function : module) {
    if (function.isDeclaration() || function.hasFnAttribute(llvm::Attribute::StrictFP) ||
        function.hasFnAttribute(llvm::Attribute::OptimizeNone)) continue;
    for (llvm::BasicBlock &block : function)
      for (llvm::Instruction &inst : llvm::make_early_inc_range(block)) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call) continue;
        auto *callee = call->getCalledFunction();
        if (!callee || callee->getName() != "__ocml_exp2_f32" ||
            call->arg_size() != 1 || !call->getType()->isFloatTy() ||
            call->getNumOperandBundles()) continue;
        llvm::IRBuilder<> b(call);
        auto *native = llvm::Intrinsic::getOrInsertDeclaration(
            &module, llvm::Intrinsic::amdgcn_exp2, {b.getFloatTy()});
        call->replaceAllUsesWith(b.CreateCall(native, {call->getArgOperand(0)}));
        call->eraseFromParent();
      }
  }
}

int main(int argc, char **argv) {
  bool crossBNK0 = false, crossBNK0Specified = false;
  bool softmaxCvtPack = false;
  bool nanGuards = false, reductionTrees = false;
  llvm::StringRef localReduce;
  mlir::weft::LocalReductionOptions localReductionOptions;
  llvm::StringRef deferLaneSum;
  mlir::weft::DeferLaneSumOptions deferLaneSumOptions;
  llvm::SmallVector<char *> positional{argv[0]};
  for (int i = 1; i < argc; ++i) {
    llvm::StringRef option(argv[i]);
    if (option == "--scalarize-nan-guards" || option == "--scalarize-vector-guards") { nanGuards = true; continue; }
    if (option == "--local-reduction-trees") { reductionTrees = true; continue; }
    bool consumed = false;
    if (option.starts_with("--softmax-fragments") ||
        option.starts_with("--k-lds-prefetch") ||
        option.starts_with("--k-tail-prefetch")) {
      llvm::errs() << "paired LDS/softmax scheduling moved to ThreadIR; use MyTest or ThreadTilingTest\n";
      return 1;
    }
    if (!mlir::weft::parseCrossBNK0Option(option, crossBNK0, consumed)) {
      llvm::errs() << "use --cross-bn-k0=0|1\n"; return 1;
    }
    if (consumed) { crossBNK0Specified = true; continue; }
    if (option.starts_with("--elide-backedge-barrier")) {
      llvm::errs() << "backedge barrier elision moved to ThreadIR; use MyTest or ThreadTilingTest\n";
      return 1;
    }
    if (option.starts_with("--lazy-softmax-base")) {
      llvm::errs() << "lazy softmax base moved to ThreadIR; use MyTest or ThreadTilingTest\n";
      return 1;
    }
    if (!mlir::weft::parseSoftmaxCvtPackOption(option, softmaxCvtPack, consumed)) {
      llvm::errs() << "use --rounding=rne|rtz (default: rne)\n"; return 1;
    }
    if (consumed) {
      llvm::errs() << "softmax rounding moved to ThreadIR; use weftc or ThreadTilingTest\n";
      return 1;
    }
    if (option.starts_with("--k-dma")) {
      llvm::errs() << "DMA/layout planning moved to Weft Base IR; use MyTest --shared-copy-constraints\n";
      return 1;
    }
    if (option.starts_with("--v-double-buffer")) {
      llvm::errs() << "V double buffering is planned by weftc --pipeline-optimize=true (default)\n";
      return 1;
    }
    if (option.starts_with("--pv-interleave")) {
      llvm::errs() << "PV interleaving moved to Thread IR; use MyTest --pv-interleave=0|1|2|4\n";
      return 1;
    }
    if (!mlir::weft::parseDeferLaneSumOption(option, deferLaneSum, deferLaneSumOptions, consumed)) {
      llvm::errs() << "invalid defer-lane-sum option: " << option << "\n";
      return 1;
    }
    if (consumed) continue;
    if (!mlir::weft::parseLocalReductionOption(option, localReduce, localReductionOptions, consumed)) {
      llvm::errs() << "invalid local-reduce option: " << option << "\n";
      return 1;
    }
    if (consumed) continue;
    if (option.starts_with("--mask-add-bypass")) {
      llvm::errs() << "mask-add-bypass moved to ThreadIR; use MyTest --mask-add-bypass=off|approx or ThreadTilingTest --weft-bypass-mask-adds\n";
      return 1;
    } else {
      positional.push_back(argv[i]);
    }
  }
  argc = positional.size();
  argv = positional.data();
  if (!localReductionOptions.valid()) {
    llvm::errs() << "local-reduce requires chains=2..16, min-inputs>=2*chains and <=2048\n";
    return 1;
  }
  // Exact standalone A/B path: do not prepare MMA attributes, change LDS
  // descriptors or run unrelated optimizations on an already-exported IR.
  if (!localReduce.empty() || !deferLaneSum.empty() || crossBNK0Specified || nanGuards || reductionTrees) {
    if (argc != 2) {
      llvm::errs() << "usage: LegacyLLVMExportTest [--local-reduction-trees] [--local-reduce=off|legal|approx] [--defer-lane-sum=off|legal|approx] [--defer-lane-sum-wave-size=0|32|64] [--cross-bn-k0=0|1] <input.ll>\n";
      return 1;
    }
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(argv[1], diagnostic, context);
    if (!module) {
      diagnostic.print(argv[0], llvm::errs());
      return 1;
    }
    if (reductionTrees)
      mlir::weft::optimizeLocalReductionTrees(*module, mlir::weft::ReductionTreeMode::Automatic);
    if (!localReduce.empty() && localReduce != "off")
      mlir::weft::optimizeLocalReductions(*module, localReductionOptions);
    if (!deferLaneSum.empty() && deferLaneSum != "off")
      mlir::weft::deferLaneSums(*module, deferLaneSumOptions);
    mlir::weft::prefetchNextK(*module, crossBNK0);
    if (nanGuards) mlir::weft::scalarizeVectorGuards(*module);
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    module->print(llvm::outs(), nullptr);
    return 0;
  }
  if (argc == 3 && (llvm::StringRef(argv[1]) == "--legalize-text" ||
                    llvm::StringRef(argv[1]) == "--llvm22-text")) {
    auto buffer = llvm::MemoryBuffer::getFileOrSTDIN(argv[2]);
    if (!buffer) {
      llvm::errs() << buffer.getError().message() << "\n";
      return 1;
    }
    std::string text = (*buffer)->getBuffer().str();
    if (llvm::StringRef(argv[1]) == "--llvm22-text")
      mlir::weft::legalizeLLVMTextForLLVM22(text);
    else
      mlir::weft::legalizeLLVMTextForLegacyLLVM(text);
    llvm::outs() << text;
    return 0;
  }
  bool ldsGeps = argc == 3 && llvm::StringRef(argv[1]) == "--canonicalize-lds-geps";
  bool ldsGepsOnly = argc == 3 && llvm::StringRef(argv[1]) == "--canonicalize-lds-geps-only";
  bool approximate = argc == 3 && llvm::StringRef(argv[1]) == "--approx-register-math";
  bool contractsOnly = argc == 3 && llvm::StringRef(argv[1]) == "--export-contracts-only";
  bool cleanupOnly = argc == 3 && llvm::StringRef(argv[1]) == "--cleanup-llvm-only";
  bool cleanupMMA = argc == 3 && llvm::StringRef(argv[1]) == "--cleanup-register-mma";
  bool lifetimes = argc == 3 && llvm::StringRef(argv[1]) == "--optimize-register-lifetimes";
  bool scheduledLifetimes = argc == 3 && llvm::StringRef(argv[1]) == "--scheduled-register-lifetimes";
  bool lateLifetimes = argc == 3 && llvm::StringRef(argv[1]) == "--late-register-lifetimes";
  lifetimes |= scheduledLifetimes;
  bool nativeExp2 = argc == 3 && llvm::StringRef(argv[1]) == "--native-exp2";
  bool reciprocal = argc == 3 && llvm::StringRef(argv[1]) == "--reciprocal";
  bool prefetch = argc == 3 && llvm::StringRef(argv[1]) == "--prefetch-global-packets";
  bool ldsReuse = argc == 3 && llvm::StringRef(argv[1]) == "--reuse-lds-fragments";
  bool guardDMA = argc == 3 && llvm::StringRef(argv[1]) == "--guard-dma-addresses";
  bool hcuDMA = argc == 3 && llvm::StringRef(argv[1]) == "--hcu-wide-dma";
  bool splitDMA = argc == 3 && llvm::StringRef(argv[1]) == "--split-full-wave-dma";
  bool dynamicDMA = argc == 3 && llvm::StringRef(argv[1]) == "--dynamic-buffer-asm-dma";
  bool asmDMA = argc == 3 && llvm::StringRef(argv[1]) == "--buffer-asm-dma";
  bool unboundedDMA = argc == 3 && llvm::StringRef(argv[1]) == "--unbounded-buffer-asm-dma";
  if (argc != 2 && !contractsOnly && !cleanupOnly && !ldsGeps && !ldsGepsOnly && !approximate && !cleanupMMA && !lifetimes && !lateLifetimes && !nativeExp2 && !reciprocal && !prefetch && !ldsReuse && !guardDMA && !hcuDMA && !splitDMA && !asmDMA && !dynamicDMA && !unboundedDMA) {
    llvm::errs() << "usage: LegacyLLVMExportTest [--export-contracts-only|--cleanup-llvm-only|--canonicalize-lds-geps|--canonicalize-lds-geps-only|--legalize-text|--approx-register-math|--cleanup-register-mma|--optimize-register-lifetimes|--native-exp2|--reciprocal|--prefetch-global-packets|--reuse-lds-fragments|--guard-dma-addresses|--hcu-wide-dma] [--cross-bn-k0=0|1] <input.ll or ->\n";
    return 1;
  }
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseIRFile(argv[argc == 3 ? 2 : 1], diagnostic, context);
  if (!module) {
    diagnostic.print(argv[0], llvm::errs());
    return 1;
  }
  if (contractsOnly || cleanupOnly) {
    if (contractsOnly) mlir::weft::prepareLLVMExportContracts(*module);
    else mlir::weft::cleanupLLVMInstructions(*module, /*simplifyCFG=*/true);
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    module->print(llvm::outs(), nullptr);
    return 0;
  }
  // A standalone A/B entry point: do not alter MMAC attributes, shared-memory
  // constants or fragment scheduling as part of an LDS address experiment.
  if (ldsGepsOnly) {
    mlir::weft::canonicalizeLDSGEPs(*module);
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    module->print(llvm::outs(), nullptr);
    return 0;
  }
  mlir::weft::prepareLLVMExportContracts(*module);
  if (approximate || nativeExp2)
    replaceLegacyExp2(*module);
  if (ldsGeps)
    mlir::weft::canonicalizeLDSGEPs(*module);
  else if (approximate)
    mlir::weft::optimizeApproximateRegisterMath(*module);
  else if (cleanupMMA)
    mlir::weft::cleanupLLVMInstructions(*module, /*simplifyCFG=*/true);
  else if (lifetimes)
    mlir::weft::optimizeRegisterLifetimes(*module, scheduledLifetimes);
  else if (lateLifetimes)
    mlir::weft::localizeLateRegisterOperands(*module);
  else if (nativeExp2 || reciprocal)
    mlir::weft::optimizeRegisterMath(*module, reciprocal);
  else if (prefetch)
    mlir::weft::prefetchGlobalPackets(*module);
  else if (ldsReuse)
    mlir::weft::reuseLDSFragments(*module);
  else if (guardDMA)
    mlir::weft::protectAsyncDMASourceAddresses(*module);
  else if (splitDMA)
    mlir::weft::splitFullWaveAsyncDMAToDwords(*module);
  else if (dynamicDMA)
    mlir::weft::lowerWideAsyncDMAToBufferAsm(*module, {}, false, {8192, 8192, 8192});
  else if (asmDMA || unboundedDMA) {
    mlir::weft::StaticDMAInputSizes sizes;
    for (const auto &function : *module) {
      if (function.getCallingConv() != llvm::CallingConv::AMDGPU_KERNEL) continue;
      auto &bytes = sizes[function.getName()];
      bytes = {33554432, 8388608, 4194304};
      if (unboundedDMA) bytes.assign(function.arg_size(), 0);
      for (const auto &arg : function.args())
        if (!unboundedDMA && arg.getArgNo() < bytes.size() && arg.getDereferenceableBytes())
          bytes[arg.getArgNo()] = static_cast<uint32_t>(arg.getDereferenceableBytes());
    }
    mlir::weft::lowerWideAsyncDMAToBufferAsm(*module, sizes);
  } else if (hcuDMA) {
    mlir::weft::protectAsyncDMASourceAddresses(*module);
    mlir::weft::lowerWideAsyncDMAToHCU(*module);
  }
  mlir::weft::prepareSharedMemoryForLegacyLLVM(*module);
  if (llvm::verifyModule(*module, &llvm::errs()))
    return 1;
  module->print(llvm::outs(), nullptr);
  return 0;
}
