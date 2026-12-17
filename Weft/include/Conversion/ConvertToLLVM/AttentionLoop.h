#ifndef WEFT_CONVERSION_CONVERTTOLLVM_ATTENTIONLOOP_H
#define WEFT_CONVERSION_CONVERTTOLLVM_ATTENTIONLOOP_H

namespace llvm { class Module; }

namespace mlir::weft {
struct AttentionLoopOptions {
  bool selectiveAddressHoist = false;
  bool qkInitMov64 = false;
  bool deferLaneMax = false;
  bool interleavePVPacks = false;
  unsigned localReduceTree = 0;
  bool relativeMaskImmediates = false;

  bool hasLoopRewrites() const {
    return selectiveAddressHoist || qkInitMov64 || deferLaneMax ||
           interleavePVPacks || localReduceTree;
  }
};

bool optimizeAttentionLoops(llvm::Module &module, AttentionLoopOptions options);
bool foldRelativeMaskImmediates(llvm::Module &module);
} // namespace mlir::weft
#endif
