#ifndef WEFT_CONVERSION_CONVERTTOLLVM_ATTENTIONLOOP_H
#define WEFT_CONVERSION_CONVERTTOLLVM_ATTENTIONLOOP_H

class HWSpecification;
namespace llvm { class Module; }

namespace mlir::weft {
struct AttentionLoopOptions {
  // A null target leaves target-dependent rewrites disabled.
  const HWSpecification *hardware = nullptr;
  bool disableAddressHoist = false;
  bool disableAccInitMov64 = false;
  bool disablePVPackInterleave = false;
  bool deferLaneMax = false;
  bool disableRelativeMaskImmediates = false;

  bool hasLoopRewrites() const {
    return deferLaneMax ||
           (hardware && (!disableAddressHoist || !disableAccInitMov64 || !disablePVPackInterleave));
  }
};

bool optimizeAttentionLoops(llvm::Module &module, AttentionLoopOptions options);
bool foldRelativeMaskImmediates(llvm::Module &module, const HWSpecification &hardware);
} // namespace mlir::weft
#endif
