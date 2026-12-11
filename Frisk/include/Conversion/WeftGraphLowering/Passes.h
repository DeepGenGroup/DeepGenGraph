#ifndef WEFT_CONVERSION_WEFTGRAPHLOWERING_PASSES_H
#define WEFT_CONVERSION_WEFTGRAPHLOWERING_PASSES_H
#include <memory>
namespace mlir {
class Pass;
namespace weft {
std::unique_ptr<Pass> createLowerWeftGraphPass();
void registerWeftGraphLoweringPasses();
} // namespace weft
} // namespace mlir
#endif
