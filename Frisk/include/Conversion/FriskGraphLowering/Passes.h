#ifndef FRISK_CONVERSION_FRISKGRAPHLOWERING_PASSES_H
#define FRISK_CONVERSION_FRISKGRAPHLOWERING_PASSES_H
#include <memory>
namespace mlir {
class Pass;
namespace frisk {
std::unique_ptr<Pass> createLowerFriskGraphPass();
void registerFriskGraphLoweringPasses();
} // namespace frisk
} // namespace mlir
#endif
