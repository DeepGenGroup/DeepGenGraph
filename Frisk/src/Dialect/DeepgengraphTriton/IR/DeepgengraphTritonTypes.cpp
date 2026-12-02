#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "Dialect/DeepgengraphTriton/IR/DeepgengraphTritonDialect.h"
#include "Dialect/DeepgengraphTriton/IR/DeepgengraphTritonTypes.h"

using namespace mlir;
using namespace mlir::deepgengraph;
using namespace mlir::deepgengraph::triton;

#define GET_TYPEDEF_CLASSES
#include "Dialect/DeepgengraphTriton/IR/DeepgengraphTritonTypes.cpp.inc"

void DeepgengraphTritonDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/DeepgengraphTriton/IR/DeepgengraphTritonTypes.cpp.inc"
      >();
}
