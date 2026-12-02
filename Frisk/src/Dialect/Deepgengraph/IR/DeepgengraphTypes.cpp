#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "Dialect/Deepgengraph/IR/DeepgengraphDialect.h"
#include "Dialect/Deepgengraph/IR/DeepgengraphTypes.h"

using namespace mlir;
using namespace mlir::deepgengraph;

#define GET_TYPEDEF_CLASSES
#include "Dialect/Deepgengraph/IR/DeepgengraphTypes.cpp.inc"
