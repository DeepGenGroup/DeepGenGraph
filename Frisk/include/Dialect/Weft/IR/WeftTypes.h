#ifndef WEFT_TYPES_H_
#define WEFT_TYPES_H_

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/Types.h"

#define GET_TYPEDEF_CLASSES
#include "Dialect/Weft/IR/WeftTypes.h.inc"

#endif // WEFT_TYPES_H_
