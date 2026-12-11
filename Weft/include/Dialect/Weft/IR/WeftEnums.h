#ifndef WEFT_ENUMS_H
#define WEFT_ENUMS_H

#include <optional>

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/OpImplementation.h"

#define GET_ENUM_CLASSES
#include "Dialect/Weft/IR/WeftEnums.h.inc"
#undef GET_ENUM_CLASSES

#endif // WEFT_ENUMS_H
