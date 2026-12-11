#ifndef WEFT_GRAPH_OPS_H
#define WEFT_GRAPH_OPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Dialect/WeftGraph/IR/WeftGraphDialect.h.inc"

#define GET_OP_CLASSES
#include "Dialect/WeftGraph/IR/WeftGraphOps.h.inc"

#endif // WEFT_GRAPH_OPS_H
