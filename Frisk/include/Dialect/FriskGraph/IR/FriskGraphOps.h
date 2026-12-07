#ifndef FRISK_GRAPH_OPS_H
#define FRISK_GRAPH_OPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Dialect/FriskGraph/IR/FriskGraphDialect.h.inc"

#define GET_OP_CLASSES
#include "Dialect/FriskGraph/IR/FriskGraphOps.h.inc"

#endif // FRISK_GRAPH_OPS_H
