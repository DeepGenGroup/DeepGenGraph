#ifndef WEFT_GRAPH_TYPES
#define WEFT_GRAPH_TYPES

include "mlir/IR/OpBase.td"

// Constraints on builtin types, not new storage-bearing TypeDefs.
// fr.tile[(M, N), dtype] -> tensor<MxNxdtype>, without placement encoding.
class WeftGraph_TileOf<list<Type> elementTypes> :
    ConfinedType<TensorRankOf<elementTypes, [2]>, [HasStaticShapePred,
      CPred<"!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()">,
      CPred<"::llvm::cast<::mlir::RankedTensorType>($_self).getDimSize(0) > 0 && "
            "::llvm::cast<::mlir::RankedTensorType>($_self).getDimSize(1) > 0">
    ], "positive static unencoded 2D tile of " #
       !interleave(!foreach(t, elementTypes, t.summary), " or "),
       "::mlir::RankedTensorType">;

def WeftGraph_FloatTile : WeftGraph_TileOf<[AnyFloat]>;
def WeftGraph_F32Tile : WeftGraph_TileOf<[F32]>;
def WeftGraph_MaskTile : WeftGraph_TileOf<[I1]>;
def WeftGraph_FloatValue : AnyTypeOf<[AnyFloat, WeftGraph_FloatTile]>;

// Dynamic extents, layout and strides are buffer properties, not tile types.
// Explicit spaces prevent default-space memrefs leaking into the graph.
class WeftGraph_BufferInSpace<int space> :
    ConfinedType<StridedMemRefOf<[AnyFloat]>, [HasRankGreaterOrEqualPred<2>,
      CPred<"::llvm::isa_and_nonnull<::mlir::IntegerAttr>("
            "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()) && "
            "::llvm::cast<::mlir::IntegerAttr>("
            "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()).getInt() == " # space>
    ], "rank >= 2 strided floating-point buffer in memory space " # space,
       "::mlir::MemRefType">;

def WeftGraph_GlobalBuffer : WeftGraph_BufferInSpace<1>;
def WeftGraph_SharedBuffer : WeftGraph_BufferInSpace<3>;
def WeftGraph_Buffer : AnyTypeOf<[
    WeftGraph_GlobalBuffer, WeftGraph_SharedBuffer]>;

// Dynamic shared views can be buffers, but alloc_shm cannot allocate them.
def WeftGraph_SharedMemRef : ConfinedType<WeftGraph_SharedBuffer, [
    HasStaticShapePred,
    CPred<"::llvm::cast<::mlir::MemRefType>($_self).getLayout().isIdentity()">
  ], "static identity-layout floating-point shared buffer",
     "::mlir::MemRefType">;

#endif // WEFT_GRAPH_TYPES
