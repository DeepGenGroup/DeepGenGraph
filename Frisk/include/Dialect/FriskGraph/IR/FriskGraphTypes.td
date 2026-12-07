#ifndef FRISK_GRAPH_TYPES
#define FRISK_GRAPH_TYPES

include "mlir/IR/OpBase.td"

// Constraints on builtin types, not new storage-bearing TypeDefs.
// fr.tile[(M, N), dtype] -> tensor<MxNxdtype>, without placement encoding.
class FriskGraph_TileOf<list<Type> elementTypes> :
    ConfinedType<TensorRankOf<elementTypes, [2]>, [HasStaticShapePred,
      CPred<"!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding()">,
      CPred<"::llvm::cast<::mlir::RankedTensorType>($_self).getDimSize(0) > 0 && "
            "::llvm::cast<::mlir::RankedTensorType>($_self).getDimSize(1) > 0">
    ], "positive static unencoded 2D tile of " #
       !interleave(!foreach(t, elementTypes, t.summary), " or "),
       "::mlir::RankedTensorType">;

def FriskGraph_FloatTile : FriskGraph_TileOf<[AnyFloat]>;
def FriskGraph_F32Tile : FriskGraph_TileOf<[F32]>;
def FriskGraph_MaskTile : FriskGraph_TileOf<[I1]>;
def FriskGraph_FloatValue : AnyTypeOf<[AnyFloat, FriskGraph_FloatTile]>;

// Dynamic extents, layout and strides are buffer properties, not tile types.
// Explicit spaces prevent default-space memrefs leaking into the graph.
class FriskGraph_BufferInSpace<int space> :
    ConfinedType<StridedMemRefOf<[AnyFloat]>, [HasRankGreaterOrEqualPred<2>,
      CPred<"::llvm::isa_and_nonnull<::mlir::IntegerAttr>("
            "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()) && "
            "::llvm::cast<::mlir::IntegerAttr>("
            "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()).getInt() == " # space>
    ], "rank >= 2 strided floating-point buffer in memory space " # space,
       "::mlir::MemRefType">;

def FriskGraph_GlobalBuffer : FriskGraph_BufferInSpace<1>;
def FriskGraph_SharedBuffer : FriskGraph_BufferInSpace<3>;
def FriskGraph_Buffer : AnyTypeOf<[
    FriskGraph_GlobalBuffer, FriskGraph_SharedBuffer]>;

// Dynamic shared views can be buffers, but alloc_shm cannot allocate them.
def FriskGraph_SharedMemRef : ConfinedType<FriskGraph_SharedBuffer, [
    HasStaticShapePred,
    CPred<"::llvm::cast<::mlir::MemRefType>($_self).getLayout().isIdentity()">
  ], "static identity-layout floating-point shared buffer",
     "::mlir::MemRefType">;

#endif // FRISK_GRAPH_TYPES
