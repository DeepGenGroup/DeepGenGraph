#ifndef FRISK_GRAPH_DIALECT
#define FRISK_GRAPH_DIALECT

include "mlir/IR/OpBase.td"

def FriskGraph_Dialect : Dialect {
  let name = "friskgraph";
  let cppNamespace = "::mlir::friskgraph";
  let useStrictPropertiesInAssemblyFormat = 0;
  let summary = "Block-level tensor computation with explicit storage";
  let description = [{
    A graph describes one GPU block's logical execution. Ranked memrefs name
    storage (including dynamic extents, layout, strides and memory space);
    positive static two-dimensional unencoded tensors are immutable tile values
    whose physical placement is unspecified. A tensor value
    does not imply register allocation or alias the storage it was loaded from.

    Memory operations execute synchronously in program order at this graph
    level, once per logical block, not once per thread. Lowering must preserve
    these semantics when distributing work across threads, including inserting
    shared-memory visibility and buffer-reuse synchronization when necessary.
    These operations are neither asynchronous transfers nor thread barriers.

    Integer memory spaces follow the GPU convention used here: 1 is global
    memory and 3 is block-local shared memory. Distinct blocks do not share an
    alloc_shm allocation. Concurrent blocks must not access overlapping global
    memory with conflicting writes without an external synchronization protocol.

    DSL global_mem maps to a strided memref in space 1, and advanced shm buffers
    to space 3. Default-space memrefs and vectors are not computation values
    here. Those representations are introduced by lowering to Frisk BlockIR.
    Tile annotations specify only shape and element type, never placement.
    load/store are the explicit boundary between storage and immutable values.

    Functions, scalar expressions, block/thread IDs and structured control
    flow reuse func, arith, gpu, affine and scf. Runtime dimension symbols bind
    to index arguments; the frontend retains stride formulas and emits launch
    and shape-binding attributes (including frisk.seq_len_args for attention).
    A '?' in a memref type alone does not encode that binding or its ABI.
  }];
}

#endif // FRISK_GRAPH_DIALECT
