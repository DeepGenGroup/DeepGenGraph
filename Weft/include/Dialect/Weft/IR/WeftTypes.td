#ifndef WEFT_TYPES
#define WEFT_TYPES

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "Dialect/Weft/IR/WeftDialect.td"

class Weft_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Weft_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

// A lane's register payload and its serializable distribution contract.
// An empty layout denotes an explicitly thread-local (non-collective) fragment.
def Weft_FragmentType : Weft_Type<"Fragment", "fragment"> {
  let parameters = (ins "::mlir::VectorType":$registerType,
                        "::mlir::DictionaryAttr":$layout);
  let assemblyFormat = "`<` $registerType `,` $layout `>`";
  let genVerifyDecl = 1;
}

def Weft_BarrierType : Weft_Type<"Barrier", "barrier"> {
  let summary = "Barrier handle type";
  let description = [{
    Lightweight handle representing a synchronization barrier in Weft.
  }];
}

// SSA identity of a block-collective asynchronous task, independent of storage.
def Weft_AsyncTaskType : Weft_Type<"weftAsyncTask", "async_task"> {
  let summary = "Completion dependency for one asynchronous task";
}

// 1. 定义统一的类型约束
def Weft_ScalarOrMemRefOrVector :
    AnyTypeOf<[AnyMemRef, AnyVectorOfNonZeroRank, F16, F32],
              "memref, vector, or f16/f32 float scalar">;
              
def Weft_MemRefOrVector :
    AnyTypeOf<[AnyMemRef, AnyVectorOfNonZeroRank],
              "memref or vector">;

// 假设这是在你的 Weft_Dialect 中
def Weft_TmaDescType : Weft_Type<"TmaDesc", "tma_desc"> {
  let summary = "TMA descriptor type encapsulating global tensor metadata";
  let description = [{
    Weft Dialect 中的 TMA 描述符类型。
    它封装了全局内存中张量的元数据（如 Shape、ElementType、Layout 等），
    用于指导硬件 TMA 单元进行高维数据的异步搬运。

    语法示例:
    `!weft.tma_desc<memref<2048x2048xf16>>`
  }];

  // 定义类型参数：它所绑定的全局内存数据类型（通常是一个全局的 MemRef）
  let parameters = (ins
    "Type":$underlyingType
  );

  // 格式化打印与解析
  let assemblyFormat = "`<` $underlyingType `>`";

  // 添加一些辅助的 C++ 方法，方便在 C++ 源码中直接获取底层类型
  let extraClassDeclaration = [{
    // 获取底层绑定的 MemRef 类型
    mlir::MemRefType getUnderlyingMemRefType() const {
      return mlir::cast<mlir::MemRefType>(getUnderlyingType());
    }
  }];
}




#endif // WEFT_TYPES
