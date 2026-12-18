// ===========================================================================
// Pass: ReorderWorkgroups（weft-reorder-workgroups）   优化汇总.py 第 2 项，block 阶段
//
// 作用：
//   只改“硬件 block 编号 -> 逻辑 (query tile, head)”的映射，不改计算内容。让同一个 head
//   的若干 query tile 在派发顺序上相邻，读同一份 K/V 时更容易命中 L2。
//
// 映射公式（G = group，Q/H = query/head 轴大小，linear = 硬件线性编号）：
//   groupSpan = G * H                一组 G 个 query 覆盖的 block 数
//   start     = linear / groupSpan * G
//   width     = min(Q - start, G)    只有 Q 不能被 G 整除时才需要这个尾组处理
//   within    = linear % groupSpan
//   逻辑 q    = start + within % width
//   逻辑 head = within / width
//   这是双射：每个硬件 block 恰好对应一个逻辑 block。
//   reverse 时再做 q = Q - 1 - q。
//
// 选项：
//   groupSize  每组连续的 query tile 数，0 表示关闭。超过 Q 时按 Q 处理。
//   reverse    翻转 query 顺序。
//   queryAxis / headAxis  默认从 DSL 推导，可显式覆盖（x/y/z）。
//
// 产物：函数属性 weft.workgroup_order = {group, q, h, reverse}，用于防止用不同配置重复执行。
// ===========================================================================
#include "Conversion/WeftToBase/Passes.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include <limits>
#include <optional>

namespace mlir::weft {
#define GEN_PASS_DEF_REORDERWORKGROUPS
#include "Conversion/WeftToBase/Passes.h.inc"
namespace {
using Axes = std::pair<int, int>;

// The legacy six-argument ABI records sequence lengths separately. With
// dynamic batch, use the Q buffer's row binding in the generic signature.
static BlockArgument queryLength(func::FuncOp f) {
  auto indexArg = [&](int64_t n) -> BlockArgument {
    if (n < 0 || n >= f.getNumArguments() || !f.getArgument(n).getType().isIndex())
      return {};
    return f.getArgument(n);
  };
  auto lengths = f->getAttrOfType<DenseI64ArrayAttr>("weft.seq_len_args");
  if (lengths && lengths.size() == 4) return indexArg(lengths[0]);
  auto signature = f->getAttrOfType<ArrayAttr>("weft.kernel_signature");
  if (!signature || signature.size() != f.getNumArguments()) return {};
  for (auto [i, entry] : llvm::enumerate(signature)) {
    auto role = f.getArgAttrOfType<StringAttr>(i, "weft.shared_role");
    if (!role || role.getValue() != "q") continue;
    auto buffer = dyn_cast<DictionaryAttr>(entry);
    auto shape = buffer ? buffer.getAs<ArrayAttr>("shape") : ArrayAttr{};
    if (!shape || shape.size() != 4) return {};
    auto row = dyn_cast<DictionaryAttr>(shape[2]);
    auto arg = row ? row.getAs<IntegerAttr>("argument") : IntegerAttr{};
    if (arg) return indexArg(arg.getInt());
  }
  return {};
}

static Value dynamicBatchSize(func::FuncOp f) {
  auto grid = f->getAttrOfType<ArrayAttr>("weftgraph.grid");
  auto dims = f->getAttrOfType<DictionaryAttr>("weftgraph.dim_args");
  if (!grid || grid.size() != 3 || !dims) return {};
  auto z = dyn_cast<StringAttr>(grid[2]);
  auto arg = z ? dims.getAs<IntegerAttr>(z.getValue()) : IntegerAttr{};
  if (!arg || arg.getInt() < 0 || arg.getInt() >= f.getNumArguments()) return {};
  Value size = f.getArgument(arg.getInt());
  return size.getType().isIndex() ? size : Value{};
}

// A DSL grid alone cannot distinguish equal-sized axes. Match the logical
// BHSD query origin [batch, head, query * tile, ...] before address lowering.
// In GQA the K/V head index may already be divided by the sharing factor.
static std::optional<Axes> inferAxes(func::FuncOp f) {
  auto grid = f->getAttrOfType<ArrayAttr>("weftgraph.grid");
  auto tile = f->getAttrOfType<IntegerAttr>("weft.query_tile");
  if (!grid || grid.size() != 3 || !tile || tile.getInt() <= 0)
    return std::nullopt;
  auto extent = [&](int axis) -> StringRef {
    auto text = dyn_cast<StringAttr>(grid[axis]);
    return text ? text.getValue() : StringRef();
  };
  auto matchesStatic = [&](gpu::BlockIdOp id, int64_t size) {
    auto range = id->getAttrOfType<IntegerAttr>("range");
    return size > 0 && range && range.getInt() == size &&
           extent(int(id.getDimension())) == std::to_string(size);
  };
  auto matchesQuery = [&](MemRefType type, gpu::BlockIdOp query) {
    int64_t rows = type.getDimSize(2);
    if (!ShapedType::isDynamic(rows))
      return rows > 0 && matchesStatic(query, 1 + (rows - 1) / tile.getInt());
    // The dynamic rewrite below uses exactly ceildiv(queryLength, tile).
    auto length = queryLength(f);
    auto dims = f->getAttrOfType<DictionaryAttr>("weftgraph.dim_args");
    StringRef expr = extent(int(query.getDimension())).trim();
    if (!length || !dims || query->hasAttr("range") ||
        !expr.consume_front("ceildiv(") || !expr.consume_back(")"))
      return false;
    auto [symbol, divisor] = expr.split(',');
    auto index = dims.getAs<IntegerAttr>(symbol.trim());
    int64_t step;
    return index && index.getInt() == length.getArgNumber() &&
           !divisor.trim().getAsInteger(10, step) && step == tile.getInt();
  };

  std::optional<Axes> result;
  auto walk = f.walk([&](BufferViewOp view) {
    auto arg = dyn_cast<BlockArgument>(view.getSource());
    if (!arg || arg.getOwner() != &f.front()) return WalkResult::advance();
    auto role = f.getArgAttrOfType<StringAttr>(arg.getArgNumber(), "weft.shared_role");
    if (!role || role.getValue() != "q") return WalkResult::advance();
    auto type = view.getSourceType();
    if (type.getRank() != 4 || !view.getIndexMap().isIdentity())
      return WalkResult::interrupt();
    auto origin = view.getIndices();
    auto head = origin[1].getDefiningOp<gpu::BlockIdOp>();
    Value row = origin[2];
    if (auto mul = row.getDefiningOp<arith::MulIOp>()) {
      auto scale = mul.getRhs().getDefiningOp<arith::ConstantIndexOp>();
      row = mul.getLhs();
      if (!scale) {
        scale = mul.getLhs().getDefiningOp<arith::ConstantIndexOp>();
        row = mul.getRhs();
      }
      if (!scale || scale.value() != tile.getInt()) return WalkResult::interrupt();
    } else if (tile.getInt() != 1) {
      return WalkResult::interrupt();
    }
    auto query = row.getDefiningOp<gpu::BlockIdOp>();
    if (!head || !query) return WalkResult::interrupt();
    int q = int(query.getDimension()), h = int(head.getDimension());
    if (q == h || !matchesStatic(head, type.getDimSize(1)) ||
        !matchesQuery(type, query) || (result && *result != Axes{q, h}))
      return WalkResult::interrupt();
    result = Axes{q, h};
    return WalkResult::advance();
  });
  return walk.wasInterrupted() ? std::nullopt : result;
}

class ReorderWorkgroups : public impl::ReorderWorkgroupsBase<ReorderWorkgroups> {
public:
  ReorderWorkgroups() = default;
  explicit ReorderWorkgroups(ModuleOp blockIR) {
    blockIR.walk([&](func::FuncOp f) {
      if (f->hasAttr("weftgraph.grid"))
        captured[f.getSymName()] = inferAxes(f);
    });
  }

private:
  // Per-kernel facts survive lowering and schedule retries without keeping
  // references into the original IR or changing the serialized kernel ABI.
  llvm::StringMap<std::optional<Axes>> captured;

  void runOnOperation() override {
    auto f = getOperation();
    if (groupSize == 0 || f.isDeclaration()) return;
    auto axis = [](StringRef s) -> int {
      if (s == "x") return 0;
      if (s == "y") return 1;
      if (s == "z") return 2;
      return -1;
    };
    auto reject = [&](StringRef message) { f.emitError(message); signalPassFailure(); };
    bool autoQ = queryAxis == "auto", autoH = headAxis == "auto";
    int q = autoQ ? 1 : axis(queryAxis), h = autoH ? 0 : axis(headAxis);
    if (q < 0 || h < 0 || groupSize < 0)
      return reject("workgroup reorder requires distinct x/y/z axes and positive group-size");
    auto found = captured.find(f.getSymName());
    if ((autoQ || autoH) && (found != captured.end() || f->hasAttr("weftgraph.grid"))) {
      std::optional<Axes> axes;
      // A previous rewrite has already replaced the logical block IDs.
      auto old = f->getAttrOfType<DenseI64ArrayAttr>("weft.workgroup_order");
      if (old && old.size() >= 4 && old[1] >= 0 && old[1] < 3 && old[2] >= 0 && old[2] < 3)
        axes = Axes{old[1], old[2]};
      else
        axes = found != captured.end() ? found->second : inferAxes(f);
      if (!axes) {
        emitRemark(f.getLoc()) << "skipping workgroup reorder for " << f.getSymName()
                               << ": cannot infer DSL query/head axes";
        return;
      }
      if (autoQ) q = axes->first;
      if (autoH) h = axes->second;
    }
    if (q == h)
      return reject("workgroup reorder requires distinct x/y/z axes and positive group-size");
    OpBuilder b(f.getContext());
    if (flattenBatch && (q != 0 || h != 1))
      return reject("flatten-batch requires query=x, head=y, batch=z");
    SmallVector<int64_t> order{groupSize, q, h, reverse ? 1 : 0};
    if (flattenBatch) order.push_back(1);
    auto config = b.getDenseI64ArrayAttr(order);
    if (auto old = f->getAttr("weft.workgroup_order")) {
      if (old != config) reject("workgroup order already set with different options");
      return;
    }
    // ids：需要被替换的原始 block_id。
    // sizes[d]：第 d 维的 block 数，取自 range 属性；同一维的多个 block_id 必须一致。
    SmallVector<gpu::BlockIdOp> ids;
    int64_t sizes[3] = {0, 0, 0};
    auto length = queryLength(f);
    auto queryTile = f->getAttrOfType<IntegerAttr>("weft.query_tile");
    bool dynamicQuery = length && queryTile && queryTile.getInt() > 0;
    Value batchSize = flattenBatch ? dynamicBatchSize(f) : Value{};
    bool invalid = false;
    f.walk([&](gpu::BlockIdOp id) {
      int d = int(id.getDimension());
      if (d != q && d != h && !flattenBatch) return;
      ids.push_back(id);
      auto range = id->getAttrOfType<IntegerAttr>("range");
      if (!range && d == q && dynamicQuery) return;
      if (!range && d == 2 && batchSize) return;
      if (!range || range.getInt() <= 0 ||
          (sizes[d] && sizes[d] != range.getInt())) invalid = true;
      else sizes[d] = range.getInt();
    });
    if (ids.empty()) return; // Host/helper functions have no launch coordinates.
    dynamicQuery &= sizes[q] == 0;
    if (invalid || (!sizes[q] && !dynamicQuery) || !sizes[h])
      return reject("workgroup reorder needs consistent positive block_id ranges or bound dynamic grid dimensions");
    // A short final group spans every batch-head, just like a full group.
    int64_t heads = sizes[h];
    if (batchSize) {
      // The launcher bounds each grid extent to uint32. The full linear
      // index is bounded by the size of the valid dense Q allocation.
      if (sizes[2] || heads > std::numeric_limits<int64_t>::max() / UINT32_MAX / groupSize)
        return reject("invalid dynamic batch range or workgroup span");
    } else if (flattenBatch) {
      if (!sizes[2] || heads > std::numeric_limits<int64_t>::max() / sizes[2])
        return reject("flatten-batch requires a positive, bounded z range");
      heads *= sizes[2];
    }
    if ((dynamicQuery ? int64_t(UINT32_MAX) : sizes[q]) >
        std::numeric_limits<int64_t>::max() / heads ||
        groupSize > std::numeric_limits<int64_t>::max() / heads)
      return reject("workgroup grid product overflows index arithmetic");
    // Newly created physical IDs are excluded from replacement. Entry-block
    // definitions dominate every original use, including nested loop bounds.
    b.setInsertionPointToStart(&f.front());
    auto loc = f.getLoc();
    auto id = [&](int d) -> Value {
      auto v = b.create<gpu::BlockIdOp>(loc, gpu::Dimension(d));
      if (sizes[d]) v->setAttr("range", b.getIndexAttr(sizes[d]));
      return v;
    };
    Value pq = id(q), ph = id(h);
    auto c = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
    auto add = [&](Value a, Value v) -> Value { return b.create<arith::AddIOp>(loc, a, v); };
    auto mul = [&](Value a, Value v) -> Value { return b.create<arith::MulIOp>(loc, a, v); };
    auto div = [&](Value a, Value v) -> Value { return b.create<arith::DivUIOp>(loc, a, v); };
    auto rem = [&](Value a, Value v) -> Value { return b.create<arith::RemUIOp>(loc, a, v); };
    Value queries = c(sizes[q]);
    if (dynamicQuery) {
      // Positive lengths are part of the dynamic attention launch contract.
      // This ceil division avoids overflowing length + tile - 1.
      Value beforeLast = b.create<arith::SubIOp>(loc, length, c(1));
      queries = add(div(beforeLast, c(queryTile.getInt())), c(1));
    }
    // 按 x + y*X 的方式还原硬件线性编号：维度编号小的是快变维。
    // 这里假设硬件大致按这个顺序派发（优化汇总.py 中标为未确认的前提）。
    if (flattenBatch) ph = add(ph, mul(id(2), c(sizes[h])));
    Value linear = q < h ? add(pq, mul(ph, queries))
                         : add(ph, mul(pq, c(sizes[h])));
    // 下面按文件头的公式生成 IR，变量名与公式一一对应。
    int64_t group = dynamicQuery ? int64_t(groupSize) : std::min<int64_t>(groupSize, sizes[q]);
    Value groupSpan = c(group * heads);
    if (batchSize) groupSpan = mul(groupSpan, batchSize);
    Value start = mul(div(linear, groupSpan), c(group));
    Value width = c(group);
    if (dynamicQuery || sizes[q] % group) {
      Value remaining = b.create<arith::SubIOp>(loc, queries, start);
      width = b.create<arith::MinUIOp>(loc, remaining, width);
    }
    Value within = rem(linear, groupSpan);
    Value remainder, logicalH;
    if (dynamicQuery && group <= 4) {
      // The positive launch contract bounds width to [1, group]. A small
      // exact selection of constant quotients avoids lowering uniform index
      // division through vector reciprocal/readfirstlane in every workgroup.
      // Keep larger groups on the compact generic path.
      logicalH = div(within, c(group));
      remainder = rem(within, c(group));
      for (int64_t n = group - 1; n >= 1; --n) {
        Value divisor = c(n);
        Value match = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, width, divisor);
        logicalH = b.create<arith::SelectOp>(loc, match, div(within, divisor), logicalH);
        remainder = b.create<arith::SelectOp>(loc, match, rem(within, divisor), remainder);
      }
    } else {
      logicalH = div(within, width);
      remainder = rem(within, width);
    }
    Value logicalQ = add(start, remainder);
    if (reverse)
      logicalQ = b.create<arith::SubIOp>(loc,
          b.create<arith::SubIOp>(loc, queries, c(1)), logicalQ);
    // 把所有旧 block_id 的使用替换成逻辑坐标。新创建的物理 block_id 不在 ids 中，不会被替换。
    Value batch;
    if (flattenBatch) {
      batch = div(logicalH, c(sizes[h]));
      logicalH = rem(logicalH, c(sizes[h]));
    }
    for (auto old : ids) {
      int d = int(old.getDimension());
      old.replaceAllUsesWith(d == q ? logicalQ : d == h ? logicalH : batch);
      old.erase();
    }
    f->setAttr("weft.workgroup_order", config);
  }
};
}
std::unique_ptr<Pass> createReorderWorkgroupsPass() {
  return std::make_unique<ReorderWorkgroups>();
}
std::function<std::unique_ptr<Pass>()> prepareWorkgroupReorder(ModuleOp blockIR) {
  return [prototype = ReorderWorkgroups(blockIR)] {
    return std::make_unique<ReorderWorkgroups>(prototype);
  };
}
}
