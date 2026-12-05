#include "ScriptedPolicyMemory.h"

#include "PnR/CorrectionObservationData.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CheckedArithmetic.h"

#include <ATen/CPUGeneratorImpl.h>
#include <torch/csrc/jit/api/module.h>

#include <initializer_list>
#include <limits>
#include <tuple>

namespace loom::learned {
namespace {

constexpr auto tensorHeader =
    sizeof(c10::TensorImpl) + sizeof(c10::StorageImpl);

class ByteBound final {
public:
  void add(std::initializer_list<std::uint64_t> factors) noexcept {
    std::optional<std::uint64_t> bytes = 1;
    for (const auto factor : factors)
      if (bytes)
        bytes = llvm::checkedMulUnsigned(*bytes, factor);
    total = total && bytes ? llvm::checkedAddUnsigned(*total, *bytes)
                           : std::nullopt;
  }

  // Use eight-byte entries to cover all tensor payload dtypes in the exports.
  void tensors(std::uint64_t count, std::uint64_t rows,
               std::uint64_t columns = 1) noexcept {
    add({tensorHeader, count});
    add({sizeof(std::uint64_t), count, rows, columns});
  }

  std::optional<std::uint64_t> total = 0;
};

torch::jit::Module child(const torch::jit::Module &module, const char *name) {
  return module.attr(name).toModule();
}

std::uint64_t weightDimension(const torch::jit::Module &module, int axis) {
  return module.attr("weight").toTensor().size(axis);
}

} // namespace

ScriptedPolicyMemory
measureScriptedPolicyMemory(const torch::jit::Module &module,
                            caffe2::serialize::PyTorchStreamReader &reader,
                            std::uint64_t archiveBytes,
                            std::uint64_t tensorStorageBytes) {
  const auto core = child(module, "core");
  const auto encoder = child(core, "encoder");
  const auto embedding = child(encoder, "embedding");
  const auto blocks = child(encoder, "blocks");
  const auto attention = child(blocks, "0");
  const auto qkv = child(attention, "qkv");
  const auto anchor = child(child(core, "anchor_head"), "0");
  const auto hardware = child(child(core, "hardware_head"), "0");
  const auto pair =
      child(child(child(core, "hardware_compatibility"), "pair_residual"), "0");

  ByteBound shared;
  shared.add({archiveBytes});
  shared.add({tensorStorageBytes});
  shared.add({sizeof(ScriptedPolicyMemory) + sizeof(torch::jit::Module)});
  for (const auto &path : reader.getAllRecords()) {
    const llvm::StringRef name(path);
    if (name == "data.pkl" || name == "constants.pkl" ||
        (name.starts_with("code/") && !name.ends_with(".debug_pkl"))) {
      // Reserve one graph object and its operand/slot records per serialized
      // byte for parsed code, inlined graphs, and object metadata.
      shared.add({reader.getRecordSize(path),
                  sizeof(torch::jit::Node) + sizeof(c10::IValue)});
    }
  }
  return {shared.total,
          weightDimension(qkv, 1),
          static_cast<std::uint64_t>(attention.attr("heads").toInt()),
          blocks.children().size(),
          weightDimension(child(child(attention, "ffn"), "0"), 0),
          static_cast<std::uint64_t>(qkv.attr("panel_rows").toInt()),
          weightDimension(child(embedding, "numeric"), 1) / 2,
          static_cast<std::uint64_t>(encoder.attr("block_count").toInt()),
          weightDimension(anchor, 1),
          weightDimension(anchor, 0),
          weightDimension(hardware, 0),
          weightDimension(pair, 1),
          weightDimension(pair, 0)};
}

std::optional<CorrectionInferenceMemory>
ScriptedPolicyMemory::bound(CorrectionInferenceShape shape) const noexcept {
  if (!sharedBytes || *sharedBytes > std::numeric_limits<std::size_t>::max())
    return std::nullopt;
  if (shape.anchors == 0)
    return CorrectionInferenceMemory{*sharedBytes, 0};

  const auto [nodes, arcs, anchors, domain] = shape;
  ByteBound work;
  work.add({sizeof(at::CPUGeneratorImpl)});
  const auto projection = [&](std::uint64_t rows, std::uint64_t input,
                              std::uint64_t output) {
    const auto padded = llvm::checkedAddUnsigned(rows, panelRows - 1);
    if (!padded) {
      work.total = std::nullopt;
      return;
    }
    // F.pad and GEMM inputs, panel outputs and their concatenation, plus
    // bookkeeping for panel views and the list of GEMM results.
    work.tensors(2, *padded, input);
    work.tensors(3, *padded, output);
    work.add({(*padded / panelRows), 4, tensorHeader});
  };

  // Both exports encode the same graph and run serially. Bound the encoder
  // once and include scratch from both heads. Within an encoder, charge all
  // layer outputs even though the layers' internal tensors are short-lived.
  constexpr auto columns =
      std::tuple_size_v<decltype(pnr::CorrectionNodeColumns{}.columns())>;
  work.tensors(columns + 14, nodes); // union columns, indexes, stable sort
  work.tensors(24, arcs);   // union arcs, offsets, sort, scalar features
  work.tensors(8, anchors); // anchor indexes and selected graph owners
  work.tensors(12, nodes, numericColumns); // numeric embedding transforms
  work.tensors(12, nodes, width);          // embeddings and their additions
  projection(nodes, 2 * numericColumns, width);

  for (std::uint64_t block = 0; block != attentionBlocks; ++block) {
    projection(nodes, width, 3 * width);
    projection(arcs, 2, 2 * width);
    work.tensors(16, arcs, width);  // edge embeddings, gathers, Q/K/V, messages
    work.tensors(12, arcs, heads);  // scores, indexed extrema/totals, softmax
    work.tensors(12, nodes, width); // norms, reductions and residuals
    work.tensors(6, nodes, heads);
    projection(nodes, width, width);
    projection(nodes, width, feedForwardWidth);
    work.tensors(2, nodes, feedForwardWidth); // GELU and its input
    projection(nodes, feedForwardWidth, width);
  }
  work.tensors(1, nodes, width); // final node LayerNorm output
  work.tensors(2, nodes);        // final node LayerNorm mean and rstd
  const auto pool = poolBlocks * (2 * width + 2);
  for (int pass = 0; pass != 3; ++pass) {
    work.tensors(4, nodes, width); // typed gathers and exchange updates
    work.tensors(8, 1, pool);      // pool reductions, masks and concatenation
    projection(1, pool, poolBlocks * width);
  }
  projection(1, std::tuple_size_v<decltype(pnr::CorrectionObservation::global)>,
             width);
  work.tensors(2, 1, pool + width); // context LayerNorm outputs in both heads
  work.tensors(4, 1);               // context LayerNorm means and rstds
  work.tensors(3, anchors, anchorInputWidth);
  projection(anchors, anchorInputWidth, anchorHiddenWidth);
  work.tensors(2, anchors, anchorHiddenWidth);
  projection(anchors, anchorHiddenWidth, 1);
  work.tensors(2, anchors); // logits and contingency for a contiguous copy

  work.tensors(10, domain);        // candidate column/index tensors and mask
  work.tensors(12, domain, width); // context, queries, keys, products and sums
  work.tensors(2, domain, width);  // context query gather and combined query
  work.tensors(2, domain, pairInputWidth);
  projection(1, width, width);
  projection(1, pool + width, width); // panel-padded context query
  projection(domain, width, width);
  projection(domain, width, hardwareHiddenWidth);
  work.tensors(2, domain, hardwareHiddenWidth);
  projection(domain, hardwareHiddenWidth, 1);
  projection(domain, pairInputWidth, pairHiddenWidth);
  work.tensors(2, domain, pairHiddenWidth);
  projection(domain, pairHiddenWidth, 1);
  work.tensors(3, domain); // scores, masks and a possible contiguous copy

  if (!work.total || *work.total > std::numeric_limits<std::size_t>::max())
    return std::nullopt;
  return CorrectionInferenceMemory{*sharedBytes, *work.total};
}

} // namespace loom::learned
