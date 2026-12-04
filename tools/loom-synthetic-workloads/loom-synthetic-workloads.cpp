#include "Synthetic/Generation.h"

#include "Common/ArtifactLocalReference.h"
#include "Common/ArtifactText.h"
#include "Dataflow/IR/DataflowCanonicalArtifact.h"
#include "Dataflow/IR/DataflowDialect.h"

#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

namespace {

using llvm::StringRef;
using namespace loom::synthetic;

llvm::Error invalid(const llvm::Twine &message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument), message);
}

llvm::Expected<std::string> executable(StringRef path) {
  return llvm::errorOrToExpected(llvm::sys::findProgramByName(path));
}

llvm::Error generate(llvm::ArrayRef<StringRef> args) {
  if (args.size() != 5 && args.size() != 6)
    return invalid("usage: loom-synthetic-workloads generate REQUESTS OUT "
                   "CLANG LOOM_CC WORKERS [ARTIFACT_STORE]");
  auto document = llvm::MemoryBuffer::getFile(args[0]);
  if (!document)
    return llvm::errorCodeToError(document.getError());
  auto parsed = llvm::json::parse((*document)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *array = parsed->getAsArray();
  if (!array)
    return invalid("requests must be a JSON array");
  std::vector<WorkloadRequest> requests;
  for (const auto &entry : *array) {
    auto request = parseRequest(entry);
    if (!request)
      return request.takeError();
    requests.push_back(std::move(*request));
  }
  unsigned workers;
  if (args[4].getAsInteger(10, workers) || !workers)
    return invalid("workers must be a positive integer");
  auto clang = executable(args[2]);
  if (!clang)
    return clang.takeError();
  auto driver = executable(args[3]);
  if (!driver)
    return driver.takeError();
  std::optional<loom::ArtifactStore> store;
  if (args.size() == 6)
    store.emplace(args[5]);
  auto manifest = generateWorkloads(
      requests, {*clang, *driver, args[1].str(), workers},
      store ? &*store : nullptr);
  if (!manifest)
    return manifest.takeError();
  llvm::outs() << hexDigest(manifest->digest()) << '\n';
  return llvm::Error::success();
}

llvm::Error
printSignatures(const dataflow::CanonicalDataflowArtifact &artifact) {
  auto signature = computeSignatures(artifact.view());
  if (signature.graphs.empty())
    return invalid("canonical program has no graph body");
  auto json = serializeSignatures(signature);
  json["actor_count"] = artifact.view().actors().size();
  llvm::outs() << canonicalJson(std::move(json)) << '\n';
  return llvm::Error::success();
}

llvm::Error signatures(llvm::ArrayRef<StringRef> args) {
  if (args.empty() || args.size() == 2)
    return invalid("usage: loom-synthetic-workloads signatures "
                   "CANONICAL_DATAFLOW [STORE ENCODED_ROOT...]");
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  registry.insert<dataflow::DataflowDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(args[0], &context);
  if (!module)
    return invalid("could not import Dataflow text");
  auto artifact = dataflow::finalizeCanonicalDataflow(module.get());
  if (!artifact)
    return artifact.takeError();
  if (args.size() == 1)
    return printSignatures(*artifact);

  const loom::ArtifactStore store(args[1]);
  for (StringRef encoded : args.drop_front(2)) {
    auto bytes = loom::parseArtifactLocalPayloadHex(encoded);
    if (!bytes)
      return bytes.takeError();
    auto root = loom::decodeArtifactRootReferencePrefix(*bytes);
    if (!root)
      return root.takeError();
    if (root->byteCount != bytes->size())
      return invalid("trailing bytes in an encoded Dataflow root reference");
    if (root->reference.artifact != artifact->identity())
      continue;
    auto published = dataflow::importCanonicalDataflow(root->reference, store);
    if (!published)
      return published.takeError();
    return printSignatures(*published);
  }
  return invalid("emitted Dataflow identity does not match any selected root");
}

llvm::Error signaturesReference(llvm::ArrayRef<StringRef> args) {
  if (args.size() != 2)
    return invalid(
        "usage: loom-synthetic-workloads signatures-reference STORE ROOT_JSON");
  auto reference = loom::loadArtifactRootReferenceJsonFile(args[1]);
  if (!reference)
    return reference.takeError();
  auto artifact = dataflow::importCanonicalDataflow(
      *reference, loom::ArtifactStore(args[0]));
  if (!artifact)
    return artifact.takeError();
  return printSignatures(*artifact);
}

int inventory(StringRef self, llvm::ArrayRef<StringRef> args) {
  auto python = llvm::sys::findProgramByName("python3");
  if (!python) {
    llvm::errs()
        << "cannot find python3 for the canonical corpus inventory owner\n";
    return 2;
  }
  // The generator revision versions the size measure and signatures that the
  // inventory records for every signed row.
  llvm::SmallVector<StringRef> command{*python, LOOM_SYNTHETIC_INVENTORY_SCRIPT,
                                       self, generatorVersion};
  llvm::append_range(command, args);
  return llvm::sys::ExecuteAndWait(*python, command);
}

} // namespace

int main(int argc, char **argv) {
  llvm::SmallVector<StringRef> args;
  for (int i = 1; i < argc; ++i)
    args.push_back(argv[i]);
  if (!args.empty() && args.front() == "inventory")
    return inventory(argv[0], llvm::ArrayRef<StringRef>(args).drop_front());
  auto dispatch = [&]() -> llvm::Error {
    if (args.empty())
      return invalid("usage: loom-synthetic-workloads "
                     "{generate|signatures|inventory} ...");
    auto rest = llvm::ArrayRef<StringRef>(args).drop_front();
    if (args.front() == "generate")
      return generate(rest);
    if (args.front() == "signatures")
      return signatures(rest);
    if (args.front() == "signatures-reference")
      return signaturesReference(rest);
    return invalid("unknown loom-synthetic-workloads command");
  };
  llvm::Error result = dispatch();
  if (result) {
    llvm::errs() << llvm::toString(std::move(result)) << '\n';
    return 2;
  }
  return 0;
}
