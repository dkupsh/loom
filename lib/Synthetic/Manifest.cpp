#include "Synthetic/Generation.h"

#include "Manifest.h"
#include "Profile.h"

#include "Common/ArtifactText.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

#include <set>
#include <tuple>

namespace loom::synthetic {
namespace {

using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;

Object serializeAttempt(llvm::StringRef name, std::size_t ordinal,
                        const WorkloadAttempt &attempt) {
  Object files;
  auto directory =
      "workloads/" + name.str() + "/attempt-" + std::to_string(ordinal);
  for (const auto &[file, digest] : attempt.files)
    files[file] =
        Object{{"path", directory + "/" + file}, {"sha256", hexDigest(digest)}};
  Object result{{"realized_parameters", serializeTree(attempt.realized)},
                {"files", std::move(files)},
                {"emission", Array(attempt.emission)}};
  if (attempt.rejection)
    result["reason"] = toString(*attempt.rejection);
  if (!attempt.diagnostic.empty())
    result["diagnostic"] = attempt.diagnostic;
  if (attempt.observedSize)
    result["observed_size"] = *attempt.observedSize;
  return result;
}

Object serializeRecord(const WorkloadRecord &record) {
  Array attempts;
  for (auto [ordinal, attempt] : llvm::enumerate(record.attempts))
    attempts.push_back(serializeAttempt(record.name, ordinal, attempt));
  Object outcome{{"attempts", std::move(attempts)}};
  const auto &last = record.attempts.back();
  if (const auto &admitted = record.admitted) {
    outcome["kind"] = "Admitted";
    outcome["realized_parameters"] = serializeTree(last.realized);
    outcome["source_digest"] = hexDigest(last.files.at("workload.c"));
    outcome["oracle_digest"] = hexDigest(last.files.at("expected.txt"));
    for (auto &entry : serializeSignatures(admitted->signatures))
      outcome[entry.first] = std::move(entry.second);
    Array witnesses;
    for (auto [ordinal, witness] : llvm::enumerate(admitted->witnesses)) {
      Array actors;
      for (const auto &actor : witness.actors)
        actors.push_back(actor.entity.value());
      witnesses.push_back(
          Object{{"instance", ordinal}, {"actors", std::move(actors)}});
    }
    outcome["witnesses"] = std::move(witnesses);
  } else {
    outcome["kind"] = "Rejected";
    outcome["reason"] = toString(*record.rejection);
    if (record.duplicateTopology)
      outcome["opcode_free_topology_signature"] =
          hexDigest(*record.duplicateTopology);
  }
  return Object{{"name", record.name},
                {"identity", serializeIdentity(record.request)},
                {"lineage", serializeLineage(record.request)},
                {"outcome", std::move(outcome)}};
}

llvm::Error malformed(StringRef field) {
  return llvm::createStringError(std::errc::invalid_argument,
                                 "invalid synthetic manifest %s",
                                 field.str().c_str());
}

std::optional<std::uint64_t> unsignedField(const Object &object,
                                           StringRef key) {
  const auto *value = object.get(key);
  return value ? value->getAsUINT64() : std::nullopt;
}

llvm::Expected<Digest> decodeDigest(std::optional<StringRef> spelling) {
  std::string bytes;
  if (!spelling || spelling->size() != Digest{}.size() * 2 ||
      !llvm::tryGetFromHex(*spelling, bytes))
    return malformed("SHA-256 digest");
  Digest digest;
  llvm::copy(bytes, digest.begin());
  return digest;
}

llvm::Expected<std::optional<SyntheticRejection>>
decodeReason(const Object &object) {
  if (!object.get("reason"))
    return std::nullopt;
  using R = SyntheticRejection;
  auto reason = object.getString("reason");
  for (auto candidate :
       {R::CompileFailed, R::HostRunFailed, R::ShapeNotPreserved,
        R::SizeOutOfRange, R::DuplicateTopology, R::ValidationBudgetExceeded})
    if (reason == toString(candidate))
      return candidate;
  return malformed("rejection reason");
}

llvm::Expected<WorkloadAttempt>
decodeAttempt(const Value &value, const WorkloadRequest &requested) {
  const auto *object = value.getAsObject();
  if (!object)
    return malformed("attempt");
  const auto *tree = object->get("realized_parameters");
  const auto *files = object->getObject("files");
  const auto *emission = object->getArray("emission");
  if (!tree || !files || !emission)
    return malformed("attempt fields");
  auto realized = parseRequest(Object{{"tree", *tree},
                                      {"target_size", requested.targetSize},
                                      {"seed", requested.seed}});
  if (!realized)
    return realized.takeError();
  auto rejection = decodeReason(*object);
  if (!rejection)
    return rejection.takeError();
  WorkloadAttempt result{std::move(realized->tree),
                         {},
                         *emission,
                         *rejection,
                         object->getString("diagnostic").value_or("").str(),
                         unsignedField(*object, "observed_size")};
  for (const auto &file : *files) {
    const auto *entry = file.second.getAsObject();
    if (!entry)
      return malformed("attempt file");
    auto digest = decodeDigest(entry->getString("sha256"));
    if (!digest)
      return digest.takeError();
    result.files.emplace(file.first.str(), *digest);
  }
  return result;
}

llvm::Expected<AdmittedWorkload> decodeAdmitted(const Object &object) {
  auto root = object.getString("dataflow_signature");
  auto size = unsignedField(object, "size");
  const auto *graphs = object.getArray("graph_topology_signatures");
  const auto *witnesses = object.getArray("witnesses");
  if (!root || !size || !graphs || !witnesses)
    return malformed("admitted fields");
  auto identity = parseArtifactIdentityHex(*root);
  if (!identity)
    return identity.takeError();
  auto topology =
      decodeDigest(object.getString("opcode_free_topology_signature"));
  if (!topology)
    return topology.takeError();
  AdmittedWorkload result{{*identity, *topology, {}, *size}, {}};
  for (const auto &row : *graphs) {
    const auto *entry = row.getAsObject();
    auto id = entry ? unsignedField(*entry, "graph") : std::nullopt;
    if (!id)
      return malformed("graph signature row");
    auto digest = decodeDigest(entry->getString("signature"));
    if (!digest)
      return digest.takeError();
    result.signatures.graphs.push_back({dataflow::GraphId(*id), *digest});
  }
  for (const auto &row : *witnesses) {
    const auto *entry = row.getAsObject();
    const auto *actors = entry ? entry->getArray("actors") : nullptr;
    if (!actors)
      return malformed("witness row");
    ShapeWitness witness;
    for (const auto &actor : *actors) {
      auto id = actor.getAsUINT64();
      if (!id)
        return malformed("witness actor");
      witness.actors.push_back({*identity, dataflow::ActorId(*id)});
    }
    result.witnesses.push_back(std::move(witness));
  }
  return result;
}

llvm::Expected<WorkloadRecord> decodeRecord(const Value &value) {
  const auto *object = value.getAsObject();
  if (!object)
    return malformed("workload row");
  auto name = object->getString("name");
  const auto *identity = object->get("identity");
  const auto *outcome = object->getObject("outcome");
  const auto *attempts = outcome ? outcome->getArray("attempts") : nullptr;
  auto kind = outcome ? outcome->getString("kind") : std::nullopt;
  if (!name || !identity || !attempts || attempts->empty() ||
      attempts->size() > 5 || (kind != "Admitted" && kind != "Rejected"))
    return malformed("workload fields");
  auto request = parseRequest(*identity);
  if (!request)
    return request.takeError();
  auto rejection = decodeReason(*outcome);
  if (!rejection)
    return rejection.takeError();
  if (bool(*rejection) != (kind == "Rejected"))
    return malformed("outcome discriminator");
  WorkloadRecord result{name->str(), std::move(*request), {},
                        {},          *rejection,          {}};
  for (const auto &value : *attempts) {
    auto attempt = decodeAttempt(value, result.request);
    if (!attempt)
      return attempt.takeError();
    result.attempts.push_back(std::move(*attempt));
  }
  if (kind == "Admitted") {
    auto admitted = decodeAdmitted(*outcome);
    if (!admitted)
      return admitted.takeError();
    result.admitted.emplace(std::move(*admitted));
  }
  if (result.rejection == SyntheticRejection::DuplicateTopology) {
    auto digest =
        decodeDigest(outcome->getString("opcode_free_topology_signature"));
    if (!digest)
      return digest.takeError();
    result.duplicateTopology = *digest;
  }
  if (auto error = detail::validateRecord(result))
    return error;
  return result;
}

} // namespace

llvm::StringRef toString(SyntheticRejection rejection) {
  switch (rejection) {
  case SyntheticRejection::CompileFailed:
    return "CompileFailed";
  case SyntheticRejection::HostRunFailed:
    return "HostRunFailed";
  case SyntheticRejection::ShapeNotPreserved:
    return "ShapeNotPreserved";
  case SyntheticRejection::SizeOutOfRange:
    return "SizeOutOfRange";
  case SyntheticRejection::DuplicateTopology:
    return "DuplicateTopology";
  case SyntheticRejection::ValidationBudgetExceeded:
    return "ValidationBudgetExceeded";
  }
  llvm_unreachable("closed synthetic rejection");
}

Object serializeSignatures(const WorkloadSignatures &signatures) {
  Array graphs;
  for (const auto &graph : signatures.graphs)
    graphs.push_back(Object{{"graph", graph.graph.value()},
                            {"signature", hexDigest(graph.topology)}});
  return Object{
      {"dataflow_signature", formatArtifactIdentityHex(signatures.semantic)},
      {"opcode_free_topology_signature", hexDigest(signatures.topology)},
      {"graph_topology_signatures", std::move(graphs)},
      {"size", signatures.size}};
}

std::string SyntheticWorkloadManifest::canonicalBytes() const {
  Array rows;
  for (const WorkloadRecord &record : workloads)
    rows.push_back(serializeRecord(record));
  return canonicalJson(Object{{"generator_version", generatorVersion},
                              {"frontend", detail::frontendProfile()},
                              {"oracle_profile", detail::oracleProfile()},
                              {"workloads", std::move(rows)}});
}
Digest SyntheticWorkloadManifest::digest() const {
  llvm::SHA256 hash;
  hash.update(canonicalBytes());
  return hash.final();
}

llvm::Expected<SyntheticWorkloadManifest>
parseSyntheticWorkloadManifest(StringRef bytes) {
  auto parsed = llvm::json::parse(bytes);
  if (!parsed)
    return parsed.takeError();
  const auto *object = parsed->getAsObject();
  const auto *rows = object ? object->getArray("workloads") : nullptr;
  if (!rows || rows->empty() ||
      object->getString("generator_version") != generatorVersion)
    return malformed("workload array or generator version");
  const auto *frontend = object->get("frontend");
  const auto *oracle = object->get("oracle_profile");
  if (!frontend || !oracle || *frontend != Value(detail::frontendProfile()) ||
      *oracle != Value(detail::oracleProfile()))
    return malformed("profile");
  SyntheticWorkloadManifest result;
  using Key = std::tuple<std::string, std::uint64_t, std::uint64_t>;
  std::optional<Key> previous;
  std::set<Digest> topologies;
  for (const auto &row : *rows) {
    auto decoded = decodeRecord(row);
    if (!decoded)
      return decoded.takeError();
    const auto &request = decoded->request;
    Key key{canonicalJson(serializeTree(request.tree)), request.targetSize,
            request.seed};
    if (previous && key <= *previous)
      return malformed("workload identity order");
    previous = std::move(key);
    if (decoded->admitted &&
        !topologies.insert(decoded->admitted->signatures.topology).second)
      return malformed("duplicate admitted topology");
    if (decoded->duplicateTopology &&
        !topologies.count(*decoded->duplicateTopology))
      return malformed("duplicate topology without an earlier admission");
    result.workloads.push_back(std::move(*decoded));
  }
  // Re-encoding enforces all field sets, redundant digests, lineage, paths,
  // ordinals and exact JSON spelling, including duplicate-key rejection.
  if (result.canonicalBytes() != bytes)
    return malformed("canonical encoding");
  return result;
}

} // namespace loom::synthetic
