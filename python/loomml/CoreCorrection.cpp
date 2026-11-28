// loomml._core.correction: the correction environment's native boundary.

#include "PnR/CorrectionEnvironment.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <pthread.h>

#include <atomic>
#include <cstring>
#include <exception>
#include <limits>

namespace nb = nanobind;

namespace loomml {
namespace {

using namespace loom;
using namespace loom::pnr;
using Failure = CorrectionEnvironmentFailure;
using Owner = InternalSpatialPnrGenerationReason;

//===----------------------------------------------------------------------===//
// Typed failures
//===----------------------------------------------------------------------===//

/// The boundary's failure discriminants. Root rejections are ordinary
/// construction outcomes; any other operation that meets one was handed a
/// root it may not use.
enum class FailureFamily : std::uint8_t {
  Precondition,
  MalformedView,
  FingerprintMismatch,
  OwnerInternal,
  RootRejection,
};

FailureFamily familyOf(Failure reason) {
  switch (reason) {
  case Failure::Precondition:
  case Failure::SplitMismatch:
  case Failure::RootMembership:
  case Failure::Distribution:
  case Failure::EpisodeIndexExhausted:
  case Failure::RootDigest:
  case Failure::MalformedRoot:
  case Failure::ProblemImport:
    return FailureFamily::Precondition;
  case Failure::MalformedView:
  case Failure::PolicyContract:
  case Failure::SlotSearch:
  case Failure::CompletionGoal:
  case Failure::MixedLevel:
  case Failure::InterleavedLevels:
  case Failure::UnweightedTemporaryViolation:
  case Failure::ViolationCode:
  case Failure::CounterpartConfig:
    return FailureFamily::MalformedView;
  case Failure::FingerprintMismatch:
  case Failure::ConfigMismatch:
    return FailureFamily::FingerprintMismatch;
  case Failure::OwnerInternal:
  case Failure::RewardCapacity:
    return FailureFamily::OwnerInternal;
  case Failure::ProblemRejected:
  case Failure::RestartOrdinal:
  case Failure::ReplayDescriptor:
  case Failure::Objective:
  case Failure::QualityAnchor:
  case Failure::AssignmentKey:
  case Failure::DuplicateAssignmentKey:
  case Failure::AssignmentIntrinsicInvalid:
  case Failure::AssignmentWorkLimit:
  case Failure::AssignmentNoop:
  case Failure::SeedProvenInfeasible:
  case Failure::SeedRejected:
  case Failure::SeedWorkLimit:
  case Failure::AnnealingFeasible:
  case Failure::UnplacedRealizations:
  case Failure::RunStartEnding:
    return FailureFamily::RootRejection;
  }
  return FailureFamily::OwnerInternal;
}

struct ExceptionTypes final {
  PyObject *base = nullptr;
  PyObject *precondition = nullptr;
  PyObject *unsupportedAction = nullptr;
  PyObject *malformedView = nullptr;
  PyObject *fingerprintMismatch = nullptr;
  PyObject *ownerInternal = nullptr;
};

/// Module-lifetime references, created once at import.
ExceptionTypes exceptions;

struct NativeFailure final {
  std::optional<Failure> reason;
  std::optional<Owner> owner;
  std::optional<SpatialCorrectionAction> unsupported;
  std::string message;
};

NativeFailure capture(llvm::Error error) {
  NativeFailure failure;
  llvm::handleAllErrors(
      std::move(error),
      [&](const CorrectionEnvironmentError &native) {
        failure.reason = native.kind();
        failure.owner = native.owner();
        failure.message = native.message();
      },
      [&](const SpatialUnsupportedCorrectionAction &native) {
        failure.unsupported = native.action();
        failure.message = native.message();
      },
      [&](const llvm::ErrorInfoBase &native) {
        failure.reason = Failure::OwnerInternal;
        failure.message = native.message();
      });
  return failure;
}

PyObject *exceptionType(const NativeFailure &failure) {
  if (failure.unsupported)
    return exceptions.unsupportedAction;
  switch (familyOf(*failure.reason)) {
  case FailureFamily::Precondition:
  case FailureFamily::RootRejection:
    return exceptions.precondition;
  case FailureFamily::MalformedView:
    return exceptions.malformedView;
  case FailureFamily::FingerprintMismatch:
    return exceptions.fingerprintMismatch;
  case FailureFamily::OwnerInternal:
    return exceptions.ownerInternal;
  }
  return exceptions.ownerInternal;
}

[[noreturn]] void raiseFailure(PyObject *type, const std::string &message,
                               std::optional<Failure> reason,
                               std::optional<Owner> owner = std::nullopt) {
  nb::object error = nb::borrow(type)(message);
  error.attr("reason") = reason ? nb::cast(*reason) : nb::none();
  error.attr("owner") = owner ? nb::cast(*owner) : nb::none();
  PyErr_SetObject(type, error.ptr());
  throw nb::python_error();
}

[[noreturn]] void raiseFailure(const NativeFailure &failure) {
  if (failure.unsupported) {
    nb::object type = nb::borrow(exceptions.unsupportedAction);
    nb::object error = type(failure.message);
    error.attr("reason") = nb::none();
    error.attr("owner") = nb::none();
    error.attr("anchor") = failure.unsupported->anchor;
    error.attr("value") = failure.unsupported->value;
    PyErr_SetObject(type.ptr(), error.ptr());
    throw nb::python_error();
  }
  raiseFailure(exceptionType(failure), failure.message, failure.reason,
               failure.owner);
}

[[noreturn]] void raisePrecondition(const std::string &message) {
  raiseFailure(exceptions.precondition, message, Failure::Precondition);
}

void check(llvm::Error error) {
  if (error)
    raiseFailure(capture(std::move(error)));
}

template <typename T> T take(llvm::Expected<T> value) {
  if (!value)
    raiseFailure(capture(value.takeError()));
  return std::move(*value);
}

/// Runs native work without the interpreter lock. Callbacks reacquire it.
template <typename Work> auto unlocked(Work &&work) {
  nb::gil_scoped_release release;
  return work();
}

/// A Python exception raised by a callback crosses native code as an error
/// and is rethrown unchanged once the native call returns.
struct PendingException final {
  std::exception_ptr exception;

  llvm::Error hold() {
    exception = std::current_exception();
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::Precondition, "a Python callback raised");
  }
  void rethrow(llvm::Error error) {
    if (!exception)
      return check(std::move(error));
    llvm::consumeError(std::move(error));
    std::rethrow_exception(std::exchange(exception, nullptr));
  }
};

/// A Python callable that native code may copy and drop without the lock.
class SharedCallable final {
public:
  explicit SharedCallable(nb::object callable)
      : callable_(std::move(callable)) {}
  ~SharedCallable() {
    nb::gil_scoped_acquire acquire;
    callable_.reset();
  }
  const nb::object &get() const { return callable_; }

private:
  nb::object callable_;
};

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

std::vector<std::uint8_t> bytesOf(const nb::bytes &value) {
  const auto *data = static_cast<const std::uint8_t *>(value.data());
  return {data, data + value.size()};
}

nb::bytes bytesOf(llvm::ArrayRef<std::uint8_t> value) {
  return nb::bytes(value.data(), value.size());
}

std::array<std::uint8_t, 32> sha256Of(const nb::bytes &value) {
  std::array<std::uint8_t, 32> digest;
  if (value.size() != digest.size())
    raisePrecondition("a digest has exactly 32 bytes");
  std::memcpy(digest.data(), value.data(), digest.size());
  return digest;
}

ComponentViewDigest viewDigestOf(const nb::bytes &value) {
  return llvm::cantFail(ComponentViewDigest::fromBytes(sha256Of(value)));
}

ArtifactIdentity artifactOf(const nb::bytes &value) {
  return llvm::cantFail(ArtifactIdentity::fromBytes(sha256Of(value)));
}

struct ConfigBytes final {
  std::vector<std::uint8_t> descriptor;
  std::vector<std::uint8_t> bytes;
  ComponentViewDigest digest;

  CorrectionConfigBytes view() const { return {descriptor, bytes, digest}; }
};

struct RootRecipe final {
  CorrectionRootRecipe value;
};

struct RootRecord final {
  CorrectionRoot value;
};

struct RootRejection final {
  Failure reason;
};

struct PreparedRoot final {
  PreparedCorrectionRootHandle handle;
};

struct Corpus final {
  std::shared_ptr<const CorrectionCorpus> handle;
};

//===----------------------------------------------------------------------===//
// Observation buffers
//===----------------------------------------------------------------------===//

template <typename T> constexpr const char *dtypeName();
template <> constexpr const char *dtypeName<std::int8_t>() { return "int8"; }
template <> constexpr const char *dtypeName<std::int16_t>() { return "int16"; }
template <> constexpr const char *dtypeName<std::int32_t>() { return "int32"; }
template <> constexpr const char *dtypeName<std::uint8_t>() { return "uint8"; }
template <> constexpr const char *dtypeName<float>() { return "float32"; }

/// A read-only view over environment-owned memory, kept alive by owner.
template <typename T>
nb::object arrayView(const T *data, std::size_t size, nb::handle owner) {
  static const T empty{};
  return nb::cast(nb::ndarray<nb::numpy, const T, nb::ndim<1>>(
      size ? data : &empty, {size}, owner));
}

const CorrectionNodeColumns &part(const CorrectionObservation &observation,
                                  const CorrectionNodeColumns *) {
  return observation.nodes;
}
const CorrectionArcColumns &part(const CorrectionObservation &observation,
                                 const CorrectionArcColumns *) {
  return observation.arcs;
}
const CorrectionDomainExclusions &part(const CorrectionObservation &observation,
                                       const CorrectionDomainExclusions *) {
  return observation.domainExclusions;
}

struct ObservationMember final {
  const char *name;
  const char *dtype;
  /// Zero for a variable-length member.
  std::size_t length;
  nb::object (*view)(const CorrectionObservation &, nb::handle);
};

template <typename> struct ColumnTraits;
template <typename Part, typename T>
struct ColumnTraits<std::vector<T> Part::*> final {
  using Owner = Part;
  using Value = T;
};

template <auto Column> ObservationMember column(const char *name) {
  using Traits = ColumnTraits<decltype(Column)>;
  using Part = typename Traits::Owner;
  return {name, dtypeName<typename Traits::Value>(), 0,
          [](const CorrectionObservation &observation, nb::handle owner) {
            const auto &values =
                part(observation, static_cast<const Part *>(nullptr)).*Column;
            return arrayView(values.data(), values.size(), owner);
          }};
}

using Nodes = CorrectionNodeColumns;
using Arcs = CorrectionArcColumns;
using Exclusions = CorrectionDomainExclusions;
using GlobalFeatures = decltype(CorrectionObservation::global);

static_assert(std::tuple_size_v<decltype(std::declval<Nodes &>().columns())> ==
                  19,
              "every node column needs an observation member");

/// The one owner of the Gymnasium observation members and their widths.
const std::array<ObservationMember, 28> observationMembers = {{
    column<&Nodes::kind>("node_kind"),
    column<&Nodes::operation>("node_operation"),
    column<&Nodes::coveredOperations>("node_covered_operations"),
    column<&Nodes::bitWidth>("node_bit_width"),
    column<&Nodes::contextCapacity>("node_context_capacity"),
    column<&Nodes::contextOccupied>("node_context_occupied"),
    column<&Nodes::overuse>("node_overuse"),
    column<&Nodes::routePressure>("node_route_pressure"),
    column<&Nodes::routeHeadroom>("node_route_headroom"),
    column<&Nodes::domainSize>("node_domain_size"),
    column<&Nodes::movable>("node_movable"),
    column<&Nodes::hardwareClass>("node_hardware_class"),
    column<&Nodes::residentDemand>("node_resident_demand"),
    column<&Nodes::bound>("node_bound"),
    column<&Nodes::fanIn>("node_fan_in"),
    column<&Nodes::fanOut>("node_fan_out"),
    column<&Nodes::sinks>("node_sinks"),
    column<&Nodes::unroutedSinks>("node_unrouted_sinks"),
    column<&Nodes::tagState>("node_tag_state"),
    column<&Arcs::source>("arc_source"),
    column<&Arcs::target>("arc_target"),
    column<&Arcs::kind>("arc_kind"),
    column<&Arcs::attribute>("arc_attribute"),
    {"global", dtypeName<GlobalFeatures::value_type>(),
     std::tuple_size_v<GlobalFeatures>,
     [](const CorrectionObservation &observation, nb::handle owner) {
       return arrayView(observation.global.data(), observation.global.size(),
                        owner);
     }},
    {"class_support", dtypeName<std::uint8_t>(), 0,
     [](const CorrectionObservation &observation, nb::handle owner) {
       return arrayView(observation.classSupport.data(),
                        observation.classSupport.size(), owner);
     }},
    column<&Exclusions::anchor>("domain_exclusion_anchor"),
    column<&Exclusions::occurrence>("domain_exclusion_occurrence"),
    column<&Exclusions::context>("domain_exclusion_context"),
}};

nb::dict observationViews(const CorrectionObservation &observation,
                          nb::handle owner) {
  nb::dict views;
  for (const auto &member : observationMembers)
    views[member.name] = member.view(observation, owner);
  return views;
}

//===----------------------------------------------------------------------===//
// Environment instance
//===----------------------------------------------------------------------===//

/// Advanced in every child process so no instance survives a fork.
std::atomic<std::uint64_t> forkGeneration{0};

/// Valid only while the training owner's draw runs.
struct RootRandomStream final {
  CorrectionRootRandomStream *stream = nullptr;

  CorrectionRootRandomStream &get() const {
    if (!stream)
      raisePrecondition("a root random stream is used outside its draw");
    return *stream;
  }
};

class Environment final {
public:
  explicit Environment(std::unique_ptr<CorrectionEnvironment> native)
      : native_(std::move(native)), thread_(PyThread_get_thread_ident()),
        generation_(forkGeneration.load()) {}

  /// Admits one call from the owning thread of the creating process.
  class Use final {
  public:
    explicit Use(Environment &environment) : environment_(environment) {
      if (environment.generation_ != forkGeneration.load())
        raisePrecondition("a correction environment is used across fork");
      if (environment.thread_ != PyThread_get_thread_ident())
        raisePrecondition(
            "a correction environment is used outside its owning thread");
      if (environment.busy_)
        raisePrecondition("a correction environment call is reentrant");
      environment.busy_ = true;
    }
    ~Use() { environment_.busy_ = false; }
    Use(const Use &) = delete;
    Use &operator=(const Use &) = delete;

  private:
    Environment &environment_;
  };

  CorrectionEnvironment &native() { return *native_; }
  PendingException &pending() { return pending_; }

private:
  std::unique_ptr<CorrectionEnvironment> native_;
  unsigned long thread_;
  std::uint64_t generation_;
  bool busy_ = false;
  PendingException pending_;
};

void installDistribution(Environment &environment,
                         const CorrectionEnvironmentIdentity &identity,
                         CorrectionSplit split,
                         const std::vector<nb::bytes> &support,
                         nb::object draw) {
  Environment::Use use(environment);
  CorrectionRootDistribution distribution{identity, split, {}, {}};
  for (const auto &digest : support)
    distribution.support.push_back(sha256Of(digest));
  auto callable = std::make_shared<SharedCallable>(std::move(draw));
  auto *pending = &environment.pending();
  distribution.draw = [callable, pending](CorrectionRootRandomStream &stream)
      -> llvm::Expected<CorrectionFileSha256> {
    nb::gil_scoped_acquire acquire;
    try {
      nb::object handle = nb::cast(RootRandomStream{&stream});
      struct Expiry final {
        RootRandomStream &random;
        ~Expiry() { random.stream = nullptr; }
      } expiry{nb::cast<RootRandomStream &>(handle)};
      nb::object selected = callable->get()(handle);
      if (!nb::isinstance<nb::bytes>(selected) ||
          nb::len(selected) != sizeof(CorrectionFileSha256))
        return llvm::make_error<CorrectionEnvironmentError>(
            Failure::Distribution, "a root draw returns a 32-byte SHA-256");
      return sha256Of(nb::borrow<nb::bytes>(selected));
    } catch (...) {
      return pending->hold();
    }
  };
  check(environment.native().installDistribution(std::move(distribution)));
}

nb::tuple reset(nb::handle self, std::optional<nb::bytes> root) {
  auto &environment = nb::cast<Environment &>(self);
  Environment::Use use(environment);
  std::optional<CorrectionFileSha256> override;
  if (root)
    override = sha256Of(*root);
  auto result = unlocked([&] { return environment.native().reset(override); });
  if (!result)
    environment.pending().rethrow(result.takeError());
  return nb::make_tuple(observationViews(*result->observation, self),
                        bytesOf(result->info.root.fileSha256));
}

nb::tuple step(nb::handle self, std::int64_t anchor, std::int64_t value) {
  auto &environment = nb::cast<Environment &>(self);
  Environment::Use use(environment);
  constexpr auto limit = std::numeric_limits<PnrIndex>::max();
  const auto representable = [](std::int64_t ordinal) {
    return ordinal >= 0 && static_cast<std::uint64_t>(ordinal) <= limit;
  };
  if (!representable(anchor) || !representable(value)) {
    nb::object type = nb::borrow(exceptions.unsupportedAction);
    nb::object error = type("an action ordinal is outside the index range");
    error.attr("reason") = nb::none();
    error.attr("owner") = nb::none();
    error.attr("anchor") = anchor;
    error.attr("value") = value;
    PyErr_SetObject(type.ptr(), error.ptr());
    throw nb::python_error();
  }
  const SpatialCorrectionAction action{static_cast<PnrIndex>(anchor),
                                       static_cast<PnrIndex>(value)};
  auto result = unlocked([&] { return environment.native().step(action); });
  if (!result)
    environment.pending().rethrow(result.takeError());
  return nb::make_tuple(observationViews(*result->observation, self),
                        result->reward, result->terminated, result->truncated,
                        std::move(result->info));
}

//===----------------------------------------------------------------------===//
// Root construction and corpus adoption
//===----------------------------------------------------------------------===//

nb::object prepareRoot(const ResolvedCorrectionEnvironmentView &view,
                       const CorrectionProblemRef &problem,
                       const RootRecipe &recipe, const ArtifactStore &store,
                       const std::optional<ConfigBytes> &counterpart) {
  std::optional<ResolvedPnrConfigView> annealing;
  if (counterpart)
    annealing = take(view.adoptCounterpart(counterpart->view()));
  auto prepared = unlocked([&] {
    return CorrectionRootCache::prepare(view, problem, recipe.value, store,
                                        annealing ? &*annealing : nullptr);
  });
  if (!prepared) {
    auto failure = capture(prepared.takeError());
    if (failure.reason &&
        familyOf(*failure.reason) == FailureFamily::RootRejection)
      return nb::cast(RootRejection{*failure.reason});
    raiseFailure(failure);
  }
  return nb::cast(PreparedRoot{std::move(*prepared)});
}

Corpus adoptCorpus(const ResolvedCorrectionEnvironmentView &view,
                   const CorrectionEnvironmentIdentity &identity,
                   const ConfigBytes &config, const ConfigBytes &counterpart,
                   CorrectionSplit split,
                   const std::vector<std::pair<nb::bytes, nb::bytes>> &files,
                   nb::object decode, const ArtifactStore &store) {
  std::vector<std::vector<std::uint8_t>> contents;
  std::vector<CorrectionAdmittedRootFile> admitted;
  contents.reserve(files.size());
  for (const auto &[digest, bytes] : files)
    contents.push_back(bytesOf(bytes));
  for (std::size_t i = 0; i != files.size(); ++i)
    admitted.push_back({sha256Of(files[i].first), contents[i]});
  PendingException pending;
  const auto decoder = [&](llvm::ArrayRef<std::uint8_t> bytes)
      -> llvm::Expected<CorrectionRoot> {
    nb::gil_scoped_acquire acquire;
    try {
      return nb::cast<const RootRecord &>(decode(bytesOf(bytes))).value;
    } catch (...) {
      return pending.hold();
    }
  };
  auto corpus = unlocked([&] {
    return CorrectionCorpus::adopt(view, identity, config.view(),
                                   counterpart.view(), split, admitted, decoder,
                                   store);
  });
  if (!corpus)
    pending.rethrow(corpus.takeError());
  return Corpus{std::move(*corpus)};
}

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

PyObject *newException(nb::module_ &module, const char *name, PyObject *base) {
  const std::string qualified =
      std::string(nb::cast<std::string>(module.attr("__name__"))) + "." + name;
  PyObject *type = PyErr_NewException(qualified.c_str(), base, nullptr);
  if (!type)
    throw nb::python_error();
  module.attr(name) = nb::borrow(type);
  return type;
}

void bindEnums(nb::module_ &module) {
  nb::enum_<CorrectionSplit>(module, "Split")
      .value("TRAIN", CorrectionSplit::Train)
      .value("VALIDATION", CorrectionSplit::Validation)
      .value("TEST", CorrectionSplit::Test);
  nb::enum_<Failure>(module, "Failure")
      .value("MALFORMED_VIEW", Failure::MalformedView)
      .value("FINGERPRINT_MISMATCH", Failure::FingerprintMismatch)
      .value("CONFIG_MISMATCH", Failure::ConfigMismatch)
      .value("POLICY_CONTRACT", Failure::PolicyContract)
      .value("SLOT_SEARCH", Failure::SlotSearch)
      .value("COMPLETION_GOAL", Failure::CompletionGoal)
      .value("MIXED_LEVEL", Failure::MixedLevel)
      .value("INTERLEAVED_LEVELS", Failure::InterleavedLevels)
      .value("UNWEIGHTED_TEMPORARY_VIOLATION",
             Failure::UnweightedTemporaryViolation)
      .value("VIOLATION_CODE", Failure::ViolationCode)
      .value("PROBLEM_IMPORT", Failure::ProblemImport)
      .value("PROBLEM_REJECTED", Failure::ProblemRejected)
      .value("COUNTERPART_CONFIG", Failure::CounterpartConfig)
      .value("RESTART_ORDINAL", Failure::RestartOrdinal)
      .value("REPLAY_DESCRIPTOR", Failure::ReplayDescriptor)
      .value("OBJECTIVE", Failure::Objective)
      .value("QUALITY_ANCHOR", Failure::QualityAnchor)
      .value("ASSIGNMENT_KEY", Failure::AssignmentKey)
      .value("DUPLICATE_ASSIGNMENT_KEY", Failure::DuplicateAssignmentKey)
      .value("ASSIGNMENT_INTRINSIC_INVALID",
             Failure::AssignmentIntrinsicInvalid)
      .value("ASSIGNMENT_WORK_LIMIT", Failure::AssignmentWorkLimit)
      .value("ASSIGNMENT_NOOP", Failure::AssignmentNoop)
      .value("SEED_PROVEN_INFEASIBLE", Failure::SeedProvenInfeasible)
      .value("SEED_REJECTED", Failure::SeedRejected)
      .value("SEED_WORK_LIMIT", Failure::SeedWorkLimit)
      .value("ANNEALING_FEASIBLE", Failure::AnnealingFeasible)
      .value("UNPLACED_REALIZATIONS", Failure::UnplacedRealizations)
      .value("RUN_START_ENDING", Failure::RunStartEnding)
      .value("MALFORMED_ROOT", Failure::MalformedRoot)
      .value("ROOT_DIGEST", Failure::RootDigest)
      .value("ROOT_MEMBERSHIP", Failure::RootMembership)
      .value("SPLIT_MISMATCH", Failure::SplitMismatch)
      .value("DISTRIBUTION", Failure::Distribution)
      .value("EPISODE_INDEX_EXHAUSTED", Failure::EpisodeIndexExhausted)
      .value("PRECONDITION", Failure::Precondition)
      .value("OWNER_INTERNAL", Failure::OwnerInternal)
      .value("REWARD_CAPACITY", Failure::RewardCapacity);
  nb::enum_<Owner>(module, "OwnerReason")
      .value("FROZEN_MODEL_CONSTRUCTION", Owner::FrozenModelConstruction)
      .value("SEED_CONSTRUCTION", Owner::SeedConstruction)
      .value("ANNEALING", Owner::Annealing)
      .value("EXACT_REPAIR", Owner::ExactRepair)
      .value("FINAL_CLOSURE", Owner::FinalClosure)
      .value("CANDIDATE_VERIFICATION", Owner::CandidateVerification)
      .value("CANDIDATE_FINALIZATION", Owner::CandidateFinalization)
      .value("ACCOUNTING_OVERFLOW", Owner::AccountingOverflow)
      .value("CORRECTION", Owner::Correction);
  nb::enum_<SpatialCorrectionProbeOutcome>(module, "ProbeOutcome")
      .value("NOT_PROBED", SpatialCorrectionProbeOutcome::NotProbed)
      .value("COMMITTED", SpatialCorrectionProbeOutcome::Committed)
      .value("INTRINSIC_INVALID",
             SpatialCorrectionProbeOutcome::IntrinsicInvalid)
      .value("WORK_LIMIT", SpatialCorrectionProbeOutcome::WorkLimit)
      .value("INTERRUPTED", SpatialCorrectionProbeOutcome::Interrupted)
      .value("INTERNAL", SpatialCorrectionProbeOutcome::Internal);
  nb::enum_<SpatialCorrectionResolution>(module, "Resolution")
      .value("MOVE", SpatialCorrectionResolution::Move)
      .value("EXCHANGE", SpatialCorrectionResolution::Exchange)
      .value("DISPLACE", SpatialCorrectionResolution::Displace)
      .value("REFUSAL", SpatialCorrectionResolution::Refusal);
  nb::enum_<dse::ObjectiveDifferenceSign>(module, "DifferenceSign")
      .value("NEGATIVE", dse::ObjectiveDifferenceSign::Negative)
      .value("ZERO", dse::ObjectiveDifferenceSign::Zero)
      .value("POSITIVE", dse::ObjectiveDifferenceSign::Positive);
  nb::enum_<SpatialCorrectionEnding>(module, "Ending")
      .value("NO_ANCHORS", SpatialCorrectionEnding::NoAnchors)
      .value("STEP_LIMIT_REACHED", SpatialCorrectionEnding::StepLimitReached)
      .value("NO_PROGRESS_LIMIT_REACHED",
             SpatialCorrectionEnding::NoProgressLimitReached)
      .value("FIRST_FEASIBLE", SpatialCorrectionEnding::FirstFeasible);
  nb::enum_<SpatialCorrectionHandoffKind>(module, "Handoff")
      .value("FEASIBLE", SpatialCorrectionHandoffKind::Feasible)
      .value("ROUTED", SpatialCorrectionHandoffKind::Routed)
      .value("COMPLETE", SpatialCorrectionHandoffKind::Complete);
  nb::enum_<CorrectionFeasibilityLabel>(module, "FeasibilityLabel")
      .value("WITNESS_KNOWN", CorrectionFeasibilityLabel::WitnessKnown)
      .value("UNKNOWN", CorrectionFeasibilityLabel::Unknown);
}

void bindValues(nb::module_ &module) {
  nb::class_<ArtifactStore>(module, "ArtifactStore")
      .def("__init__", [](ArtifactStore *self, const std::string &root) {
        new (self) ArtifactStore(root);
      });

  nb::class_<ArtifactRootReference>(module, "ArtifactRootReference")
      .def(
          "__init__",
          [](ArtifactRootReference *self, const std::string &schemaIdentity,
             std::pair<std::uint32_t, std::uint32_t> schemaVersion,
             const nb::bytes &artifact) {
            new (self) ArtifactRootReference{
                schemaIdentity,
                {schemaVersion.first, schemaVersion.second},
                artifactOf(artifact)};
          },
          nb::arg("schema_identity"), nb::arg("schema_version"),
          nb::arg("artifact"))
      .def_ro("schema_identity", &ArtifactRootReference::schemaIdentity)
      .def_prop_ro("schema_version",
                   [](const ArtifactRootReference &reference) {
                     return std::pair(reference.schemaVersion.major,
                                      reference.schemaVersion.minor);
                   })
      .def_prop_ro("artifact",
                   [](const ArtifactRootReference &reference) {
                     return bytesOf(reference.artifact.bytes());
                   })
      .def(nb::self == nb::self);

  nb::class_<CorrectionProblemRef>(module, "ProblemRef")
      .def(
          "__init__",
          [](CorrectionProblemRef *self, ArtifactRootReference dataflow,
             ArtifactRootReference techMapping, ArtifactRootReference fabric,
             ArtifactRootReference constraints,
             ArtifactRootReference physicalTimingProfile,
             const nb::bytes &physicalTimingDigest) {
            new (self) CorrectionProblemRef{std::move(dataflow),
                                            std::move(techMapping),
                                            std::move(fabric),
                                            std::move(constraints),
                                            std::move(physicalTimingProfile),
                                            viewDigestOf(physicalTimingDigest)};
          },
          nb::arg("dataflow"), nb::arg("tech_mapping"), nb::arg("fabric"),
          nb::arg("constraints"), nb::arg("physical_timing_profile"),
          nb::arg("physical_timing_digest"))
      .def(nb::self == nb::self);

  nb::class_<ConfigBytes>(module, "ConfigBytes")
      .def(
          "__init__",
          [](ConfigBytes *self, const nb::bytes &descriptor,
             const nb::bytes &bytes, const nb::bytes &digest) {
            new (self) ConfigBytes{bytesOf(descriptor), bytesOf(bytes),
                                   viewDigestOf(digest)};
          },
          nb::arg("descriptor"), nb::arg("bytes"), nb::arg("digest"));

  nb::class_<CorrectionEnvironmentIdentity>(module, "EnvironmentIdentity")
      .def(
          "__init__",
          [](CorrectionEnvironmentIdentity *self, const nb::bytes &fingerprint,
             const nb::bytes &configDigest, std::string descriptor) {
            new (self) CorrectionEnvironmentIdentity{viewDigestOf(fingerprint),
                                                     viewDigestOf(configDigest),
                                                     std::move(descriptor)};
          },
          nb::arg("fingerprint"), nb::arg("config_digest"),
          nb::arg("environment_descriptor"))
      .def_prop_ro("fingerprint",
                   [](const CorrectionEnvironmentIdentity &identity) {
                     return bytesOf(identity.fingerprint.bytes());
                   })
      .def_prop_ro("config_digest",
                   [](const CorrectionEnvironmentIdentity &identity) {
                     return bytesOf(identity.configDigest.bytes());
                   })
      .def_ro("environment_descriptor",
              &CorrectionEnvironmentIdentity::environmentDescriptor)
      .def(nb::self == nb::self);

  nb::class_<ResolvedCorrectionEnvironmentView>(module, "EnvironmentView")
      .def_static("project",
                  [](const ConfigBytes &config) {
                    return take(ResolvedCorrectionEnvironmentView::project(
                        config.view()));
                  })
      .def_static(
          "adopt",
          [](const std::string &descriptor, const nb::bytes &bytes,
             const ConfigBytes &config) {
            const auto view = bytesOf(bytes);
            return take(ResolvedCorrectionEnvironmentView::adopt(
                descriptor, view, config.view()));
          },
          nb::arg("descriptor"), nb::arg("bytes"), nb::arg("config"))
      .def_prop_ro("canonical_bytes",
                   [](const ResolvedCorrectionEnvironmentView &view) {
                     return bytesOf(view.canonicalViewBytes());
                   })
      .def_prop_ro("identity", &ResolvedCorrectionEnvironmentView::identity);

  nb::class_<RootRecipe>(module, "RootRecipe")
      .def_static("empty",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionEmpty{ordinal}};
                  })
      .def_static("restart_start",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionRestartStart{ordinal}};
                  })
      .def_static("annealing_failure",
                  [](std::uint32_t ordinal) {
                    return RootRecipe{CorrectionAnnealingFailure{ordinal}};
                  })
      .def_prop_ro("restart_ordinal", [](const RootRecipe &recipe) {
        return std::visit(
            [](const auto &value) { return value.restartOrdinal; },
            recipe.value);
      });

  nb::class_<RootRecord>(module, "RootRecord");
  nb::class_<RootRejection>(module, "RootRejection")
      .def_ro("reason", &RootRejection::reason);
  nb::class_<PreparedRoot>(module, "PreparedRoot")
      .def("record",
           [](const PreparedRoot &root, CorrectionFeasibilityLabel label) {
             return RootRecord{root.handle->record(label)};
           });
  nb::class_<Corpus>(module, "Corpus")
      .def_static("adopt", &adoptCorpus, nb::arg("view"), nb::arg("identity"),
                  nb::arg("config"), nb::arg("counterpart"), nb::arg("split"),
                  nb::arg("files"), nb::arg("decode"), nb::arg("store"))
      .def_prop_ro(
          "identity",
          [](const Corpus &corpus) { return corpus.handle->identity(); })
      .def_prop_ro("split",
                   [](const Corpus &corpus) { return corpus.handle->split(); });
  module.def("prepare_root", &prepareRoot, nb::arg("view"), nb::arg("problem"),
             nb::arg("recipe"), nb::arg("store"),
             nb::arg("counterpart") = nb::none());
}

void bindEnvironment(nb::module_ &module) {
  nb::class_<CorrectionEpisodeId>(module, "EpisodeId")
      .def(
          "__init__",
          [](CorrectionEpisodeId *self, std::uint64_t runSeed,
             std::uint64_t envRunnerIndex, std::uint64_t vectorIndex,
             std::uint64_t localEpisodeIndex) {
            new (self) CorrectionEpisodeId{runSeed, envRunnerIndex, vectorIndex,
                                           localEpisodeIndex};
          },
          nb::arg("run_seed"), nb::arg("env_runner_index"),
          nb::arg("vector_index"), nb::arg("local_episode_index"))
      .def_ro("run_seed", &CorrectionEpisodeId::runSeed)
      .def_ro("env_runner_index", &CorrectionEpisodeId::envRunnerIndex)
      .def_ro("vector_index", &CorrectionEpisodeId::vectorIndex)
      .def_ro("local_episode_index", &CorrectionEpisodeId::localEpisodeIndex)
      .def(nb::self == nb::self);

  nb::class_<CorrectionResetStatistics>(module, "ResetStatistics")
      .def_ro("restores", &CorrectionResetStatistics::restores)
      .def_ro("draws", &CorrectionResetStatistics::draws)
      .def_ro("random_words", &CorrectionResetStatistics::randomWords);

  nb::class_<CorrectionTerminalInfo>(module, "TerminalInfo")
      .def_prop_ro("objective",
                   [](const CorrectionTerminalInfo &info) {
                     const auto codes = info.objective.codes();
                     return std::vector<std::uint64_t>(codes.begin(),
                                                       codes.end());
                   })
      .def_prop_ro("violations",
                   [](const CorrectionTerminalInfo &info) {
                     return std::vector<std::uint64_t>(info.violations.begin(),
                                                       info.violations.end());
                   })
      .def_ro("quality_target", &CorrectionTerminalInfo::qualityTarget);

  nb::class_<CorrectionStepInfo>(module, "StepInfo")
      .def_ro("outcome", &CorrectionStepInfo::outcome)
      .def_ro("resolution", &CorrectionStepInfo::resolution)
      .def_ro("energy_difference_sign",
              &CorrectionStepInfo::energyDifferenceSign)
      .def_ro("ending", &CorrectionStepInfo::ending)
      .def_ro("handoff", &CorrectionStepInfo::handoff)
      .def_ro("terminal", &CorrectionStepInfo::terminal);

  nb::class_<RootRandomStream>(module, "RootRandomStream")
      .def(
          "next_u64",
          [](const RootRandomStream &random) { return random.get().nextU64(); })
      .def("next_bounded",
           [](const RootRandomStream &random, std::uint64_t upperBound) {
             return take(random.get().nextBounded(upperBound));
           });

  nb::class_<Environment>(module, "Environment")
      .def(
          "__init__",
          [](Environment *self, ResolvedCorrectionEnvironmentView view,
             const Corpus &corpus, CorrectionSplit split,
             CorrectionEpisodeId nextEpisode,
             const CorrectionEnvironmentIdentity &checkpointIdentity) {
            auto native = take(CorrectionEnvironment::create(
                std::move(view), corpus.handle, split, nextEpisode,
                checkpointIdentity));
            new (self) Environment(std::move(native));
          },
          nb::arg("view"), nb::arg("corpus"), nb::arg("split"),
          nb::arg("next_episode"), nb::arg("checkpoint_identity"))
      .def("install_distribution", &installDistribution, nb::arg("identity"),
           nb::arg("split"), nb::arg("support"), nb::arg("draw"))
      .def("reset", &reset, nb::arg("root") = nb::none())
      .def("step", &step, nb::arg("anchor"), nb::arg("value"))
      .def_prop_ro("next_episode",
                   [](Environment &environment) {
                     Environment::Use use(environment);
                     return environment.native().nextEpisode();
                   })
      .def_prop_ro("reset_statistics", [](Environment &environment) {
        Environment::Use use(environment);
        return environment.native().resetStatistics();
      });

  nb::list members;
  for (const auto &member : observationMembers)
    members.append(
        nb::make_tuple(member.name, member.dtype,
                       member.length ? nb::cast(member.length) : nb::none()));
  module.attr("OBSERVATION_MEMBERS") = nb::tuple(members);
  module.attr("ENVIRONMENT_DESCRIPTOR") = correctionEnvironmentDescriptor.str();
}

} // namespace

void bindCorrection(nb::module_ &core) {
  auto module = core.def_submodule(
      "correction", "Native correction environment, roots and corpus.");
  exceptions.base = newException(module, "CorrectionError", PyExc_Exception);
  exceptions.precondition =
      newException(module, "PreconditionError", exceptions.base);
  exceptions.unsupportedAction =
      newException(module, "UnsupportedActionError", exceptions.base);
  exceptions.malformedView =
      newException(module, "MalformedViewError", exceptions.base);
  exceptions.fingerprintMismatch =
      newException(module, "FingerprintMismatchError", exceptions.base);
  exceptions.ownerInternal =
      newException(module, "OwnerInternalError", exceptions.base);
  if (pthread_atfork(nullptr, nullptr, [] { ++forkGeneration; }))
    throw std::runtime_error("cannot register the fork handler");
  bindEnums(module);
  bindValues(module);
  bindEnvironment(module);
}

} // namespace loomml
