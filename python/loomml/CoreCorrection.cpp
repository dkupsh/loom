// loomml._core.correction: the correction environment's native boundary.

#include "SpatialEvaluationPublications.h"

#include "Common/ArtifactLocalReference.h"
#include "Common/BlobStore.h"
#include "Config/ResolvedConfig.h"
#include "Evaluation/ModelParameterBundle.h"
#include "Fabric/Identity/FabricRefBytes.h"
#include "LearnedPolicy/CorrectionPolicyContract.h"
#include "PnR/CorrectionEnvironment.h"
#include "PnR/SpatialCorrectionTrace.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>

namespace nb = nanobind;

namespace loomml {
void bindSpatialPnrOutcomes(nb::module_ &module);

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
  ResourceExhausted,
  ArtifactIO,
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
  case Failure::MalformedStart:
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
  case Failure::ResourceExhausted:
    return FailureFamily::ResourceExhausted;
  case Failure::ArtifactIO:
    return FailureFamily::ArtifactIO;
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
  PyObject *resourceExhausted = nullptr;
  PyObject *artifactIO = nullptr;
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
  case FailureFamily::ResourceExhausted:
    return exceptions.resourceExhausted;
  case FailureFamily::ArtifactIO:
    return exceptions.artifactIO;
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

/// Native calls running without the interpreter lock. Only these can hold
/// native locks while another thread forks.
std::atomic<std::uint64_t> nativeCallsInFlight{0};

/// Set in a child forked while native work was in flight: native locks and
/// caches it inherited may be held by threads that do not exist in it.
std::atomic<bool> forkedDuringNativeWork{false};

void afterForkInChild();

/// Runs native work without the interpreter lock. Callbacks reacquire it.
template <typename Work> auto unlocked(Work &&work) {
  if (forkedDuringNativeWork.load())
    raisePrecondition("this process forked while native correction work was "
                      "in flight, so its native state is unusable");
  struct InFlight final {
    InFlight() { ++nativeCallsInFlight; }
    ~InFlight() { --nativeCallsInFlight; }
  } inFlight;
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
  void discard() { exception = nullptr; }
  void rethrow(llvm::Error error) {
    if (!exception)
      return check(std::move(error));
    llvm::consumeError(std::move(error));
    std::rethrow_exception(std::exchange(exception, nullptr));
  }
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

  static ConfigBytes fromView(const ResolvedPnrConfigView &view) {
    return {view.schemaDescriptorBytes().vec(), view.canonicalViewBytes().vec(),
            view.digest()};
  }
};

template <typename T> T takePolicy(llvm::Expected<T> value) {
  if (!value)
    throw nb::value_error(llvm::toString(value.takeError()).c_str());
  return std::move(*value);
}

llvm::Expected<ResolvedPnrConfigView> adoptConfig(const ConfigBytes &config) {
  return adoptResolvedSpatialPnrConfigView(config.descriptor, config.bytes,
                                           config.digest);
}

ConfigBytes firstVerifiedConfig(const ConfigBytes &config) {
  return takePolicy(unlocked([&]() -> llvm::Expected<ConfigBytes> {
    auto view = adoptConfig(config);
    if (!view)
      return view.takeError();
    ResolvedConfig settings;
    settings.dse.spatialPnr = view->policy();
    settings.dse.spatialPnr.search.completionGoal =
        ResolvedPnrCompletionGoal::FirstVerifiedCandidate;
    settings.dse.objectiveCatalogs = view->selectedObjectiveCatalogs();
    auto first = projectResolvedSpatialPnrConfigView(settings);
    if (!first)
      return first.takeError();
    return ConfigBytes::fromView(*first);
  }));
}

std::optional<EvaluationClock::time_point>
spatialDeadline(EvaluationClock::time_point start, std::uint64_t timeoutMs) {
  using Milliseconds = std::chrono::milliseconds;
  const auto maximum = std::chrono::duration_cast<Milliseconds>(
                           EvaluationClock::time_point::max() - start)
                           .count();
  if (timeoutMs > static_cast<std::uint64_t>(maximum))
    return std::nullopt;
  return start + Milliseconds(timeoutMs);
}

SpatialPnrGenerationOutcome invalidSpatialTimeout() {
  return InvalidSpatialPnrGeneration{
      InvalidSpatialPnrGenerationReason::FrozenInput,
      {},
      "the Spatial timeout is unrepresentable"};
}

SpatialPnrGenerationOutcome
generateSpatialImpl(const CorrectionProblemRef &problem,
                    const ConfigBytes &config, const ArtifactStore &store,
                    const BlobStore *blobs,
                    const std::optional<ArtifactRootReference> &policyBundle,
                    const std::optional<ArtifactRootReference> &correctionTrace,
                    std::uint32_t workers,
                    std::optional<std::uint64_t> maximumCandidatePublications,
                    std::optional<EvaluationClock::time_point> deadline,
                    SpatialPnrPublicationObserver observer = {}) {
  SpatialPnrCorrectionInputs correction;
  correction.replay = correctionTrace;
  if (policyBundle) {
    if (!blobs)
      return InvalidSpatialPnrGeneration{
          InvalidSpatialPnrGenerationReason::FrozenInput,
          {},
          "a policy bundle requires a Blob Store"};
    correction.policyBundle.emplace(
        SpatialCorrectionPolicyInput{*policyBundle, std::cref(*blobs)});
  }

  using Clock = EvaluationClock;
  ExecutionControlView control;
  if (deadline) {
    control = ExecutionControlView{
        &*deadline,
        [](const void *context) {
          return Clock::now() >=
                 *static_cast<const Clock::time_point *>(context);
        },
        [](const void *context) -> std::optional<Clock::duration> {
          return std::max(Clock::duration::zero(),
                          *static_cast<const Clock::time_point *>(context) -
                              Clock::now());
        }};
  }
  return unlocked([&] {
    return generateSpatialMappingsFromRefs(
        problem, config.view(), store,
        policyBundle || correctionTrace ? &correction : nullptr, workers,
        maximumCandidatePublications, control, {}, observer);
  });
}

SpatialPnrGenerationOutcome
generateSpatial(const CorrectionProblemRef &problem, const ConfigBytes &config,
                const ArtifactStore &store, const BlobStore *blobs,
                const std::optional<ArtifactRootReference> &policyBundle,
                std::uint32_t workers,
                std::optional<std::uint64_t> maximumCandidatePublications,
                std::optional<std::uint64_t> timeoutMs,
                const std::optional<ArtifactRootReference> &correctionTrace) {
  std::optional<EvaluationClock::time_point> deadline;
  if (timeoutMs) {
    deadline = spatialDeadline(EvaluationClock::now(), *timeoutMs);
    if (!deadline)
      return invalidSpatialTimeout();
  }
  return generateSpatialImpl(problem, config, store, blobs, policyBundle,
                             correctionTrace, workers,
                             maximumCandidatePublications, deadline);
}

llvm::ArrayRef<ArtifactRootReference>
publishedMappings(const SpatialPnrGenerationOutcome &outcome) {
  if (const auto *generated = std::get_if<GeneratedSpatialMappings>(&outcome))
    return generated->candidates;
  if (const auto *interrupted =
          std::get_if<InterruptedSpatialPnrGeneration>(&outcome))
    return interrupted->candidates;
  return {};
}

nb::tuple evaluateSpatial(const CorrectionProblemRef &problem,
                          const ConfigBytes &config, const ArtifactStore &store,
                          const BlobStore *blobs,
                          const std::optional<ArtifactRootReference> &bundle,
                          std::uint32_t workers, std::uint64_t timeoutMs) {
  auto view = takePolicy(unlocked([&] { return adoptConfig(config); }));
  std::vector<SpatialEvaluationPublication> publications;
  std::mutex publicationMutex;
  const auto observe = [&](const auto &root, const auto &objective, auto time) {
    std::lock_guard lock(publicationMutex);
    publications.push_back({root, objective, time});
  };
  const auto started = EvaluationClock::now();
  const auto deadline = spatialDeadline(started, timeoutMs);
  auto outcome =
      deadline ? generateSpatialImpl(problem, config, store, blobs, bundle,
                                     std::nullopt, workers, std::nullopt,
                                     deadline, observe)
               : invalidSpatialTimeout();
  const auto wallTime = EvaluationClock::now() - started;

  const auto candidates = publishedMappings(outcome);
  std::optional<std::uint64_t> firstNs;
  nb::object best = nb::none();
  if (deadline && !candidates.empty()) {
    const auto &catalogs = view.selectedObjectiveCatalogs();
    const auto &selection = view.policy().objectiveSelection;
    auto program =
        takePolicy(MappingObjectiveProgram::get(catalogs, selection));
    const auto selected = takePolicy(selectSpatialEvaluationPublications(
        publications, candidates, program, *deadline));
    if (selected.best) {
      nb::list levels;
      for (auto level : catalogs.totalOrderings[selection.selectedTotalOrdering]
                            .weightedLevels) {
        const auto value = takePolicy(
            program.weightedLevelValue(*selected.best->objective, level));
        levels.append(nb::make_tuple(value.high, value.low));
      }
      auto codes = selected.best->objective->codes();
      best = nb::make_tuple(
          selected.best->root,
          std::vector<std::uint64_t>(codes.begin(), codes.end()), levels);
      firstNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    selected.first - started)
                    .count();
    }
  }
  return nb::make_tuple(
      std::move(outcome), std::move(best), firstNs,
      std::chrono::duration_cast<std::chrono::nanoseconds>(wallTime).count());
}

void verifySpatialTrace(const ArtifactRootReference &traceRef,
                        const CorrectionProblemRef &problem,
                        const ConfigBytes &config, const ArtifactStore &store,
                        const ArtifactRootReference &bundle,
                        const SpatialPnrGenerationOutcome &outcome) {
  auto trace = takePolicy(
      unlocked([&] { return importSpatialCorrectionTrace(traceRef, store); }));
  const SpatialCorrectionTraceRoots roots{problem.dataflow, problem.techMapping,
                                          problem.fabric, problem.constraints};
  if (!(trace.invocation.roots == roots) ||
      trace.invocation.config.digest != config.digest ||
      trace.invocation.physicalTiming.digest != problem.physicalTimingDigest ||
      trace.invocation.publicationCap || trace.policyBundle != bundle ||
      !(describeSpatialCorrectionTraceOutcome(outcome) ==
        std::optional{trace.outcome}) ||
      publishedMappings(outcome) != llvm::ArrayRef(trace.candidates))
    throw nb::value_error("Spatial correction trace does not bind this run");
}

struct RootRecipe final {
  CorrectionRootRecipe value;
};

/// The alternatives of CorrectionRootRecipe, in variant order.
enum class RecipeKind : std::uint8_t {
  Empty,
  RestartStart,
  AnnealingFailure,
  Assignment,
};
static_assert(
    std::variant_size_v<CorrectionRootRecipe> == 4 &&
    std::is_same_v<std::variant_alternative_t<
                       static_cast<std::size_t>(RecipeKind::Assignment),
                       CorrectionRootRecipe>,
                   CorrectionAssignment>);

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

CorrectionNodeColumns &part(CorrectionObservation &observation,
                            const CorrectionNodeColumns *) {
  return observation.nodes;
}
CorrectionArcColumns &part(CorrectionObservation &observation,
                           const CorrectionArcColumns *) {
  return observation.arcs;
}
CorrectionDomainExclusions &part(CorrectionObservation &observation,
                                 const CorrectionDomainExclusions *) {
  return observation.domainExclusions;
}

/// numpy.ndarray itself; only exact arrays are read, so no caller code runs.
PyObject *numpyArrayType() {
  static PyObject *type =
      nb::object(nb::module_::import_("numpy").attr("ndarray")).release().ptr();
  return type;
}

/// The native-order buffer format character of each member element type.
template <typename T> constexpr char bufferFormat();
template <> constexpr char bufferFormat<std::int8_t>() { return 'b'; }
template <> constexpr char bufferFormat<std::uint8_t>() { return 'B'; }
template <> constexpr char bufferFormat<std::int16_t>() { return 'h'; }
template <> constexpr char bufferFormat<std::int32_t>() { return 'i'; }
template <> constexpr char bufferFormat<float>() { return 'f'; }

/// Copies one exact one-dimensional numpy array of element type T through
/// its buffer, element by element from each byte address, so any byte
/// stride and alignment is read without dereferencing a misaligned pointer.
template <typename T> std::optional<std::vector<T>> arrayCopy(PyObject *item) {
  if (reinterpret_cast<PyObject *>(Py_TYPE(item)) != numpyArrayType())
    return std::nullopt;
  Py_buffer buffer;
  if (PyObject_GetBuffer(item, &buffer, PyBUF_RECORDS_RO) != 0) {
    PyErr_Clear();
    return std::nullopt;
  }
  struct Release final {
    Py_buffer &buffer;
    ~Release() { PyBuffer_Release(&buffer); }
  } release{buffer};
  const char *format = buffer.format ? buffer.format : "B";
  // Native order and size: "@", "=" or "<" on this little-endian host.
  if (*format == '@' || *format == '=' || *format == '<')
    ++format;
  if (buffer.ndim != 1 || buffer.itemsize != sizeof(T) ||
      format[0] != bufferFormat<T>() || format[1] != '\0')
    return std::nullopt;
  const auto *bytes = static_cast<const unsigned char *>(buffer.buf);
  std::vector<T> values(static_cast<std::size_t>(buffer.shape[0]));
  for (std::size_t i = 0; i != values.size(); ++i)
    std::memcpy(&values[i],
                bytes + static_cast<std::ptrdiff_t>(i) * buffer.strides[0],
                sizeof(T));
  return values;
}

struct ObservationMember final {
  const char *name;
  const char *dtype;
  /// Zero for a variable-length member.
  std::size_t length;
  nb::object (*view)(const CorrectionObservation &, nb::handle);
  /// Copies the member from a caller's array; false when it does not match.
  bool (*adopt)(PyObject *, CorrectionObservation &);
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
          },
          [](PyObject *item, CorrectionObservation &observation) {
            auto values = arrayCopy<typename Traits::Value>(item);
            if (!values)
              return false;
            part(observation, static_cast<const Part *>(nullptr)).*Column =
                std::move(*values);
            return true;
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
     },
     [](PyObject *item, CorrectionObservation &observation) {
       auto values = arrayCopy<GlobalFeatures::value_type>(item);
       if (!values || values->size() != observation.global.size())
         return false;
       llvm::copy(*values, observation.global.begin());
       return true;
     }},
    {"class_support", dtypeName<std::uint8_t>(), 0,
     [](const CorrectionObservation &observation, nb::handle owner) {
       return arrayView(observation.classSupport.data(),
                        observation.classSupport.size(), owner);
     },
     [](PyObject *item, CorrectionObservation &observation) {
       auto values = arrayCopy<std::uint8_t>(item);
       if (!values)
         return false;
       observation.classSupport = std::move(*values);
       return true;
     }},
    column<&Exclusions::anchor>("domain_exclusion_anchor"),
    column<&Exclusions::occurrence>("domain_exclusion_occurrence"),
    column<&Exclusions::context>("domain_exclusion_context"),
}};

/// Each export runs Python through numpy.asarray, so checkProcess runs
/// after every member before the next export starts.
template <typename CheckProcess>
nb::dict observationViews(const CorrectionObservation &observation,
                          nb::handle owner, CheckProcess checkProcess) {
  nb::dict views;
  for (const auto &member : observationMembers) {
    views[member.name] = member.view(observation, owner);
    checkProcess();
  }
  return views;
}

//===----------------------------------------------------------------------===//
// Environment instance
//===----------------------------------------------------------------------===//

/// Advanced in every child process so no instance survives a fork.
std::atomic<std::uint64_t> forkGeneration{0};

void afterForkInChild() {
  ++forkGeneration;
  if (nativeCallsInFlight.load())
    forkedDuringNativeWork = true;
}

/// A process-unique identity of the calling thread. Unlike interpreter thread
/// identifiers it is never reused by a later thread.
std::uint64_t currentThread() {
  static std::atomic<std::uint64_t> next{1};
  thread_local const std::uint64_t token = next++;
  return token;
}

/// The thread and process that own an instance and its draw streams.
struct Ownership final {
  std::uint64_t thread = currentThread();
  std::uint64_t generation = forkGeneration.load();

  void check(const char *subject) const {
    if (generation != forkGeneration.load())
      raisePrecondition(std::string(subject) + " is used across fork");
    if (thread != currentThread())
      raisePrecondition(std::string(subject) +
                        " is used outside its owning thread");
  }
  bool forked() const { return generation != forkGeneration.load(); }
};

/// Valid only while the training owner's draw runs, on the owning thread.
struct RootRandomStream final {
  CorrectionRootRandomStream *stream = nullptr;
  Ownership owner;

  CorrectionRootRandomStream &get() const {
    owner.check("a root random stream");
    if (!stream)
      raisePrecondition("a root random stream is used outside its draw");
    return *stream;
  }
};

class Environment final {
public:
  explicit Environment(std::unique_ptr<CorrectionEnvironment> native)
      : native_(std::move(native)) {}

  /// Admits one call from the owning thread of the creating process. The
  /// process is checked again before results leave a call, since a
  /// callback may fork while the call runs.
  class Use final {
  public:
    explicit Use(Environment &environment) : environment_(environment) {
      environment.owner_.check("a correction environment");
      if (environment.busy_)
        raisePrecondition("a correction environment call is reentrant");
      environment.busy_ = true;
    }
    ~Use() { environment_.busy_ = false; }
    Use(const Use &) = delete;
    Use &operator=(const Use &) = delete;

    template <typename T> T finish(llvm::Expected<T> result) {
      if (!result) {
        finish(result.takeError());
        llvm_unreachable("a failed call raised");
      }
      refuseForked();
      return std::move(*result);
    }
    void finish(llvm::Error error) {
      if (environment_.owner_.forked())
        llvm::consumeError(std::move(error));
      refuseForked();
      environment_.pending_.rethrow(std::move(error));
    }

    /// Converts a result for Python and hands it back. Conversion may run
    /// Python that forks, then returns or raises, so the process is checked
    /// once more either way.
    template <typename Convert> nb::object deliver(Convert &&convert) {
      nb::object result;
      try {
        result = convert();
      } catch (...) {
        refuseForked();
        throw;
      }
      refuseForked();
      return result;
    }

    void checkProcess() { refuseForked(); }

  private:
    /// A call that forked returns nothing to the child, whatever its result.
    void refuseForked() {
      if (!environment_.owner_.forked())
        return;
      environment_.pending_.discard();
      raisePrecondition("a correction environment is used across fork");
    }

  public:
  private:
    Environment &environment_;
  };

  CorrectionEnvironment &native() { return *native_; }

  /// Binds the training owner's draw. The callable stays visible to the
  /// garbage collector through this instance.
  llvm::Error installDistribution(CorrectionRootDistribution distribution,
                                  nb::object draw) {
    distribution.draw = [this](CorrectionRootRandomStream &stream)
        -> llvm::Expected<CorrectionFileSha256> { return this->draw(stream); };
    if (auto error = unlocked([&] {
          return native_->installDistribution(std::move(distribution));
        }))
      return error;
    draw_ = std::move(draw);
    return llvm::Error::success();
  }

  static int traverse(PyObject *self, visitproc visit, void *arg) {
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self))
      return 0;
    Py_VISIT(nb::inst_ptr<Environment>(self)->draw_.ptr());
    return 0;
  }
  static int clear(PyObject *self) {
    nb::inst_ptr<Environment>(self)->draw_.reset();
    return 0;
  }

private:
  llvm::Expected<CorrectionFileSha256>
  draw(CorrectionRootRandomStream &stream) {
    const auto refused = [](const char *message) {
      return llvm::make_error<CorrectionEnvironmentError>(Failure::Distribution,
                                                          message);
    };
    nb::gil_scoped_acquire acquire;
    if (!draw_.is_valid())
      return refused("the root draw was released");
    const auto forked = [] {
      return llvm::make_error<CorrectionEnvironmentError>(
          Failure::Precondition, "the process forked during a root draw");
    };
    std::optional<CorrectionFileSha256> selected;
    try {
      // Every Python object of the call, and so every finalizer it may run,
      // is released before the process is checked.
      nb::object handle = nb::cast(RootRandomStream{&stream, owner_});
      struct Expiry final {
        RootRandomStream &random;
        ~Expiry() { random.stream = nullptr; }
      } expiry{nb::cast<RootRandomStream &>(handle)};
      nb::object result = draw_(handle);
      // Exact bytes only: a subclass could run its own code here.
      if (PyBytes_CheckExact(result.ptr()) &&
          PyBytes_GET_SIZE(result.ptr()) == sizeof(CorrectionFileSha256))
        selected = sha256Of(nb::borrow<nb::bytes>(result));
    } catch (...) {
      if (owner_.forked())
        return forked();
      return pending_.hold();
    }
    if (owner_.forked())
      return forked();
    if (!selected)
      return refused("a root draw returns a 32-byte SHA-256");
    return *selected;
  }

  std::unique_ptr<CorrectionEnvironment> native_;
  Ownership owner_;
  bool busy_ = false;
  PendingException pending_;
  nb::object draw_;
};

PyType_Slot environmentSlots[] = {
    {Py_tp_traverse, reinterpret_cast<void *>(&Environment::traverse)},
    {Py_tp_clear, reinterpret_cast<void *>(&Environment::clear)},
    {0, nullptr}};

/// A digest of a plain list or tuple, read without running caller code.
std::vector<CorrectionFileSha256> digestsOf(nb::handle sequence) {
  const bool list = PyList_CheckExact(sequence.ptr());
  if (!list && !PyTuple_CheckExact(sequence.ptr()))
    raisePrecondition("root support is a list or tuple of SHA-256 digests");
  const auto size =
      list ? PyList_GET_SIZE(sequence.ptr()) : PyTuple_GET_SIZE(sequence.ptr());
  std::vector<CorrectionFileSha256> digests;
  for (Py_ssize_t i = 0; i != size; ++i) {
    PyObject *item = list ? PyList_GET_ITEM(sequence.ptr(), i)
                          : PyTuple_GET_ITEM(sequence.ptr(), i);
    if (!PyBytes_CheckExact(item) ||
        PyBytes_GET_SIZE(item) != sizeof(CorrectionFileSha256))
      raisePrecondition("root support is a list or tuple of SHA-256 digests");
    digests.push_back(sha256Of(nb::borrow<nb::bytes>(item)));
  }
  return digests;
}

void installDistribution(Environment &environment,
                         const CorrectionEnvironmentIdentity &identity,
                         CorrectionSplit split, nb::handle support,
                         nb::object draw) {
  Environment::Use use(environment);
  if (!PyCallable_Check(draw.ptr()))
    raisePrecondition("a root draw is callable");
  CorrectionRootDistribution distribution{
      identity, split, digestsOf(support), {}};
  // Replacing a draw finalizes the previous callable, which may run Python.
  use.finish(environment.installDistribution(std::move(distribution),
                                             std::move(draw)));
}

nb::object reset(nb::handle self, nb::handle root) {
  auto &environment = nb::cast<Environment &>(self);
  Environment::Use use(environment);
  std::optional<CorrectionFileSha256> override;
  if (!root.is_none()) {
    if (!PyBytes_CheckExact(root.ptr()))
      raisePrecondition("a start override is a root file SHA-256");
    override = sha256Of(nb::borrow<nb::bytes>(root));
  }
  auto result = use.finish(
      unlocked([&] { return environment.native().reset(override); }));
  return use.deliver([&] {
    return nb::make_tuple(observationViews(*result.observation, self,
                                           [&] { use.checkProcess(); }),
                          bytesOf(result.info.root.fileSha256));
  });
}

/// An action ordinal is an exact Python integer; one outside the native
/// index range is outside every support.
std::optional<PnrIndex> actionOrdinal(nb::handle ordinal) {
  // A subclass, bool included, could present another value than it holds.
  if (!PyLong_CheckExact(ordinal.ptr()))
    raisePrecondition("an action ordinal is an exact Python integer");
  int overflow = 0;
  const long long value =
      PyLong_AsLongLongAndOverflow(ordinal.ptr(), &overflow);
  if (value == -1 && PyErr_Occurred())
    throw nb::python_error();
  if (overflow || value < 0 ||
      static_cast<unsigned long long>(value) >
          std::numeric_limits<PnrIndex>::max())
    return std::nullopt;
  return static_cast<PnrIndex>(value);
}

nb::object step(nb::handle self, nb::handle anchor, nb::handle value) {
  auto &environment = nb::cast<Environment &>(self);
  Environment::Use use(environment);
  const auto anchorOrdinal = actionOrdinal(anchor);
  const auto valueOrdinal = actionOrdinal(value);
  if (!anchorOrdinal || !valueOrdinal) {
    nb::object type = nb::borrow(exceptions.unsupportedAction);
    nb::object error = type("an action ordinal is outside the index range");
    error.attr("reason") = nb::none();
    error.attr("owner") = nb::none();
    error.attr("anchor") = anchor;
    error.attr("value") = value;
    PyErr_SetObject(type.ptr(), error.ptr());
    throw nb::python_error();
  }
  const SpatialCorrectionAction action{*anchorOrdinal, *valueOrdinal};
  auto result =
      use.finish(unlocked([&] { return environment.native().step(action); }));
  return use.deliver([&] {
    return nb::make_tuple(observationViews(*result.observation, self,
                                           [&] { use.checkProcess(); }),
                          result.reward, result.terminated, result.truncated,
                          std::move(result.info));
  });
}

//===----------------------------------------------------------------------===//
// Candidate sets
//===----------------------------------------------------------------------===//

/// Copies a caller's observation, such as the copy a policy scored, through
/// the member table. Only an exact dict of exact str keys and exact numpy
/// arrays of the member widths is read, so no caller code runs.
CorrectionObservation observationCopy(nb::handle observation) {
  PyObject *members = observation.ptr();
  if (!PyDict_CheckExact(members) ||
      PyDict_Size(members) !=
          static_cast<Py_ssize_t>(observationMembers.size()))
    raisePrecondition("an observation is a dict of its members");
  Py_ssize_t position = 0;
  PyObject *key, *value;
  while (PyDict_Next(members, &position, &key, &value))
    if (!PyUnicode_CheckExact(key))
      raisePrecondition("an observation is a dict of its members");
  CorrectionObservation copy;
  for (const auto &member : observationMembers) {
    PyObject *item = PyDict_GetItemString(members, member.name);
    if (!item || !member.adopt(item, copy))
      raisePrecondition(std::string("observation member ") + member.name +
                        " is not a one-dimensional array of its width");
  }
  return copy;
}

/// Checks the structure buildCorrectionCandidateSet reads from an
/// observation that did not come from the native owner, so the builder only
/// indexes within it: consistent column lengths, enum ranges, arc endpoints,
/// class-support rows, the anchor, and exclusions that are exactly the
/// ordered subsequence of the anchor's values the builder skips, leaving as
/// many values as the anchor's domain size.
void checkCandidateInput(const CorrectionObservation &observation,
                         PnrIndex anchor) {
  const auto refuse = [](const char *message) { raisePrecondition(message); };
  const auto &nodes = observation.nodes;
  const auto count = nodes.kind.size();
  bool sameLength = count <= std::numeric_limits<std::int32_t>::max();
  std::apply(
      [&](const auto &...columns) {
        ((sameLength &= columns.size() == count), ...);
      },
      nodes.columns());
  const auto &arcs = observation.arcs;
  const auto &exclusions = observation.domainExclusions;
  if (!sameLength || arcs.source.size() != arcs.kind.size() ||
      arcs.target.size() != arcs.kind.size() ||
      arcs.attribute.size() != arcs.kind.size() ||
      exclusions.occurrence.size() != exclusions.anchor.size() ||
      exclusions.context.size() != exclusions.anchor.size())
    refuse("observation columns differ in length");

  constexpr auto lastNode =
      static_cast<std::int8_t>(CorrectionNodeKind::LogicalNet);
  constexpr auto lastOccurrence =
      static_cast<std::int8_t>(CorrectionNodeKind::OtherOccurrence);
  constexpr auto lastArc =
      static_cast<std::int8_t>(CorrectionArcKind::RoutedOver);
  std::size_t rows = 0;
  std::int32_t maxClass = -1;
  std::vector<std::int32_t> anchors;
  for (std::size_t node = 0; node != count; ++node) {
    const auto kind = nodes.kind[node];
    if (kind < 0 || kind > lastNode || nodes.hardwareClass[node] < -1)
      refuse("observation node kind or hardware class out of range");
    // Capacity and occupancy are both absent or both counts, as the owner
    // writes them, so the builder's free-context difference stays in range.
    const auto capacity = nodes.contextCapacity[node];
    const auto occupied = nodes.contextOccupied[node];
    if (!((capacity == -1 && occupied == -1) ||
          (capacity >= 0 && occupied >= 0)))
      refuse("observation context capacity or occupancy out of range");
    rows += kind <= lastOccurrence;
    maxClass = std::max(maxClass, nodes.hardwareClass[node]);
    if (nodes.movable[node] == 1)
      anchors.push_back(static_cast<std::int32_t>(node));
  }
  std::vector<std::int32_t> parent(count, -1);
  for (std::size_t arc = 0; arc != arcs.kind.size(); ++arc) {
    const auto source = arcs.source[arc];
    const auto target = arcs.target[arc];
    if (arcs.kind[arc] < 0 || arcs.kind[arc] > lastArc || source < 0 ||
        target < 0 || static_cast<std::size_t>(source) >= count ||
        static_cast<std::size_t>(target) >= count)
      refuse("observation arc kind or endpoint out of range");
    if (arcs.kind[arc] ==
        static_cast<std::int8_t>(CorrectionArcKind::ContainedIn))
      parent[source] = target;
  }
  if (anchor >= anchors.size())
    refuse("a candidate set names an anchor of the observation");
  const auto node = anchors[anchor];
  const auto hardwareClass = nodes.hardwareClass[node];
  if (hardwareClass < 0 || nodes.domainSize[node] < 0)
    refuse("the anchor has no hardware class or domain size");
  const std::size_t stride = (static_cast<std::size_t>(maxClass) + 8) / 8;
  if (observation.classSupport.size() != rows * stride)
    refuse("class support rows do not match the observation's occurrences");
  if (!std::is_sorted(exclusions.anchor.begin(), exclusions.anchor.end()))
    refuse("domain exclusions are not ordered by anchor");

  const auto [first, last] =
      std::equal_range(exclusions.anchor.begin(), exclusions.anchor.end(),
                       static_cast<std::int32_t>(anchor));
  auto skip = static_cast<std::size_t>(first - exclusions.anchor.begin());
  const auto skipEnd =
      static_cast<std::size_t>(last - exclusions.anchor.begin());
  std::int64_t values = 0;
  std::size_t row = 0;
  for (std::size_t occurrence = 0; occurrence != count; ++occurrence) {
    if (nodes.kind[occurrence] > lastOccurrence)
      continue;
    const auto byte =
        observation.classSupport[row++ * stride + hardwareClass / 8];
    if ((byte & (1U << (hardwareClass % 8))) == 0)
      continue;
    const auto pe = parent[occurrence];
    const std::int64_t begin = pe < 0 ? -1 : 0;
    const std::int64_t end = pe < 0 ? 0 : nodes.contextCapacity[pe];
    // The owner's width rule, for each occurrence in the anchor's domain:
    // every generated context fits the context ordinal column.
    if (end >
        std::int64_t(std::numeric_limits<CorrectionContextOrdinal>::max()) + 1)
      refuse("a PE's contexts exceed the context ordinal width");
    values += std::max<std::int64_t>(end - begin, 0);
    // The builder skips each exclusion as its value comes up, in context
    // order, so only an ascending run inside this occurrence matches.
    for (std::int64_t previous = begin - 1;
         skip != skipEnd &&
         exclusions.occurrence[skip] == static_cast<std::int32_t>(occurrence) &&
         exclusions.context[skip] > previous &&
         exclusions.context[skip] >= begin && exclusions.context[skip] < end;
         ++skip, --values)
      previous = exclusions.context[skip];
  }
  if (skip != skipEnd || values != nodes.domainSize[node])
    refuse("domain exclusions and domain size disagree with class support");
}

/// The native candidate set of one anchor of an observation copy, as arrays
/// the caller owns.
nb::object candidateSet(nb::handle observation, nb::handle anchor) {
  auto copy = observationCopy(observation);
  const auto ordinal = actionOrdinal(anchor);
  if (!ordinal)
    raisePrecondition("a candidate set names an anchor of the observation");
  checkCandidateInput(copy, *ordinal);
  auto *set = new CorrectionCandidateSet(unlocked([&] {
    return buildCorrectionCandidateSet(copy,
                                       static_cast<std::int32_t>(*ordinal));
  }));
  nb::capsule owner(set, [](void *pointer) noexcept {
    delete static_cast<CorrectionCandidateSet *>(pointer);
  });
  const auto rows = set->occurrence.size();
  constexpr auto width = std::tuple_size_v<
      std::decay_t<decltype(CorrectionCandidateSet::features)>::value_type>;
  static const float noFeatures = 0;
  nb::dict candidates;
  candidates["occurrence"] = arrayView(set->occurrence.data(), rows, owner);
  candidates["context"] = arrayView(set->context.data(), rows, owner);
  candidates["context_state"] =
      arrayView(set->contextState.data(), rows, owner);
  candidates["supported"] = arrayView(set->supported.get(), rows, owner);
  candidates["features"] =
      nb::cast(nb::ndarray<nb::numpy, const float, nb::ndim<2>>(
          rows ? set->features.front().data() : &noFeatures, {rows, width},
          owner));
  return candidates;
}

struct AdoptedPolicy final {
  evaluation::OwnerValue parameters;
};

struct PolicySampler final {
  explicit PolicySampler(std::uint64_t seed)
      : stream(unlocked(
            [&] { return learned::createCorrectionSamplingStream(seed); })) {
    if (!stream)
      throw nb::value_error("correction policy sampling is unavailable");
  }

  std::shared_ptr<learned::CorrectionSamplingStream> stream;
  std::mutex mutex;
};

nb::object samplePolicyAction(Environment &environment,
                              const AdoptedPolicy &adopted,
                              PolicySampler &sampler) {
  Environment::Use use(environment);
  const auto *observation = environment.native().activeObservation();
  if (!observation)
    raisePrecondition("policy sampling requires an active correction episode");
  const auto anchors = std::count(observation->nodes.movable.begin(),
                                  observation->nodes.movable.end(), 1);
  const auto *policy =
      adopted.parameters.getIf<learned::AdoptedCorrectionPolicy>();
  const auto action = unlocked([&] {
    std::lock_guard lock(sampler.mutex);
    return learned::sampleCorrectionAction(policy->scorer(), *sampler.stream,
                                           *observation, anchors,
                                           buildCorrectionCandidateSet);
  });
  return use.deliver([&] {
    if (action.error != learned::CorrectionScoringError::None)
      throw nb::value_error("correction policy failed to sample an action");
    return nb::make_tuple(action.anchor, action.value);
  });
}

void bindPolicy(nb::module_ &module) {
  using namespace loom::learned;
  module.def("policy_contract_text",
             [] { return correctionPolicyContractText().str(); });
  module.def(
      "adopt_policy",
      [](nb::bytes archive) {
        const auto *data = static_cast<const std::uint8_t *>(archive.data());
        return AdoptedPolicy{takePolicy(unlocked([&] {
          return correctionPolicyContract().adopt({data, archive.size()});
        }))};
      },
      nb::arg("archive"));
  module.def(
      "load_policy_bundle",
      [](const ArtifactRootReference &root, const ArtifactStore &artifacts,
         const BlobStore &blobs) {
        auto bundle = takePolicy(unlocked([&] {
          return evaluation::importModelParameterBundle(root, artifacts, blobs);
        }));
        if (!bundle.parametersIf<AdoptedCorrectionPolicy>())
          throw nb::value_error("bundle does not contain a correction policy");
        return AdoptedPolicy{bundle.ownerParameters()};
      },
      nb::arg("root"), nb::arg("artifact_store"), nb::arg("blob_store"));
  nb::class_<PolicySampler>(module, "PolicySampler")
      .def(nb::init<std::uint64_t>(), nb::arg("seed"));
  module.def("sample_policy_action", &samplePolicyAction,
             nb::arg("environment"), nb::arg("policy"), nb::arg("sampler"));
  nb::class_<AdoptedPolicy>(module, "AdoptedPolicy")
      .def(
          "score",
          [](const AdoptedPolicy &adopted, nb::handle observation,
             nb::handle anchor) {
            auto copy = observationCopy(observation);
            const auto ordinal = actionOrdinal(anchor);
            if (!ordinal)
              raisePrecondition("policy scoring requires a correction anchor");
            checkCandidateInput(copy, *ordinal);
            const auto index = static_cast<std::int32_t>(*ordinal);
            const auto anchors = std::count(copy.nodes.movable.begin(),
                                            copy.nodes.movable.end(), 1);
            const auto &policy =
                *adopted.parameters.getIf<AdoptedCorrectionPolicy>();
            auto scores = takePolicy(unlocked([&] {
              return scoreCorrectionPolicy(
                  policy.scorer(), copy, index, anchors,
                  buildCorrectionCandidateSet(copy, index));
            }));
            auto *rows = new CorrectionPolicyLogits(std::move(scores));
            nb::capsule owner(rows, [](void *pointer) noexcept {
              delete static_cast<CorrectionPolicyLogits *>(pointer);
            });
            return nb::make_tuple(
                arrayView(rows->anchor.data(), rows->anchor.size(), owner),
                arrayView(rows->value.data(), rows->value.size(), owner));
          },
          nb::arg("observation"), nb::arg("anchor"))
      .def(
          "publish",
          [](const AdoptedPolicy &adopted, const ArtifactStore &artifacts,
             const BlobStore &blobs) {
            return takePolicy(unlocked([&] {
                     return evaluation::finalizeModelParameterBundle(
                         correctionPolicyContract().reference,
                         adopted.parameters, artifacts, blobs);
                   }))
                .reference();
          },
          nb::arg("artifact_store"), nb::arg("blob_store"));

  nb::enum_<CorrectionContextState>(module, "ContextState")
      .value("MEMORY", CorrectionContextState::Memory)
      .value("FREE", CorrectionContextState::Free)
      .value("OCCUPIED", CorrectionContextState::Occupied);
}

//===----------------------------------------------------------------------===//
// Root construction and corpus adoption
//===----------------------------------------------------------------------===//

nb::object prepareRoot(CorrectionRootCache &cache,
                       const ResolvedCorrectionEnvironmentView &view,
                       const CorrectionProblemRef &problem,
                       const RootRecipe &recipe, const ArtifactStore &store,
                       const std::optional<ConfigBytes> &counterpart) {
  std::optional<ResolvedPnrConfigView> annealing;
  if (counterpart)
    annealing = take(
        unlocked([&] { return view.adoptCounterpart(counterpart->view()); }));
  auto prepared = unlocked([&] {
    return cache.prepare(view, problem, recipe.value, store,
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

nb::object checkProblem(CorrectionRootCache &cache,
                        const ResolvedCorrectionEnvironmentView &view,
                        const CorrectionProblemRef &problem,
                        const ArtifactStore &store) {
  auto admission = take(
      unlocked([&] { return cache.prepareProblem(view, problem, store); }));
  const auto *rejected = std::get_if<SpatialPnrGenerationOutcome>(&admission);
  if (!rejected)
    return nb::none();
  return std::visit(
      [](const auto &failure) -> nb::object {
        using Outcome = std::decay_t<decltype(failure)>;
        if constexpr (std::is_same_v<Outcome, ProvenInfeasibleSpatialMapping>)
          return nb::cast(failure.proofKind);
        else if constexpr (std::is_same_v<Outcome, GeneratedSpatialMappings> ||
                           std::is_same_v<Outcome,
                                          InterruptedSpatialPnrGeneration>)
          llvm_unreachable("unexpected uncontrolled pre-restart outcome");
        else
          return nb::cast(failure.reason);
      },
      *rejected);
}

template <typename Ref> Ref decodeAssignmentRef(const nb::bytes &value) {
  auto decoded = loom::fabric::decodeFabricRef<Ref>(bytesOf(value));
  if (!decoded) {
    llvm::consumeError(decoded.takeError());
    raisePrecondition("invalid canonical Fabric reference in assignment");
  }
  return std::move(*decoded);
}

/// One admitted root file as Python supplies it, with its persisted start
/// when the admission restores starts.
struct RootFileInput final {
  CorrectionFileSha256 digest;
  std::vector<std::uint8_t> bytes;
  std::vector<std::uint8_t> start;
};

Corpus admitCorpus(decltype(&CorrectionCorpus::adopt) admission,
                   const ResolvedCorrectionEnvironmentView &view,
                   const CorrectionEnvironmentIdentity &identity,
                   const ConfigBytes &config, const ConfigBytes &counterpart,
                   CorrectionSplit split,
                   const std::vector<RootFileInput> &files, nb::object decode,
                   const ArtifactStore &store,
                   const std::pair<std::string, std::string> &replay) {
  std::vector<CorrectionAdmittedRootFile> admitted;
  for (const auto &file : files)
    admitted.push_back({file.digest, file.bytes, file.start});
  if (!files.empty() && !PyCallable_Check(decode.ptr()))
    raisePrecondition("a root decoder is callable");
  PendingException pending;
  // A decoder that forks leaves the child inside this in-flight adoption, so
  // the child stops before any native work that may wait on inherited locks.
  const auto forkedDuringDecode = [] {
    return llvm::make_error<CorrectionEnvironmentError>(
        Failure::Precondition, "the process forked during root decoding");
  };
  const auto decoder = [&](llvm::ArrayRef<std::uint8_t> bytes)
      -> llvm::Expected<CorrectionRoot> {
    nb::gil_scoped_acquire acquire;
    std::optional<CorrectionRoot> root;
    try {
      // Every Python object of the call, and so every finalizer it may run,
      // is released before the process is checked.
      nb::object decoded = decode(bytesOf(bytes));
      // Checked before conversion, which can itself run Python.
      if (forkedDuringNativeWork.load())
        return forkedDuringDecode();
      const RootRecord *record = nullptr;
      if (nb::try_cast(decoded, record) && record)
        root = record->value;
    } catch (...) {
      if (forkedDuringNativeWork.load())
        return forkedDuringDecode();
      return pending.hold();
    }
    if (forkedDuringNativeWork.load())
      return forkedDuringDecode();
    if (!root)
      return llvm::make_error<CorrectionEnvironmentError>(
          Failure::MalformedRoot, "a root decoder returns a RootRecord");
    return std::move(*root);
  };
  auto corpus = unlocked([&] {
    return admission(view, identity, config.view(), counterpart.view(), split,
                     {replay.first, replay.second}, admitted, decoder, store);
  });
  if (forkedDuringNativeWork.load()) {
    if (!corpus)
      llvm::consumeError(corpus.takeError());
    pending.discard();
    raisePrecondition("the process forked during corpus adoption");
  }
  if (!corpus)
    pending.rethrow(corpus.takeError());
  return Corpus{std::move(*corpus)};
}

Corpus replayCorpus(const ResolvedCorrectionEnvironmentView &view,
                    const CorrectionEnvironmentIdentity &identity,
                    const ConfigBytes &config, const ConfigBytes &counterpart,
                    CorrectionSplit split,
                    const std::vector<std::pair<nb::bytes, nb::bytes>> &files,
                    nb::object decode, const ArtifactStore &store,
                    const std::pair<std::string, std::string> &replay) {
  std::vector<RootFileInput> inputs;
  for (const auto &[digest, bytes] : files)
    inputs.push_back({sha256Of(digest), bytesOf(bytes), {}});
  return admitCorpus(&CorrectionCorpus::replay, view, identity, config,
                     counterpart, split, inputs, std::move(decode), store,
                     replay);
}

Corpus adoptCorpus(
    const ResolvedCorrectionEnvironmentView &view,
    const CorrectionEnvironmentIdentity &identity, const ConfigBytes &config,
    const ConfigBytes &counterpart, CorrectionSplit split,
    const std::vector<std::tuple<nb::bytes, nb::bytes, nb::bytes>> &files,
    nb::object decode, const ArtifactStore &store,
    const std::pair<std::string, std::string> &replay) {
  std::vector<RootFileInput> inputs;
  for (const auto &[digest, bytes, start] : files)
    inputs.push_back({sha256Of(digest), bytesOf(bytes), bytesOf(start)});
  return admitCorpus(&CorrectionCorpus::adopt, view, identity, config,
                     counterpart, split, inputs, std::move(decode), store,
                     replay);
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
      .value("MALFORMED_START", Failure::MalformedStart)
      .value("ROOT_DIGEST", Failure::RootDigest)
      .value("ROOT_MEMBERSHIP", Failure::RootMembership)
      .value("SPLIT_MISMATCH", Failure::SplitMismatch)
      .value("DISTRIBUTION", Failure::Distribution)
      .value("EPISODE_INDEX_EXHAUSTED", Failure::EpisodeIndexExhausted)
      .value("PRECONDITION", Failure::Precondition)
      .value("OWNER_INTERNAL", Failure::OwnerInternal)
      .value("REWARD_CAPACITY", Failure::RewardCapacity)
      .value("RESOURCE_EXHAUSTED", Failure::ResourceExhausted)
      .value("ARTIFACT_IO", Failure::ArtifactIO);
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
  nb::enum_<RecipeKind>(module, "RecipeKind")
      .value("EMPTY", RecipeKind::Empty)
      .value("RESTART_START", RecipeKind::RestartStart)
      .value("ANNEALING_FAILURE", RecipeKind::AnnealingFailure)
      .value("ASSIGNMENT", RecipeKind::Assignment);
  nb::enum_<CorrectionFeasibilityLabel>(module, "FeasibilityLabel")
      .value("WITNESS_KNOWN", CorrectionFeasibilityLabel::WitnessKnown)
      .value("UNKNOWN", CorrectionFeasibilityLabel::Unknown);
  using Proof = SpatialPnrInfeasibilityProofKind;
  nb::enum_<Proof>(module, "InfeasibilityProof")
      .value("FrozenDerivedContext", Proof::FrozenDerivedContext)
      .value("FrozenActiveProblem", Proof::FrozenActiveProblem)
      .value("InitializerRelation", Proof::InitializerRelation)
      .value("GraphBoundaryEndpointHall", Proof::GraphBoundaryEndpointHall);
  using Unsupported = UnsupportedSpatialPnrGenerationReason;
  nb::enum_<Unsupported>(module, "UnsupportedProblem")
      .value("RoutingNegotiation", Unsupported::RoutingNegotiation)
      .value("ExactRepairCapability", Unsupported::ExactRepairCapability)
      .value("SlotSearchCapability", Unsupported::SlotSearchCapability)
      .value("OutOfCatalog", Unsupported::OutOfCatalog)
      .value("ObservationUnrepresentable",
             Unsupported::ObservationUnrepresentable);
  using Incomplete = IncompleteSpatialPnrGenerationReason;
  nb::enum_<Incomplete>(module, "IncompleteProblem")
      .value("ProofNotEstablished", Incomplete::ProofNotEstablished)
      .value("NoPreparedSeed", Incomplete::NoPreparedSeed)
      .value("SemanticLimitReached", Incomplete::SemanticLimitReached);
  using Invalid = InvalidSpatialPnrGenerationReason;
  nb::enum_<Invalid>(module, "InvalidProblem")
      .value("FrozenInput", Invalid::FrozenInput)
      .value("CorrectionTraceMismatch", Invalid::CorrectionTraceMismatch);
  nb::enum_<PnrWorkUnit> work(module, "WorkUnit");
  for (const auto &[unit, spelling] : pnrWorkUnitDescriptors())
    work.value(spelling.data(), unit);
}

void bindValues(nb::module_ &module) {
  nb::class_<ArtifactStore>(module, "ArtifactStore")
      .def("__init__", [](ArtifactStore *self, const std::string &root) {
        new (self) ArtifactStore(root);
      })
      .def("require_model_parameter_bundle_root",
           [](const ArtifactStore &store, const ArtifactRootReference &ref) {
             auto bundle = evaluation::importModelParameterBundleRoot(ref, store);
             if (!bundle)
               throw nb::value_error(llvm::toString(bundle.takeError()).c_str());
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
      .def_ro("dataflow", &CorrectionProblemRef::dataflow)
      .def_ro("tech_mapping", &CorrectionProblemRef::techMapping)
      .def_ro("fabric", &CorrectionProblemRef::fabric)
      .def_ro("constraints", &CorrectionProblemRef::constraints)
      .def_ro("physical_timing_profile",
              &CorrectionProblemRef::physicalTimingProfile)
      .def_prop_ro("physical_timing_digest",
                   [](const CorrectionProblemRef &problem) {
                     return bytesOf(problem.physicalTimingDigest.bytes());
                   })
      .def(nb::self == nb::self);

  nb::class_<ConfigBytes>(module, "ConfigBytes")
      .def(
          "__init__",
          [](ConfigBytes *self, const nb::bytes &descriptor,
             const nb::bytes &bytes, const nb::bytes &digest) {
            new (self) ConfigBytes{bytesOf(descriptor), bytesOf(bytes),
                                   viewDigestOf(digest)};
          },
          nb::arg("descriptor"), nb::arg("bytes"), nb::arg("digest"))
      .def_static("from_profile",
                  [](const std::string &profile) {
                    return take(unlocked([&]() -> llvm::Expected<ConfigBytes> {
                      auto config = resolveConfigProfile(profile);
                      if (!config)
                        return config.takeError();
                      auto view = projectResolvedSpatialPnrConfigView(*config);
                      if (!view)
                        return view.takeError();
                      return ConfigBytes::fromView(*view);
                    }));
                  })
      .def("first_verified_candidate", &firstVerifiedConfig)
      .def_prop_ro(
          "descriptor",
          [](const ConfigBytes &config) { return bytesOf(config.descriptor); })
      .def_prop_ro(
          "canonical_bytes",
          [](const ConfigBytes &config) { return bytesOf(config.bytes); })
      .def_prop_ro("digest", [](const ConfigBytes &config) {
        return bytesOf(config.digest.bytes());
      });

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
                    return take(unlocked([&] {
                      return ResolvedCorrectionEnvironmentView::project(
                          config.view());
                    }));
                  })
      .def_static(
          "adopt",
          [](const std::string &descriptor, const nb::bytes &bytes,
             const ConfigBytes &config) {
            const auto view = bytesOf(bytes);
            return take(unlocked([&] {
              return ResolvedCorrectionEnvironmentView::adopt(descriptor, view,
                                                              config.view());
            }));
          },
          nb::arg("descriptor"), nb::arg("bytes"), nb::arg("config"))
      .def_prop_ro("canonical_bytes",
                   [](const ResolvedCorrectionEnvironmentView &view) {
                     return bytesOf(view.canonicalViewBytes());
                   })
      .def_prop_ro("identity", &ResolvedCorrectionEnvironmentView::identity)
      .def_prop_ro(
          "restart_count",
          [](const ResolvedCorrectionEnvironmentView &view) {
            return view.config().policy().search.initializer.seedAttemptCount;
          })
      .def(
          "counterpart_from_preset",
          [](const ResolvedCorrectionEnvironmentView &view,
             const std::string &preset) {
            return take(unlocked([&]() -> llvm::Expected<ConfigBytes> {
              if (!isBuiltinConfigProfile(preset))
                return llvm::make_error<CorrectionEnvironmentError>(
                    Failure::CounterpartConfig,
                    "counterpart requires a builtin preset");
              auto config = resolveConfigProfile(preset);
              if (!config)
                return config.takeError();
              const auto search = config->dse.spatialPnr.search.searchMode;
              config->dse.spatialPnr = view.config().policy();
              config->dse.spatialPnr.search.searchMode = search;
              config->dse.objectiveCatalogs =
                  view.config().selectedObjectiveCatalogs();
              auto projected = projectResolvedSpatialPnrConfigView(*config);
              if (!projected)
                return projected.takeError();
              return ConfigBytes::fromView(*projected);
            }));
          },
          nb::arg("preset"))
      .def("validate_counterpart",
           [](const ResolvedCorrectionEnvironmentView &view,
              const ConfigBytes &config) {
             (void)take(unlocked([&] { return view.adoptCounterpart(config.view()); }));
           });

  using Binding = CorrectionAssignmentBinding;
  nb::class_<Binding>(module, "AssignmentBinding")
      .def_static(
          "compute",
          [](std::uint64_t entity, nb::bytes occurrence, nb::bytes context) {
            return Binding{
                loom::mapping::TechComputeRealizationRef{entity},
                CorrectionComputeValueKey{
                    decodeAssignmentRef<loom::fabric::FabricFuOccurrenceRef>(
                        occurrence),
                    decodeAssignmentRef<loom::fabric::InstructionContextRef>(
                        context)}};
          },
          nb::arg("entity"), nb::arg("occurrence"), nb::arg("context"))
      .def_static(
          "memory",
          [](std::uint64_t entity, nb::bytes occurrence) {
            return Binding{
                loom::mapping::TechMemoryRealizationRef{entity},
                decodeAssignmentRef<loom::fabric::FabricMemoryOccurrenceRef>(
                    occurrence)};
          },
          nb::arg("entity"), nb::arg("occurrence"))
      .def_prop_ro("entity",
                   [](const Binding &binding) {
                     return std::visit([](auto ref) { return ref.entity; },
                                       binding.realization);
                   })
      .def_prop_ro(
          "occurrence",
          [](const Binding &binding) {
            if (const auto *compute =
                    std::get_if<CorrectionComputeValueKey>(&binding.value))
              return bytesOf(
                  loom::fabric::canonicalFabricBytes(compute->occurrence));
            return bytesOf(loom::fabric::canonicalFabricBytes(
                std::get<loom::fabric::FabricMemoryOccurrenceRef>(
                    binding.value)));
          })
      .def_prop_ro(
          "context",
          [](const Binding &binding) -> nb::object {
            if (const auto *compute =
                    std::get_if<CorrectionComputeValueKey>(&binding.value))
              return bytesOf(
                  loom::fabric::canonicalFabricBytes(compute->context));
            return nb::none();
          })
      .def(nb::self == nb::self);
  nb::class_<CorrectionWitness>(module, "Witness")
      .def_ro("reference", &CorrectionWitness::reference)
      .def_ro("bindings", &CorrectionWitness::bindings)
      .def_ro("anchor_bindings", &CorrectionWitness::anchorBindings);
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
      .def_static(
          "assignment",
          [](std::vector<Binding> bindings, std::uint32_t ordinal) {
            return RootRecipe{
                CorrectionAssignment{std::move(bindings), ordinal}};
          },
          nb::arg("bindings"), nb::arg("restart_ordinal"))
      .def_prop_ro("bindings",
                   [](const RootRecipe &recipe) {
                     if (const auto *assignment =
                             std::get_if<CorrectionAssignment>(&recipe.value))
                       return assignment->bindings;
                     return std::vector<Binding>{};
                   })
      .def_prop_ro("restart_ordinal",
                   [](const RootRecipe &recipe) {
                     return std::visit(
                         [](const auto &value) { return value.restartOrdinal; },
                         recipe.value);
                   })
      .def_prop_ro("kind",
                   [](const RootRecipe &recipe) {
                     return static_cast<RecipeKind>(recipe.value.index());
                   })
      .def("__eq__", [](const RootRecipe &a, const RootRecipe &b) {
        return a.value == b.value;
      });

  nb::class_<CorrectionRootReplay>(module, "RootReplay")
      .def(
          "__init__",
          [](CorrectionRootReplay *self, std::string spatialConfigDescriptor,
             const nb::bytes &spatialConfigDigest, std::string freezeDescriptor,
             std::string objectiveRegistry,
             std::pair<std::uint32_t, std::uint32_t> objectiveRegistryVersion,
             ArtifactRootReference physicalTimingProfile,
             const nb::bytes &physicalTimingDigest,
             std::string correctionDescriptor) {
            new (self) CorrectionRootReplay{std::move(spatialConfigDescriptor),
                                            viewDigestOf(spatialConfigDigest),
                                            std::move(freezeDescriptor),
                                            std::move(objectiveRegistry),
                                            {objectiveRegistryVersion.first,
                                             objectiveRegistryVersion.second},
                                            std::move(physicalTimingProfile),
                                            viewDigestOf(physicalTimingDigest),
                                            std::move(correctionDescriptor)};
          },
          nb::arg("spatial_config_descriptor"),
          nb::arg("spatial_config_digest"), nb::arg("freeze_descriptor"),
          nb::arg("objective_registry"), nb::arg("objective_registry_version"),
          nb::arg("physical_timing_profile"), nb::arg("physical_timing_digest"),
          nb::arg("correction_descriptor"))
      .def_ro("spatial_config_descriptor",
              &CorrectionRootReplay::spatialConfigDescriptor)
      .def_prop_ro("spatial_config_digest",
                   [](const CorrectionRootReplay &replay) {
                     return bytesOf(replay.spatialConfigDigest.bytes());
                   })
      .def_ro("freeze_descriptor", &CorrectionRootReplay::freezeDescriptor)
      .def_ro("objective_registry", &CorrectionRootReplay::objectiveRegistry)
      .def_prop_ro("objective_registry_version",
                   [](const CorrectionRootReplay &replay) {
                     return std::pair(replay.objectiveRegistryVersion.major,
                                      replay.objectiveRegistryVersion.minor);
                   })
      .def_ro("physical_timing_profile",
              &CorrectionRootReplay::physicalTimingProfile)
      .def_prop_ro("physical_timing_digest",
                   [](const CorrectionRootReplay &replay) {
                     return bytesOf(replay.physicalTimingDigest.bytes());
                   })
      .def_ro("correction_descriptor",
              &CorrectionRootReplay::correctionDescriptor);

  // The corpus owner's codec reads and writes these fields; adoption
  // validates every decoded record against a fresh construction.
  nb::class_<RootRecord>(module, "RootRecord")
      .def(
          "__init__",
          [](RootRecord *self, CorrectionProblemRef problem,
             const RootRecipe &recipe, CorrectionRootReplay replay,
             std::vector<std::uint64_t> objectiveCodes,
             const std::vector<std::pair<std::uint64_t, std::uint64_t>>
                 &qualityAnchor,
             CorrectionFeasibilityLabel feasibility) {
            std::vector<dse::ObjectiveWideValue> anchor;
            for (const auto &[high, low] : qualityAnchor)
              anchor.push_back({high, low});
            new (self) RootRecord{{std::move(problem), recipe.value,
                                   std::move(replay), std::move(objectiveCodes),
                                   std::move(anchor), feasibility}};
          },
          nb::arg("problem"), nb::arg("recipe"), nb::arg("replay"),
          nb::arg("objective_codes"), nb::arg("quality_anchor"),
          nb::arg("feasibility"))
      .def_prop_ro(
          "problem",
          [](const RootRecord &record) { return record.value.problem; })
      .def_prop_ro("recipe",
                   [](const RootRecord &record) {
                     return RootRecipe{record.value.recipe};
                   })
      .def_prop_ro("replay",
                   [](const RootRecord &record) { return record.value.replay; })
      .def_prop_ro(
          "objective_codes",
          [](const RootRecord &record) { return record.value.objectiveCodes; })
      .def_prop_ro(
          "quality_anchor",
          [](const RootRecord &record) {
            std::vector<std::pair<std::uint64_t, std::uint64_t>> anchor;
            for (const auto &value : record.value.qualityAnchor)
              anchor.emplace_back(value.high, value.low);
            return anchor;
          })
      .def_prop_ro("feasibility", [](const RootRecord &record) {
        return record.value.feasibility;
      });
  nb::class_<RootRejection>(module, "RootRejection")
      .def_ro("reason", &RootRejection::reason);
  module.def(
      "mapping_violation_keys",
      [] {
        std::array<std::string, resolvedPnrViolationKindCount> keys;
        for (const auto &[kind, spelling] : mappingViolationDescriptors())
          keys[static_cast<std::size_t>(kind)] = spelling.str();
        return keys;
      },
      "Mapping violation keys indexed by their native ordinal.");
  nb::class_<CorrectionRootFacts>(module, "RootFacts")
      .def_ro("assignment", &CorrectionRootFacts::assignment)
      .def_ro("anchors", &CorrectionRootFacts::anchors)
      .def_ro("nets", &CorrectionRootFacts::nets)
      .def_ro("unplaced", &CorrectionRootFacts::unplaced)
      .def_ro("resident_occurrences", &CorrectionRootFacts::residentOccurrences)
      .def_ro("occupied_resident_occurrences",
              &CorrectionRootFacts::occupiedResidentOccurrences)
      .def_prop_ro("violations",
                   [](const CorrectionRootFacts &facts) {
                     nb::dict counts;
                     for (const auto &[kind, spelling] :
                          mappingViolationDescriptors())
                       counts[nb::str(spelling.data(), spelling.size())] =
                           facts.violations[static_cast<std::size_t>(kind)];
                     return counts;
                   })
      .def_ro("consumed_work", &CorrectionRootFacts::consumedWork);
  nb::class_<PreparedRoot>(module, "PreparedRoot")
      .def_prop_ro(
          "facts",
          [](const PreparedRoot &root) -> const CorrectionRootFacts & {
            return root.handle->facts();
          },
          nb::rv_policy::reference_internal)
      .def("record",
           [](const PreparedRoot &root, CorrectionFeasibilityLabel label) {
             return RootRecord{root.handle->record(label)};
           })
      .def_prop_ro("start", [](const PreparedRoot &root) {
        return bytesOf(take(unlocked([&] { return root.handle->start(); })));
      });
  nb::class_<Corpus>(module, "Corpus")
      .def_static("replay", &replayCorpus, nb::arg("view"),
                  nb::arg("identity"), nb::arg("config"),
                  nb::arg("counterpart"), nb::arg("split"), nb::arg("files"),
                  nb::arg("decode").none(), nb::arg("store"), nb::arg("replay"),
                  "Admit roots by constructing them again. Only start "
                  "verification replays roots.")
      .def_static("adopt", &adoptCorpus, nb::arg("view"), nb::arg("identity"),
                  nb::arg("config"), nb::arg("counterpart"), nb::arg("split"),
                  nb::arg("files"), nb::arg("decode").none(), nb::arg("store"),
                  nb::arg("replay"),
                  "Admit roots by restoring each (digest, root, start) "
                  "file's persisted start.")
      .def(
          "root",
          [](const Corpus &corpus, const nb::bytes &digest) {
            const auto *root = corpus.handle->root(sha256Of(digest));
            if (!root)
              raisePrecondition("the corpus admits no root with this digest");
            return PreparedRoot{*root};
          },
          nb::arg("digest"))
      .def_static("current_replay", [] {
        const auto replay = CorrectionCorpusReplay::current();
        return std::pair(replay.correction.str(), replay.annealing.str());
      })
      .def_static("validate_replay",
                  [](const std::pair<std::string, std::string> &replay) {
                    check(CorrectionCorpusReplay{replay.first,
                                                 replay.second}.validate());
                  })
      .def_prop_ro(
          "identity",
          [](const Corpus &corpus) { return corpus.handle->identity(); })
      .def_prop_ro("split",
                   [](const Corpus &corpus) { return corpus.handle->split(); });
  module.def("candidate_set", &candidateSet, nb::arg("observation").none(),
             nb::arg("anchor").none(),
             "The native candidate set of one anchor of an observation, such "
             "as a policy's copy, after checking the structure the native "
             "builder reads.");
  nb::class_<CorrectionRootCache>(module, "RootConstruction")
      .def(nb::init<>())
      .def("prepare_root", &prepareRoot, nb::arg("view"), nb::arg("problem"),
           nb::arg("recipe"), nb::arg("store"),
           nb::arg("counterpart") = nb::none())
      .def("check_problem", &checkProblem, nb::arg("view"), nb::arg("problem"),
           nb::arg("store"))
      .def(
          "counterpart_witnesses",
          [](CorrectionRootCache &cache,
             const ResolvedCorrectionEnvironmentView &view,
             const CorrectionProblemRef &problem, const ArtifactStore &store,
             const ConfigBytes &counterpart) {
            return take(unlocked(
                [&]() -> llvm::Expected<std::vector<CorrectionWitness>> {
                  auto config = view.adoptCounterpart(counterpart.view());
                  if (!config)
                    return config.takeError();
                  return cache.counterpartWitnesses(view, problem, store,
                                                    *config);
                }));
          },
          nb::arg("view"), nb::arg("problem"), nb::arg("store"),
          nb::arg("counterpart"));
  module.def("construction_worker_count",
             [](const ResolvedCorrectionEnvironmentView &view,
                const ConfigBytes &counterpart, std::uint32_t workers,
                std::uint64_t memoryBytes) {
               auto config = take(unlocked(
                   [&] { return view.adoptCounterpart(counterpart.view()); }));
               return correctionConstructionWorkerCount(config, workers,
                                                        memoryBytes);
             });
  auto process =
      nb::cast(&CorrectionRootCache::process(), nb::rv_policy::reference);
  for (const char *method :
       {"prepare_root", "check_problem", "counterpart_witnesses"})
    module.attr(method) = process.attr(method);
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
      .def(
          "next_bounded",
          [](const RootRandomStream &random, nb::handle upperBound) {
            auto &stream = random.get();
            if (!PyLong_CheckExact(upperBound.ptr()))
              raisePrecondition("a draw bound is an exact Python integer");
            const auto bound = PyLong_AsUnsignedLongLong(upperBound.ptr());
            if (bound == static_cast<unsigned long long>(-1) &&
                PyErr_Occurred()) {
              PyErr_Clear();
              raisePrecondition("a draw bound is an unsigned 64-bit integer");
            }
            return take(stream.nextBounded(bound));
          },
          nb::arg("upper_bound").none());

  nb::class_<Environment>(module, "Environment",
                          nb::type_slots(environmentSlots))
      .def(
          "__init__",
          [](Environment *self, ResolvedCorrectionEnvironmentView view,
             const Corpus &corpus, CorrectionSplit split,
             CorrectionEpisodeId nextEpisode,
             const CorrectionEnvironmentIdentity &checkpointIdentity) {
            auto native = take(unlocked([&] {
              return CorrectionEnvironment::create(
                  std::move(view), corpus.handle, split, nextEpisode,
                  checkpointIdentity);
            }));
            new (self) Environment(std::move(native));
          },
          nb::arg("view"), nb::arg("corpus"), nb::arg("split"),
          nb::arg("next_episode"), nb::arg("checkpoint_identity"))
      .def("install_distribution", &installDistribution, nb::arg("identity"),
           nb::arg("split"), nb::arg("support").none(), nb::arg("draw").none(),
           "Installs the training owner's root draw. The draw is visible to "
           "the garbage collector through this instance; an observation view "
           "it retains is not, because views keep the instance alive from "
           "outside the collector, so a draw holds no observation view.")
      .def("reset", &reset, nb::arg("root").none() = nb::none())
      .def("step", &step, nb::arg("anchor").none(), nb::arg("value").none())

      .def_prop_ro("next_episode",
                   [](Environment &environment) {
                     Environment::Use use(environment);
                     return use.deliver([&] {
                       return nb::cast(environment.native().nextEpisode());
                     });
                   })
      .def_prop_ro("reset_statistics", [](Environment &environment) {
        Environment::Use use(environment);
        return use.deliver(
            [&] { return nb::cast(environment.native().resetStatistics()); });
      });

  nb::list members;
  for (const auto &member : observationMembers)
    members.append(
        nb::make_tuple(member.name, member.dtype,
                       member.length ? nb::cast(member.length) : nb::none()));
  module.attr("OBSERVATION_MEMBERS") = nb::tuple(members);
  module.attr("ENVIRONMENT_DESCRIPTOR") = correctionEnvironmentDescriptor.str();
}

/// The exception each native reason raises, and the reasons root
/// construction returns as data, derived from the classification above.
void bindFailureTable(nb::module_ &module) {
  static_assert(static_cast<unsigned>(Failure::ArtifactIO) == 39,
                "bind every CorrectionEnvironmentFailure");
  nb::dict raised;
  nb::list rejections;
  nb::object members = module.attr("Failure").attr("__members__");
  if (nb::len(members) != 40)
    throw std::runtime_error("the Failure enum binding is incomplete");
  for (nb::handle member : members.attr("values")()) {
    const auto reason = nb::cast<Failure>(member);
    raised[member] = nb::borrow(exceptionType({reason, {}, {}, {}}));
    if (familyOf(reason) == FailureFamily::RootRejection)
      rejections.append(member);
  }
  module.attr("FAILURE_EXCEPTIONS") =
      nb::module_::import_("types").attr("MappingProxyType")(raised);
  module.attr("ROOT_REJECTION_REASONS") =
      nb::module_::import_("builtins").attr("frozenset")(rejections);
}

} // namespace

void bindCorrection(nb::module_ &core) {
  auto module = core.def_submodule(
      "correction",
      "Native correction environment, roots and corpus.\n\n"
      "One environment instance belongs to the thread and process that "
      "created it. A process forked while any thread had a native call of "
      "this module in flight may hold native locks no thread will release, "
      "so every later native operation in it, including on fresh "
      "instances, raises PreconditionError; fork workers while no such "
      "call runs, or start them fresh.");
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
  exceptions.resourceExhausted =
      newException(module, "ResourceExhaustedError", exceptions.base);
  exceptions.artifactIO =
      newException(module, "ArtifactIOError", exceptions.base);
  if (pthread_atfork(nullptr, nullptr, afterForkInChild))
    throw std::runtime_error("cannot register the fork handler");
  bindEnums(module);
  bindValues(module);
  bindEnvironment(module);
  bindFailureTable(module);
  bindSpatialPnrOutcomes(module);
  bindPolicy(module);
  core.def("generate_spatial_mappings", &generateSpatial, nb::arg("problem"),
           nb::arg("config"), nb::arg("artifact_store"),
           nb::arg("blob_store").none() = nb::none(),
           nb::arg("policy_bundle").none() = nb::none(), nb::arg("workers") = 1,
           nb::arg("maximum_candidate_publications").none() = nb::none(),
           nb::arg("timeout_ms").none() = nb::none(),
           nb::arg("correction_trace").none() = nb::none());
  module.def("evaluate_spatial_mappings", &evaluateSpatial, nb::arg("problem"),
             nb::arg("config"), nb::arg("artifact_store"),
             nb::arg("blob_store").none(), nb::arg("policy_bundle").none(),
             nb::arg("workers"), nb::arg("timeout_ms"));
  module.def(
      "validate_spatial_deadline",
      [](std::uint64_t timeoutMs) {
        if (!spatialDeadline(EvaluationClock::now(), timeoutMs))
          throw nb::value_error(
              "deadline_ms exceeds the monotonic clock range");
      },
      nb::arg("timeout_ms"));
  module.def("verify_spatial_correction_trace", &verifySpatialTrace,
             nb::arg("trace"), nb::arg("problem"), nb::arg("config"),
             nb::arg("artifact_store"), nb::arg("policy_bundle"),
             nb::arg("outcome"));
}

} // namespace loomml
