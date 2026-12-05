// loomml._core.correction: the correction environment's native boundary.

#include "CoreCorrectionBoundary.h"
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

using namespace correction;

void afterForkInChild();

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

constexpr char environmentClockMember[] = "clock";

/// Each export runs Python through numpy.asarray, so checkProcess runs
/// after every member before the next export starts.
template <typename CheckProcess>
nb::dict observationViews(const CorrectionObservation &observation,
                          const CorrectionEnvironmentClock &clock,
                          nb::handle owner, CheckProcess checkProcess) {
  nb::dict views;
  for (const auto &member : observationMembers) {
    views[member.name] = member.view(observation, owner);
    checkProcess();
  }
  views[environmentClockMember] = arrayView(clock.data(), clock.size(), owner);
  checkProcess();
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
    return nb::make_tuple(
        observationViews(*result.observation, *result.clock, self,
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
    return nb::make_tuple(
        observationViews(*result.observation, *result.clock, self,
                         [&] { use.checkProcess(); }),
        result.reward, result.terminated, result.truncated, std::move(result.info));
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
          "exact_repair_max_route_expansions",
          [](const ResolvedCorrectionEnvironmentView &view)
              -> std::optional<std::uint64_t> {
            const auto &repair = view.config().policy().search.exactRepair;
            if (repair.kind == ResolvedPnrExactRepairKind::Disabled)
              return std::nullopt;
            return repair.maxRouteExpansions;
          })
      .def_prop_ro(
          "restart_count",
          [](const ResolvedCorrectionEnvironmentView &view) {
            return view.config().policy().search.initializer.seedAttemptCount;
          })
      .def(
          "episode_steps",
          [](const ResolvedCorrectionEnvironmentView &view,
             std::uint64_t anchors) {
            const auto &search = view.config().policy().search;
            const auto *policy = search.correctionPolicy();
            if (!policy)
              raisePrecondition("the view does not select learned correction");
            auto fewest = take(spatialCorrectionShortestRun(search, anchors));
            return std::make_pair(
                fewest, take(spatialCorrectionStepLimit(*policy, anchors)));
          },
          nb::arg("anchors"))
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

  module.def("candidate_set", &candidateSet, nb::arg("observation").none(),
             nb::arg("anchor").none(),
             "The native candidate set of one anchor of an observation, such "
             "as a policy's copy, after checking the structure the native "
             "builder reads.");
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
  module.attr("ENVIRONMENT_CLOCK_MEMBER") =
      nb::make_tuple(environmentClockMember,
                     dtypeName<CorrectionEnvironmentClock::value_type>(),
                     std::tuple_size_v<CorrectionEnvironmentClock>);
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
  bindRoots(module);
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
