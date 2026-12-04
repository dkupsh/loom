// Shared native boundary of loomml._core.correction: typed failure
// translation, the fork guard, byte values, and the root and corpus handles
// that the environment and root bindings exchange.

#ifndef LOOMML_CORECORRECTIONBOUNDARY_H
#define LOOMML_CORECORRECTIONBOUNDARY_H

#include "PnR/CorrectionEnvironment.h"
#include "PnR/SpatialCorrection.h"

#include <nanobind/nanobind.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace loomml::correction {

namespace nb = nanobind;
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

inline FailureFamily familyOf(Failure reason) {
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
inline ExceptionTypes exceptions;

struct NativeFailure final {
  std::optional<Failure> reason;
  std::optional<Owner> owner;
  std::optional<SpatialCorrectionAction> unsupported;
  std::string message;
};

inline NativeFailure capture(llvm::Error error) {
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

inline PyObject *exceptionType(const NativeFailure &failure) {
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

[[noreturn]] inline void
raiseFailure(PyObject *type, const std::string &message,
             std::optional<Failure> reason,
             std::optional<Owner> owner = std::nullopt) {
  nb::object error = nb::borrow(type)(message);
  error.attr("reason") = reason ? nb::cast(*reason) : nb::none();
  error.attr("owner") = owner ? nb::cast(*owner) : nb::none();
  PyErr_SetObject(type, error.ptr());
  throw nb::python_error();
}

[[noreturn]] inline void raiseFailure(const NativeFailure &failure) {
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

[[noreturn]] inline void raisePrecondition(const std::string &message) {
  raiseFailure(exceptions.precondition, message, Failure::Precondition);
}

inline void check(llvm::Error error) {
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
inline std::atomic<std::uint64_t> nativeCallsInFlight{0};

/// Set in a child forked while native work was in flight: native locks and
/// caches it inherited may be held by threads that do not exist in it.
inline std::atomic<bool> forkedDuringNativeWork{false};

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

inline std::vector<std::uint8_t> bytesOf(const nb::bytes &value) {
  const auto *data = static_cast<const std::uint8_t *>(value.data());
  return {data, data + value.size()};
}

inline nb::bytes bytesOf(llvm::ArrayRef<std::uint8_t> value) {
  return nb::bytes(value.data(), value.size());
}

inline std::array<std::uint8_t, 32> sha256Of(const nb::bytes &value) {
  std::array<std::uint8_t, 32> digest;
  if (value.size() != digest.size())
    raisePrecondition("a digest has exactly 32 bytes");
  std::memcpy(digest.data(), value.data(), digest.size());
  return digest;
}

inline ComponentViewDigest viewDigestOf(const nb::bytes &value) {
  return llvm::cantFail(ComponentViewDigest::fromBytes(sha256Of(value)));
}

inline ArtifactIdentity artifactOf(const nb::bytes &value) {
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

/// Binds root recipes, records, construction, and corpus admission.
void bindRoots(nb::module_ &module);

} // namespace loomml::correction

#endif
