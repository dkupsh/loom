#ifndef LOOM_COMMON_INVOCATIONRUNTIME_H
#define LOOM_COMMON_INVOCATIONRUNTIME_H

namespace loom {

/// Execution target whose call boundary is used for an application projection.
enum class InvocationRuntime {
  AttributeOnly,
  NativeJit,
};

} // namespace loom

#endif // LOOM_COMMON_INVOCATIONRUNTIME_H
