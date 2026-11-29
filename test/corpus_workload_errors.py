"""Shared failures for exact corpus workload materialization."""


class WorkloadProviderError(ValueError):
    """Raised when an owned workload cannot be materialized exactly."""


class CmsisNnProtocolSourceUnavailable(WorkloadProviderError):
    """The pinned CMSIS-NN closure has no definition for a selected call."""
