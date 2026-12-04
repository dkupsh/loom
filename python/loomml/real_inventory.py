"""Typed failure categories shared by the real inventory and its consumers."""

from enum import Enum


class RealFailureOwner(Enum):
    COMPILER = "Compiler"
    LLVM_ARTIFACT = "LLVMArtifact"
    RAISE = "Raise"
    S0_ARTIFACT = "S0Artifact"
    VERIFY = "Verify"
    PRE_MAPPING = "PreMapping"
    FINAL_LINK = "FinalLink"
    PAYLOAD_IMPORT = "PayloadImport"
    DATAFLOW_SIMULATOR = "DataflowSimulator"
    CORPUS_INVENTORY = "CorpusInventory"
    TARGET_PROFILE = "TargetProfile"
    WORKLOAD_PROVIDER = "WorkloadProvider"
    CORPUS_GATE = "CorpusGate"
    TOOLCHAIN = "Toolchain"
    PORTFOLIO_INVENTORY = "PortfolioInventory"
    PORTFOLIO_ADMISSION = "PortfolioAdmission"
    SYNTHETIC_SIGNATURES = "SyntheticSignatures"
    REAL_INVENTORY = "RealInventory"


class RealFailure(Enum):
    def __new__(cls, category: str, owner: RealFailureOwner):
        member = object.__new__(cls)
        member._value_ = category
        member.owner = owner
        return member

    COMPILE = ("compile", RealFailureOwner.COMPILER)
    LLVM_ARTIFACT = ("llvm-artifact", RealFailureOwner.LLVM_ARTIFACT)
    RAISE = ("raise", RealFailureOwner.RAISE)
    S0_ARTIFACT = ("s0-artifact", RealFailureOwner.S0_ARTIFACT)
    VERIFY = ("verify", RealFailureOwner.VERIFY)
    PRE_MAPPING = ("pre-mapping", RealFailureOwner.PRE_MAPPING)
    D0_ARTIFACT = ("d0-artifact", RealFailureOwner.PRE_MAPPING)
    FINAL_LINK = ("final-link", RealFailureOwner.FINAL_LINK)
    FINAL_LINK_ARTIFACT = ("final-link-artifact", RealFailureOwner.FINAL_LINK)
    PAYLOAD_IMPORT = ("payload-import", RealFailureOwner.PAYLOAD_IMPORT)
    LINKED_LLVM_ARTIFACT = ("linked-llvm-artifact", RealFailureOwner.PAYLOAD_IMPORT)
    DFG_SIM = ("dfg-sim", RealFailureOwner.DATAFLOW_SIMULATOR)
    DFG_SIM_ARTIFACT = ("dfg-sim-artifact", RealFailureOwner.DATAFLOW_SIMULATOR)
    SOURCE_COVERAGE = ("source-coverage", RealFailureOwner.CORPUS_INVENTORY)
    TARGET_PROFILE_UNSUPPORTED = ("target-profile-unsupported", RealFailureOwner.TARGET_PROFILE)
    WORKLOAD_PROVIDER_UNAVAILABLE = ("workload-provider-unavailable", RealFailureOwner.WORKLOAD_PROVIDER)
    TIMEOUT = ("timeout", RealFailureOwner.CORPUS_GATE)
    INTERNAL = ("internal", RealFailureOwner.CORPUS_GATE)
    TOOLCHAIN_UNAVAILABLE = ("ToolchainUnavailable", RealFailureOwner.TOOLCHAIN)
    PORTFOLIO_INVENTORY = ("PortfolioInventoryFailed", RealFailureOwner.PORTFOLIO_INVENTORY)
    PORTFOLIO_ADMISSION = ("PortfolioAdmissionFailed", RealFailureOwner.PORTFOLIO_ADMISSION)
    PORTFOLIO_LINK = ("FinalLinkFailed", RealFailureOwner.FINAL_LINK)
    PORTFOLIO_PAYLOAD = ("PayloadImportFailed", RealFailureOwner.PAYLOAD_IMPORT)
    PORTFOLIO_PRE_MAPPING = ("PreMappingFailed", RealFailureOwner.PRE_MAPPING)
    SIGNATURE = ("SignatureFailed", RealFailureOwner.SYNTHETIC_SIGNATURES)
    MISSING_SIGNATURES = ("MissingSignatures", RealFailureOwner.REAL_INVENTORY)
    INVALID_SELECTION = ("InvalidDataflowSelection", RealFailureOwner.REAL_INVENTORY)


class StaleRealInventory(ValueError):
    """An inventory signed under another synthetic generator revision.

    The generator revision versions the size measure and signatures of every
    signed row, so a consumer refuses the whole inventory instead of letting
    each row fail its signature check.
    """

    def __init__(self, recorded: object, current: str):
        super().__init__(
            f"the real inventory was signed by generator revision {recorded!r}, "
            f"not the current {current!r}; regenerate the inventory"
        )
        self.recorded = recorded
        self.current = current
