"""Compile manifest-owned real workloads and project their native signatures."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test"))
import corpus_gate
import corpus_inventory
import corpus_compilation_environment
from corpus_d0_evidence import read_d0_evidence
from corpus_d0_provenance import artifact_evidence, cmsis_nn_adapter_build_evidence
from corpus_nn_protocol import uses_private_cmsis_nn_adapter
from corpus_workload_provider import (
    WorkloadProviderError, cmake_provider_directory, effective_protocol_symbols,
    supports_typed_cmsis_dsp_runner, verify_typed_cmsis_dsp_build,
)
from loomml.real_inventory import RealFailure

PORTFOLIO = ROOT / "test" / "applications" / "manifest.json"
INVOCATION_TIMEOUT_SECONDS = 600
COOPERATIVE_SHUTDOWN_GRACE_SECONDS = 10


class InvocationError(RuntimeError):
    def __init__(self, reason: RealFailure, command: list[str], diagnostic: str):
        super().__init__(
            f"{shlex.join(command)}: {diagnostic.strip() or 'no diagnostic'}"
        )
        self.reason = reason


def invoke(reason: RealFailure, command: list[str], log: Path | None = None) -> str:
    try:
        run = subprocess.run(
            command, capture_output=True, text=True, errors="replace",
            timeout=INVOCATION_TIMEOUT_SECONDS,
            env=corpus_compilation_environment.environment(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InvocationError(reason, command, str(exc)) from exc
    if log is not None:
        log.write_text(shlex.join(command) + "\n" + run.stdout + run.stderr)
    if run.returncode:
        raise InvocationError(
            reason, command, f"exit {run.returncode}\n{run.stderr[-8000:]}"
        )
    return run.stdout


def verify_counts(signature: dict, counts: dict, path: Path) -> dict:
    actor_count = signature.pop("actor_count")
    graph_count = len(signature["graph_topology_signatures"])
    if (counts["actors"], counts["graphs"]) != (actor_count, graph_count):
        raise ValueError(
            f"{path}: owner counted {counts['actors']} actors and {counts['graphs']} "
            f"graphs, native import counted {actor_count} actors and {graph_count} graphs"
        )
    return signature


def sign_selected_dataflow(binary: Path, directory: Path) -> tuple[dict, str]:
    counts_path = directory / "program.counts.json"
    evidence = read_d0_evidence(counts_path)
    if evidence.selected_root is None:
        raise ValueError(f"{counts_path}: selected Dataflow root reference is missing")
    command = [
        str(binary), "signatures", str(directory / "program.dfg.mlir"),
        str(directory / "artifact-store"), evidence.selected_root,
    ]
    parsed = json.loads(invoke(RealFailure.SIGNATURE, command))
    return verify_counts(parsed, evidence.counts, counts_path), evidence.selected_root


def dataflow_selection(directory: Path, inventory: Path, root: str) -> dict:
    return {
        "store": os.path.relpath(directory / "artifact-store", inventory),
        "root": root,
    }


def corpus_outcomes(args, cases, externals: Path) -> tuple[Path, dict]:
    if args.corpus_report:
        report = json.loads(args.corpus_report.read_text())
        if not isinstance(report, dict) or report.get("stage") != "d0":
            raise ValueError("corpus report must come from the ordinary d0 gate")
        results = report.get("cases")
        if not isinstance(results, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("identity"), str)
            for row in results
        ):
            raise ValueError("d0 report has invalid outcome rows")
        root = args.corpus_report.resolve().parent
        if any(not isinstance(row.get("d0_provenance"), dict) for row in results):
            raise ValueError("d0 report lacks source-selection provenance; rerun the ordinary gate")
        toolchain = corpus_gate.resolve_toolchain(args)
        # The inventory's ordinary d0 invocation uses default acceleration
        # settings and one candidate worker per case.
        context = corpus_gate.d0_selection_context(cases, toolchain, externals, 1, None)
    else:
        root = args.output / "corpus"
        root.mkdir()
        try:
            toolchain = corpus_gate.resolve_toolchain(args)
        except corpus_gate.GateConfigError as exc:
            return root, {
                case.identity: {
                    "status": "fail",
                    "category": RealFailure.TOOLCHAIN_UNAVAILABLE,
                    "detail": str(exc),
                }
                for case in cases
            }
        limits = corpus_gate.DfgExecutionLimits(
            corpus_gate.DEFAULT_DFG_MAX_WAVEFRONT_STEPS,
            corpus_gate.DEFAULT_DFG_MAX_EVENT_COUNT,
            corpus_gate.DEFAULT_DFG_MAX_CAPTURE_BYTES,
        )
        results = [
            {
                "identity": result.case.identity,
                "suite": result.case.suite,
                "case": result.case.case,
                "sources": len(result.case.sources),
                "status": result.outcome.value,
                "category": result.category,
                "detail": result.detail,
                "d0_provenance": result.d0_provenance,
                "graphs": result.graphs,
                "actors": result.actors,
            }
            for result in corpus_gate.run_cases(
                cases,
                "d0",
                toolchain,
                externals,
                root,
                args.jobs,
                corpus_gate.default_case_timeout("d0"),
                1,
                None,
                limits,
                corpus_gate.DEFAULT_DFG_SIMULATION_TIMEOUT_SECONDS,
            )
        ]
    by_identity = {row["identity"]: row for row in results}
    if set(by_identity) != {case.identity for case in cases} or len(by_identity) != len(results):
        raise ValueError("d0 outcome rows differ from the authoritative workload inventory")
    for case in cases:
        result = by_identity[case.identity]
        if (result.get("suite"), result.get("case"), result.get("sources")) != (
            case.suite, case.case, len(case.sources)
        ) or result.get("status") not in ("pass", "fail", "unsupported"):
            raise ValueError(f"{case.identity}: invalid d0 outcome row")
        recorded = result["d0_provenance"]
        if args.corpus_report:
            try:
                described = corpus_gate.describe_d0_selection(
                    context, case, toolchain, externals
                )
            except OSError as exc:
                raise ValueError(
                    f"{case.identity}: cannot resolve the current d0 sources: {exc}"
                ) from exc
            if recorded.get("compiler_runtime_sha256") != described["compiler_runtime_sha256"]:
                raise ValueError(f"{case.identity}: d0 compiler runtime provenance differs")
            actual = {key: recorded.get(key) for key in described}
            if actual != described:
                raise ValueError(f"{case.identity}: d0 source selection provenance differs")
            if supports_typed_cmsis_dsp_runner(case):
                build = cmake_provider_directory(root, case.suite, case.target_profile) / "target"
                if (
                    "typed_runner_evidence" in recorded
                    or result["status"] == "pass"
                    or (build / "workloads" / case.executable).is_file()
                ):
                    try:
                        typed_evidence = {
                            **verify_typed_cmsis_dsp_build(build, case, externals),
                            "build": context.dsp_build_evidence(build),
                        }
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        raise ValueError(
                            f"{case.identity}: cannot attest CMSIS-DSP typed build: {exc}"
                        ) from exc
                    if recorded.get("typed_runner_evidence") != typed_evidence:
                        raise ValueError(f"{case.identity}: d0 typed runner provenance differs")
            elif "typed_runner_evidence" in recorded:
                raise ValueError(f"{case.identity}: d0 outcome has unexpected typed runner evidence")
        if result["status"] == "pass":
            if args.corpus_report and isinstance(
                case.producer, corpus_inventory.CmsisNnWorkloadProducer
            ):
                build = cmake_provider_directory(root, case.suite, case.target_profile) / "target"
                try:
                    unity_evidence = context.unity_build_evidence(build)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    raise ValueError(
                        f"{case.identity}: cannot attest CMSIS-NN Unity build: {exc}"
                    ) from exc
                if recorded.get("unity_build_evidence") != unity_evidence:
                    raise ValueError(f"{case.identity}: d0 Unity build provenance differs")
            try:
                expected_protocol = list(effective_protocol_symbols(case, externals))
            except (OSError, WorkloadProviderError) as exc:
                raise ValueError(
                    f"{case.identity}: cannot resolve the current d0 operator protocol: {exc}"
                ) from exc
            if not expected_protocol or recorded.get("operator_protocol_symbols") != expected_protocol:
                raise ValueError(f"{case.identity}: d0 operator protocol selection differs")
            uses_adapter = uses_private_cmsis_nn_adapter(case)
            if args.corpus_report and uses_adapter:
                build = cmake_provider_directory(root, case.suite, case.target_profile) / "target"
                try:
                    adapter_evidence = cmsis_nn_adapter_build_evidence(
                        build, case, externals, expected_protocol[0]
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    raise ValueError(f"{case.identity}: cannot attest CMSIS-NN private adapter: {exc}") from exc
                if recorded.get("private_adapter_build_evidence") != adapter_evidence:
                    raise ValueError(f"{case.identity}: d0 private adapter provenance differs")
            elif "private_adapter_build_evidence" in recorded and not uses_adapter:
                raise ValueError(f"{case.identity}: d0 outcome has unexpected private adapter evidence")
            directory = corpus_gate.case_out_dir(root, case)
            evidence = read_d0_evidence(directory / "program.counts.json")
            if (
                not evidence.selected_root
                or recorded.get("artifact_evidence") != artifact_evidence(directory, evidence.selected_root)
                or (result.get("category"), result.get("detail")) != (None, None)
                or (result.get("graphs"), result.get("actors"))
                    != (evidence.counts["graphs"], evidence.counts["actors"])
            ):
                raise ValueError(f"{case.identity}: d0 selected artifact provenance differs")
        else:
            if {
                "artifact_evidence", "operator_protocol_symbols", "unity_build_evidence",
                "private_adapter_build_evidence",
            } & recorded.keys():
                raise ValueError(f"{case.identity}: failed d0 outcome carries successful selection evidence")
            if args.corpus_report:
                result["category"] = RealFailure(result["category"])
    return root, by_identity


def corpus_row(binary: Path, root: Path, case, result: dict, inventory: Path) -> dict:
    row = {
        "identity": case.identity, "suite": case.suite, "workload": case.case,
        "manifest_row": case.as_dict(),
    }
    if "d0_provenance" in result:
        row["d0_provenance"] = result["d0_provenance"]
    directory = corpus_gate.case_out_dir(root, case)
    if result["status"] != "pass":
        row["failure"] = {
            "category": result["category"].value,
            "detail": result["detail"],
            "status": result["status"],
        }
        return row
    try:
        signed, selected = sign_selected_dataflow(binary, directory)
        row["signatures"] = signed
        row["dataflow"] = dataflow_selection(directory, inventory, selected)
    except (InvocationError, OSError, KeyError, TypeError, ValueError) as error:
        row["signature_failure"] = {
            "category": RealFailure.SIGNATURE.value, "detail": str(error),
        }
    return row


def portfolio_row(args, binary: Path, externals: Path, selection: dict) -> dict:
    workspace = args.output / "portfolio"
    application = selection["application_identity"]
    input_name = selection["input_name"]
    row = {
        "identity": f"portfolio:{application}:{input_name}",
        "suite": "portfolio",
        "workload": selection["workload"],
        "application": application,
        "input": input_name,
        "manifest_row": selection,
    }
    directory = workspace / application / input_name
    directory.mkdir(parents=True)
    tools = binary.parent
    arguments = directory / "driver-arguments"
    product_builder = str(tools / "loom-application-build")
    portfolio_arguments = [
        f"--portfolio-manifest={PORTFOLIO}",
        f"--portfolio-repository-root={ROOT}",
        f"--portfolio-cache-root={args.cache_root or externals.parent}",
        f"--portfolio-application={application}",
        f"--portfolio-input={input_name}",
    ]
    try:
        invoke(
            RealFailure.PORTFOLIO_ADMISSION,
            [
                product_builder,
                f"--driver-arguments-output={arguments}",
                f"--deployment-output={directory / 'deployment'}",
                *portfolio_arguments,
            ],
            directory / "admission.log",
        )
        driver_args = [
            os.fsdecode(arg) for arg in arguments.read_bytes().split(b"\0") if arg
        ]
        final_link = directory / "portfolio.elf"
        driver_args[driver_args.index("-o") + 1] = str(final_link)
        language = selection["build"]["language"]
        driver = tools / ("loom-c++" if language == "c++" else "loom-cc")
        invoke(
            RealFailure.PORTFOLIO_LINK,
            [str(driver), *driver_args, "-save-temps=obj"],
            directory / "final-link.log",
        )
        store = directory / "artifact-store"
        reference = directory / "dataflow.json"
        if selection["build"]["product_execution"] is not None:
            planning_limit_ms = (
                INVOCATION_TIMEOUT_SECONDS - COOPERATIVE_SHUTDOWN_GRACE_SECONDS
            ) * 1000
            selected = invoke(
                RealFailure.PORTFOLIO_PRE_MAPPING,
                [product_builder, "pre-mapping", str(directory),
                 f"--final-link-output={final_link}",
                 f"--mapping-wall-time-limit-ms={planning_limit_ms}",
                 *portfolio_arguments],
                directory / "pre-mapping.log",
            ).strip()
            signed = json.loads(invoke(
                RealFailure.SIGNATURE,
                [str(binary), "signatures-reference", str(store), str(reference)],
                directory / "signatures.log",
            ))
            signed.pop("actor_count")
            row["signatures"] = signed
            row["dataflow"] = dataflow_selection(directory, args.output, selected)
            return row
        bitcode = directory / "program.bc"
        invoke(
            RealFailure.PORTFOLIO_PAYLOAD,
            corpus_gate.payload_import_command(
                SimpleNamespace(payload=str(tools / "loom-payload")), final_link, bitcode
            ),
            directory / "payload-import.log",
        )
        store.mkdir()
        module = directory / "program.dfg.mlir"
        counts = directory / "program.counts.json"
        command = corpus_gate.pre_mapping_command(
            SimpleNamespace(pre_mapping=str(tools / "loom-pre-mapping")),
            bitcode,
            store,
            module,
            counts,
            1,
            selection["build"]["operator_protocol_symbols"],
        )
        command.append(f"--root-reference={reference}")
        invoke(RealFailure.PORTFOLIO_PRE_MAPPING, command, directory / "pre-mapping.log")
        # Both the independent root-reference export and the selected ordinary
        # planning root must identify the emitted text and stored artifact.
        signed, selected = sign_selected_dataflow(binary, directory)
        parsed = json.loads(invoke(
            RealFailure.SIGNATURE, [str(binary), "signatures-reference", str(store), str(reference)]
        ))
        if signed != verify_counts(parsed, read_d0_evidence(counts).counts, counts):
            raise ValueError("portfolio root export disagrees with planning selection")
        row["signatures"] = signed
        row["dataflow"] = dataflow_selection(directory, args.output, selected)
    except (InvocationError, OSError, KeyError, TypeError, ValueError) as error:
        reason = error.reason if isinstance(error, InvocationError) else RealFailure.SIGNATURE
        row["failure"] = {"category": reason.value, "detail": str(error), "status": "fail"}
    return row


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("generator_revision", help=argparse.SUPPRESS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--riscv-gcc")
    parser.add_argument("--gcc-toolchain")
    parser.add_argument("--sysroot")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--corpus-report", type=Path)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.output = args.output.resolve()
    binary = args.binary.resolve()
    cases = corpus_inventory.load_workload_inventory(ROOT)
    externals = corpus_inventory.resolve_externals_root(ROOT)
    selection = json.loads(
        invoke(
            RealFailure.PORTFOLIO_INVENTORY,
            [
                str(binary.parent / "loom-application-manifest-inspect"),
                f"--manifest={PORTFOLIO}",
            ],
        )
    )
    args.output.mkdir()
    if not args.corpus_report:
        os.environ["TMPDIR"] = str(args.output)
    root, outcomes = corpus_outcomes(args, cases, externals)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(
            pool.map(
                lambda case: corpus_row(
                    binary, root, case, outcomes[case.identity], args.output
                ),
                cases,
            )
        )
        rows.extend(
            pool.map(lambda entry: portfolio_row(args, binary, externals, entry), selection["rows"])
        )
    rows.sort(key=lambda row: row["identity"])
    output = args.output / "inventory.json"
    output.write_text(json.dumps(
        {"generator_revision": args.generator_revision, "workloads": rows},
        sort_keys=True, separators=(",", ":"),
    ))
    signed = sum("signatures" in row for row in rows)
    print(f"{len(rows)} workloads, {signed} signed, {len(rows) - signed} unsigned: {output}")
    return int(signed != len(rows))


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (InvocationError, corpus_inventory.InventoryError, OSError, ValueError) as exc:
        print(f"real workload inventory: {exc}", file=sys.stderr)
        raise SystemExit(2)
