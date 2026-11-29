"""Bind ordinary d0 results to the source and tool selection that produced them."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from typing import Callable

import corpus_inventory
import corpus_compilation_environment
import corpus_nn_workload_provider
from corpus_link_ownership import load_compilation_owners


class CompilerRuntimeError(ValueError):
    """An effective d0 tool could not attest its runtime inputs."""


def file_digest(path: Path) -> str:
    with path.open("rb") as contents:
        return hashlib.file_digest(contents, "sha256").hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _tree_digest(root: Path) -> str:
    return _digest([
        (str(path.relative_to(root)), file_digest(path))
        for path in sorted(root.rglob("*"))
        if not {".git", "__pycache__"}.intersection(path.relative_to(root).parts)
        and path.is_file()
    ])


def _query(command: list[str]) -> str:
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=60,
        env=corpus_compilation_environment.environment(),
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(
            f"{command[-1]} query exited {result.returncode}: "
            f"{result.stderr.strip() or 'no diagnostic'}"
        )
    return result.stdout


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate runtime evidence field")
    return result


def _native_runtime(tool: str, driver: bool) -> dict:
    revision = _query([tool, "--loom-frontend-revision"]).strip()
    if not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("invalid --loom-frontend-revision output")
    evidence = json.loads(
        _query([tool, "--loom-frontend-libraries"]), object_pairs_hook=_unique_object
    )
    providers = ("candidate_projection", "relocatable_payload") if driver else ()
    if not isinstance(evidence, dict) or evidence.keys() != {"loaded", *providers}:
        raise ValueError("unexpected --loom-frontend-libraries fields")
    paths = evidence["loaded"]
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError("invalid --loom-frontend-libraries path list")
    for provider in providers:
        if evidence[provider] not in paths:
            raise ValueError(f"{provider} was not loaded by the frontend query")
    return {"frontend_revision": revision, **evidence}


def _loader_dependencies(tool: str) -> list[str]:
    # Frozen LLVM utilities have no Loom query. Their ELF loader reports its
    # resolved objects, including preloads, with ldd in the gate environment.
    paths = []
    for line in _query(["/usr/bin/ldd", tool]).splitlines():
        match = re.fullmatch(
            r"(?:\S+ => )?(.+) \(0x[0-9a-fA-F]+\)", line.strip()
        )
        if not match:
            raise ValueError(f"cannot resolve loader dependency: {line.strip()}")
        path = match[1]
        if path != "linux-vdso.so.1":
            paths.append(path)
    return paths


def _compiler_runtime(tools: dict[str, str]) -> dict:
    files = {}
    resources = {}

    def evidence(path: str) -> dict:
        resolved = Path(path).resolve(strict=True)
        if resolved not in files:
            files[resolved] = file_digest(resolved)
        return {"path": str(resolved), "sha256": files[resolved]}

    runtime = {}
    for role, tool in sorted(tools.items()):
        try:
            if role in {"cc", "cxx", "payload", "pre_mapping"}:
                report = _native_runtime(tool, driver=role in {"cc", "cxx"})
            else:
                report = {"loaded": _loader_dependencies(tool)}
            paths = report["loaded"]
            if not paths or len(set(paths)) != len(paths) or any(
                not Path(path).is_absolute() for path in paths
            ):
                raise ValueError("missing, duplicate or non-absolute loaded-library paths")
            runtime[role] = {
                "executable": evidence(tool),
                **report,
                # Loader order is significant for symbol resolution.
                "loaded": [evidence(path) for path in paths],
            }
            if role in {"cc", "cxx"}:
                resource = Path(_query([tool, "-print-resource-dir"]).strip())
                if not resource.is_absolute() or not (resource / "include").is_dir():
                    raise ValueError("invalid compiler resource directory")
                resolved = resource.resolve(strict=True)
                if resolved not in resources:
                    resources[resolved] = _tree_digest(resolved)
                runtime[role]["resources"] = {
                    "path": str(resolved), "tree_sha256": resources[resolved],
                }
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise CompilerRuntimeError(
                f"d0 compiler runtime for {role} ({tool}): {exc}"
            ) from exc
    return runtime


def _ninja_build_evidence(build_dir: Path, include_configuration_inputs: bool = False) -> dict:
    # The Ninja recipes include the launcher and dependency flags that the
    # CMake compilation database omits. Ninja's dependency log also records
    # actual preprocessor and linker inputs, including generated sources.
    build_files = {
        name: file_digest(build_dir / name)
        for name in (
            "CMakeCache.txt", "compile_commands.json",
            "build.ninja", "CMakeFiles/rules.ninja", ".ninja_deps",
        )
    }
    dependencies = _query(["ninja", "-C", str(build_dir), "-t", "deps"])
    inputs = {
        (build_dir / line[4:]).resolve(strict=True)
        for line in dependencies.splitlines()
        if line.startswith("    ")
    }
    if include_configuration_inputs:
        configure = _query(["ninja", "-C", str(build_dir), "-t", "query", "build.ninja"])
        inputs.update(
            (build_dir / line[6:]).resolve(strict=True)
            for line in configure.splitlines()
            if line.startswith("    | ")
        )
    if not inputs:
        raise ValueError("corpus Ninja build lacks recorded dependencies")
    return {
        "build_files": build_files,
        "dependency_inputs_sha256": _digest([
            (str(path), file_digest(path)) for path in sorted(inputs)
        ]),
    }


def _unity_build_evidence(build_dir: Path) -> dict:
    source_dir = build_dir.parent / "harness" / "source"
    if (build_dir / "TestCases").resolve(strict=True) != source_dir / "TestCases":
        raise ValueError("CMSIS-NN Unity logical source path differs")
    return {"harness_sha256": _tree_digest(source_dir), **_ninja_build_evidence(build_dir)}


def cmsis_nn_adapter_build_evidence(
    build_dir: Path, case: corpus_inventory.ProgramWorkload,
    external_root: Path, protocol_symbol: str,
) -> dict:
    generated = corpus_nn_workload_provider.select_protocol(
        case, external_root, protocol_symbol
    ).generated
    assert generated is not None and generated.private_adapter is not None
    assert generated.compiled_owner is not None
    source_dir = (
        build_dir.parent / "harness" / "source" / "generated" / "targets" / case.executable
    ).resolve()
    adapter = source_dir / "PrivateAdapter.c"
    runner = source_dir / "OperatorProtocol.c"
    for path, expected in ((adapter, generated.private_adapter), (runner, generated.source)):
        if path.read_bytes() != expected.encode("utf-8"):
            raise ValueError(f"CMSIS-NN generated source differs: {path}")
    owners, defect = load_compilation_owners(build_dir / "compile_commands.json")
    if defect is not None:
        raise ValueError(defect)
    assert owners is not None
    adapter_objects = [obj for obj, source in owners if source == adapter]
    if len(adapter_objects) != 1:
        raise ValueError("CMSIS-NN private adapter does not have one compiled object")
    (obj,) = adapter_objects
    relative = obj.relative_to(build_dir.resolve()).as_posix()
    resolution = build_dir / "workloads" / f"{case.executable}.resolution.txt"
    prefix = f"-r={relative},{protocol_symbol},"
    prevailing = [
        line for line in resolution.read_text().splitlines()
        if line.startswith(prefix) and "p" in line.removeprefix(prefix)
    ]
    if len(prevailing) != 1:
        raise ValueError("CMSIS-NN private adapter is not the prevailing protocol definition")
    deps = _query(["ninja", "-C", str(build_dir), "-t", "deps", relative])
    if str(generated.compiled_owner.resolve()) not in (
        str((build_dir / line[4:]).resolve())
        for line in deps.splitlines() if line.startswith("    ")
    ):
        raise ValueError("CMSIS-NN private adapter did not compile its pinned source")
    return {
        **_ninja_build_evidence(build_dir),
        "adapter_object_sha256": file_digest(obj),
        "resolution_sha256": file_digest(resolution),
    }


def dsp_build_evidence(build_dir: Path) -> dict:
    return _ninja_build_evidence(build_dir, include_configuration_inputs=True)


class D0Selection:
    def __init__(
        self, repo: Path, externals: Path, suites: set[str],
        tools: dict[str, str], target: dict[str, str],
        candidate_jobs: int, config: str | Path | None,
    ):
        owners = sorted((repo / "test").glob("corpus_*.py"))
        owners.extend([
            repo / "config" / "timeout-budgets.json",
            repo / "test" / "app" / "manifest.json",
        ])
        # The harness can select generated sources, upstream build scripts,
        # headers and vector data beyond a row's direct translation units.
        providers = {
            suite: {"path": str(externals / suite),
                    "tree_sha256": _tree_digest(externals / suite)}
            for suite in sorted(suites & {"cmsis-dsp", "cmsis-nn"})
        }
        if "cmsis-nn" in suites:
            providers["unity"] = {
                "path": str(externals / "unity"),
                "tree_sha256": _tree_digest(externals / "unity"),
            }
        build_tools = {}
        if suites & {"cmsis-nn", "cmsis-dsp"}:
            for name, path in (
                ("python", sys.executable),
                ("cmake", shutil.which("cmake")),
                ("ninja", shutil.which("ninja")),
            ):
                if path is not None:
                    build_tools[name] = {"path": path, "sha256": file_digest(Path(path))}
        if "cmsis-dsp" in suites:
            import pyparsing

            parser = Path(pyparsing.__file__).resolve().parent
            build_tools["pyparsing"] = {
                "path": str(parser), "tree_sha256": _tree_digest(parser),
            }
        self.unity_build_evidence = cache(_unity_build_evidence)
        self.dsp_build_evidence = cache(dsp_build_evidence)
        config_name = str(config) if config is not None else None
        config_path = Path(config_name) if config_name is not None else None
        self.compiler_runtime = _digest(_compiler_runtime(tools))
        self.context = _digest({
            "compilation_environment": corpus_compilation_environment.environment(),
            "target": target,
            "owners": {str(path.relative_to(repo)): file_digest(path) for path in owners},
            "providers": providers,
            "build_tools": build_tools,
            "loombench_inputs": _tree_digest(repo / "test" / "app"),
            "resources": {
                "sysroot": _tree_digest(Path(target["sysroot"])),
                "gcc_runtime": _tree_digest(
                    Path(target["gcc_toolchain"]) / "lib" / "gcc" / target["triple"]
                ),
                "float16_runtime": _tree_digest(
                    externals / "llvm" / "compiler-rt" / "lib" / "builtins"
                ),
            },
            "candidate_jobs": candidate_jobs,
            "profile": config_name,
            "profile_sha256": (
                file_digest(config_path) if config_path is not None and config_path.is_file() else None
            ),
        })

    def describe(
        self, case: corpus_inventory.ProgramWorkload, flags: list[str],
        resolve_source: Callable[[str], Path],
    ) -> dict:
        try:
            corpus_compilation_environment.validate_flags(flags)
            corpus_compilation_environment.validate_flags(case.link_flags)
        except ValueError as exc:
            raise CompilerRuntimeError(f"{case.identity}: {exc}") from exc
        sources = []
        for selected in case.sources:
            path = resolve_source(selected)
            sources.append({
                "source": selected,
                "path": str(path.resolve()),
                "sha256": file_digest(path),
            })
        return {
            "schema": "loom.corpus.d0_provenance.2",
            "context_sha256": self.context,
            "compiler_runtime_sha256": self.compiler_runtime,
            "selection": case.as_dict(),
            "sources": sources,
            "compile_flags": flags,
        }


def artifact_evidence(directory: Path, selected_root: str) -> dict:
    return {
        "selected_root": selected_root,
        "files": {
            filename: file_digest(directory / filename)
            for filename in (
                "program.bc", "program.ll", "program.dfg.mlir", "program.counts.json"
            )
        },
    }
