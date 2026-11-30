#!/usr/bin/env python3
"""Anchor tests for corpus gate execution and failure handling."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unittest
from pathlib import Path
from unittest import mock

from test.test_corpus_gate import (
    AXPY_WORKLOAD_ID,
    ROOT,
    VALID_DFG_REPORT,
    VECADD_WORKLOAD_ID,
    CorpusGateTestBase,
    make_executable,
)

import corpus_gate
from corpus_d0_evidence import read_d0_evidence


NATIVE_ALLOCATOR_RUNTIME = {
    "libc_path": "/usr/lib/x86_64-linux-gnu/libc.so.6",
    "libc_sha256": "4ebb1967c395ca547dcfeaeeab7a2819724604a331aede44e8a749a7e1a4628e",
    "libstdcxx_path": "/archived/producer/lib/libstdc++.so.6.0.34",
    "libstdcxx_sha256": "9581ad615b7c073423f57b69a3b148a89f8ea76fc909124211f9007909b807a6",
    "classifier_digest": "01" * 32,
    "projection_contract_digest": "01" * 32,
    "malloc_debug_loaded": False,
    "ld_preload_empty": True,
    "ld_audit_empty": True,
    "allocator_interposed": False,
}


class NativeAllocatorEvidenceTest(unittest.TestCase):
    def test_d0_and_replay_reports_read_the_same_native_evidence(self) -> None:
        import tempfile

        from corpus_simulation_report import parse_dfg_simulation_report

        root = "000000176c6f6f6d2e63616e6f6e6963616c5f64617461666c6f770000000300000000" + "02" * 32
        selected = {
            "candidate_identity": "03" * 32,
            "planning_record_ordinal": 0,
            "preference_rank": 1,
        }
        funnel = {"selected_candidates_with_functional_replay": 1}
        planning = {
            "schema": "loom.pre_mapping.evidence.2",
            "status": "completed_selection",
            "completeness": {"selection_complete": True, "evidence_complete": True},
            "selected_candidates": [selected],
            "candidate_inventory": [{
                **selected,
                "disposition": "retained",
                "canonical_dataflow": root,
                "materialized_projection": {"actor_count": 1},
            }],
            "funnel": funnel,
        }
        d0 = {
            **dict.fromkeys(corpus_gate.PRE_MAPPING_COUNT_FIELDS, 0),
            "actors": 1,
            "graphs": 1,
            "central_generate_invocations": 1,
            "central_incomplete_generate_invocations": 0,
            "schema": "loom.pre_mapping.cli_evidence.1",
            "status": "completed_selection",
            "search_complete": True,
            "planning": planning,
        }
        replay = json.loads(VALID_DFG_REPORT)
        field = "native_allocator_runtime"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            def read_counts():
                path.write_text(json.dumps(d0))
                return read_d0_evidence(path)

            def read_replay():
                path.write_text(json.dumps(replay))
                return parse_dfg_simulation_report(path)

            self.assertEqual(read_counts().selected_root, root)
            self.assertIsNone(read_counts().native_allocator_runtime)
            self.assertIsNone(read_replay()[0].native_allocator_runtime)
            for projected in (True, False):
                runtime = dict(NATIVE_ALLOCATOR_RUNTIME)
                projection = runtime["projection_contract_digest"] if projected else None
                if not projected:
                    del runtime["projection_contract_digest"]
                selected[field] = replay[field] = runtime
                proof = read_counts()
                self.assertEqual(proof.selected_root, root)
                self.assertEqual(proof.native_allocator_runtime.projection_contract_digest, projection)
                self.assertEqual(read_replay()[0].native_allocator_runtime, proof.native_allocator_runtime)

            for malformed in (
                None,
                {key: value for key, value in NATIVE_ALLOCATOR_RUNTIME.items() if key != "ld_audit_empty"},
                {**NATIVE_ALLOCATOR_RUNTIME, "allocator_interposed": 0},
                {**NATIVE_ALLOCATOR_RUNTIME, "malloc_debug_loaded": True},
                {**NATIVE_ALLOCATOR_RUNTIME, "ld_audit_empty": False},
                {**NATIVE_ALLOCATOR_RUNTIME, "classifier_digest": "AB" * 32},
                {**NATIVE_ALLOCATOR_RUNTIME, "projection_contract_digest": None},
                {**NATIVE_ALLOCATOR_RUNTIME, "projection_contract_digest": "05" * 32},
                {**NATIVE_ALLOCATOR_RUNTIME, "libstdcxx_sha256": "05" * 32},
                {**NATIVE_ALLOCATOR_RUNTIME, "libstdcxx_path": "/old/../lib/libstdc++.so"},
                {**NATIVE_ALLOCATOR_RUNTIME, "libstdcxx_path": "relative/libstdc++.so"},
                {**NATIVE_ALLOCATOR_RUNTIME, "libstdcxx_path": "/lib/libstdc++.so\0"},
                {**NATIVE_ALLOCATOR_RUNTIME, "schema": "unknown"},
            ):
                with self.subTest(runtime=malformed):
                    selected[field] = replay[field] = malformed
                    with self.assertRaisesRegex(ValueError, "native allocator runtime"):
                        read_counts()
                    parsed, error = read_replay()
                    self.assertIsNone(parsed)
                    self.assertIn("native allocator runtime", error)

            selected[field] = replay[field] = NATIVE_ALLOCATOR_RUNTIME
            for replay_count in (0, True, 2):
                funnel["selected_candidates_with_functional_replay"] = replay_count
                with self.assertRaisesRegex(ValueError, "lacks selected functional replay"):
                    read_counts()
            funnel["selected_candidates_with_functional_replay"] = 1
            selected["unexpected"] = replay["unexpected"] = False
            with self.assertRaisesRegex(ValueError, "invalid selected"):
                read_counts()
            self.assertIn("unexpected fields", read_replay()[1])
            del selected["unexpected"], replay["unexpected"]

            for payload, read in ((d0, read_d0_evidence), (replay, parse_dfg_simulation_report)):
                path.write_text(json.dumps(payload).replace(
                    '"ld_audit_empty": true', '"ld_audit_empty": true, "ld_audit_empty": true'
                ))
                if read is read_d0_evidence:
                    with self.assertRaisesRegex(ValueError, "duplicate key"):
                        read(path)
                else:
                    self.assertIn("duplicate key", read(path)[1])


class CommandConstructionTest(CorpusGateTestBase):
    def test_compilation_environment_excludes_implicit_options(self) -> None:
        import corpus_compilation_environment

        with mock.patch.dict(os.environ, {
            "CCC_OVERRIDE_OPTIONS": "#O0",
            "CPATH": str(self.work / "foreign-headers"),
            "CPLUS_INCLUDE_PATH": str(self.work / "foreign-cxx-headers"),
            "CLANG_CONFIG_PATH": str(self.work / "foreign-configs"),
            "CFLAGS": "-ffast-math",
            "SOURCE_DATE_EPOCH": "999",
        }):
            env = corpus_compilation_environment.environment()
        for name in ("CCC_OVERRIDE_OPTIONS", "CPATH", "CPLUS_INCLUDE_PATH",
                     "CLANG_CONFIG_PATH", "CFLAGS"):
            self.assertNotIn(name, env)
        self.assertEqual(env["CLANG_NO_DEFAULT_CONFIG"], "1")
        self.assertEqual(env["SOURCE_DATE_EPOCH"], "0")
        for flags in (("--config=foreign.cfg",), ("--config", "foreign.cfg"),
                      ("@foreign.rsp",), ("-Wl,@foreign.rsp",),
                      ("-Wl,--as-needed,@foreign.rsp,-O1",),
                      ("-Wa,@foreign.rsp",), ("-Wp,@foreign.rsp",),
                      ("-Xlinker", "@foreign.rsp"),
                      ("-Xlinker=@foreign.rsp",),
                      ("--for-linker=@foreign.rsp",),
                      ("--for-linker", "@foreign.rsp"),
                      ("-Xclang=@foreign.rsp",), ("-Xclangas=@foreign.rsp",),
                      ("-mllvm=@foreign.rsp",),
                      ("-Xthinlto-distributor=--verbose,@foreign.rsp",),
                      ("-Wl,--config=foreign.cfg",)):
            with self.assertRaisesRegex(ValueError, "explicit flags"):
                corpus_compilation_environment.validate_flags(flags)
        corpus_compilation_environment.validate_flags(
            ("-Wl,--as-needed,-O1", "--for-linker=--gc-sections",
             "-Xlinker", "--gc-sections", "-mllvm=-inline-threshold=100", "-lm")
        )

    def toolchain(self) -> corpus_gate.Toolchain:
        return corpus_gate.Toolchain(
            cc=self.tool_paths["cc"],
            cxx=self.tool_paths["cxx"],
            raise_tool=self.tool_paths["raise"],
            raise_opt=self.tool_paths["opt"],
            pre_mapping=self.tool_paths["pre_mapping"],
            dfg_run=self.tool_paths["dfg_run"],
            lld=self.tool_paths["lld"],
            payload=self.tool_paths["payload"],
            llvm_dis=self.tool_paths["llvm_dis"],
            sysroot=self.sysroot,
            gcc_toolchain=self.gcc_toolchain,
        )

    def test_exact_target_and_sysroot_compile_command(self) -> None:
        toolchain = self.toolchain()
        external_root = self.work / "externals"
        source = (
            external_root
            / "cmsis-dsp"
            / "Source"
            / "BasicMathFunctions"
            / "arm_abs_f32.c"
        )
        output = self.out_dir / "arm_abs_f32.ll"
        command = corpus_gate.compile_command(
            toolchain,
            corpus_gate.suite_compile_flags("cmsis-dsp", external_root),
            source,
            output,
        )
        self.assertEqual(
            command,
            [
                self.tool_paths["cc"],
                "--target=riscv64-unknown-elf",
                "-march=rv64imafdc_zicsr_zifencei",
                "-mabi=lp64d",
                "-mcmodel=medany",
                f"--sysroot={self.sysroot}",
                f"--gcc-toolchain={self.gcc_toolchain}",
                "-D__GNUC_PYTHON__",
                f"-I{external_root / 'cmsis-dsp' / 'Include'}",
                f"-I{external_root / 'cmsis-dsp' / 'PrivateInclude'}",
                "-emit-llvm",
                "-S",
                "-O1",
                "-gline-tables-only",
                str(source),
                "-o",
                str(output),
            ],
        )

    def test_cxx_source_uses_cxx_driver(self) -> None:
        toolchain = self.toolchain()
        command = corpus_gate.compile_command(
            toolchain,
            [],
            ROOT / "test" / "app" / "axpy" / "main_func.cpp",
            self.out_dir / "main_func.ll",
        )
        self.assertEqual(command[0], self.tool_paths["cxx"])

    def test_standard_float16_profile_preserves_target_and_uses_standard_type(
        self,
    ) -> None:
        toolchain = self.toolchain()
        external_root = self.work / "externals"
        source = (
            external_root
            / "cmsis-dsp"
            / "Source"
            / "BasicMathFunctions"
            / "arm_abs_f16.c"
        )
        command = corpus_gate.compile_command(
            toolchain,
            corpus_gate.suite_compile_flags(
                "cmsis-dsp",
                external_root,
                target_profile="riscv64-standard-float16",
            ),
            source,
            self.out_dir / "arm_abs_f16.ll",
        )

        self.assertIn("--target=riscv64-unknown-elf", command)
        self.assertIn("-march=rv64imafdc_zicsr_zifencei", command)
        self.assertIn("-mabi=lp64d", command)
        self.assertIn("-D__ARM_FP16_FORMAT_IEEE=1", command)
        self.assertIn("-D__fp16=_Float16", command)

    def test_dfg_sim_command_binds_target_and_outputs(self) -> None:
        config = self.out_dir / "resolved-config.yaml"
        protocol = ("arm_abs_f32",)
        command = corpus_gate.dfg_sim_command(
            self.toolchain(),
            self.out_dir / "target.ll",
            self.out_dir / "store",
            self.out_dir / "program.dfg.mlir",
            self.out_dir / "simulation.json",
            3,
            corpus_gate.DfgExecutionLimits(400, 500, 600),
            corpus_gate.DEFAULT_DFG_SIMULATION_TIMEOUT_SECONDS,
            protocol,
            config,
            expected_entry_result=0,
        )
        self.assertEqual(
            command,
            [
                self.tool_paths["dfg_run"],
                f"--loom-accel-profile={config}",
                f"--artifact-store={self.out_dir / 'store'}",
                f"--canonical-output={self.out_dir / 'program.dfg.mlir'}",
                f"--output={self.out_dir / 'simulation.json'}",
                "--candidate-jobs=3",
                "--max-event-steps=400",
                "--max-event-count=500",
                "--max-capture-bytes=600",
                "--max-simulation-wall-seconds="
                f"{corpus_gate.DEFAULT_DFG_SIMULATION_TIMEOUT_SECONDS}",
                "--expected-entry-result=0",
                "--operator-protocol-symbol=arm_abs_f32",
                str(self.out_dir / "target.ll"),
            ],
        )

    def test_dfg_report_requires_exact_substantive_projection(self) -> None:
        report = self.out_dir / "simulation.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(VALID_DFG_REPORT)
        parsed, defect = corpus_gate.parse_dfg_simulation_report(report)
        self.assertIsNone(defect)
        self.assertEqual(parsed.graphs, 1)
        self.assertEqual(parsed.operation_firings, {"arith.addi": 4})
        self.assertEqual(parsed.canonical_dataflow_identity, "03" * 32)
        self.assertEqual(parsed.simulation_workload_identity, "04" * 32)
        self.assertEqual(parsed.simulation_runtime_input_identity, "05" * 32)
        self.assertEqual(parsed.execution_terminal, "retired")

        payload = json.loads(VALID_DFG_REPORT)
        payload["memory_bytes_compared"] = 0
        payload["value_lanes_compared"] = 1
        report.write_text(json.dumps(payload))
        parsed, defect = corpus_gate.parse_dfg_simulation_report(report)
        self.assertIsNone(defect)
        self.assertEqual(parsed.value_lanes_compared, 1)

        payload["value_lanes_compared"] = 0
        report.write_text(json.dumps(payload))
        parsed, defect = corpus_gate.parse_dfg_simulation_report(report)
        self.assertIsNone(parsed)
        self.assertIn("substantive", defect)

    def namespace(self, **overrides: object) -> argparse.Namespace:
        values: dict[str, object] = {
            "sysroot": None,
            "gcc_toolchain": None,
            "riscv_gcc": None,
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def make_fake_gcc(self) -> tuple[str, Path]:
        root = self.work / "fake-toolchain-root"
        sysroot = root / corpus_gate.TARGET_TRIPLE
        (sysroot / "include").mkdir(parents=True)
        (sysroot / "include" / "stdint.h").write_text("/* newlib */\n")
        install = root / "lib" / "gcc" / corpus_gate.TARGET_TRIPLE / "15.2.0"
        install.mkdir(parents=True)
        gcc = root / "bin" / corpus_gate.RISCV_GCC_NAME
        gcc.parent.mkdir(parents=True)
        make_executable(
            gcc,
            "#!/usr/bin/env bash\n"
            'if [[ "$*" == "-print-sysroot" ]]; then\n'
            f'  echo "{root}/bin/../{corpus_gate.TARGET_TRIPLE}"\n'
            'elif [[ "$*" == "-print-search-dirs" ]]; then\n'
            f'  echo "install: {root}/bin/../lib/gcc/{corpus_gate.TARGET_TRIPLE}/15.2.0/"\n'
            "else\n"
            "  exit 1\n"
            "fi\n",
        )
        return str(gcc), root

    def test_sysroot_and_toolchain_derive_from_real_gcc(self) -> None:
        gcc, root = self.make_fake_gcc()
        toolchain = corpus_gate.resolve_toolchain(self.namespace(riscv_gcc=gcc))
        self.assertEqual(toolchain.sysroot, root / corpus_gate.TARGET_TRIPLE)
        self.assertEqual(toolchain.gcc_toolchain, root)

    def test_explicit_sysroot_and_toolchain_win_over_derivation(self) -> None:
        gcc, root = self.make_fake_gcc()
        toolchain = corpus_gate.resolve_toolchain(
            self.namespace(
                sysroot=str(self.sysroot),
                gcc_toolchain=str(self.gcc_toolchain),
                riscv_gcc=gcc,
            )
        )
        self.assertEqual(toolchain.sysroot, self.sysroot.resolve())
        self.assertEqual(toolchain.gcc_toolchain, self.gcc_toolchain.resolve())
        toolchain = corpus_gate.resolve_toolchain(
            self.namespace(sysroot=str(self.sysroot), riscv_gcc=gcc)
        )
        self.assertEqual(toolchain.sysroot, self.sysroot.resolve())
        self.assertEqual(toolchain.gcc_toolchain, root)

    def test_unavailable_toolchain_fails_honestly(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": str(self.tools)}):
            with self.assertRaisesRegex(
                corpus_gate.GateConfigError, "RISC-V cross sysroot"
            ):
                corpus_gate.resolve_toolchain(self.namespace())
        with self.assertRaisesRegex(
            corpus_gate.GateConfigError, "not a configured RISC-V cross sysroot"
        ):
            corpus_gate.resolve_toolchain(
                self.namespace(
                    sysroot=str(self.work / "empty-sysroot"),
                    gcc_toolchain=str(self.gcc_toolchain),
                )
            )


class DeterministicResultsTest(CorpusGateTestBase):
    def normalize_human(self, text: str) -> str:
        text = re.sub(
            r"\(\d+ source\(s\), \d+\.\d+s wall, \d+\.\d+s CPU, "
            r"\d+\.\d+ MiB peak RSS\)",
            "(SOURCES)",
            text,
        )
        text = re.sub(r"in \d+\.\d+s", "in DURATION", text)
        return re.sub(r"jobs=\d+", "jobs=N", text)

    def test_repeated_runs_and_job_counts_preserve_results(self) -> None:
        selection = [
            "--case",
            AXPY_WORKLOAD_ID,
            "--case",
            VECADD_WORKLOAD_ID,
        ]
        runs: list[tuple[str, list[str], list[str]]] = []
        for jobs in ("1", "4", "1"):
            exit_code, human, summary = self.run_gate(
                *selection, "--stage", "s0", "--jobs", jobs
            )
            self.assertEqual(exit_code, 0)
            identities = [case["identity"] for case in summary["cases"]]
            statuses = [case["status"] for case in summary["cases"]]
            runs.append((self.normalize_human(human), identities, statuses))
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        self.assertEqual(
            runs[0][1],
            [
                AXPY_WORKLOAD_ID,
                VECADD_WORKLOAD_ID,
            ],
        )

    def test_d0_repeated_runs_preserve_results_and_counts(self) -> None:
        selection = ["--case", AXPY_WORKLOAD_ID]
        runs: list[tuple[str, str, str, int, int]] = []
        for jobs in ("1", "4", "1"):
            exit_code, human, summary = self.run_gate(
                *selection, "--stage", "d0", "--jobs", jobs
            )
            self.assertEqual(exit_code, 0)
            case = summary["cases"][0]
            runs.append(
                (
                    self.normalize_human(human),
                    case["identity"],
                    case["status"],
                    case["graphs"],
                    case["actors"],
                )
            )
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])

    def test_d0_candidate_workers_are_forwarded_and_reported(self) -> None:
        config = self.work / "resolved-config.yaml"
        config.write_text(
            "dse:\n  structured_ownership:\n    scope_expansion_limit: 16\n"
        )
        exit_code, human, summary = self.run_gate(
            "--case",
            AXPY_WORKLOAD_ID,
            "--stage",
            "d0",
            "--jobs",
            "1",
            "--candidate-jobs",
            "3",
            "--loom-accel-profile",
            str(config),
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(summary["candidate_jobs"], 3)
        self.assertEqual(summary["acceleration_profile"], str(config.resolve()))
        self.assertIn("candidate-jobs=3", human)
        self.assertIn(f"acceleration-profile={config.resolve()}", human)
        pre_mapping = [
            line
            for line in self.invocation_lines()
            if line.split(" ", 1)[0].endswith("stub-pre-mapping")
        ]
        self.assertEqual(len(pre_mapping), 1)
        self.assertTrue(
            all("--candidate-jobs=3" in invocation for invocation in pre_mapping)
        )
        self.assertTrue(
            all(
                f"--loom-accel-profile={config.resolve()}" in invocation
                for invocation in pre_mapping
            )
        )

    def test_d0_builtin_acceleration_profile_is_forwarded(self) -> None:
        exit_code, human, summary = self.run_gate(
            "--case",
            AXPY_WORKLOAD_ID,
            "--stage",
            "d0",
            "--jobs",
            "1",
            "--loom-accel-profile",
            "quick_explore",
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(summary["acceleration_profile"], "quick_explore")
        self.assertIn("acceleration-profile=quick_explore", human)
        pre_mapping = [
            line
            for line in self.invocation_lines()
            if line.split(" ", 1)[0].endswith("stub-pre-mapping")
        ]
        self.assertEqual(len(pre_mapping), 1)
        self.assertIn("--loom-accel-profile=quick_explore", pre_mapping[0])


class TimeoutCleanupTest(CorpusGateTestBase):
    def test_deadline_kills_the_case_process_group(self) -> None:
        pgid_file = self.work / "pgid"
        os.environ["STUB_BEHAVIOR"] = "sleep"
        os.environ["STUB_PGID_FILE"] = str(pgid_file)
        started = time.monotonic()
        exit_code, _, summary = self.run_gate(
            "--case",
            "cmsis-dsp:BasicMathFunctions/arm_abs_f32.c",
            "--stage",
            "llvm",
            "--jobs",
            "1",
            "--case-timeout",
            "0.5",
        )
        elapsed = time.monotonic() - started
        self.assertEqual(exit_code, 1)
        self.assertLess(elapsed, 30.0)
        result = summary["cases"][0]
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["category"], "timeout")
        self.assertIn("killed process group", result["detail"])

        pgid = int(pgid_file.read_text().strip())
        # The whole group, including the grandchild sleep, is gone. Killed
        # grandchildren may linger as zombies for a moment, so poll briefly.
        group_gone = False
        for _ in range(100):
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                group_gone = True
                break
            time.sleep(0.05)
        self.assertTrue(group_gone, f"process group {pgid} leaked")
        os.environ.pop("STUB_BEHAVIOR", None)


class NoFailureAsPassTest(CorpusGateTestBase):
    def assert_every_requested_case_fails(
        self, exit_code: int, summary: dict[str, object], category: str
    ) -> None:
        self.assertEqual(exit_code, 1)
        self.assertEqual(summary["passed"], 0)
        self.assertEqual(summary["failed"], summary["case_count"])
        self.assertEqual(
            summary["failure_categories"], {category: summary["case_count"]}
        )
        for case in summary["cases"]:
            self.assertEqual(case["status"], "fail")
            self.assertEqual(case["category"], category)
            self.assertIsInstance(case["detail"], str)

    def test_compile_failure_fails_the_gate(self) -> None:
        os.environ["STUB_FAIL_SUFFIX"] = ".o"
        exit_code, human, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "s0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "compile")
        self.assertIn("[corpus-gate] FAIL", human)

    def test_fabricated_llvm_artifact_fails_the_gate(self) -> None:
        os.environ["STUB_CORRUPT_SUFFIX"] = ".ll"
        exit_code, _, summary = self.run_gate(
            "--case", "cmsis-dsp:BasicMathFunctions/arm_abs_f32.c", "--stage", "llvm"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "llvm-artifact")

    def test_fabricated_s0_artifact_fails_the_gate(self) -> None:
        os.environ["STUB_CORRUPT_SUFFIX"] = ".scf.mlir"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "s0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "s0-artifact")

    def test_raise_and_verify_failures_fail_the_gate(self) -> None:
        os.environ["STUB_FAIL_SUFFIX"] = ".scf.mlir"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "s0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "raise")

        os.environ.pop("STUB_FAIL_SUFFIX", None)
        os.environ["STUB_FAIL_INPUT_SUFFIX"] = ".scf.mlir"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "s0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "verify")

    def test_pre_mapping_failure_fails_the_gate(self) -> None:
        os.environ["STUB_FAIL_SUFFIX"] = ".dfg.mlir"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "d0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "pre-mapping")

    def test_fabricated_d0_artifact_fails_the_gate(self) -> None:
        os.environ["STUB_CORRUPT_SUFFIX"] = ".dfg.mlir"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "d0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "d0-artifact")

    def test_malformed_d0_counts_fail_the_gate(self) -> None:
        os.environ["STUB_CORRUPT_SUFFIX"] = ".counts.json"
        exit_code, _, summary = self.run_gate(
            "--case", AXPY_WORKLOAD_ID, "--stage", "d0"
        )
        self.assert_every_requested_case_fails(exit_code, summary, "d0-artifact")

    def test_d0_counts_reject_undeclared_fields(self) -> None:
        counts = self.work / "counts.json"
        payload = {field: 0 for field in corpus_gate.PRE_MAPPING_COUNT_FIELDS}
        payload["other"] = 0
        counts.write_text(json.dumps(payload) + "\n")
        parsed, defect = corpus_gate.parse_d0_counts(counts)
        self.assertIsNone(parsed)
        self.assertIn("unexpected fields", defect)

    def test_d0_counts_require_completed_current_schema(self) -> None:
        path = self.work / "counts.json"
        counts = {
            **dict.fromkeys(corpus_gate.PRE_MAPPING_COUNT_FIELDS, 0),
            "actors": 1,
            "graphs": 1,
            "central_incomplete_generate_invocations": 0,
            "schema": "loom.pre_mapping.cli_evidence.1",
            "status": "completed_selection",
            "search_complete": True,
            "planning": None,
        }
        path.write_text(json.dumps(counts))
        self.assertEqual(corpus_gate.parse_d0_counts(path)[0]["actors"], 1)
        for change, defect in (
            ({"schema": "NOT_A_SCHEMA"}, "unrecognized"),
            ({"status": "incomplete"}, "completed selection"),
            ({"actors": True}, "non-negative integer"),
            ({"central_incomplete_generate_invocations": 1}, "completeness"),
            ({"planning": {}}, "Generate provenance"),
        ):
            with self.subTest(change=change):
                path.write_text(json.dumps({**counts, **change}))
                parsed, error = corpus_gate.parse_d0_counts(path)
                self.assertIsNone(parsed)
                self.assertIn(defect, error)


if __name__ == "__main__":
    unittest.main()
