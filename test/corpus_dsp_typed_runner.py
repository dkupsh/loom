"""Source projection of the pinned CMSIS-DSP embedded runner."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
import json
import re
import shlex
from pathlib import Path

from corpus_d0_provenance import _tree_digest, file_digest
from corpus_inventory import CmsisDspWorkloadProducer, ProgramWorkload
from corpus_workload_errors import WorkloadProviderError


FRAMEWORK_SOURCES = (
    "ArrayMemory", "Calibrate", "Error", "FPGA", "Generators",
    "IORunner", "Pattern", "PatternMgr", "Test", "Timing",
)
RECIPE = "loom.cmsis-dsp.embedded-typed-runner.1"
EXPANDED_RECIPE = "loom.cmsis-dsp.embedded-typed-runner.2"
PINNED_SOURCE = "d1db7c1a5824727b42c299532ae77d2787c44d41a08e43fc99ebc9a4e87384fe"


class SuiteBinding(Enum):
    BASIC_F16 = "BasicTestsF16"
    BASIC_F64 = "BasicTestsF64"
    BAYES_F16 = "BayesF16"
    BAYES_F32 = "BayesF32"
    BINARY_MATRIX_Q15 = "BinaryTestsQ15"
    BINARY_MATRIX_Q31 = "BinaryTestsQ31"
    COMPLEX_F16 = "ComplexTestsF16"
    COMPLEX_F32 = "ComplexTestsF32"
    COMPLEX_F64 = "ComplexTestsF64"
    COMPLEX_Q15 = "ComplexTestsQ15"
    COMPLEX_Q31 = "ComplexTestsQ31"
    DISTANCE_F16 = "DistanceTestsF16"
    DISTANCE_F32 = "DistanceTestsF32"
    DISTANCE_F64 = "DistanceTestsF64"
    DISTANCE_U32 = "DistanceTestsU32"
    FAST_MATH_F16 = "FastMathF16"
    FAST_MATH_F32 = "FastMathF32"
    FAST_MATH_Q15 = "FastMathQ15"
    FAST_MATH_Q31 = "FastMathQ31"
    INTERPOLATION_F16 = "InterpolationTestsF16"
    INTERPOLATION_F32 = "InterpolationTestsF32"
    INTERPOLATION_Q15 = "InterpolationTestsQ15"
    INTERPOLATION_Q31 = "InterpolationTestsQ31"
    INTERPOLATION_Q7 = "InterpolationTestsQ7"
    MISC_FILTERING_F16 = "MISCF16"
    MISC_FILTERING_F32 = "MISCF32"
    MISC_FILTERING_Q15 = "MISCQ15"
    MISC_FILTERING_Q31 = "MISCQ31"
    MISC_FILTERING_Q7 = "MISCQ7"
    QUATERNION_F32 = "QuaternionTestsF32"
    STATISTICS_F16 = "StatsTestsF16"
    STATISTICS_F32 = "StatsTestsF32"
    STATISTICS_F64 = "StatsTestsF64"
    STATISTICS_Q15 = "StatsTestsQ15"
    STATISTICS_Q31 = "StatsTestsQ31"
    STATISTICS_Q7 = "StatsTestsQ7"
    SUPPORT_BARYCENTER_F16 = "SupportBarTestsF16"
    SUPPORT_BARYCENTER_F32 = "SupportBarTestsF32"
    SUPPORT_F16 = "SupportTestsF16"
    SUPPORT_F32 = "SupportTestsF32"
    SUPPORT_F64 = "SupportTestsF64"
    SUPPORT_Q15 = "SupportTestsQ15"
    SUPPORT_Q31 = "SupportTestsQ31"
    SUPPORT_Q7 = "SupportTestsQ7"
    UNARY_MATRIX_F16 = "UnaryTestsF16"
    UNARY_MATRIX_F32 = "UnaryTestsF32"
    UNARY_MATRIX_F64 = "UnaryTestsF64"
    UNARY_MATRIX_Q15 = "UnaryTestsQ15"
    UNARY_MATRIX_Q31 = "UnaryTestsQ31"
    UNARY_MATRIX_Q7 = "UnaryTestsQ7"

    @property
    def recipe(self) -> str:
        if self in (SuiteBinding.BASIC_F64, SuiteBinding.STATISTICS_F16):
            return RECIPE
        return EXPANDED_RECIPE


_SUITE_CLASSES = frozenset(binding.value for binding in SuiteBinding)

# The pinned test bodies call these public symbols under different test names.
# The pair is local to the concrete suite and remains subject to manifest equality.
_PROTOCOL_OVERRIDES = {
    SuiteBinding.FAST_MATH_F16: {
        "test_atan2_scalar_f16": "arm_atan2_f16",
        "test_inverse_f16": "arm_vinverse_f16",
    },
    SuiteBinding.FAST_MATH_F32: {"test_atan2_scalar_f32": "arm_atan2_f32"},
    SuiteBinding.FAST_MATH_Q15: {"test_atan2_scalar_q15": "arm_atan2_q15"},
    SuiteBinding.FAST_MATH_Q31: {"test_atan2_scalar_q31": "arm_atan2_q31"},
    SuiteBinding.QUATERNION_F32: {
        "test_quaternion_prod_single_f32": "arm_quaternion_product_single_f32",
    },
    SuiteBinding.SUPPORT_F16: {
        "test_f16_f64": "arm_f16_to_f64",
        "test_f16_f32": "arm_f16_to_float",
        "test_f16_q15": "arm_f16_to_q15",
        "test_f64_f16": "arm_f64_to_f16",
        "test_f32_f16": "arm_float_to_f16",
        "test_q15_f16": "arm_q15_to_f16",
    },
    SuiteBinding.SUPPORT_Q15: {
        "test_q15_f64": "arm_q15_to_f64",
        "test_q15_float": "arm_q15_to_float",
        "test_q15_q31": "arm_q15_to_q31",
        "test_q15_q7": "arm_q15_to_q7",
    },
    SuiteBinding.SUPPORT_Q31: {
        "test_q31_f64": "arm_q31_to_f64",
        "test_q31_float": "arm_q31_to_float",
        "test_q31_q15": "arm_q31_to_q15",
        "test_q31_q7": "arm_q31_to_q7",
    },
    SuiteBinding.SUPPORT_Q7: {
        "test_q7_f64": "arm_q7_to_f64",
        "test_q7_float": "arm_q7_to_float",
        "test_q7_q15": "arm_q7_to_q15",
        "test_q7_q31": "arm_q7_to_q31",
    },
    SuiteBinding.UNARY_MATRIX_F16: {"test_mat_cholesky_dpo_f16": "arm_mat_cholesky_f16"},
    SuiteBinding.UNARY_MATRIX_F32: {"test_mat_cholesky_dpo_f32": "arm_mat_cholesky_f32"},
    SuiteBinding.UNARY_MATRIX_F64: {"test_mat_cholesky_dpo_f64": "arm_mat_cholesky_f64"},
}


def applies(workload: ProgramWorkload) -> bool:
    producer = workload.producer
    return (
        isinstance(producer, CmsisDspWorkloadProducer)
        and producer.test_class in _SUITE_CLASSES
        and producer.selector_kind == "official"
        and len(workload.protocol) == 1
    )


def verify_source(testing: Path) -> None:
    if _tree_digest(testing.parent) != PINNED_SOURCE:
        raise WorkloadProviderError("CMSIS-DSP typed runner upstream source closure differs")


def verify_selection(workload: ProgramWorkload, authority: ProgramWorkload | None) -> None:
    producer = workload.producer
    if (
        workload != authority
        or not applies(workload)
        or not isinstance(producer, CmsisDspWorkloadProducer)
        or not producer.test_method.startswith("test_")
        or workload.entry_symbol != "main"
    ):
        raise WorkloadProviderError("CMSIS-DSP typed runner manifest selection differs")
    aliases = _PROTOCOL_OVERRIDES.get(SuiteBinding(producer.test_class), {})
    method = producer.test_method
    if workload.protocol[0].symbol != aliases.get(method, "arm_" + method.removeprefix("test_")):
        raise WorkloadProviderError("CMSIS-DSP typed runner manifest protocol differs")


@dataclass(frozen=True)
class TypedRunner:
    sources: tuple[Path, ...]
    include: Path
    recipe_sha256: str


def _descriptor_bytes(path: Path) -> bytes:
    contents = path.read_text().partition("testDesc[]={")[2].partition("};")[0]
    try:
        return bytes(
            ord(ast.literal_eval(token)) if token.startswith("'") else int(token)
            for token in re.findall(r"'(?:\\.|[^'\\])'|[^,\s]+", contents)
        )
    except (ValueError, TypeError, SyntaxError) as exc:
        raise WorkloadProviderError("CMSIS-DSP typed runner driver is invalid") from exc


def _verify_driver(path: Path, chain, leaf, kinds) -> None:
    remaining = _descriptor_bytes(path)
    offset = 0

    def take(size: int) -> bytes:
        nonlocal offset
        value = remaining[offset:offset + size]
        if len(value) != size:
            raise WorkloadProviderError("CMSIS-DSP typed runner driver is truncated")
        offset += size
        return value

    def number() -> int:
        return int.from_bytes(take(4), "little")

    def string() -> str:
        end = remaining.find(b"\0", offset)
        if end < 0:
            raise WorkloadProviderError("CMSIS-DSP typed runner driver string is truncated")
        return take(end - offset + 1)[:-1].decode("ascii")

    def expect(actual, expected) -> None:
        if actual != expected:
            raise WorkloadProviderError("CMSIS-DSP typed runner driver differs from descriptor")

    for node in (*chain, leaf):
        expect((number(), number()), (node.kind, node.id))
        parameter = node.data.get("PARAMID")
        if parameter is None:
            expect(take(1), b"n")
        else:
            expect(take(1), b"y")
            parameter_ids = node.parameterToID or node.parent.parameterToID
            expect(number(), parameter_ids[parameter])
        expect(take(1), b"y" if node.path else b"n")
        if node.path:
            expect(string(), node.path)
        if node.kind != kinds.SUITE:
            continue
        expect(number(), len(node.params.full) if node.params else 0)
        expect(number(), len(node.patterns))
        take(8 * len(node.patterns))
        expect(number(), len(node.outputs))
        for _, output in node.outputs:
            expect(string(), output.strip())
        expect(number(), len(node.parameters))
        for kind, _, values in node.parameters:
            if kind == kinds.PARAMFILE:
                expect(take(1), b"p")
                take(8)
                continue
            expect(kind, kinds.PARAMGEN)
            expect(take(1), b"g")
            expect(number(), 1)
            input_count, output_count, dimensions = number(), number(), number()
            expect(dimensions, len(values))
            expected_input, expected_output = 0, 1
            for dimension in values:
                entries = dimension["INTS"]
                expect(number(), len(entries))
                expect([number() for _ in entries], [value & 0xffffffff for value in entries])
                expected_input += len(entries) + 1
                expected_output *= len(entries)
            expect((input_count, output_count), (expected_input, expected_output))
    expect(offset, len(remaining))


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    if source.count(old) != count:
        raise WorkloadProviderError(f"CMSIS-DSP typed runner could not bind {old!r}")
    return source.replace(old, new)


def _tokens(source: str) -> str:
    return "".join(source.split())


def _verify_suite_header(path: Path, suite: str) -> None:
    # The pinned declaration has one direct Suite base and uses its original
    # setup and teardown overrides. Before/after-suite and accept are inherited.
    header = path.read_text()
    header = re.sub(r"/\*.*?\*/|//[^\n]*", "", header, flags=re.DOTALL)
    if (
        re.findall(r"\bclass\s+(\w+)\s*:\s*public\s+Client::Suite\s*\{", header) != [suite]
        or len(re.findall(r"\bvirtual\b", header)) != 2
        or re.findall(r"\bvirtual\s+void\s+(\w+)\s*\(", header) != ["setUp", "tearDown"]
        or re.search(r"\b(beforeSuite|afterSuite|accept|override|final)\b|~\s*" + suite, header)
        or re.findall(r'^\s*#\s*include\s+"(\w+_decl\.h)"', header, re.MULTILINE)
        != [f"{suite}_decl.h"]
    ):
        raise WorkloadProviderError(f"CMSIS-DSP typed runner suite declaration differs: {suite}")


def _suite_source_inputs(testing: Path, suite: str) -> dict[str, str]:
    paths = (Path("Include/Tests") / f"{suite}.h", Path("Source/Tests") / f"{suite}.cpp")
    return {path.as_posix(): file_digest(testing / path) for path in paths}


def _binding(producer, tree, kinds, generated: Path) -> tuple[list[str], int]:
    chain = []
    while tree.kind == kinds.GROUP:
        chain.append(tree)
        if len(tree.children) != 1:
            raise WorkloadProviderError("CMSIS-DSP typed runner requires one group child")
        tree = tree.children[0]
    if tree.kind != kinds.SUITE or len(tree.children) != 1:
        raise WorkloadProviderError("CMSIS-DSP typed runner requires one suite and test")
    chain.append(tree)
    leaf = tree.children[0]
    suite, method = producer.test_class, producer.test_method
    classes = [node.data["class"] for node in chain]
    if (
        leaf.kind != kinds.TEST or leaf.children or leaf.data["class"] != method
        or classes[0] != "Root" or classes[-1] != suite
        or len(set(classes)) != len(classes)
        or any(node.data["deprecated"] for node in (*chain, leaf))
        or any(not re.fullmatch(r"[a-zA-Z_]\w*", name, re.ASCII) for name in (*classes, method))
    ):
        raise WorkloadProviderError("CMSIS-DSP typed runner descriptor binding differs")

    expected_groups = f'#include "Test.h"\n#include "Pattern.h"\n#include "{suite}.h"\n'
    for parent, child in reversed(list(zip(chain[:-1], chain[1:], strict=True))):
        parent_class, child_class = parent.data["class"], child.data["class"]
        member = child_class + "Var"
        expected_groups += f"""
class {parent_class} : public Client::Group {{
public:
  {parent_class}(Testing::testID_t id):Client::Group(id),{member}({child.id})
  {{ this->addContainer(&{member}); }}
private:
  {child_class} {member};
}};
"""
    expected_suite = f"""
#include "Test.h"
#include "{suite}.h"
{suite}::{suite}(Testing::testID_t id):Client::Suite(id) {{
  this->addTest({leaf.id},(Client::test)&{suite}::{method});
}}
"""
    for relative, expected in (
        ("GeneratedInclude/TestDesc.h", expected_groups),
        ("GeneratedSource/TestDesc.cpp", expected_suite),
    ):
        if _tokens((generated / relative).read_text()) != _tokens(expected):
            raise WorkloadProviderError(f"CMSIS-DSP typed registration differs: {relative}")
    _verify_driver(generated / "GeneratedInclude" / "TestDrive.h", chain, leaf, kinds)
    return classes, leaf.id


def _pattern_manager(headers: dict[str, str], source: str) -> str:
    header = headers["Test.h"]
    memory_header = headers["ArrayMemory.h"]
    declaration = re.search(r"class ArrayMemory:public Client::Memory\n\{.*?\n\};", memory_header, re.DOTALL)
    if declaration is None:
        raise WorkloadProviderError("CMSIS-DSP typed ArrayMemory declaration differs")
    memory_class = declaration.group()
    headers["ArrayMemory.h"] = _replace(memory_header, memory_class, "")
    header = _replace(header, "class PatternMgr\n{",
                      memory_class + "\n\nclass FPGA;\n\nclass PatternMgr\n{")
    header = _replace(header, "PatternMgr(IO*,Memory*);", "PatternMgr(FPGA*,ArrayMemory*);")
    header = _replace(header, "    IO *m_io;", "    FPGA *m_io;")
    header = _replace(header, "    Memory *m_mem;", "    ArrayMemory *m_mem;")
    headers["Test.h"] = header.replace("m_mem->", "m_mem->ArrayMemory::")
    source = _replace(source, '#include "Test.h"', '#include "Test.h"\n#include "FPGA.h"')
    source = _replace(source, "PatternMgr::PatternMgr(IO* io, Memory *mem)",
                      "PatternMgr::PatternMgr(FPGA* io, ArrayMemory *mem)")
    return source.replace("m_io->", "m_io->FPGA::").replace("m_mem->", "m_mem->ArrayMemory::")


def _runner(source: str, header: str, suite: str) -> tuple[str, str]:
    suite_start = source.index("      Testing::TestStatus IORunner::run(Suite *s)")
    group_start = source.index("      /** Read driver data to control execution of a group")
    calibration = source[:suite_start]
    calibration = _replace(calibration, "        Client::Suite *s=(Client::Suite *)&c;\n", "")
    calibration = _replace(calibration, "        Client::test t = (Client::test)&Calibrate::empty;\n", "")
    calibration = _replace(calibration, "(s->*t)();", "c.Calibrate::empty();", 2)
    calibration = _replace(calibration, '#include "Test.h"', f'#include "Test.h"\n#include "FPGA.h"\n#include "{suite}.h"')
    calibration = _replace(calibration, "IORunner::IORunner(IO *io,PatternMgr *mgr,  Testing::RunningMode",
                           "IORunner::IORunner(FPGA *io,PatternMgr *mgr,  Testing::RunningMode")
    calibration = _replace(calibration, "IORunner::IORunner(IO *io,PatternMgr *mgr):",
                           "IORunner::IORunner(FPGA *io,PatternMgr *mgr):")
    header = _replace(header, '      IORunner(IO*,PatternMgr*);', '      IORunner(FPGA*,PatternMgr*);')
    header = _replace(header, 'namespace Client', f'class {suite};\n\nnamespace Client')
    header = _replace(header, '      IORunner(IO*,PatternMgr*, Testing::RunningMode);',
                      '      IORunner(FPGA*,PatternMgr*, Testing::RunningMode);')
    header = _replace(header, "      IO *m_io;", "      FPGA *m_io;")
    header = _replace(header, "     private:", f"      Testing::TestStatus runSelected(::{suite} *s);\n     private:")
    original = source[suite_start:group_start]
    typed = _replace(original, "IORunner::run(Suite *s)", f"IORunner::runSelected(::{suite} *s)")
    typed = _replace(typed, "test t = s->getTest(i);", "(void)s->getTest(i);")
    typed = _replace(typed, "(s->*t)();", "s->loomSelectedTest();", 2)
    for method in ("beforeSuite", "setUp", "tearDown", "afterSuite"):
        typed = _replace(typed, f"s->{method}(", f"s->{suite}::{method}(")
    typed = typed.replace("m_io->", "m_io->FPGA::")
    return calibration + original + typed + source[group_start:], header


def _group_routines(source: str, chain: list[str]) -> str:
    start = source.index("      Testing::TestStatus IORunner::run(Group *g)")
    end = source.rindex("\n}")
    body = source[start:end].strip()
    functions = []
    for group, child in reversed(list(zip(chain[:-1], chain[1:], strict=True))):
        routine = _replace(
            body, "Testing::TestStatus IORunner::run(Group *g)",
            f"static Testing::TestStatus run{group}({group} *g, Client::IORunner &runner, Client::FPGA &io)",
        )
        routine = routine.replace("m_io->", "io.FPGA::")
        routine = _replace(routine, "TestContainer *c = g->getContainer(i);",
                           f"auto *c = static_cast<{child} *>(g->getContainer(i));")
        call = "runner.runSelected(c)" if child == chain[-1] else f"run{child}(c, runner, io)"
        functions.append(_replace(routine, "c->accept(this)", call))
    return "\n\n".join(functions)


def materialize(workload: ProgramWorkload, testing: Path, selected, kinds,
                generated: Path, shared_include: Path) -> TypedRunner:
    producer = workload.producer
    chain, test_id = _binding(producer, selected, kinds, generated)
    suite, method = producer.test_class, producer.test_method
    binding = SuiteBinding(suite)
    _verify_suite_header(testing / "Include" / "Tests" / f"{suite}.h", suite)
    staging = generated / "typed"
    source_dir, include_dir = staging / "source", staging / "include"
    source_dir.mkdir(parents=True)
    include_dir.mkdir()
    declaration = f"{suite}_decl.h"
    contents = (shared_include / declaration).read_text()
    if contents.splitlines().count(f"void {method}();") != 1:
        raise WorkloadProviderError("CMSIS-DSP typed runner test declaration differs")
    (include_dir / declaration).write_text(
        contents + f"\npublic:\n  void loomSelectedTest() {{ {method}(); }}\nprivate:\n"
    )

    upstream_include = testing / "FrameworkInclude"
    upstream_source = testing / "FrameworkSource"
    headers = {path.name: path.read_text() for path in sorted(upstream_include.glob("*.h"))}
    sources = {f"{stem}.cpp": (upstream_source / f"{stem}.cpp").read_text()
               for stem in FRAMEWORK_SOURCES}
    runner = sources["IORunner.cpp"]
    sources["IORunner.cpp"], headers["IORunner.h"] = _runner(runner, headers["IORunner.h"], suite)
    sources["PatternMgr.cpp"] = _pattern_manager(headers, sources["PatternMgr.cpp"])
    sources["FPGA.cpp"] = _replace(sources["FPGA.cpp"], "this->ReadTestIdentification();",
                                  "this->FPGA::ReadTestIdentification();")
    main = (testing / "testmain.cpp").read_text()
    main = _replace(main, 'int testmain(const char *patterns)', _group_routines(runner, chain) +
                    "\n\nint testmain(const char *patterns)")
    sources["testmain.cpp"] = _replace(main, "d.accept(&runner);", "runRoot(&d, runner, io);")
    for name, contents in headers.items():
        (include_dir / name).write_text(contents)
    for name, contents in sources.items():
        (source_dir / name).write_text(contents)
    files = [*sorted(generated.rglob("*.h")), *sorted(generated.rglob("*.cpp"))]
    bound_inputs = {
        path.relative_to(generated).as_posix(): file_digest(path) for path in files
    }
    bound_inputs["shared/Patterns.h"] = file_digest(shared_include / "Patterns.h")
    bound_inputs[f"shared/{declaration}"] = file_digest(shared_include / declaration)
    recipe = staging / "recipe.json"
    record = {
        "recipe": binding.recipe,
        "selection": workload.as_dict(),
        "source_closure_sha256": PINNED_SOURCE,
        "test_id": test_id,
        "group_path": chain[:-1],
        "suite": chain[-1],
        "include_order": ["selected", "typed", "shared", "upstream_suite", "cmsis_dsp"],
        "bound_inputs": bound_inputs,
    }
    if binding.recipe == EXPANDED_RECIPE:
        record["suite_source_inputs"] = _suite_source_inputs(testing, suite)
    recipe.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return TypedRunner(tuple(source_dir / name for name in sources), include_dir, file_digest(recipe))


def verify_build(
    build: Path,
    workload: ProgramWorkload,
    upstream: Path,
    shared_name: str,
    expected_recipe: str | None,
) -> dict:
    producer = workload.producer
    if not isinstance(producer, CmsisDspWorkloadProducer) or not applies(workload):
        raise WorkloadProviderError("CMSIS-DSP typed runner has no descriptor")
    binding = SuiteBinding(producer.test_class)
    source_dir = build.parent / "harness" / "source"
    generated_root = source_dir / "generated"
    generated = generated_root / "targets" / workload.executable
    shared_include = generated_root / "shared" / shared_name / "GeneratedInclude"
    recipe = generated / "typed" / "recipe.json"
    recipe_sha256 = file_digest(recipe)
    if expected_recipe is not None and recipe_sha256 != expected_recipe:
        raise WorkloadProviderError("CMSIS-DSP typed runner recipe changed after generation")
    record = json.loads(recipe.read_bytes())
    if (
        not isinstance(record, dict)
        or record.get("recipe") != binding.recipe
        or record.get("selection") != workload.as_dict()
        or record.get("source_closure_sha256") != PINNED_SOURCE
    ):
        raise WorkloadProviderError("CMSIS-DSP typed runner recipe selection differs")
    if binding.recipe == EXPANDED_RECIPE and record.get("suite_source_inputs") != _suite_source_inputs(
        upstream / "Testing", producer.test_class
    ):
        raise WorkloadProviderError("CMSIS-DSP typed runner suite source inputs differ")
    files = [*sorted(generated.rglob("*.h")), *sorted(generated.rglob("*.cpp"))]
    actual = {path.relative_to(generated).as_posix(): file_digest(path) for path in files}
    for name in ("Patterns.h", f"{producer.test_class}_decl.h"):
        actual[f"shared/{name}"] = file_digest(shared_include / name)
    if actual != record.get("bound_inputs"):
        raise WorkloadProviderError("CMSIS-DSP typed runner bound inputs differ")
    commands = json.loads((build / "compile_commands.json").read_bytes())
    object_directory = Path("CMakeFiles") / (workload.executable + ".dir")
    includes = [
        generated / "GeneratedInclude",
        generated / "typed" / "include",
        shared_include,
        upstream / "Testing" / "Include" / "Tests",
        upstream / "Include",
    ]
    selected_commands = [
        entry for entry in commands if Path(entry["output"]).is_relative_to(object_directory)
    ]
    expected_sources = {
        source_dir / "OperatorMain.cpp",
        upstream / "Testing" / "patterndata.c",
        upstream / "Testing" / "Source" / "Tests" / f"{producer.test_class}.cpp",
        generated / "GeneratedSource" / "TestDesc.cpp",
        *sorted((generated / "typed" / "source").glob("*.cpp")),
    }
    if (
        len(selected_commands) != len(expected_sources)
        or {Path(entry["file"]) for entry in selected_commands} != expected_sources
    ):
        raise WorkloadProviderError("CMSIS-DSP typed runner compiled sources differ")
    expected_includes = [directory.resolve() for directory in includes]
    for entry in selected_commands:
        arguments = shlex.split(entry["command"])
        effective_includes = [
            Path(argument[2:]).resolve() for argument in arguments if argument.startswith("-I")
        ]
        if effective_includes != expected_includes:
            raise WorkloadProviderError("CMSIS-DSP typed runner effective include order differs")
    target = build / "workloads" / workload.executable
    return {
        "recipe_sha256": recipe_sha256,
        "target_sha256": file_digest(target),
        "precodegen_sha256": file_digest(target.with_suffix(".0.5.precodegen.bc")),
        "linked_inputs_sha256": file_digest(target.with_suffix(".resolution.txt")),
        "harness_cmake_sha256": file_digest(source_dir / "CMakeLists.txt"),
        "entry_source_sha256": file_digest(source_dir / "OperatorMain.cpp"),
    }
