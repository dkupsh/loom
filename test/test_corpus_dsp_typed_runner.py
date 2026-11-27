"""Admission anchors for pinned CMSIS-DSP suite bindings."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from corpus_dsp_typed_runner import (
    EXPANDED_RECIPE,
    RECIPE,
    SuiteBinding,
    _verify_suite_header,
    verify_selection,
)
from corpus_inventory import load_workload_inventory
from corpus_workload_errors import WorkloadProviderError
from corpus_workload_provider import supports_typed_cmsis_dsp_runner


ROOT = Path(__file__).resolve().parents[1]


class TypedRunnerBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workloads = {row.case: row for row in load_workload_inventory(ROOT)}

    def test_manifest_binds_aliased_method_to_exact_public_symbol(self) -> None:
        workload = self.workloads["arm-f16-to-float"]
        self.assertTrue(supports_typed_cmsis_dsp_runner(workload))
        verify_selection(workload, workload)
        wrong_symbol = replace(
            workload, protocol=(replace(workload.protocol[0], symbol="arm_f16_f32"),)
        )
        with self.assertRaisesRegex(WorkloadProviderError, "manifest selection differs"):
            verify_selection(wrong_symbol, workload)
        with self.assertRaisesRegex(WorkloadProviderError, "manifest protocol differs"):
            verify_selection(wrong_symbol, wrong_symbol)

    def test_admission_preserves_ordered_and_direct_provider_protocols(self) -> None:
        for case in ("arm-sort-f32", "arm-merge-sort-f32", "arm-entropy-f32"):
            with self.subTest(case=case):
                self.assertFalse(supports_typed_cmsis_dsp_runner(self.workloads[case]))

    def test_expanded_suite_cannot_add_a_lifecycle_override(self) -> None:
        name = SuiteBinding.STATISTICS_Q15.value
        header = ROOT / "externals" / "cmsis-dsp" / "Testing" / "Include" / "Tests" / f"{name}.h"
        _verify_suite_header(header, name)
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / header.name
            changed.write_text(header.read_text().replace(
                "private:", "void beforeSuite();\n        private:", 1
            ))
            with self.assertRaisesRegex(WorkloadProviderError, "suite declaration differs"):
                _verify_suite_header(changed, name)

    def test_recipe_versions_are_bound_to_their_suites(self) -> None:
        self.assertEqual(SuiteBinding.BASIC_F64.recipe, RECIPE)
        self.assertEqual(SuiteBinding.STATISTICS_F16.recipe, RECIPE)
        self.assertEqual(SuiteBinding.STATISTICS_Q15.recipe, EXPANDED_RECIPE)
        self.assertEqual(SuiteBinding.SUPPORT_F16.recipe, EXPANDED_RECIPE)


if __name__ == "__main__":
    unittest.main()
