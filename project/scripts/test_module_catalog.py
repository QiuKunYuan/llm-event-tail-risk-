"""Explicit module coverage and safe-list metadata; no model execution."""
from pathlib import Path
import unittest
from module_catalog import catalog,owner,DEFAULT_SAFE_TESTS


class ModuleTests(unittest.TestCase):
    def test_all_code_has_registered_owner(self):
        rows=catalog(Path(__file__).resolve().parents[2]);self.assertGreater(len(rows),100);self.assertEqual(len(rows),len({r['path'] for r in rows}));self.assertTrue(all(r['module'] in {f'{i:02d}' for i in range(10)} for r in rows))
    def test_unknown_code_is_not_silently_classified(self):
        with self.assertRaises(ValueError):owner('unknown_model.py')
    def test_fitting_tests_not_in_default_suite(self):
        self.assertNotIn('test_research_model',DEFAULT_SAFE_TESTS);self.assertNotIn('test_loss_baselines',DEFAULT_SAFE_TESTS);self.assertIn('test_contracts_v2',DEFAULT_SAFE_TESTS)


if __name__=='__main__':unittest.main()
