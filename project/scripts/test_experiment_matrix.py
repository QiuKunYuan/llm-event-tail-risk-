"""Declaration and gate tests; no financial optimizers are invoked."""
import json
from pathlib import Path
import tempfile
import unittest

import prepare_experiment_matrix as m

ROOT=Path(__file__).resolve().parents[2]


class MatrixPreparationTests(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads((ROOT/'project/config/experiment_protocol.json').read_text())

    def test_declared_matrix_ids_unique_and_folds_seed_preserved(self):
        jobs=m.matrix(self.protocol)
        self.assertEqual(len(jobs),4*5*len(m.MODES))
        self.assertEqual(len({j['job_id'] for j in jobs}),len(jobs))
        self.assertEqual({j['seed'] for j in jobs},set(self.protocol['seeds']))
        self.assertTrue(all(j['status']=='declared_not_executed' and not j['formal_training_allowed'] for j in jobs))

    def test_missing_or_non_boolean_gate_refused(self):
        with self.assertRaises(ValueError):m.check_gates({})
        flags={name:False for name in m.REQUIRED_GATE_KEYS};flags['accepted_human_gold']='yes'
        with self.assertRaises(ValueError):m.check_gates(flags)

    def test_all_default_gates_blocked(self):
        flags={name:False for name in m.REQUIRED_GATE_KEYS}
        self.assertEqual(set(m.check_gates(flags)),m.REQUIRED_GATE_KEYS)

    def test_even_true_flags_do_not_launch_or_certify_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'matrix'
            result=m.preflight(ROOT/'project/config/experiment_protocol.json',out,gates={n:True for n in m.REQUIRED_GATE_KEYS})
            self.assertFalse(result['formal_optimization_launched'])
            self.assertIn('this_program_is_preparation_only_not_a_training_approval_authority',result['blockers'])
            self.assertTrue((out/'declared_jobs.json').is_file())

    def test_bad_protocol_or_duplicate_seed_refused(self):
        self.protocol['seeds']=[42]*5
        with self.assertRaises(ValueError):m.matrix(self.protocol)
        self.protocol['version']='old_residual'
        with self.assertRaises(ValueError):m.matrix(self.protocol)

    def test_source_privacy_output_directory_guard(self):
        with self.assertRaises(ValueError):m.preflight(ROOT/'project/config/experiment_protocol.json',ROOT/'forbidden-matrix-output')


if __name__=='__main__':unittest.main()
