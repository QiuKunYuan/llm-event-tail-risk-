"""Bounded synthetic catalog tests; links never become new cleaning or training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build_cleaned_data_catalog as c
from validation_io import sha256


def fixture(root):
    source = root / '.thesis-validation/fixture'
    source.mkdir(parents=True)
    csv = source / 'synthetic.csv'; csv.write_text('date,value\n2020-01-02,1\n')
    directory = source / 'synthetic-batch'; directory.mkdir()
    (directory / 'manifest.json').write_text('{"scope":"synthetic_fixture"}')
    return {'01_returns/synthetic.csv': csv, '07_validation_batches/synthetic': directory}


class CleanedCatalogTests(unittest.TestCase):
    def test_reuse_links_hashes_and_no_original_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sources = fixture(root); old = sha256(sources['01_returns/synthetic.csv'])
            output = root / '清洗数据/v1'
            with patch.object(c, 'registry', return_value=sources):
                doc = c.build(root, output)
                self.assertEqual(c.verify(root, output), doc)
            self.assertEqual(sha256(sources['01_returns/synthetic.csv']), old)
            self.assertTrue((output / '01_returns/synthetic.csv').is_symlink())
            self.assertEqual((output / '01_returns/synthetic.csv').read_text(), sources['01_returns/synthetic.csv'].read_text())
            self.assertFalse(doc['standalone_portable_copy']); self.assertFalse(doc['new_cleaning_computation_performed'])
            self.assertFalse(doc['filesystem_write_protection']); self.assertFalse(doc['financial_training_allowed'])
            self.assertTrue(json.loads((output / 'checkpoint.json').read_text())['complete'])

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sources = fixture(root); output = root / '清洗数据/v1'; output.mkdir(parents=True)
            sentinel = output / 'keep'; sentinel.write_text('original')
            with patch.object(c, 'registry', return_value=sources), self.assertRaises(FileExistsError): c.build(root, output)
            self.assertEqual(sentinel.read_text(), 'original')

    def test_output_under_raw_sources_or_git_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for output in (root, root / 'RESSET论文数据/new', root / 'llm-event-tail-risk-/data', root / '清洗数据'):
                with self.subTest(output=output), self.assertRaises(ValueError): c.output_root(root, output)

    def test_missing_source_does_not_create_fake_data_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); output = root / '清洗数据/v1'
            with patch.object(c, 'registry', return_value={'x': root / 'missing'}), self.assertRaises(ValueError): c.build(root, output)
            self.assertFalse(output.exists())

    def test_changed_file_and_directory_hashes_are_rejected(self):
        for kind in ('file', 'directory'):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); sources = fixture(root); output = root / '清洗数据/v1'
                with patch.object(c, 'registry', return_value=sources):
                    c.build(root, output)
                    if kind == 'file': sources['01_returns/synthetic.csv'].write_text('changed')
                    else: (sources['07_validation_batches/synthetic'] / 'new').write_text('changed')
                    with self.assertRaises(ValueError): c.verify(root, output)

    def test_repointed_links_and_unknown_manifest_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sources = fixture(root); output = root / '清洗数据/v1'
            with patch.object(c, 'registry', return_value=sources):
                c.build(root, output)
                link = output / '01_returns/synthetic.csv'; link.unlink(); link.symlink_to(sources['07_validation_batches/synthetic'])
                with self.assertRaises(ValueError): c.verify(root, output)
                link.unlink(); link.symlink_to(sources['01_returns/synthetic.csv'])
                path = output / 'manifest.json'; doc = json.loads(path.read_text()); doc['certified'] = True
                path.write_text(json.dumps(doc))
                with self.assertRaises(ValueError): c.verify(root, output)

    def test_empty_directory_cannot_stand_in_for_ready_data(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError): c.fingerprint(Path(tmp))

    def test_explicit_registry_excludes_old_residual_labels_and_raw_archives(self):
        items = c.registry('/synthetic-workspace')
        self.assertTrue(any('primary_daily_returns' in name for name in items))
        self.assertTrue(any('actual_loss_candidate_panel' in name for name in items))
        self.assertFalse(any('tail_risk_labels' in str(p) or str(p).endswith('.zip') for p in items.values()))


if __name__ == '__main__': unittest.main()
