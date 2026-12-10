"""Read-only public annotation workspace checks; no model execution."""
import json
from pathlib import Path
import unittest

from annotation_workbook_io import read_workbook
from validation_io import sha256

ROOT=Path(__file__).resolve().parents[2]
WORKSPACE=ROOT/'标注工作区'


class GitHubAnnotationWorkspaceTests(unittest.TestCase):
    def test_same_directory_has_teaching_and_exact_pending_members(self):
        self.assertTrue((WORKSPACE/'README.md').is_file());self.assertTrue((WORKSPACE/'教学.md').is_file())
        manifest=json.loads((WORKSPACE/'manifest.json').read_text())
        self.assertFalse(manifest['training_allowed'])
        self.assertEqual(set(manifest['workbooks']),{'先做_200条_A.xlsx','独立试标_42条_B.xlsx'})
        for name,count in [('先做_200条_A.xlsx',200),('独立试标_42条_B.xlsx',42)]:
            path=WORKSPACE/name;sheets=read_workbook(path)
            self.assertEqual(len(sheets['待标注'])-1,count);self.assertEqual(sha256(path),manifest['workbooks'][name]['published_sha256'])
            self.assertTrue(all(not row[2] for row in sheets['待标注'][1:]))
            self.assertIn('GitHub',str(sheets['说明']))

    def test_git_ignore_exception_is_narrow_and_completed_files_are_named(self):
        text=(ROOT/'.gitignore').read_text()
        for name in ('先做_200条_A.xlsx','独立试标_42条_B.xlsx','已标注_200条_A.xlsx','已标注_42条_B.xlsx'):
            self.assertIn('!标注工作区/'+name,text)
        self.assertNotIn('!*.xlsx',text)
        self.assertIn('ff-only',(WORKSPACE/'README.md').read_text())

    def test_plain_explanation_distinguishes_time_folds_and_prediction_from_guarantee(self):
        text=(WORKSPACE/'一折四折与算法说明.md').read_text()
        for token in ('按时间检验','不是把所有年份随机打乱','未来五个市场交易日','不等于已经证明','当前用户未授权训练'):
            self.assertIn(token,text)


if __name__=='__main__':unittest.main()
