"""Text/pilot/file-only tests; never train or infer a model."""
import json
from pathlib import Path
import unittest

from annotation_workbook_io import read_workbook,text_row_height
from rebuild_textchecked_annotation_pilot import choose_pilot

ROOT=Path(__file__).resolve().parents[2]


class TextRevisionTests(unittest.TestCase):
    def test_pilot_preserves_good_old_members_and_exact_double_overlap(self):
        main=[{'record_id':str(i),'proposed_split':'train','publication_date':'2018-01-02','stock_code':str(i)} for i in range(800)]
        old=main[:200];double=main[:42]+main[200:458];good={str(i) for i in range(800)}-{'4','6','10'}
        result=choose_pilot(main,old,double,good)
        ids={r['record_id'] for r in result}
        self.assertEqual(len(result),200);self.assertEqual(len(ids&{r['record_id'] for r in double}),42)
        self.assertNotIn('4',ids);self.assertTrue({r['record_id'] for r in old if r['record_id'] in good}<=ids)

    def test_small_complete_source_pool_does_not_fabricate_members(self):
        with self.assertRaises(ValueError):choose_pilot([],[],[],set())

    def test_adaptive_height_is_bounded_and_expands_long_multiline_text(self):
        self.assertEqual(text_row_height('短句。'),96.)
        self.assertGreater(text_row_height('长'*300+'\n'+'长'*300),96.)
        self.assertLessEqual(text_row_height('长'*10000),409.5)

    def test_revised_workbooks_are_blank_and_have_new_package_identity(self):
        workspace=ROOT/'标注工作区';manifest=json.loads((workspace/'正文核查v2_manifest.json').read_text())
        self.assertNotEqual(manifest['package_id'],manifest['old_package_id'])
        self.assertFalse(manifest['training_allowed']);self.assertFalse(manifest['full_announcement_PDF_completeness_certified'])
        ids=[]
        for name,count in [('先做_200条_A_正文核查v2.xlsx',200),('独立试标_42条_B_正文核查v2.xlsx',42)]:
            sheets=read_workbook(workspace/name);rows=sheets['待标注'][1:]
            self.assertEqual(len(rows),count);self.assertTrue(all(not r[2] for r in rows))
            self.assertTrue(all(r[1].rstrip()[-1] in '。！？；.!?;' for r in rows))
            ids.append({r[0] for r in rows})
        self.assertTrue(ids[1]<=ids[0]);self.assertEqual(len(ids[0]&ids[1]),42)


if __name__=='__main__':unittest.main()
