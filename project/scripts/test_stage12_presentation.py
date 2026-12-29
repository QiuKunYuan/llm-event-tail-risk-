"""Presentation engineering tests; no made-up financial charts or model execution."""
import json
from pathlib import Path
import tempfile
import unittest

from build_stage12_presentation import PREAMBLE,table,esc,number,build


class Stage12PresentationTests(unittest.TestCase):
    def test_incomplete_actual_matrix_not_drawn_or_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);evaluation=root/'evaluation';evaluation.mkdir();out=root/'presentation'
            (evaluation/'independent_evaluation.json').write_text(json.dumps({'complete':True,'full_planned_matrix_verified':False}))
            (evaluation/'receipt.json').write_text('{}')
            with self.assertRaises(ValueError):build(root,evaluation,root/'experiments',out)
            self.assertFalse(out.exists())

    def test_unicode_fonts_and_correct_pgf_number_format(self):
        self.assertIn(r'\setmainfont{Noto Serif CJK SC}',PREAMBLE)
        self.assertIn('/pgf/number format/precision=3',PREAMBLE)
        self.assertNotIn('/pgf/numberformat/',PREAMBLE)
        self.assertIn('legend',PREAMBLE)

    def test_table_sensitive_tex_characters_escaped(self):
        text=table(['model','AP'],[['price_only','5%']])
        self.assertIn(r'price\_only',text);self.assertIn(r'5\%',text)
        self.assertEqual(number(None),'—');self.assertEqual(number(.125),'0.1250')


if __name__=='__main__':unittest.main()
