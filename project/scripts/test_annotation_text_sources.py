"""File/text-only truncation screening tests; no model execution."""
import unittest

from audit_annotation_text_sources import text_flags,canonical


class SourceTextTests(unittest.TestCase):
    def test_unfinished_employee_fragment_is_not_called_complete(self):
        flags,_=text_flags('这一变化对员工素质、员')
        self.assertIn('unfinished_or_unpunctuated_source_ending',flags)

    def test_near_export_byte_limit_is_conservatively_flagged(self):
        raw='甲'*249+'。'
        flags,size=text_flags(raw)
        self.assertEqual(size,500)
        self.assertIn('source_near_500_byte_boundary',flags)

    def test_short_closed_sentence_can_pass_source_screen(self):
        flags,size=text_flags('预计净利润同比增长30%，主要由于销量增加。')
        self.assertEqual(flags,[]);self.assertLess(size,499)

    def test_unclosed_parenthesis_or_quotes_fail_screen(self):
        for text in ('预计净利润增长（主要由于销量增加。','预计“业绩改善。'):
            with self.subTest(text=text):self.assertIn('unbalanced_punctuation',text_flags(text)[0])

    def test_only_newlines_and_outer_whitespace_are_canonicalized(self):
        self.assertEqual(canonical('  预计\r\n增长。  '),'预计\n增长。')
        self.assertNotEqual(canonical('利润  增长。'),canonical('利润增长。'))


if __name__=='__main__':unittest.main()
