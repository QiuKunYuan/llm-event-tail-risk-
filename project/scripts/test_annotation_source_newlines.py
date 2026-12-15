"""Accept line-ending-only annotation source differences, never content edits."""
import tempfile
import unittest
from pathlib import Path

from annotation_validation import SOURCE_FIELDS, canonical_newlines, source_matches
from annotation_workbench import import_book, metadata, save_annotation_book
from annotation_workbook_io import read_workbook, write_workbook


def source():
    return {"record_id": "synthetic-newline", "family_id": "synthetic-family",
            "forecast_object": "1", "stock_code": "000001", "publication_date": "2018-02-12",
            "report_date": "2017-12-31", "proposed_split": "train",
            "forecast_text": "预计净利润同比增长20%。\r\n原因是产品销量增加。"}


class AnnotationSourceNewlineTests(unittest.TestCase):
    def test_only_body_line_endings_are_equivalent(self):
        original = source()
        for newline in ("\n", "\r", "\r\n"):
            changed = {**original, "forecast_text": original["forecast_text"].replace("\r\n", newline)}
            self.assertTrue(source_matches(changed, original))

    def test_body_characters_spaces_and_numbers_remain_strict(self):
        original = source()
        for text in (original["forecast_text"] + " ", original["forecast_text"].replace("20", "30"),
                     original["forecast_text"].replace("。", "."),
                     original["forecast_text"].replace("净利润", "净 利润")):
            self.assertFalse(source_matches({**original, "forecast_text": text}, original))

    def test_all_non_body_source_fields_remain_exact(self):
        original = source()
        for field in SOURCE_FIELDS:
            if field != "forecast_text":
                with self.subTest(field=field):
                    self.assertFalse(source_matches({**original, field: original[field] + "\n"}, original))

    def test_workbook_import_accepts_newlines_without_modifying_file_or_approving_gold(self):
        original = source()
        pack = {"main": {original["record_id"]: original}, "pilot": {original["record_id"]: original},
                "double": {}, "package_id": "synthetic-newline-package"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blank, submitted = root / "blank.xlsx", root / "submitted.xlsx"
            save_annotation_book(blank, [original], metadata(pack, "pilot_a", "A"))
            sheets = read_workbook(blank)
            row = sheets["待标注"][1]
            row[1] = canonical_newlines(row[1])
            row[2:12] = ["改善", "已说明", "产品销量增加", "预计净利润同比增长20%。", "", "",
                         "高", "已填写", "", ""]
            write_workbook(submitted, sheets)
            before = submitted.read_bytes()
            rows, issues, report = import_book(submitted, pack)
            self.assertFalse(issues)
            self.assertEqual(report["counts"]["valid_draft"], 1)
            self.assertEqual(report["human_gold_count"], 0)
            self.assertEqual(rows[0]["review_status"], "pending")
            self.assertEqual(submitted.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
