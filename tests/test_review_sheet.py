from scripts.export_review_sheet import CASES, build_rows
from src.feedback import save_feedback


def test_review_sheet_has_every_case_and_no_formulas(tmp_path):
    save_feedback(tmp_path / "f.jsonl", {"helpful": False, "question": "=HYPERLINK(1)", "answer": "x"})
    rows = build_rows(tmp_path / "f.jsonl", tmp_path / "none.jsonl")
    assert len(rows) == len(CASES) + 1
    assert rows[-1][2].startswith("'=")
