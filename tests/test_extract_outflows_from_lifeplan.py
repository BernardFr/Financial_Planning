#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
Tests for extract_outflows_from_lifeplan.ExtractorClass: find the latest Life Plan PDF, read the
Total Withdrawals row of each year, and save it to Excel.
The tests replace pdfplumber with fake pages, so they do not need a real PDF.
"""
import sys
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
sys.path.insert(0, str(SRC_DIR))  # import the modules of src/

import extract_outflows_from_lifeplan  # noqa: E402
from extract_outflows_from_lifeplan import ExtractorClass  # noqa: E402

PROJECT_DATA_DIR = SRC_DIR.parent / "Data"

OUTPUT_FILE_PREFIX = "test_life_plan"
SECTION_TEXT = "Detailed Withdrawals\nBase Facts from First Year to Last Year\nYEARS (AGES)\n"
FIRST_PAGE_TEXT = SECTION_TEXT + "2027 (64/62) 2028 (65/63)"
SECOND_PAGE_TEXT = "YEARS (AGES)\n2029 (66/64)"
OTHER_PAGE_TEXT = "Summary of the plan"
FIRST_PAGE_TABLE = [["Income", "$1", "$2"], ["Total Withdrawals", "$120,000", "(5,000)"]]
SECOND_PAGE_TABLE = [["Total Withdrawals", "--"]]
EXPECTED_WITHDRAWAL_DICT = {2027: 120000.0, 2028: -5000.0, 2029: 0.0}


class FakeConfigManager:
    """Gives the [ExtractorClass] table of the real TOML file, with test folders"""

    def __init__(self, input_directory: Path) -> None:
        toml_dict = tomllib.loads((SRC_DIR / "extract_outflows_from_lifeplan.toml").read_text())
        self.class_config = toml_dict["ExtractorClass"] | {"input_directory": str(input_directory),
                                                           "output_directory": str(TESTS_DIR),
                                                           "output_file_prefix": OUTPUT_FILE_PREFIX}

    def get_class_config(self, class_name: str) -> dict[str, Any]:
        return self.class_config


class FakePage:
    def __init__(self, text: str, table_lst: list[list[list[str]]]) -> None:
        self.text = text
        self.table_lst = table_lst

    def extract_text(self) -> str:
        return self.text

    def extract_tables(self) -> list[list[list[str]]]:
        return self.table_lst


class FakePdf:
    """A PDF with a page before the section, two section pages, and a page after the section"""

    def __init__(self, pdf_path: Path) -> None:
        self.pages = [FakePage(OTHER_PAGE_TEXT, [[["Total Withdrawals", "$999"]]]),
                      FakePage(FIRST_PAGE_TEXT, [FIRST_PAGE_TABLE]),
                      FakePage(SECOND_PAGE_TEXT, [SECOND_PAGE_TABLE]),
                      FakePage(OTHER_PAGE_TEXT, [[["Total Withdrawals", "$999"]]])]

    def __enter__(self) -> "FakePdf":
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.fixture
def extractor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ExtractorClass:
    monkeypatch.setattr(extract_outflows_from_lifeplan.pdfplumber, "open", FakePdf)
    return ExtractorClass(FakeConfigManager(tmp_path))  # type: ignore[arg-type]


def test_relative_output_directory_starts_at_src(tmp_path: Path) -> None:
    config_manager = FakeConfigManager(tmp_path)
    config_manager.class_config["output_directory"] = "../Data"

    extractor = ExtractorClass(config_manager)  # type: ignore[arg-type]

    assert extractor.output_directory == PROJECT_DATA_DIR


def test_toml_output_directory_is_project_data_folder() -> None:
    toml_dict = tomllib.loads((SRC_DIR / "extract_outflows_from_lifeplan.toml").read_text())

    assert (SRC_DIR / toml_dict["ExtractorClass"]["output_directory"]).resolve() == PROJECT_DATA_DIR


def test_find_latest_pdf_uses_date_in_file_name(extractor: ExtractorClass, tmp_path: Path) -> None:
    for name in ["fraenkel.davis.life.plan.9.30.26.pdf", "fraenkel.davis.life.plan.10.6.26.pdf",
                 "fraenkel.davis.life.plan.12.1.25.pdf", "other.report.12.31.26.pdf"]:
        (tmp_path / name).touch()

    pdf_path, plan_date = extractor._find_latest_pdf()

    assert pdf_path == tmp_path / "fraenkel.davis.life.plan.10.6.26.pdf"
    assert plan_date is not None and plan_date.isoformat() == "2026-10-06"


def test_find_latest_pdf_returns_none_without_match(extractor: ExtractorClass) -> None:
    assert extractor._find_latest_pdf() == (None, None)


@pytest.mark.parametrize("raw_value, expected_value", [("$1,234", 1234.0), ("(5,000)", -5000.0),
                                                       ("--", 0.0), ("", 0.0), (" 12.5 ", 12.5)])
def test_currency_str_2_float(extractor: ExtractorClass, raw_value: str, expected_value: float) -> None:
    assert extractor._currency_str_2_float(raw_value) == expected_value


def test_extract_withdrawals_reads_section_pages_only(extractor: ExtractorClass, tmp_path: Path) -> None:
    withdrawal_df = extractor._extract_withdrawals(tmp_path / "plan.pdf")

    assert withdrawal_df.iloc[0].to_dict() == EXPECTED_WITHDRAWAL_DICT


def test_run_saves_withdrawals_to_excel(extractor: ExtractorClass, tmp_path: Path) -> None:
    (tmp_path / "fraenkel.davis.life.plan.10.6.26.pdf").touch()

    extractor.run()

    saved_df = pd.read_excel(TESTS_DIR / f"{OUTPUT_FILE_PREFIX}_2026_10_06.xlsx", engine="openpyxl")
    assert saved_df.iloc[0].to_dict() == EXPECTED_WITHDRAWAL_DICT


def test_run_without_pdf_raises(extractor: ExtractorClass) -> None:
    with pytest.raises(FileNotFoundError):
        extractor.run()
