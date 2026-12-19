# -*- coding: utf-8 -*-
"""Centralized path configuration for the bike-sharing final exam.

Every pipeline script imports its input/output paths from this module, so the
whole project folder can be moved to another location or machine without
editing any hard-coded absolute path.
"""
from pathlib import Path

# Repository root = the parent folder of src/
ROOT = Path(__file__).resolve().parents[1]

# ----- data -----
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RAW_CSV = DATA_RAW / "FinalProject_data.csv"
CLEAN_CSV = DATA_PROCESSED / "clean_data.csv"
REMOVED_CSV = DATA_PROCESSED / "removed_rows.csv"
ROW_CALENDAR_CSV = DATA_PROCESSED / "row_calendar.csv"

# ----- results -----
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
FIGURES = RESULTS / "figures"
FIGURES_EXPLORATORY = FIGURES / "exploratory"

# ----- docs -----
DOCS = ROOT / "docs"
REPORT_PDF = DOCS / "FinalExam_Report.pdf"

# Create output directories on import so the pipeline can run from a clean checkout.
for _p in (DATA_PROCESSED, METRICS, FIGURES, FIGURES_EXPLORATORY, DOCS):
    _p.mkdir(parents=True, exist_ok=True)