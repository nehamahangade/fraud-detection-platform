"""Reusable dataset analysis: statistics, data-quality profiling, EDA, leakage audit, plots.

All functions take DataFrames and return DataFrames/dicts/figures so they can be unit-tested
and reused from notebooks. ``run_eda`` orchestrates them on the real IEEE-CIS files.
Test-split labels do not exist; no function here computes a fraud rate on the test split.
"""
