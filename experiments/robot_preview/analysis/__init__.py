"""Paired, episode-level summaries for a single preview experiment."""

from .paired import analyze_paired_results
from .report import write_report

__all__ = ["analyze_paired_results", "write_report"]
