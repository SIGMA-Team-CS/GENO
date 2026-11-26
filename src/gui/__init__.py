"""GENO desktop GUI package."""

from __future__ import annotations


def launch() -> None:
    """Launch the CustomTkinter GENO desktop application."""
    from gui.home_page import run_gui

    run_gui()
