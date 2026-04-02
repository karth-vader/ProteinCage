"""Visualization utilities for nanocage structures using py3Dmol.

Provides helpers for:
  - Rendering an assembled cage in a Jupyter or Streamlit context.
  - Overlaying the designed monomer vs the ESMFold-predicted structure.
  - Generating HTML widgets for standalone embedding.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StructureViewer:
    """Wraps py3Dmol to provide cage-specific visualisation presets.

    Attributes:
        width: Viewer width in pixels.
        height: Viewer height in pixels.
    """

    def __init__(self, width: int = 800, height: int = 600) -> None:
        self.width = width
        self.height = height

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def view_assembly(self, pdb_path: str | Path, style: str = "cartoon") -> Any:
        """Return a py3Dmol view of the full nanocage assembly.

        Each chain is coloured by a distinct spectral colour so inter-subunit
        interfaces are immediately visible.

        Args:
            pdb_path: Path to the assembled cage PDB.
            style: Rendering style — 'cartoon', 'stick', or 'sphere'.

        Returns:
            py3Dmol.view object (can be displayed in Jupyter via .show()).
        """
        import py3Dmol  # noqa: PLC0415 — optional dependency

        pdb_text = Path(pdb_path).read_text()
        view = py3Dmol.view(width=self.width, height=self.height)
        view.addModel(pdb_text, "pdb")
        view.setStyle({}, {style: {"colorscheme": "chain"}})
        view.zoomTo()
        return view

    def view_overlay(
        self,
        designed_pdb: str | Path,
        predicted_pdb: str | Path,
    ) -> Any:
        """Overlay designed (grey) and predicted (blue) monomer structures.

        Args:
            designed_pdb: Path to the designed monomer backbone PDB.
            predicted_pdb: Path to the ESMFold-predicted structure PDB.

        Returns:
            py3Dmol.view object showing both structures.
        """
        import py3Dmol  # noqa: PLC0415

        designed_text = Path(designed_pdb).read_text()
        predicted_text = Path(predicted_pdb).read_text()

        view = py3Dmol.view(width=self.width, height=self.height)

        view.addModel(designed_text, "pdb")
        view.setStyle({"model": 0}, {"cartoon": {"color": "grey", "opacity": 0.6}})

        view.addModel(predicted_text, "pdb")
        view.setStyle({"model": 1}, {"cartoon": {"color": "blue", "opacity": 0.9}})

        view.zoomTo()
        return view

    def to_html(self, view: Any) -> str:
        """Serialise a py3Dmol view to a self-contained HTML string.

        Args:
            view: py3Dmol.view object.

        Returns:
            HTML string suitable for embedding in a web page.
        """
        return view._make_html()  # py3Dmol internal method

    def view_in_streamlit(self, pdb_path: str | Path, style: str = "cartoon") -> None:
        """Render the cage assembly directly in a Streamlit app using stmol.

        Args:
            pdb_path: Path to the PDB file to display.
            style: Rendering style.
        """
        try:
            import streamlit as st  # noqa: PLC0415
            from stmol import showmol  # noqa: PLC0415
        except ImportError:
            logger.error("streamlit and stmol are required for Streamlit rendering.")
            return

        view = self.view_assembly(pdb_path, style=style)
        showmol(view, height=self.height, width=self.width)
