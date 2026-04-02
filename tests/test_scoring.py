"""Unit tests for Stage 6: interface scoring metrics."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from protein_cage.scoring.interface_metrics import (
    InterfaceScorer,
    _load_chains,
    _zero_scores,
    WEIGHTS,
)


# ------------------------------------------------------------------
# Helpers: generate synthetic PDB files for testing
# ------------------------------------------------------------------

def _write_two_chain_pdb(path: Path, sep: float = 5.0) -> None:
    """Write a two-chain PDB with chains A and B separated by *sep* Å.

    Uses strict 8-char coordinate fields so element column lands at 76-78.
    """
    with path.open("w") as fh:
        for i in range(20):
            fh.write(
                f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    "
                f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
            )
            fh.write(
                f"ATOM  {i+21:5d}  CA  ALA B{i+1:4d}    "
                f"{float(i):8.3f}{sep:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
            )
        fh.write("TER\nEND\n")


def _write_nitrogen_pdb(path: Path, sep: float = 3.0) -> None:
    """Write a PDB with nitrogen atoms on both chains for H-bond testing.

    Uses strict 8-char coordinate fields so element column lands at 76-78.
    """
    with path.open("w") as fh:
        for i in range(5):
            fh.write(
                f"ATOM  {i+1:5d}  N   ALA A{i+1:4d}    "
                f"{float(i):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           N\n"
            )
            fh.write(
                f"ATOM  {i+6:5d}  N   ALA B{i+1:4d}    "
                f"{float(i):8.3f}{sep:8.3f}{0.0:8.3f}  1.00  0.00           N\n"
            )
        fh.write("TER\nEND\n")


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestInterfaceScorer:
    def test_composite_score_in_valid_range(self, tmp_path: Path) -> None:
        """Composite score must be in [0, 1]."""
        pdb = tmp_path / "test.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert 0.0 <= metrics["composite_score"] <= 1.0

    def test_bsa_non_negative(self, tmp_path: Path) -> None:
        """BSA must never be negative."""
        pdb = tmp_path / "test.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert metrics["bsa"] >= 0.0

    def test_hbond_count_non_negative(self, tmp_path: Path) -> None:
        """H-bond count must be non-negative."""
        pdb = tmp_path / "test.pdb"
        _write_nitrogen_pdb(pdb, sep=3.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert metrics["hbonds"] >= 0

    def test_hbonds_detected_within_cutoff(self, tmp_path: Path) -> None:
        """Nitrogen atoms within 3.5 Å across chains should be counted as H-bonds."""
        pdb = tmp_path / "test.pdb"
        _write_nitrogen_pdb(pdb, sep=3.0)  # within 3.5 Å cutoff
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert metrics["hbonds"] > 0

    def test_shape_complementarity_in_range(self, tmp_path: Path) -> None:
        """Shape complementarity score must be in [0, 1]."""
        pdb = tmp_path / "test.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert 0.0 <= metrics["shape_complementarity"] <= 1.0

    def test_packing_density_in_range(self, tmp_path: Path) -> None:
        """Packing density must be in [0, 1]."""
        pdb = tmp_path / "test.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert 0.0 <= metrics["packing"] <= 1.0

    def test_composite_score_formula(self, tmp_path: Path) -> None:
        """Composite score must equal the weighted sum of normalised components."""
        pdb = tmp_path / "test.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)

        # Reconstruct from stored values
        bsa_ref = 3000.0
        hbond_ref = 20.0
        norm_bsa = min(metrics["bsa"] / bsa_ref, 1.0)
        norm_hbonds = min(metrics["hbonds"] / hbond_ref, 1.0)
        expected = (
            WEIGHTS["bsa"] * norm_bsa
            + WEIGHTS["shape_complementarity"] * metrics["shape_complementarity"]
            + WEIGHTS["hbonds"] * norm_hbonds
            + WEIGHTS["packing"] * metrics["packing"]
        )
        assert abs(metrics["composite_score"] - round(expected, 4)) < 1e-3

    def test_single_chain_returns_zero_scores(self, tmp_path: Path) -> None:
        """A single-chain PDB should return all-zero metrics."""
        pdb = tmp_path / "mono.pdb"
        with pdb.open("w") as fh:
            fh.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
            fh.write("TER\nEND\n")
        scorer = InterfaceScorer()
        metrics = scorer.score_assembly(pdb)
        assert metrics["composite_score"] == 0.0

    def test_score_all_writes_files(self, tmp_path: Path) -> None:
        """score_all() must write interface_scores.json and rankings.csv."""
        pdb = tmp_path / "cage.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        designs = [
            {"seq_id": "design_001", "sequence": "ACDEFGHIKLM", "rmsd": 1.2, "mean_plddt": 80.0, "passed": True},
            {"seq_id": "design_002", "sequence": "MNPQRSTVWY", "rmsd": 1.8, "mean_plddt": 75.0, "passed": True},
        ]
        scorer = InterfaceScorer()
        json_path, csv_path = scorer.score_all(designs, pdb, output_dir=tmp_path)
        assert json_path.exists()
        assert csv_path.exists()
        # JSON must be a valid list
        with json_path.open() as fh:
            data = json.load(fh)
        assert isinstance(data, list)
        assert len(data) == 2

    def test_rankings_sorted_by_composite_score(self, tmp_path: Path) -> None:
        """Rankings CSV must be sorted descending by composite_score."""
        import pandas as pd  # noqa: PLC0415
        pdb = tmp_path / "cage.pdb"
        _write_two_chain_pdb(pdb, sep=5.0)
        designs = [
            {"seq_id": f"d{i:02d}", "sequence": "A" * 20, "rmsd": 1.0,
             "mean_plddt": 60.0 + i * 5.0, "passed": True}
            for i in range(4)
        ]
        scorer = InterfaceScorer()
        _, csv_path = scorer.score_all(designs, pdb, output_dir=tmp_path)
        df = pd.read_csv(csv_path)
        scores = df["composite_score"].tolist()
        assert scores == sorted(scores, reverse=True)


class TestZeroScores:
    def test_zero_scores_structure(self) -> None:
        """_zero_scores should return a dict with all expected keys."""
        z = _zero_scores()
        required_keys = {"bsa", "hbonds", "shape_complementarity", "packing",
                         "interface_residues", "composite_score"}
        assert required_keys.issubset(z.keys())
        assert z["composite_score"] == 0.0
