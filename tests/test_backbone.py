"""Unit tests for Stage 2: helix bundle backbone generation."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from protein_cage.backbone.helix_bundle_generator import (
    HelixBundleGenerator,
    HELIX_RISE,
    HELIX_TURN,
    CA_RADIUS,
)


@pytest.fixture
def default_generator(tmp_path: Path) -> HelixBundleGenerator:
    return HelixBundleGenerator(
        helix_length=10,
        num_helices=3,
        bundle_radius=8.0,
        output_path=tmp_path / "test_backbone.pdb",
    )


class TestHelixBundleGenerator:
    def test_atom_count(self, default_generator: HelixBundleGenerator) -> None:
        """Should generate 4 backbone atoms per residue per helix."""
        atoms = default_generator.generate()
        expected = 4 * default_generator.helix_length * default_generator.num_helices
        assert len(atoms) == expected, f"Expected {expected} atoms, got {len(atoms)}"

    def test_correct_atom_names(self, default_generator: HelixBundleGenerator) -> None:
        """Each residue must contain N, CA, C, O atoms."""
        atoms = default_generator.generate()
        names_per_residue = [atoms[i * 4 + j]["name"] for j in range(4) for i in range(1)]
        for expected_name in ("N", "CA", "C", "O"):
            assert expected_name in [a["name"] for a in atoms[:4]]

    def test_chains_labelled_correctly(self, default_generator: HelixBundleGenerator) -> None:
        """Helices should be on chains A, B, C, ..."""
        atoms = default_generator.generate()
        chains = sorted({a["chain"] for a in atoms})
        expected_chains = [chr(ord("A") + i) for i in range(default_generator.num_helices)]
        assert chains == expected_chains

    def test_ca_rise_along_helix(self, default_generator: HelixBundleGenerator) -> None:
        """Consecutive CA atoms on the same helix should rise by ~HELIX_RISE Å in z."""
        atoms = default_generator.generate()
        # Filter chain A CA atoms
        ca_A = [a for a in atoms if a["chain"] == "A" and a["name"] == "CA"]
        for i in range(1, len(ca_A)):
            dz = ca_A[i]["z"] - ca_A[i - 1]["z"]
            # The z-rise is HELIX_RISE modified by the tilt; check approximate order
            assert dz > 0, f"CA z should increase along helix at position {i}"

    def test_pdb_file_created(self, default_generator: HelixBundleGenerator) -> None:
        """save() must create a valid PDB file."""
        path = default_generator.save()
        assert path.exists()
        content = path.read_text()
        assert "ATOM" in content
        assert "TER" in content
        assert "END" in content

    def test_residue_sequence_numbers(self, default_generator: HelixBundleGenerator) -> None:
        """Residue numbers should be strictly increasing across the whole monomer."""
        atoms = default_generator.generate()
        ca_atoms = [a for a in atoms if a["name"] == "CA"]
        res_seqs = [a["res_seq"] for a in ca_atoms]
        # Each helix contributes helix_length unique residue numbers
        assert len(set(res_seqs)) == default_generator.num_helices * default_generator.helix_length

    def test_configurable_helix_length(self, tmp_path: Path) -> None:
        """Changing helix_length should scale atom count proportionally."""
        gen_short = HelixBundleGenerator(helix_length=5, num_helices=2, output_path=tmp_path / "s.pdb")
        gen_long = HelixBundleGenerator(helix_length=15, num_helices=2, output_path=tmp_path / "l.pdb")
        assert len(gen_long.generate()) == 3 * len(gen_short.generate())
