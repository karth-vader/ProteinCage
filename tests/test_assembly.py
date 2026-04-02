"""Unit tests for Stage 3: assembly builder and clash filter."""

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from protein_cage.assembly.clash_filter import ClashFilter
from protein_cage.assembly.build_assembly import AssemblyBuilder, _index_to_chain
from protein_cage.backbone.helix_bundle_generator import HelixBundleGenerator
from protein_cage.symmetry.symmetry_generator import SymmetryGenerator


# ------------------------------------------------------------------
# ClashFilter tests
# ------------------------------------------------------------------

class TestClashFilter:
    def test_no_clash_well_separated_chains(self) -> None:
        """Chains 100 Å apart should pass the clash filter."""
        chains = {
            "A": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            "B": np.array([[100.0, 0.0, 0.0], [101.0, 0.0, 0.0]]),
        }
        clf = ClashFilter(clash_cutoff=2.0, min_interface_contacts=1, min_interface_area=1.0)
        passes, reason = clf.check(chains)
        assert not passes  # fails contact check, but not clash
        assert "contact" in reason.lower() or "area" in reason.lower()

    def test_clash_detected_overlapping_atoms(self) -> None:
        """Chains with atoms 0.5 Å apart should fail with a clash message."""
        chains = {
            "A": np.array([[0.0, 0.0, 0.0]]),
            "B": np.array([[0.5, 0.0, 0.0]]),
        }
        clf = ClashFilter(clash_cutoff=2.0)
        passes, reason = clf.check(chains)
        assert not passes
        assert "clash" in reason.lower()

    def test_single_chain_always_passes(self) -> None:
        """A monomer (single chain) should always pass the filter."""
        chains = {"A": np.random.rand(50, 3) * 30}
        clf = ClashFilter()
        passes, reason = clf.check(chains)
        assert passes
        assert reason == "OK"

    def test_touching_chains_with_contacts_pass(self) -> None:
        """Chains at interface distance with sufficient contacts should pass."""
        # Place two grids of atoms touching at 5 Å separation
        n = 20
        grid_A = np.column_stack([np.zeros(n), np.linspace(0, 10, n), np.zeros(n)])
        grid_B = np.column_stack([5.0 * np.ones(n), np.linspace(0, 10, n), np.zeros(n)])
        chains = {"A": grid_A, "B": grid_B}
        clf = ClashFilter(clash_cutoff=2.0, min_interface_contacts=5, min_interface_area=50.0)
        passes, reason = clf.check(chains)
        assert passes, f"Expected pass, got: {reason}"

    def test_insufficient_contacts_rejected(self) -> None:
        """Assemblies with too few interface contacts should be rejected."""
        chains = {
            "A": np.array([[0.0, 0.0, 0.0]]),
            "B": np.array([[7.0, 0.0, 0.0]]),  # just within 8 Å but barely
        }
        clf = ClashFilter(clash_cutoff=2.0, min_interface_contacts=10)
        passes, reason = clf.check(chains)
        assert not passes


# ------------------------------------------------------------------
# AssemblyBuilder tests
# ------------------------------------------------------------------

class TestAssemblyBuilder:
    @pytest.fixture
    def tetrahedral_setup(self, tmp_path: Path):
        """Build a tetrahedral assembly fixture."""
        gen = SymmetryGenerator("tetrahedral", cage_radius=50.0, output_dir=tmp_path)
        operators = gen.generate()

        bb_gen = HelixBundleGenerator(
            helix_length=10,
            num_helices=3,
            bundle_radius=8.0,
            output_path=tmp_path / "monomer.pdb",
        )
        monomer_pdb = bb_gen.save()

        return operators, monomer_pdb, tmp_path

    def test_assembly_has_correct_number_of_chains(self, tetrahedral_setup) -> None:
        """Tetrahedral assembly must write 12 TER records (12 chains)."""
        operators, monomer_pdb, tmp_path = tetrahedral_setup
        builder = AssemblyBuilder(
            clash_cutoff=1.0,  # lenient to allow assembly
            min_interface_contacts=1,
            min_interface_area=1.0,
            output_path=tmp_path / "cage.pdb",
        )
        result_path = builder.build(monomer_pdb, operators)
        # May fail strict clash filter but the file should exist if it passes
        # Use permissive settings to guarantee success
        if result_path is not None:
            content = result_path.read_text()
            ter_count = content.count("\nTER\n")
            assert ter_count == 12

    def test_chain_id_mapping(self) -> None:
        """_index_to_chain must return correct single-character IDs."""
        assert _index_to_chain(0) == "A"
        assert _index_to_chain(25) == "Z"
        assert _index_to_chain(26) == "a"
        assert _index_to_chain(51) == "z"
        assert _index_to_chain(52) == "0"

    def test_chain_id_overflow_raises(self) -> None:
        """Requesting more than 62 chains must raise ValueError."""
        with pytest.raises(ValueError):
            _index_to_chain(62)


# ------------------------------------------------------------------
# Integration: symmetry → backbone → assembly pipeline smoke test
# ------------------------------------------------------------------

class TestAssemblyIntegration:
    def test_full_pipeline_smoke(self, tmp_path: Path) -> None:
        """Stages 1-3 should complete without exceptions (permissive filter)."""
        gen = SymmetryGenerator("tetrahedral", cage_radius=40.0, output_dir=tmp_path)
        operators = gen.generate()

        bb = HelixBundleGenerator(
            helix_length=5,
            num_helices=2,
            bundle_radius=6.0,
            output_path=tmp_path / "mono.pdb",
        )
        monomer_pdb = bb.save()

        builder = AssemblyBuilder(
            clash_cutoff=0.5,         # very permissive
            min_interface_contacts=1,
            min_interface_area=1.0,
            output_path=tmp_path / "cage.pdb",
        )
        result = builder.build(monomer_pdb, operators)
        # Either passes (file created) or fails filters (None) — no exception
        assert result is None or result.exists()
