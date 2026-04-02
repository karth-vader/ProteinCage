"""Unit tests for Stage 1: symmetry operator generation."""

import math
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from protein_cage.symmetry.symmetry_generator import (
    SymmetryGenerator,
    SYMMETRY_ORDERS,
    load_symmetry_operators,
    _rotation_matrix,
)


# ------------------------------------------------------------------
# Parametrised fixtures
# ------------------------------------------------------------------

SYMMETRY_TYPES = list(SYMMETRY_ORDERS.keys())


@pytest.fixture(params=SYMMETRY_TYPES)
def generator(request) -> SymmetryGenerator:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield SymmetryGenerator(
            symmetry_type=request.param,
            cage_radius=50.0,
            output_dir=tmpdir,
        )


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

class TestSymmetryGenerator:
    def test_correct_number_of_operators(self, generator: SymmetryGenerator) -> None:
        """Each symmetry group must produce the correct number of operators."""
        ops = generator.generate()
        expected = SYMMETRY_ORDERS[generator.symmetry_type]
        assert ops["num_subunits"] == expected, (
            f"{generator.symmetry_type}: expected {expected} subunits, got {ops['num_subunits']}"
        )

    def test_rotations_are_orthogonal(self, generator: SymmetryGenerator) -> None:
        """R @ R.T == I for every rotation matrix."""
        ops = generator.generate()
        for i, R in enumerate(ops["rotations"]):
            R = np.array(R)
            product = R @ R.T
            assert np.allclose(product, np.eye(3), atol=1e-6), (
                f"{generator.symmetry_type} rotation {i} is not orthogonal"
            )

    def test_rotations_have_determinant_one(self, generator: SymmetryGenerator) -> None:
        """det(R) == +1 for every proper rotation matrix."""
        ops = generator.generate()
        for i, R in enumerate(ops["rotations"]):
            R = np.array(R)
            det = np.linalg.det(R)
            assert math.isclose(det, 1.0, abs_tol=1e-6), (
                f"{generator.symmetry_type} rotation {i}: det={det:.6f}"
            )

    def test_identity_is_included(self, generator: SymmetryGenerator) -> None:
        """The identity matrix must be one of the rotation operators."""
        ops = generator.generate()
        has_identity = any(
            np.allclose(np.array(R), np.eye(3), atol=1e-6)
            for R in ops["rotations"]
        )
        assert has_identity, f"{generator.symmetry_type}: identity rotation missing"

    def test_translations_have_correct_length(self, generator: SymmetryGenerator) -> None:
        """Each translation vector must be at the configured cage_radius."""
        ops = generator.generate()
        for i, t in enumerate(ops["translations"]):
            norm = np.linalg.norm(np.array(t))
            assert math.isclose(norm, generator.cage_radius, rel_tol=1e-5), (
                f"{generator.symmetry_type} translation {i}: |t|={norm:.4f} != {generator.cage_radius}"
            )

    def test_save_and_load_roundtrip(self, generator: SymmetryGenerator) -> None:
        """Operators saved to JSON must survive a load round-trip."""
        ops = generator.generate()
        path = generator.save(ops)
        loaded = load_symmetry_operators(path)
        assert loaded["num_subunits"] == ops["num_subunits"]
        for R_orig, R_loaded in zip(ops["rotations"], loaded["rotations"]):
            assert np.allclose(np.array(R_orig), R_loaded, atol=1e-9)

    def test_invalid_symmetry_type_raises(self) -> None:
        """Unsupported symmetry types must raise ValueError."""
        with pytest.raises(ValueError, match="symmetry_type"):
            SymmetryGenerator(symmetry_type="cubic")


class TestRotationMatrix:
    def test_identity_at_zero_angle(self) -> None:
        R = _rotation_matrix(np.array([0.0, 0.0, 1.0]), 0.0)
        assert np.allclose(R, np.eye(3), atol=1e-9)

    def test_z_axis_quarter_turn(self) -> None:
        R = _rotation_matrix(np.array([0.0, 0.0, 1.0]), math.pi / 2)
        expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
        assert np.allclose(R, expected, atol=1e-9)

    def test_normalises_axis_automatically(self) -> None:
        """Rodrigues must handle unnormalised axis input."""
        R_normalised = _rotation_matrix(np.array([0.0, 0.0, 1.0]), math.pi / 3)
        R_unnormalised = _rotation_matrix(np.array([0.0, 0.0, 5.0]), math.pi / 3)
        assert np.allclose(R_normalised, R_unnormalised, atol=1e-9)
