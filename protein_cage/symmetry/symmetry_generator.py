"""Stage 1: Symmetry operator generation for protein nanocage assembly.

Generates rotation matrices and subunit positions for tetrahedral (T),
octahedral (O), and icosahedral (I) point-group symmetries.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Number of symmetry operators per point group
SYMMETRY_ORDERS = {
    "tetrahedral": 12,
    "octahedral": 24,
    "icosahedral": 60,
}


class SymmetryGenerator:
    """Generates symmetry operators and subunit positions for cage point groups.

    Attributes:
        symmetry_type: One of 'tetrahedral', 'octahedral', 'icosahedral'.
        cage_radius: Distance (Å) from cage centre to each subunit origin.
        output_dir: Directory where JSON operator files are saved.
    """

    def __init__(
        self,
        symmetry_type: str,
        cage_radius: float = 50.0,
        output_dir: str | Path = "protein_cage/symmetry",
    ) -> None:
        valid = set(SYMMETRY_ORDERS)
        if symmetry_type not in valid:
            raise ValueError(f"symmetry_type must be one of {valid}, got '{symmetry_type}'")
        self.symmetry_type = symmetry_type
        self.cage_radius = cage_radius
        self.output_dir = Path(output_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> dict[str, Any]:
        """Generate operators and subunit positions for the configured symmetry.

        Returns:
            Dictionary with keys 'rotations' (list of 3×3 matrices),
            'translations' (list of 3-vectors), and 'num_subunits' (int).
        """
        logger.info("Generating %s symmetry operators (R=%g Å)", self.symmetry_type, self.cage_radius)
        rotations = self._build_rotation_matrices()
        translations = self._build_translation_vectors(rotations)
        operators = {
            "symmetry_type": self.symmetry_type,
            "cage_radius": self.cage_radius,
            "num_subunits": len(rotations),
            "rotations": [R.tolist() for R in rotations],
            "translations": [t.tolist() for t in translations],
        }
        self._validate_operators(rotations)
        logger.info("Generated %d symmetry operators", len(rotations))
        return operators

    def save(self, operators: dict[str, Any] | None = None) -> Path:
        """Save operators to a JSON file in output_dir.

        Args:
            operators: Pre-computed operator dict; if None, calls generate().

        Returns:
            Path to the written JSON file.
        """
        if operators is None:
            operators = self.generate()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.output_dir / f"{self.symmetry_type}.json"
        with out_path.open("w") as fh:
            json.dump(operators, fh, indent=2)
        logger.info("Saved symmetry operators to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # Rotation matrix builders
    # ------------------------------------------------------------------

    def _build_rotation_matrices(self) -> list[np.ndarray]:
        """Dispatch to the correct point-group rotation builder."""
        builders = {
            "tetrahedral": self._tetrahedral_rotations,
            "octahedral": self._octahedral_rotations,
            "icosahedral": self._icosahedral_rotations,
        }
        return builders[self.symmetry_type]()

    def _tetrahedral_rotations(self) -> list[np.ndarray]:
        """Build the 12 proper rotation matrices of the T point group.

        The tetrahedral group T has:
          - 1 identity
          - 4 C3 axes (4 face normals, each with 2 non-trivial rotations → 8)
          - 3 C2 axes (edge midpoints → 3)
        Total = 12.
        """
        rotations = [np.eye(3)]

        # Four C3 axes: vertices of a tetrahedron inscribed in unit cube
        c3_axes = np.array([
            [ 1,  1,  1],
            [ 1, -1, -1],
            [-1,  1, -1],
            [-1, -1,  1],
        ], dtype=float)
        for axis in c3_axes:
            axis /= np.linalg.norm(axis)
            for k in (1, 2):
                rotations.append(_rotation_matrix(axis, 2 * math.pi * k / 3))

        # Three C2 axes: midpoints of opposite edges
        c2_axes = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ], dtype=float)
        for axis in c2_axes:
            rotations.append(_rotation_matrix(axis, math.pi))

        assert len(rotations) == 12, f"Expected 12 T rotations, got {len(rotations)}"
        return rotations

    def _octahedral_rotations(self) -> list[np.ndarray]:
        """Build the 24 proper rotation matrices of the O point group.

        Generated via the closure of C4 rotations about x,y,z axes.
        """
        seen: list[np.ndarray] = []
        x, y, z = np.eye(3)

        def add(R: np.ndarray) -> None:
            for S in seen:
                if np.allclose(R, S, atol=1e-9):
                    return
            seen.append(R)

        add(np.eye(3))
        # Generate all 24 by composing quarter-turns around x, y, z
        for ax in (x, y, z):
            for k in (1, 2, 3):
                add(_rotation_matrix(ax, math.pi / 2 * k))
        # Face diagonals (C3 axes through body diagonals)
        for s1 in (1, -1):
            for s2 in (1, -1):
                axis = np.array([1.0, float(s1), float(s2)])
                axis /= np.linalg.norm(axis)
                for k in (1, 2):
                    add(_rotation_matrix(axis, 2 * math.pi * k / 3))
        # Edge midpoints (C2)
        for pair in [(x + y), (x - y), (x + z), (x - z), (y + z), (y - z)]:
            ax = pair / np.linalg.norm(pair)
            add(_rotation_matrix(ax, math.pi))
        # Fill remaining via composition until we have 24
        for i in range(len(seen)):
            for j in range(len(seen)):
                if len(seen) >= 24:
                    break
                add(seen[i] @ seen[j])

        assert len(seen) == 24, f"Expected 24 O rotations, got {len(seen)}"
        return seen

    def _icosahedral_rotations(self) -> list[np.ndarray]:
        """Build the 60 proper rotation matrices of the I point group.

        Uses the golden ratio φ = (1+√5)/2 to define the 6 C5 axes of the
        icosahedron, then closes the group by composition.
        """
        phi = (1 + math.sqrt(5)) / 2
        seen: list[np.ndarray] = []

        def add(R: np.ndarray) -> None:
            for S in seen:
                if np.allclose(R, S, atol=1e-9):
                    return
            seen.append(R)

        add(np.eye(3))

        # 6 C5 axes along the 12 vertices of the icosahedron (6 pairs)
        c5_vertices = [
            np.array([0.0, 1.0, phi]),
            np.array([0.0, -1.0, phi]),
            np.array([0.0, 1.0, -phi]),
            np.array([0.0, -1.0, -phi]),
            np.array([1.0, phi, 0.0]),
            np.array([-1.0, phi, 0.0]),
            np.array([1.0, -phi, 0.0]),
            np.array([-1.0, -phi, 0.0]),
            np.array([phi, 0.0, 1.0]),
            np.array([-phi, 0.0, 1.0]),
            np.array([phi, 0.0, -1.0]),
            np.array([-phi, 0.0, -1.0]),
        ]
        for v in c5_vertices:
            axis = v / np.linalg.norm(v)
            for k in range(1, 5):
                add(_rotation_matrix(axis, 2 * math.pi * k / 5))

        # 10 C3 axes along face centres
        c3_vertices = [
            np.array([1.0, 1.0, 1.0]),
            np.array([-1.0, 1.0, 1.0]),
            np.array([1.0, -1.0, 1.0]),
            np.array([1.0, 1.0, -1.0]),
            np.array([-1.0, -1.0, 1.0]),
            np.array([-1.0, 1.0, -1.0]),
            np.array([1.0, -1.0, -1.0]),
            np.array([-1.0, -1.0, -1.0]),
            np.array([0.0, 1.0/phi, phi]),
            np.array([0.0, -1.0/phi, phi]),
        ]
        for v in c3_vertices:
            axis = v / np.linalg.norm(v)
            for k in (1, 2):
                add(_rotation_matrix(axis, 2 * math.pi * k / 3))

        # Close the group by composition until 60 unique elements
        changed = True
        while changed and len(seen) < 60:
            changed = False
            current_len = len(seen)
            for i in range(current_len):
                for j in range(current_len):
                    if len(seen) >= 60:
                        break
                    before = len(seen)
                    add(seen[i] @ seen[j])
                    if len(seen) > before:
                        changed = True

        assert len(seen) == 60, f"Expected 60 I rotations, got {len(seen)}"
        return seen

    # ------------------------------------------------------------------
    # Translation vectors
    # ------------------------------------------------------------------

    def _build_translation_vectors(
        self, rotations: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Place each subunit origin on the cage surface at cage_radius.

        The first subunit is placed at (0, 0, cage_radius).  Subsequent
        subunit origins are obtained by rotating that seed position.

        Args:
            rotations: List of rotation matrices from _build_rotation_matrices().

        Returns:
            List of 3-vectors, one per subunit.
        """
        seed = np.array([0.0, 0.0, self.cage_radius])
        return [R @ seed for R in rotations]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_operators(rotations: list[np.ndarray]) -> None:
        """Assert every matrix is a proper rotation (orthogonal, det = +1)."""
        for i, R in enumerate(rotations):
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
                raise ValueError(f"Rotation {i} is not orthogonal")
            det = np.linalg.det(R)
            if not math.isclose(det, 1.0, abs_tol=1e-6):
                raise ValueError(f"Rotation {i} has det={det:.6f}, expected 1.0")


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula — rotate by *angle* radians about *axis*.

    Args:
        axis: Unit vector (normalised inside the function for safety).
        angle: Rotation angle in radians.

    Returns:
        3×3 rotation matrix as a float64 ndarray.
    """
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    return np.array([
        [c + x*x*(1-c),   x*y*(1-c) - z*s, x*z*(1-c) + y*s],
        [y*x*(1-c) + z*s, c + y*y*(1-c),   y*z*(1-c) - x*s],
        [z*x*(1-c) - y*s, z*y*(1-c) + x*s, c + z*z*(1-c)  ],
    ])


def load_symmetry_operators(path: str | Path) -> dict[str, Any]:
    """Load symmetry operators from a JSON file.

    Args:
        path: Path to the JSON file produced by SymmetryGenerator.save().

    Returns:
        Dictionary with 'rotations', 'translations', and metadata.
    """
    path = Path(path)
    with path.open() as fh:
        data = json.load(fh)
    # Convert lists back to numpy arrays
    data["rotations"] = [np.array(R) for R in data["rotations"]]
    data["translations"] = [np.array(t) for t in data["translations"]]
    return data
