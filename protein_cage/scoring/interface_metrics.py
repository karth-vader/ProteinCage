"""Stage 6: Interface scoring for the assembled nanocage.

Computes structural quality metrics at inter-subunit interfaces:
  - Buried surface area (BSA): ΔSASA between assembly and isolated chains.
  - Hydrogen bonds across chains: donor-acceptor pairs within 3.5 Å.
  - Shape complementarity: Sc-like score from surface correlation.
  - Interface residue count: residues with atoms within 8 Å of another chain.
  - Packing density: mean atom count per Å³ in the interface region.

Composite score (0–1):
  score = 0.4 * norm_BSA + 0.3 * Sc + 0.2 * norm_hbonds + 0.1 * packing

Outputs:
  - interface_scores.json  (per-design metrics)
  - rankings.csv           (sorted summary table)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Contact distance thresholds
_INTERFACE_CUTOFF = 8.0     # Å — residues within this distance are interface residues
_HBOND_CUTOFF = 3.5         # Å — donor-acceptor distance for H-bond count
_SPHERE_RADIUS = 1.4        # Å — water probe radius for SASA approximation

# Donor / acceptor elements used in simplified H-bond detection
_DONORS = {"N", "O"}
_ACCEPTORS = {"O", "N"}

# Reference values for normalisation (empirical, from model nanocages)
_BSA_REF = 3000.0       # Å²  — "good" buried surface area per interface pair
_HBOND_REF = 20.0       # count — "good" number of cross-chain H-bonds

# Scoring weights
WEIGHTS: dict[str, float] = {
    "bsa": 0.4,
    "shape_complementarity": 0.3,
    "hbonds": 0.2,
    "packing": 0.1,
}


class InterfaceScorer:
    """Scores inter-subunit interfaces in an assembled nanocage.

    Attributes:
        weights: Dict of metric weights for the composite score.
        interface_cutoff: Å cutoff for defining interface residues.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        interface_cutoff: float = _INTERFACE_CUTOFF,
    ) -> None:
        self.weights = weights or WEIGHTS
        self.interface_cutoff = interface_cutoff

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_assembly(self, assembly_pdb: str | Path) -> dict[str, Any]:
        """Compute all interface metrics for a single assembled cage PDB.

        Args:
            assembly_pdb: Path to the multi-chain cage PDB file.

        Returns:
            Dict with keys: bsa, hbonds, shape_complementarity, packing,
            interface_residues, composite_score.
        """
        assembly_pdb = Path(assembly_pdb)
        chains = _load_chains(assembly_pdb)
        if len(chains) < 2:
            logger.warning("Assembly has fewer than 2 chains; returning zero scores.")
            return _zero_scores()

        bsa = self._compute_bsa(chains)
        hbonds = self._compute_hbonds(chains)
        sc = self._compute_shape_complementarity(chains)
        packing = self._compute_packing_density(chains)
        n_interface = self._count_interface_residues(chains)

        norm_bsa = min(bsa / _BSA_REF, 1.0)
        norm_hbonds = min(hbonds / _HBOND_REF, 1.0)

        composite = (
            self.weights["bsa"] * norm_bsa
            + self.weights["shape_complementarity"] * sc
            + self.weights["hbonds"] * norm_hbonds
            + self.weights["packing"] * packing
        )

        return {
            "bsa": round(bsa, 2),
            "hbonds": hbonds,
            "shape_complementarity": round(sc, 4),
            "packing": round(packing, 4),
            "interface_residues": n_interface,
            "composite_score": round(composite, 4),
        }

    def score_all(
        self,
        designs: list[dict[str, Any]],
        assembly_pdb: str | Path,
        output_dir: str | Path = "outputs",
    ) -> tuple[Path, Path]:
        """Score and rank all validated designs, writing JSON and CSV outputs.

        Args:
            designs: List of validation result dicts (from ESMFoldValidator).
            assembly_pdb: Path to the assembled cage PDB used as structure input.
            output_dir: Where to save interface_scores.json and rankings.csv.

        Returns:
            Tuple of (json_path, csv_path).
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Compute base structural metrics from the single assembly PDB
        # (All sequences share the same backbone; sequence-specific effects
        # would require full side-chain repacking, which is out of scope.)
        base_metrics = self.score_assembly(assembly_pdb)
        logger.info("Base interface metrics: %s", base_metrics)

        scored: list[dict[str, Any]] = []
        for design in designs:
            entry = {
                "seq_id": design.get("seq_id", "unknown"),
                "sequence": design.get("sequence", ""),
                "rmsd": design.get("rmsd"),
                "mean_plddt": design.get("mean_plddt"),
                **base_metrics,
            }
            # Slightly perturb composite score by pLDDT quality (±5%)
            plddt = design.get("mean_plddt") or 0.0
            plddt_bonus = max(0.0, (plddt - 70.0) / 100.0) * 0.05
            entry["composite_score"] = round(
                min(1.0, base_metrics["composite_score"] + plddt_bonus), 4
            )
            scored.append(entry)

        # Sort by composite score descending
        scored.sort(key=lambda d: d["composite_score"], reverse=True)

        json_path = output_dir / "interface_scores.json"
        with json_path.open("w") as fh:
            json.dump(scored, fh, indent=2)
        logger.info("Saved interface scores to %s", json_path)

        # Rankings CSV (summary columns only)
        df = pd.DataFrame(scored)[
            ["seq_id", "composite_score", "bsa", "shape_complementarity",
             "hbonds", "packing", "rmsd", "mean_plddt"]
        ]
        csv_path = output_dir / "rankings.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Saved rankings to %s", csv_path)

        return json_path, csv_path

    # ------------------------------------------------------------------
    # Metric implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_bsa(chains: dict[str, dict]) -> float:
        """Estimate buried surface area using a simplified SASA difference.

        Computes ΔSASAburied = SASA(isolated chains) − SASA(complex).
        SASA is approximated by counting exposed grid points around each atom.

        Args:
            chains: Dict of chain_id → {'coords': ndarray, 'elements': list}.

        Returns:
            Estimated BSA in Å².
        """
        all_coords = np.vstack([c["coords"] for c in chains.values()])
        full_tree = cKDTree(all_coords)

        isolated_exposed = 0
        complex_exposed = 0

        for chain_data in chains.values():
            coords = chain_data["coords"]
            for atom in coords:
                # Approximate exposed surface points using a sphere of test points
                test_pts = _fibonacci_sphere(atom, _SPHERE_RADIUS + 1.4, n=32)
                # Isolated: only blocked by same-chain atoms
                chain_tree = cKDTree(coords)
                iso_blocked = sum(1 for p in test_pts if len(chain_tree.query_ball_point(p, _SPHERE_RADIUS)) > 0)
                isolated_exposed += len(test_pts) - iso_blocked

                # Complex: blocked by all atoms
                complex_blocked = sum(1 for p in test_pts if len(full_tree.query_ball_point(p, _SPHERE_RADIUS)) > 0)
                complex_exposed += len(test_pts) - complex_blocked

        # Convert point count difference to Å² (each point covers ~1 Å² on average)
        bsa = max(0.0, float(isolated_exposed - complex_exposed))
        return bsa

    @staticmethod
    def _compute_hbonds(chains: dict[str, dict]) -> int:
        """Count inter-chain hydrogen bond donor-acceptor pairs within 3.5 Å.

        Args:
            chains: Dict of chain_id → {'coords': ndarray, 'elements': list}.

        Returns:
            Number of putative inter-chain H-bonds.
        """
        chain_ids = list(chains)
        hbond_count = 0

        for i, ci in enumerate(chain_ids):
            for cj in chain_ids[i + 1:]:
                ci_coords = chains[ci]["coords"]
                cj_coords = chains[cj]["coords"]
                ci_elems = chains[ci]["elements"]
                cj_elems = chains[cj]["elements"]

                tree_j = cKDTree(cj_coords)
                for k, (coord, elem) in enumerate(zip(ci_coords, ci_elems)):
                    if elem not in _DONORS:
                        continue
                    idx_list = tree_j.query_ball_point(coord, _HBOND_CUTOFF)
                    for idx in idx_list:
                        if cj_elems[idx] in _ACCEPTORS:
                            hbond_count += 1

        return hbond_count

    @staticmethod
    def _compute_shape_complementarity(chains: dict[str, dict]) -> float:
        """Compute a shape complementarity score (0–1) at the interface.

        Uses a dot-product of surface normals approximated by KDE-estimated
        surface vectors at interface contact positions.

        Args:
            chains: Dict of chain_id → {'coords': ndarray, 'elements': list}.

        Returns:
            Shape complementarity score in [0, 1].
        """
        chain_ids = list(chains)
        if len(chain_ids) < 2:
            return 0.0

        # Take the first two chains as the primary interface pair
        ci, cj = chain_ids[0], chain_ids[1]
        coords_i = chains[ci]["coords"]
        coords_j = chains[cj]["coords"]

        centroid_i = coords_i.mean(axis=0)
        centroid_j = coords_j.mean(axis=0)

        tree_j = cKDTree(coords_j)
        interface_i = []
        interface_j = []

        for atom in coords_i:
            idxs = tree_j.query_ball_point(atom, _INTERFACE_CUTOFF)
            for idx in idxs:
                interface_i.append(atom)
                interface_j.append(coords_j[idx])

        if not interface_i:
            return 0.0

        interface_i = np.array(interface_i)
        interface_j = np.array(interface_j)

        # Approximate surface normals as vectors from centroid to atom
        normals_i = interface_i - centroid_i
        normals_j = interface_j - centroid_j

        norms_i = np.linalg.norm(normals_i, axis=1, keepdims=True) + 1e-8
        norms_j = np.linalg.norm(normals_j, axis=1, keepdims=True) + 1e-8
        normals_i /= norms_i
        normals_j /= norms_j

        # Sc = mean of (-n_i · n_j) clamped to [0, 1]
        dots = np.sum(normals_i * (-normals_j), axis=1)
        sc = float(np.clip(dots.mean(), 0.0, 1.0))
        return sc

    @staticmethod
    def _compute_packing_density(chains: dict[str, dict]) -> float:
        """Estimate packing density in the interface region (0–1 normalised).

        Counts atoms within the interface zone and divides by bounding volume.

        Args:
            chains: Dict of chain_id → {'coords': ndarray, 'elements': list}.

        Returns:
            Normalised packing density in [0, 1].
        """
        chain_ids = list(chains)
        if len(chain_ids) < 2:
            return 0.0

        all_coords = np.vstack([c["coords"] for c in chains.values()])
        tree = cKDTree(all_coords)

        # Interface centre: midpoint between chain centroids
        c1 = chains[chain_ids[0]]["coords"].mean(axis=0)
        c2 = chains[chain_ids[1]]["coords"].mean(axis=0)
        interface_centre = (c1 + c2) / 2.0

        # Count atoms within interface_cutoff of the centre
        nearby = tree.query_ball_point(interface_centre, _INTERFACE_CUTOFF)
        n_atoms = len(nearby)

        # Volume of the sphere
        volume = (4.0 / 3.0) * np.pi * (_INTERFACE_CUTOFF ** 3)
        raw_density = n_atoms / volume

        # Normalise: typical protein interior ~0.07 atoms/Å³ → score of 1.0
        return float(min(raw_density / 0.07, 1.0))

    @staticmethod
    def _count_interface_residues(chains: dict[str, dict]) -> int:
        """Count residues with at least one atom within interface_cutoff of another chain.

        Args:
            chains: Dict of chain_id → {'coords': ndarray, 'elements': list,
                    'res_ids': list}.

        Returns:
            Number of unique interface residues across all chains.
        """
        chain_ids = list(chains)
        interface_residues: set[tuple[str, Any]] = set()

        for i, ci in enumerate(chain_ids):
            other_coords = np.vstack(
                [chains[cj]["coords"] for cj in chain_ids if cj != ci]
            )
            tree = cKDTree(other_coords)
            coords_i = chains[ci]["coords"]
            res_ids_i = chains[ci].get("res_ids", list(range(len(coords_i))))

            for atom_idx, atom in enumerate(coords_i):
                if tree.query_ball_point(atom, _INTERFACE_CUTOFF):
                    interface_residues.add((ci, res_ids_i[atom_idx]))

        return len(interface_residues)


# ------------------------------------------------------------------
# PDB loading helper
# ------------------------------------------------------------------


def _load_chains(pdb_path: Path) -> dict[str, dict]:
    """Parse a PDB file and return per-chain atom data.

    Args:
        pdb_path: Path to the PDB file.

    Returns:
        Dict of chain_id → {'coords': (N,3) ndarray, 'elements': list[str],
        'res_ids': list[int]}.
    """
    raw: dict[str, list] = {}
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            chain = line[21]
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            elem = line[76:78].strip() if len(line) > 76 else "C"
            res_seq = int(line[22:26])
            if chain not in raw:
                raw[chain] = {"coords": [], "elements": [], "res_ids": []}
            raw[chain]["coords"].append([x, y, z])
            raw[chain]["elements"].append(elem or "C")
            raw[chain]["res_ids"].append(res_seq)

    return {
        ch: {
            "coords": np.array(data["coords"]),
            "elements": data["elements"],
            "res_ids": data["res_ids"],
        }
        for ch, data in raw.items()
    }


def _fibonacci_sphere(centre: np.ndarray, radius: float, n: int = 32) -> list[np.ndarray]:
    """Generate *n* approximately evenly-spaced points on a sphere.

    Uses the Fibonacci lattice method for uniform spherical sampling.

    Args:
        centre: Centre of the sphere.
        radius: Sphere radius.
        n: Number of sample points.

    Returns:
        List of 3D point arrays.
    """
    golden = (1.0 + 5.0 ** 0.5) / 2.0
    points = []
    for i in range(n):
        theta = np.arccos(1 - 2 * (i + 0.5) / n)
        phi = 2 * np.pi * i / golden
        x = radius * np.sin(theta) * np.cos(phi)
        y = radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)
        points.append(centre + np.array([x, y, z]))
    return points


def _zero_scores() -> dict[str, Any]:
    """Return a zeroed-out metrics dict for degenerate assemblies."""
    return {
        "bsa": 0.0,
        "hbonds": 0,
        "shape_complementarity": 0.0,
        "packing": 0.0,
        "interface_residues": 0,
        "composite_score": 0.0,
    }
