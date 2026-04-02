"""Stage 3: Assembly builder — apply symmetry operators to the monomer backbone.

Reads a monomer PDB file, replicates it using the symmetry rotation matrices
and translation vectors from Stage 1, then runs the ClashFilter.  The final
multi-chain PDB is written to *output_path*.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from .clash_filter import ClashFilter

logger = logging.getLogger(__name__)


class AssemblyBuilder:
    """Applies symmetry operators to a monomer backbone to build a cage assembly.

    Attributes:
        clash_filter: ClashFilter instance for geometric quality checks.
        output_path: Where to write the assembled cage PDB.
    """

    def __init__(
        self,
        clash_cutoff: float = 2.0,
        min_interface_contacts: int = 5,
        min_interface_area: float = 400.0,
        output_path: str | Path = "outputs/assembled_cage.pdb",
    ) -> None:
        self.clash_filter = ClashFilter(
            clash_cutoff=clash_cutoff,
            min_interface_contacts=min_interface_contacts,
            min_interface_area=min_interface_area,
        )
        self.output_path = Path(output_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        monomer_pdb: str | Path,
        operators: dict[str, Any],
    ) -> Path | None:
        """Replicate the monomer backbone and write the assembled cage PDB.

        Args:
            monomer_pdb: Path to the monomer backbone PDB (from Stage 2).
            operators: Operator dict from SymmetryGenerator or load_symmetry_operators().

        Returns:
            Path to the assembled PDB, or None if the assembly fails filters.
        """
        monomer_pdb = Path(monomer_pdb)
        logger.info("Building assembly from %s with %d operators", monomer_pdb, operators["num_subunits"])

        monomer_coords, monomer_atoms = self._load_monomer(monomer_pdb)
        chains = self._apply_operators(monomer_coords, operators)

        passes, reason = self.clash_filter.check(chains)
        if not passes:
            logger.warning("Assembly failed filters: %s", reason)
            return None

        logger.info("Assembly passed all filters (%d chains)", len(chains))
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_assembly(monomer_atoms, operators, self.output_path)
        logger.info("Saved assembled cage to %s", self.output_path)
        return self.output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_monomer(pdb_path: Path) -> tuple[np.ndarray, list[dict]]:
        """Parse monomer PDB and return coordinates + atom records.

        Args:
            pdb_path: Path to the monomer PDB file.

        Returns:
            Tuple of (coords array (N,3), list of atom dicts).
        """
        atoms: list[dict] = []
        with pdb_path.open() as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                atoms.append({
                    "name":     line[12:16].strip(),
                    "res_name": line[17:20].strip(),
                    "chain":    line[21],
                    "res_seq":  int(line[22:26]),
                    "x":        float(line[30:38]),
                    "y":        float(line[38:46]),
                    "z":        float(line[46:54]),
                    "occupancy": float(line[54:60]) if len(line) > 60 else 1.0,
                    "b_factor":  float(line[60:66]) if len(line) > 66 else 0.0,
                    "element":   line[76:78].strip() if len(line) > 76 else "",
                })
        coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms])
        logger.debug("Loaded %d atoms from %s", len(atoms), pdb_path)
        return coords, atoms

    @staticmethod
    def _apply_operators(
        coords: np.ndarray, operators: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Apply rotation + translation to monomer coords for each subunit.

        Args:
            coords: (N, 3) array of monomer atom coordinates.
            operators: Symmetry operator dict.

        Returns:
            Dict mapping chain_id → (N, 3) transformed coordinate array.
        """
        chains: dict[str, np.ndarray] = {}
        rotations = operators["rotations"]
        translations = operators["translations"]

        for idx, (R, t) in enumerate(zip(rotations, translations)):
            chain_id = _index_to_chain(idx)
            # R rotates the monomer; t places the subunit origin on the cage
            transformed = (np.array(R) @ coords.T).T + np.array(t)
            chains[chain_id] = transformed

        return chains

    @staticmethod
    def _write_assembly(
        monomer_atoms: list[dict],
        operators: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Write the multi-chain assembly as a PDB file.

        Args:
            monomer_atoms: Atom records loaded from the monomer PDB.
            operators: Symmetry operator dict.
            output_path: Destination PDB path.
        """
        rotations = operators["rotations"]
        translations = operators["translations"]
        n_subunits = operators["num_subunits"]

        atom_serial = 1
        with output_path.open("w") as fh:
            fh.write(
                f"REMARK  ProteinCage assembled cage  "
                f"symmetry={operators['symmetry_type']}  "
                f"subunits={n_subunits}\n"
            )
            for idx in range(n_subunits):
                R = np.array(rotations[idx])
                t = np.array(translations[idx])
                chain_id = _index_to_chain(idx)

                for atom in monomer_atoms:
                    orig = np.array([atom["x"], atom["y"], atom["z"]])
                    new_xyz = R @ orig + t
                    elem = atom.get("element", "C") or "C"
                    fh.write(
                        f"ATOM  {atom_serial:5d} {atom['name']:^4s} {atom['res_name']:<3s} "
                        f"{chain_id}{atom['res_seq']:4d}    "
                        f"{new_xyz[0]:8.3f}{new_xyz[1]:8.3f}{new_xyz[2]:8.3f}"
                        f"{atom['occupancy']:6.2f}{atom['b_factor']:6.2f}          "
                        f"{elem:>2s}\n"
                    )
                    atom_serial += 1
                fh.write("TER\n")
            fh.write("END\n")


def _index_to_chain(idx: int) -> str:
    """Convert a zero-based subunit index to a PDB chain identifier.

    Uses A–Z then a–z then 0–9, giving 62 unique IDs (enough for icosahedral
    assemblies with 60 subunits).

    Args:
        idx: Zero-based subunit index.

    Returns:
        Single-character chain identifier.
    """
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    if idx < len(alphabet):
        return alphabet[idx]
    raise ValueError(f"Chain index {idx} exceeds available single-char IDs ({len(alphabet)})")
