"""Stage 2: Procedural alpha-helix bundle backbone generation.

Generates an idealised coiled-coil helix bundle that can form inter-subunit
interfaces when symmetry-expanded into a full nanocage assembly.

Helix geometry:
  - Rise per residue: 1.5 Å  (ideal α-helix)
  - Turn per residue: 100°   (ideal α-helix ≈ 3.6 res/turn → 100°/res)
  - Backbone atoms per residue: N, CA, C, O
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Ideal α-helix parameters
HELIX_RISE = 1.5       # Å per residue along the helix axis
HELIX_TURN = 100.0     # degrees per residue
CA_RADIUS = 2.3        # Å — CA displacement from local helix axis (minor radius)

# Bond lengths (Å) used to place N, C, O relative to CA
BOND_CA_N = 1.46
BOND_CA_C = 1.52
BOND_C_O = 1.23

# One-letter codes for the default sequence (alanine placeholder)
DEFAULT_AA = "A"


class HelixBundleGenerator:
    """Generates an idealised alpha-helix bundle as a PDB file.

    Each helix is placed with its axis parallel to the global z-axis and
    offset radially by *bundle_radius*, distributed evenly around the bundle
    axis.  The terminal residues of each helix are angled slightly outward so
    that symmetry-expanded copies produce inter-subunit interfaces.

    Attributes:
        helix_length: Number of residues per helix.
        num_helices: Number of helices in the bundle.
        bundle_radius: Radial offset of each helix axis from the bundle centre (Å).
        output_path: Where to write the PDB file.
    """

    def __init__(
        self,
        helix_length: int = 30,
        num_helices: int = 3,
        bundle_radius: float = 8.0,
        output_path: str | Path = "outputs/monomer_backbone.pdb",
    ) -> None:
        self.helix_length = helix_length
        self.num_helices = num_helices
        self.bundle_radius = bundle_radius
        self.output_path = Path(output_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> list[dict]:
        """Generate all atoms for the helix bundle.

        Returns:
            List of atom dicts with keys: serial, name, res_name, chain,
            res_seq, x, y, z, occupancy, b_factor, element.
        """
        logger.info(
            "Generating helix bundle: %d helices × %d residues, bundle_radius=%.1f Å",
            self.num_helices, self.helix_length, self.bundle_radius,
        )
        atoms: list[dict] = []
        atom_serial = 1
        res_seq_global = 1

        for helix_idx in range(self.num_helices):
            helix_atoms, atom_serial, res_seq_global = self._build_helix(
                helix_idx, atom_serial, res_seq_global
            )
            atoms.extend(helix_atoms)

        logger.info("Generated %d backbone atoms", len(atoms))
        return atoms

    def save(self, atoms: list[dict] | None = None) -> Path:
        """Write atoms to a PDB file.

        Args:
            atoms: Pre-computed atom list; if None, calls generate().

        Returns:
            Path to the written PDB file.
        """
        if atoms is None:
            atoms = self.generate()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_pdb(atoms, self.output_path)
        logger.info("Saved monomer backbone to %s", self.output_path)
        return self.output_path

    # ------------------------------------------------------------------
    # Helix construction
    # ------------------------------------------------------------------

    def _build_helix(
        self,
        helix_idx: int,
        atom_serial: int,
        res_seq_global: int,
    ) -> tuple[list[dict], int, int]:
        """Build all backbone atoms for one helix.

        Args:
            helix_idx: Zero-based helix index (determines angular placement).
            atom_serial: Starting PDB atom serial number.
            res_seq_global: Starting residue sequence number.

        Returns:
            Tuple of (atom_list, next_atom_serial, next_res_seq).
        """
        # Each helix axis is offset from the bundle centre by bundle_radius
        # and distributed evenly around 360°.
        angle_offset = 2 * math.pi * helix_idx / self.num_helices
        axis_x = self.bundle_radius * math.cos(angle_offset)
        axis_y = self.bundle_radius * math.sin(angle_offset)

        # Tilt the helix slightly outward so terminal residues face outward
        # and can form inter-subunit contacts.
        tilt_angle = math.radians(15.0)  # degrees of outward tilt
        tilt_axis = np.array([-math.sin(angle_offset), math.cos(angle_offset), 0.0])

        atoms: list[dict] = []
        chain_id = chr(ord("A") + helix_idx)

        for res_idx in range(self.helix_length):
            ca_xyz = self._ca_position(res_idx, axis_x, axis_y, tilt_angle, tilt_axis)
            residue_atoms = self._residue_atoms(
                ca_xyz,
                atom_serial,
                res_seq_global,
                chain_id,
            )
            atoms.extend(residue_atoms)
            atom_serial += len(residue_atoms)
            res_seq_global += 1

        return atoms, atom_serial, res_seq_global

    def _ca_position(
        self,
        res_idx: int,
        axis_x: float,
        axis_y: float,
        tilt_angle: float,
        tilt_axis: np.ndarray,
    ) -> np.ndarray:
        """Compute the CA position for residue *res_idx* along the helix.

        Uses ideal α-helix geometry with a supercoil displacement from the
        bundle axis.

        Args:
            res_idx: Residue index (0-based) along this helix.
            axis_x, axis_y: XY position of the helix axis in the bundle frame.
            tilt_angle: Outward tilt angle in radians.
            tilt_axis: Unit vector about which the tilt is applied.

        Returns:
            3D position of the CA atom.
        """
        # Local helix frame: CA sweeps a circle of radius CA_RADIUS
        # around the local helix axis (z), rising by HELIX_RISE per residue.
        theta = math.radians(HELIX_TURN * res_idx)
        local_x = CA_RADIUS * math.cos(theta)
        local_y = CA_RADIUS * math.sin(theta)
        local_z = HELIX_RISE * res_idx

        ca_local = np.array([local_x, local_y, local_z])

        # Apply the outward tilt (Rodrigues rotation around tilt_axis)
        ca_tilted = _rodrigues(ca_local, tilt_axis, tilt_angle)

        # Translate to the helix axis position in the bundle
        return ca_tilted + np.array([axis_x, axis_y, 0.0])

    def _residue_atoms(
        self,
        ca_xyz: np.ndarray,
        atom_serial: int,
        res_seq: int,
        chain_id: str,
    ) -> list[dict]:
        """Place N, CA, C, O atoms for one alanine residue around the CA position.

        Args:
            ca_xyz: Computed CA coordinates.
            atom_serial: Starting serial number for this residue.
            res_seq: Residue sequence number.
            chain_id: PDB chain identifier.

        Returns:
            List of 4 atom dicts.
        """
        # Approximate backbone geometry around CA
        # N is slightly below CA, C slightly above, O perpendicular to C
        n_xyz = ca_xyz + np.array([-BOND_CA_N * 0.5, 0.0, -BOND_CA_N * 0.866])
        c_xyz = ca_xyz + np.array([ BOND_CA_C * 0.5, 0.0,  BOND_CA_C * 0.866])
        o_xyz = c_xyz  + np.array([ BOND_C_O,        0.0,  0.0              ])

        template = {
            "res_name": "ALA",
            "chain": chain_id,
            "res_seq": res_seq,
            "occupancy": 1.0,
            "b_factor": 0.0,
        }
        backbone = [
            {**template, "serial": atom_serial,     "name": "N",  "element": "N", "x": n_xyz[0], "y": n_xyz[1], "z": n_xyz[2]},
            {**template, "serial": atom_serial + 1, "name": "CA", "element": "C", "x": ca_xyz[0],"y": ca_xyz[1],"z": ca_xyz[2]},
            {**template, "serial": atom_serial + 2, "name": "C",  "element": "C", "x": c_xyz[0], "y": c_xyz[1], "z": c_xyz[2]},
            {**template, "serial": atom_serial + 3, "name": "O",  "element": "O", "x": o_xyz[0], "y": o_xyz[1], "z": o_xyz[2]},
        ]
        return backbone


# ------------------------------------------------------------------
# PDB I/O
# ------------------------------------------------------------------


def _write_pdb(atoms: list[dict], path: Path) -> None:
    """Write atom records to a PDB-format file.

    Args:
        atoms: List of atom dicts as produced by HelixBundleGenerator.generate().
        path: Output file path.
    """
    with path.open("w") as fh:
        fh.write("REMARK  Generated by ProteinCage HelixBundleGenerator\n")
        current_chain = None
        for atom in atoms:
            if current_chain is not None and atom["chain"] != current_chain:
                fh.write("TER\n")
            current_chain = atom["chain"]
            # PDB ATOM record format (columns are 1-indexed in spec)
            fh.write(
                f"ATOM  {atom['serial']:5d} {atom['name']:^4s} {atom['res_name']:<3s} "
                f"{atom['chain']}{atom['res_seq']:4d}    "
                f"{atom['x']:8.3f}{atom['y']:8.3f}{atom['z']:8.3f}"
                f"{atom['occupancy']:6.2f}{atom['b_factor']:6.2f}          "
                f"{atom['element']:>2s}\n"
            )
        fh.write("TER\nEND\n")


# ------------------------------------------------------------------
# Geometry utilities
# ------------------------------------------------------------------


def _rodrigues(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotate vector *v* by *angle* radians about *axis* (Rodrigues' formula).

    Args:
        v: 3D vector to rotate.
        axis: Unit rotation axis (normalised internally).
        angle: Rotation angle in radians.

    Returns:
        Rotated 3D vector.
    """
    k = axis / np.linalg.norm(axis)
    return (v * math.cos(angle)
            + np.cross(k, v) * math.sin(angle)
            + k * np.dot(k, v) * (1 - math.cos(angle)))
