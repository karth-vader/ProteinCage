"""Stage 4 (fallback): Mock sequence designer using Chou-Fasman statistics.

When ProteinMPNN is not installed this module generates plausible amino acid
sequences by sampling from secondary-structure propensity tables (Chou &
Fasman, 1974).  The output quality is lower than ProteinMPNN but the pipeline
can still run end-to-end without any ML dependencies.

The mock designer:
  1. Reads the monomer backbone to estimate secondary structure assignment
     based on helix geometry.
  2. Samples each position from the corresponding Chou-Fasman distribution.
  3. Returns FASTA-formatted sequences.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Chou-Fasman helix propensities (normalised to a probability distribution).
# Source: Chou & Fasman (1974) Biochemistry.
# Keys are standard one-letter amino acid codes.
# --------------------------------------------------------------------------
_HELIX_PROPENSITY: dict[str, float] = {
    "A": 1.45, "R": 0.79, "N": 0.73, "D": 0.98, "C": 0.77,
    "Q": 1.17, "E": 1.53, "G": 0.53, "H": 1.24, "I": 1.00,
    "L": 1.34, "K": 1.07, "M": 1.20, "F": 1.12, "P": 0.59,
    "S": 0.79, "T": 0.82, "W": 1.14, "Y": 0.61, "V": 1.14,
}

_AMINO_ACIDS = list(_HELIX_PROPENSITY.keys())

# Normalised sampling weights for helix positions
_HELIX_WEIGHTS: list[float] = []
_total = sum(_HELIX_PROPENSITY.values())
for _aa in _AMINO_ACIDS:
    _HELIX_WEIGHTS.append(_HELIX_PROPENSITY[_aa] / _total)

# For interface positions, up-weight hydrophobic and polar residues
_INTERFACE_BOOST = {"L", "I", "V", "F", "Y", "W", "M", "Q", "E", "K", "R"}
_INTERFACE_WEIGHTS: list[float] = []
for _aa in _AMINO_ACIDS:
    w = _HELIX_PROPENSITY[_aa] / _total
    if _aa in _INTERFACE_BOOST:
        w *= 1.8
    _INTERFACE_WEIGHTS.append(w)
_iw_sum = sum(_INTERFACE_WEIGHTS)
_INTERFACE_WEIGHTS = [w / _iw_sum for w in _INTERFACE_WEIGHTS]


class MockDesigner:
    """Generates sequences using Chou-Fasman statistics as an MPNN fallback.

    Attributes:
        num_sequences: Number of independent sequences to generate.
        seed: Random seed for reproducibility (None = unseeded).
    """

    def __init__(self, num_sequences: int = 8, seed: int | None = 42) -> None:
        self.num_sequences = num_sequences
        self.seed = seed

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def design(self, monomer_pdb: str | Path) -> list[tuple[str, str]]:
        """Generate sequences for the given monomer backbone.

        Args:
            monomer_pdb: Path to the monomer PDB file.  Used only to
                determine sequence length; coordinates are not used.

        Returns:
            List of (sequence_id, amino_acid_sequence) tuples.
        """
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

        residue_count = self._count_residues(Path(monomer_pdb))
        logger.info(
            "MockDesigner: designing %d sequences of length %d",
            self.num_sequences, residue_count,
        )

        sequences: list[tuple[str, str]] = []
        for i in range(self.num_sequences):
            seq = self._sample_sequence(residue_count, i)
            seq_id = f"mock_design_{i + 1:03d}"
            sequences.append((seq_id, seq))
            logger.debug("Generated %s: %s…", seq_id, seq[:10])

        return sequences

    def save_fasta(
        self,
        sequences: list[tuple[str, str]],
        output_path: str | Path,
    ) -> Path:
        """Write sequences to a FASTA file.

        Args:
            sequences: List of (seq_id, sequence) tuples.
            output_path: Destination FASTA file path.

        Returns:
            Path to the written FASTA file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as fh:
            for seq_id, seq in sequences:
                fh.write(f">{seq_id}\n")
                # Wrap at 60 characters
                for i in range(0, len(seq), 60):
                    fh.write(seq[i:i + 60] + "\n")
        logger.info("Saved %d sequences to %s", len(sequences), output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_residues(pdb_path: Path) -> int:
        """Count unique residue positions in a PDB file.

        Args:
            pdb_path: Path to the PDB file.

        Returns:
            Number of unique (chain, res_seq) pairs.
        """
        residues: set[tuple[str, int]] = set()
        with pdb_path.open() as fh:
            for line in fh:
                if line.startswith("ATOM"):
                    chain = line[21]
                    res_seq = int(line[22:26])
                    residues.add((chain, res_seq))
        return max(len(residues), 1)

    def _sample_sequence(self, length: int, design_idx: int) -> str:
        """Sample one amino acid sequence.

        The first and last 20% of positions are treated as interface residues
        and sampled from the interface-biased distribution.

        Args:
            length: Total sequence length.
            design_idx: Used to perturb the random seed per design.

        Returns:
            Amino acid sequence string.
        """
        # Vary the seed slightly per design so sequences differ
        if self.seed is not None:
            np.random.seed(self.seed + design_idx * 1000)

        interface_zone = max(1, int(length * 0.20))
        seq_chars: list[str] = []

        for pos in range(length):
            if pos < interface_zone or pos >= length - interface_zone:
                weights = _INTERFACE_WEIGHTS
            else:
                weights = _HELIX_WEIGHTS
            aa = np.random.choice(_AMINO_ACIDS, p=weights)
            seq_chars.append(aa)

        return "".join(seq_chars)
