"""Stage 4: ProteinMPNN sequence design runner.

ProteinMPNN (Dauparas et al., 2022) is not pip-installable.  This module
clones the repository into vendor/ProteinMPNN on first use and invokes its
inference script via subprocess.

Design strategy:
  - Input: the full multi-chain assembled cage PDB (so MPNN sees interfaces).
  - Output: FASTA sequences for a single chain (the asymmetric unit / monomer).

Hardware:
  - CUDA GPU detected at runtime → sequences_gpu designs.
  - CPU only → sequences_cpu designs.

Reference: https://github.com/dauparas/ProteinMPNN
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

PROTEINMPNN_REPO = "https://github.com/dauparas/ProteinMPNN.git"
_VENDOR_DIR = Path(__file__).resolve().parents[3] / "vendor" / "ProteinMPNN"


class ProteinMPNNRunner:
    """Runs ProteinMPNN inference to design sequences for an assembled cage.

    Attributes:
        num_seqs_cpu: Number of sequences to generate on CPU.
        num_seqs_gpu: Number of sequences to generate on GPU.
        vendor_dir: Path to the cloned ProteinMPNN repository.
    """

    def __init__(
        self,
        num_seqs_cpu: int = 8,
        num_seqs_gpu: int = 80,
        vendor_dir: str | Path = _VENDOR_DIR,
    ) -> None:
        self.num_seqs_cpu = num_seqs_cpu
        self.num_seqs_gpu = num_seqs_gpu
        self.vendor_dir = Path(vendor_dir)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("ProteinMPNNRunner device: %s", self._device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if the ProteinMPNN vendor directory exists."""
        return (self.vendor_dir / "protein_mpnn_run.py").exists()

    def install(self) -> None:
        """Clone the ProteinMPNN repository into vendor_dir if absent.

        Raises:
            RuntimeError: If git is not available or the clone fails.
        """
        if self.is_available():
            logger.info("ProteinMPNN already present at %s", self.vendor_dir)
            return
        if shutil.which("git") is None:
            raise RuntimeError("git is required to install ProteinMPNN but was not found.")
        self.vendor_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning ProteinMPNN from %s …", PROTEINMPNN_REPO)
        subprocess.run(
            ["git", "clone", "--depth", "1", PROTEINMPNN_REPO, str(self.vendor_dir)],
            check=True,
        )
        logger.info("ProteinMPNN cloned to %s", self.vendor_dir)

    def design(
        self,
        assembly_pdb: str | Path,
        output_dir: str | Path,
        chain_to_design: str = "A",
    ) -> list[tuple[str, str]]:
        """Run ProteinMPNN on the assembled cage and return designed sequences.

        Args:
            assembly_pdb: Path to the full multi-chain cage PDB.
            output_dir: Directory to write ProteinMPNN output files.
            chain_to_design: Chain to design (typically the asymmetric unit).

        Returns:
            List of (sequence_id, sequence) tuples.

        Raises:
            RuntimeError: If ProteinMPNN is not installed (call install() first).
        """
        if not self.is_available():
            raise RuntimeError(
                "ProteinMPNN not found. Call install() or set design.use_mock=true."
            )

        assembly_pdb = Path(assembly_pdb)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        num_seqs = self.num_seqs_gpu if self._device == "cuda" else self.num_seqs_cpu
        logger.info("Running ProteinMPNN: %d sequences on %s", num_seqs, self._device)

        fasta_path = self._run_mpnn(assembly_pdb, output_dir, num_seqs, chain_to_design)
        sequences = self._parse_fasta(fasta_path)
        logger.info("ProteinMPNN generated %d sequences", len(sequences))
        return sequences

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_mpnn(
        self,
        pdb_path: Path,
        output_dir: Path,
        num_seqs: int,
        chain_to_design: str,
    ) -> Path:
        """Invoke the ProteinMPNN inference script via subprocess.

        Args:
            pdb_path: Input PDB path.
            output_dir: Where ProteinMPNN writes its outputs.
            num_seqs: Number of sequences to sample.
            chain_to_design: Chain letter(s) to redesign.

        Returns:
            Path to the output FASTA file.
        """
        script = self.vendor_dir / "protein_mpnn_run.py"
        cmd = [
            sys.executable, str(script),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(output_dir),
            "--num_seq_per_target", str(num_seqs),
            "--sampling_temp", "0.1",
            "--chains_to_design", chain_to_design,
            "--use_soluble_model",
        ]
        if self._device == "cpu":
            cmd.append("--use_cpu")

        logger.debug("ProteinMPNN command: %s", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(self.vendor_dir))

        # ProteinMPNN writes seqs/[pdb_stem].fa
        stem = pdb_path.stem
        fasta_path = output_dir / "seqs" / f"{stem}.fa"
        if not fasta_path.exists():
            # Fall back to searching recursively
            candidates = list(output_dir.rglob("*.fa")) + list(output_dir.rglob("*.fasta"))
            if not candidates:
                raise FileNotFoundError(
                    f"Could not find ProteinMPNN FASTA output in {output_dir}"
                )
            fasta_path = candidates[0]
        return fasta_path

    @staticmethod
    def _parse_fasta(fasta_path: Path) -> list[tuple[str, str]]:
        """Parse a FASTA file into (seq_id, sequence) pairs.

        Args:
            fasta_path: Path to the FASTA file.

        Returns:
            List of (header, sequence) tuples.
        """
        sequences: list[tuple[str, str]] = []
        current_id: str | None = None
        current_seq: list[str] = []

        with fasta_path.open() as fh:
            for line in fh:
                line = line.rstrip()
                if line.startswith(">"):
                    if current_id is not None:
                        sequences.append((current_id, "".join(current_seq)))
                    current_id = line[1:]
                    current_seq = []
                else:
                    current_seq.append(line)

        if current_id is not None:
            sequences.append((current_id, "".join(current_seq)))

        return sequences
