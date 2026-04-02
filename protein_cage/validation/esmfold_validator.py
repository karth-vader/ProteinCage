"""Stage 5: Folding validation via the ESMFold REST API.

For each designed sequence:
  1. POST to the ESMFold API (https://api.esmatlas.com/foldSequence/v1/pdb/).
  2. Receive a predicted PDB structure.
  3. Align predicted CA atoms to the designed monomer backbone.
  4. Compute RMSD and mean pLDDT.
  5. Accept designs with RMSD ≤ threshold and mean pLDDT ≥ plddt_threshold.

Robustness features:
  - Exponential-backoff retry (3 attempts by default).
  - 60-second per-request timeout.
  - Graceful degradation: API failures do not crash the pipeline; sequences
    are saved to a pending_validation/ directory for later processing.
  - 1-second inter-request delay to avoid hammering the API.

Reference: https://esmatlas.com/resources?action=fold
"""

from __future__ import annotations

import logging
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import requests

logger = logging.getLogger(__name__)

_ESMFOLD_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
_RETRY_BASE_DELAY = 2.0  # seconds; doubled each retry


class ESMFoldValidator:
    """Validates designed sequences by comparing ESMFold predictions to the backbone.

    Attributes:
        rmsd_threshold: Maximum allowed CA RMSD (Å) for a design to pass.
        plddt_threshold: Minimum mean pLDDT for a design to pass.
        api_retries: Number of retry attempts per sequence.
        api_timeout: Per-request HTTP timeout in seconds.
        output_dir: Base directory; predicted PDBs are saved here.
    """

    def __init__(
        self,
        rmsd_threshold: float = 2.5,
        plddt_threshold: float = 70.0,
        api_retries: int = 3,
        api_timeout: int = 60,
        output_dir: str | Path = "outputs",
    ) -> None:
        self.rmsd_threshold = rmsd_threshold
        self.plddt_threshold = plddt_threshold
        self.api_retries = api_retries
        self.api_timeout = api_timeout
        self.output_dir = Path(output_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        sequences: list[tuple[str, str]],
        monomer_pdb: str | Path,
    ) -> list[dict[str, Any]]:
        """Validate a list of designed sequences against the monomer backbone.

        Args:
            sequences: List of (seq_id, amino_acid_sequence) tuples.
            monomer_pdb: Path to the reference monomer backbone PDB.

        Returns:
            List of result dicts, one per sequence, with keys:
            seq_id, sequence, passed, rmsd, mean_plddt, predicted_pdb_path,
            failure_reason.
        """
        reference_ca = _load_ca_coords(Path(monomer_pdb))
        logger.info("Validating %d sequences (reference: %d CA atoms)", len(sequences), len(reference_ca))

        results: list[dict[str, Any]] = []
        pending_dir = self.output_dir / "pending_validation"
        predicted_dir = self.output_dir / "predicted_structures"
        predicted_dir.mkdir(parents=True, exist_ok=True)

        for seq_id, sequence in sequences:
            time.sleep(1.0)  # rate limiting
            result = self._validate_one(seq_id, sequence, reference_ca, predicted_dir, pending_dir)
            results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            logger.info(
                "[%s] %s  RMSD=%.2f Å  pLDDT=%.1f",
                status, seq_id, result.get("rmsd", float("nan")), result.get("mean_plddt", 0.0),
            )

        passed = sum(1 for r in results if r["passed"])
        logger.info("Validation complete: %d/%d sequences passed", passed, len(results))
        return results

    # ------------------------------------------------------------------
    # Per-sequence validation
    # ------------------------------------------------------------------

    def _validate_one(
        self,
        seq_id: str,
        sequence: str,
        reference_ca: np.ndarray,
        predicted_dir: Path,
        pending_dir: Path,
    ) -> dict[str, Any]:
        """Fold and evaluate a single sequence.

        Args:
            seq_id: Identifier for logging and file naming.
            sequence: Amino acid sequence string.
            reference_ca: (N, 3) CA coordinates of the reference backbone.
            predicted_dir: Where to save the predicted PDB.
            pending_dir: Where to save sequences if the API is unavailable.

        Returns:
            Result dict (see validate() docstring for keys).
        """
        base_result: dict[str, Any] = {
            "seq_id": seq_id,
            "sequence": sequence,
            "passed": False,
            "rmsd": None,
            "mean_plddt": None,
            "predicted_pdb_path": None,
            "failure_reason": None,
        }

        pdb_text = self._fold_with_retry(sequence)

        if pdb_text is None:
            # API unavailable — save to pending
            self._save_pending(seq_id, sequence, pending_dir)
            base_result["failure_reason"] = "ESMFold API unavailable; saved to pending_validation/"
            return base_result

        # Save predicted structure
        pred_path = predicted_dir / f"{seq_id}_predicted.pdb"
        pred_path.write_text(pdb_text)
        base_result["predicted_pdb_path"] = str(pred_path)

        # Parse predicted CA coords and pLDDT
        predicted_ca, plddt_values = _parse_predicted_pdb(pdb_text)
        if predicted_ca is None or len(predicted_ca) == 0:
            base_result["failure_reason"] = "Could not parse predicted PDB"
            return base_result

        mean_plddt = float(np.mean(plddt_values)) if len(plddt_values) > 0 else 0.0
        base_result["mean_plddt"] = mean_plddt

        # Compute RMSD after alignment
        rmsd = _compute_aligned_rmsd(reference_ca, predicted_ca)
        base_result["rmsd"] = rmsd

        # Apply thresholds
        if mean_plddt < self.plddt_threshold:
            base_result["failure_reason"] = (
                f"pLDDT {mean_plddt:.1f} < threshold {self.plddt_threshold:.1f}"
            )
        elif rmsd > self.rmsd_threshold:
            base_result["failure_reason"] = (
                f"RMSD {rmsd:.2f} Å > threshold {self.rmsd_threshold:.2f} Å"
            )
        else:
            base_result["passed"] = True

        return base_result

    def _fold_with_retry(self, sequence: str) -> str | None:
        """POST sequence to ESMFold API with exponential backoff.

        Args:
            sequence: Amino acid sequence to fold.

        Returns:
            PDB text string, or None if all retries fail.
        """
        delay = _RETRY_BASE_DELAY
        for attempt in range(1, self.api_retries + 1):
            try:
                response = requests.post(
                    _ESMFOLD_URL,
                    data=sequence,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=self.api_timeout,
                )
                response.raise_for_status()
                return response.text
            except requests.RequestException as exc:
                logger.warning(
                    "ESMFold attempt %d/%d failed: %s", attempt, self.api_retries, exc
                )
                if attempt < self.api_retries:
                    logger.debug("Retrying in %.1f seconds…", delay)
                    time.sleep(delay)
                    delay *= 2.0

        logger.warning("ESMFold API unavailable after %d attempts", self.api_retries)
        return None

    def _save_pending(self, seq_id: str, sequence: str, pending_dir: Path) -> None:
        """Save a sequence to the pending_validation directory.

        Args:
            seq_id: Sequence identifier.
            sequence: Amino acid sequence.
            pending_dir: Directory to write the FASTA file.
        """
        pending_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = pending_dir / f"{seq_id}.fasta"
        with fasta_path.open("w") as fh:
            fh.write(f">{seq_id}\n{sequence}\n")
        logger.info("Saved pending sequence to %s", fasta_path)


# ------------------------------------------------------------------
# PDB parsing helpers
# ------------------------------------------------------------------


def _load_ca_coords(pdb_path: Path) -> np.ndarray:
    """Extract CA coordinates from a PDB file.

    Args:
        pdb_path: Path to the PDB file.

    Returns:
        (N, 3) array of CA atom coordinates.
    """
    coords: list[list[float]] = []
    with pdb_path.open() as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords) if coords else np.empty((0, 3))


def _parse_predicted_pdb(pdb_text: str) -> tuple[np.ndarray | None, np.ndarray]:
    """Parse CA coordinates and pLDDT (B-factor) from a predicted PDB string.

    Args:
        pdb_text: PDB format string as returned by ESMFold.

    Returns:
        Tuple of (CA coordinates array, pLDDT values array).
        CA array is None if no atoms are parsed.
    """
    ca_coords: list[list[float]] = []
    plddt: list[float] = []

    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            ca_coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            try:
                plddt.append(float(line[60:66]))
            except ValueError:
                plddt.append(0.0)

    if not ca_coords:
        return None, np.array([])
    return np.array(ca_coords), np.array(plddt)


def _compute_aligned_rmsd(ref: np.ndarray, pred: np.ndarray) -> float:
    """Superpose *pred* onto *ref* and return the CA RMSD (Kabsch algorithm).

    Truncates to the shorter length if sizes differ.

    Args:
        ref: (N, 3) reference CA coordinates.
        pred: (M, 3) predicted CA coordinates.

    Returns:
        RMSD in Å after optimal superposition.
    """
    n = min(len(ref), len(pred))
    if n == 0:
        return float("inf")

    r = ref[:n].copy()
    p = pred[:n].copy()

    # Centre both structures
    r -= r.mean(axis=0)
    p -= p.mean(axis=0)

    # Kabsch rotation matrix
    H = p.T @ r
    U, _, Vt = np.linalg.svd(H)
    # Correct for reflection
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    rot = Vt.T @ D @ U.T

    p_rot = p @ rot.T
    diff = r - p_rot
    rmsd = float(np.sqrt((diff ** 2).sum() / n))
    return rmsd
