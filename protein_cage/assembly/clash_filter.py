"""Geometric filters applied after symmetry expansion.

Filters:
  1. Steric clash: rejects if any inter-chain atom pair is closer than
     clash_cutoff (default 2.0 Å).
  2. Minimum interface contacts: rejects if fewer than min_contacts pairs
     exist within contact_cutoff (default 8.0 Å) across different chains.
  3. Minimum interface area proxy: rejects if the contact count times a
     per-contact area estimate falls below min_interface_area (Å²).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Approximate per-contact buried surface area used as a simple proxy
_AREA_PER_CONTACT = 20.0  # Å²


class ClashFilter:
    """Applies steric and interface quality filters to a multi-chain assembly.

    Attributes:
        clash_cutoff: Minimum allowed inter-chain atom distance (Å).
        min_interface_contacts: Minimum inter-chain contacts (within 8 Å).
        min_interface_area: Minimum estimated interface area (Å²).
        contact_cutoff: Distance used to count interface contacts (Å).
    """

    def __init__(
        self,
        clash_cutoff: float = 2.0,
        min_interface_contacts: int = 5,
        min_interface_area: float = 400.0,
        contact_cutoff: float = 8.0,
    ) -> None:
        self.clash_cutoff = clash_cutoff
        self.min_interface_contacts = min_interface_contacts
        self.min_interface_area = min_interface_area
        self.contact_cutoff = contact_cutoff

    def check(self, chains: dict[str, np.ndarray]) -> tuple[bool, str]:
        """Evaluate all filters for a multi-chain assembly.

        Args:
            chains: Mapping of chain_id → (N, 3) coordinate array.

        Returns:
            Tuple of (passes: bool, reason: str).  *reason* is 'OK' when all
            filters pass, or a human-readable rejection message.
        """
        chain_ids = list(chains)
        if len(chain_ids) < 2:
            return True, "OK"

        clash_result = self._check_clashes(chains, chain_ids)
        if clash_result is not None:
            return False, clash_result

        contact_result = self._check_contacts(chains, chain_ids)
        if contact_result is not None:
            return False, contact_result

        return True, "OK"

    # ------------------------------------------------------------------
    # Individual filters
    # ------------------------------------------------------------------

    def _check_clashes(
        self, chains: dict[str, np.ndarray], chain_ids: list[str]
    ) -> str | None:
        """Return a rejection message if any inter-chain clash is found.

        Args:
            chains: Chain coordinate dict.
            chain_ids: Ordered list of chain identifiers.

        Returns:
            Rejection string, or None if no clash detected.
        """
        for i, ci in enumerate(chain_ids):
            for cj in chain_ids[i + 1:]:
                coords_i = chains[ci]
                coords_j = chains[cj]
                tree = cKDTree(coords_j)
                dists, _ = tree.query(coords_i, k=1, workers=-1)
                min_dist = float(dists.min())
                if min_dist < self.clash_cutoff:
                    msg = (
                        f"Steric clash between chains {ci} and {cj}: "
                        f"min distance {min_dist:.2f} Å < cutoff {self.clash_cutoff:.2f} Å"
                    )
                    logger.debug(msg)
                    return msg
        return None

    def _check_contacts(
        self, chains: dict[str, np.ndarray], chain_ids: list[str]
    ) -> str | None:
        """Return a rejection message if inter-chain contacts are insufficient.

        Args:
            chains: Chain coordinate dict.
            chain_ids: Ordered list of chain identifiers.

        Returns:
            Rejection string, or None if contacts are sufficient.
        """
        total_contacts = 0
        for i, ci in enumerate(chain_ids):
            for cj in chain_ids[i + 1:]:
                coords_i = chains[ci]
                coords_j = chains[cj]
                tree = cKDTree(coords_j)
                # Count atoms in chain i within contact_cutoff of any atom in j
                pairs = tree.query_ball_point(coords_i, self.contact_cutoff)
                contacts = sum(len(p) > 0 for p in pairs)
                total_contacts += contacts

        if total_contacts < self.min_interface_contacts:
            return (
                f"Insufficient interface contacts: {total_contacts} < "
                f"{self.min_interface_contacts}"
            )

        # Area proxy
        estimated_area = total_contacts * _AREA_PER_CONTACT
        if estimated_area < self.min_interface_area:
            return (
                f"Insufficient interface area: {estimated_area:.0f} Å² < "
                f"{self.min_interface_area:.0f} Å²"
            )
        return None
