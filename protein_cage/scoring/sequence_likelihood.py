"""Sequence-level scoring: ESM-2 pseudo-log-likelihood per residue.

The interface metrics in :mod:`interface_metrics` are computed from the shared
backbone, so every design in a run receives the same structural score and the
pipeline cannot rank two sequences against each other at all. This module adds
the first score that depends on the sequence itself.

For a sequence ``s`` of length ``L`` the score is the mean log-probability the
model assigns to the observed residues::

    pll(s) / L = (1 / L) * sum_i log p(s_i | context)

Two schemes decide what ``context`` means:

  - ``wt_marginals``: one forward pass over the unmasked sequence; position *i*
    is read off the logits at *i*. Cheap (one pass per sequence) and the
    default.
  - ``masked_marginals``: position *i* is masked and predicted from the rest of
    the sequence, one pass per position. ``L`` times the cost, and the usual
    definition of a pseudo-log-likelihood.

The number is a per-residue mean, so sequences of different length are
comparable; it is not calibrated and carries no units. It says how typical a
sequence looks to a model trained on natural proteins, which is not the same as
whether a chain folds, assembles, or is any good.

Scoring an assembly string
--------------------------
``designed_sequences.fasta`` in the committed example holds one entry per
design, each the twelve 90-residue chains of the cage concatenated into a
single 1080-residue string. That concatenation is a property of the file
format, not of any protein: a language model reading it sees eleven chain
junctions that do not exist. :func:`split_chains` splits it back into chains,
and chains are what should be scored.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# The 20 standard amino acids, in the order used for the uniform-random control.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Default ESM-2 checkpoint. The 35M model is small enough to run on a laptop
# CPU; the conclusions reported in the example were checked against 150M and
# 650M as well (see examples/.../sequence_likelihood_summary.json).
DEFAULT_CHECKPOINT = "facebook/esm2_t12_35M_UR50D"

SCHEMES = ("wt_marginals", "masked_marginals")


def split_chains(sequence: str, chain_length: int = 90) -> list[str]:
    """Split a concatenated assembly string into its equal-length chains.

    Args:
        sequence: Residue string, e.g. the 1080-residue entry written for a
            twelve-chain tetrahedral cage.
        chain_length: Residues per chain.

    Returns:
        The chains, in order.

    Raises:
        ValueError: If *sequence* is not a whole number of chains, which means
            the caller's chain length does not match the file.
    """
    if chain_length <= 0:
        raise ValueError(f"chain_length must be positive, got {chain_length}")
    if len(sequence) % chain_length != 0:
        raise ValueError(
            f"sequence of length {len(sequence)} is not a whole number of "
            f"{chain_length}-residue chains"
        )
    return [
        sequence[i : i + chain_length]
        for i in range(0, len(sequence), chain_length)
    ]


def shuffled(sequence: str, rng: random.Random) -> str:
    """Return *sequence* with its residues permuted.

    Composition is held exactly; order is destroyed. A score that drops from
    the real sequence to its shuffle is reading sequence context. A score that
    does not is reading amino acid composition only.
    """
    residues = list(sequence)
    rng.shuffle(residues)
    return "".join(residues)


def uniform_random(length: int, rng: random.Random) -> str:
    """Return a sequence of *length* residues drawn uniformly from the 20."""
    return "".join(rng.choice(AMINO_ACIDS) for _ in range(length))


def mean_log_prob(log_probs: np.ndarray, token_ids: Sequence[int]) -> float:
    """Mean log-probability of the observed tokens.

    Args:
        log_probs: ``(L, V)`` log-probabilities over the vocabulary, one row per
            scored residue, special tokens already stripped.
        token_ids: The ``L`` observed token ids.

    Returns:
        The mean over positions of ``log_probs[i, token_ids[i]]``.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    if log_probs.ndim != 2:
        raise ValueError(f"expected (L, V) log-probabilities, got {log_probs.shape}")
    if log_probs.shape[0] != len(token_ids):
        raise ValueError(
            f"{log_probs.shape[0]} rows for {len(token_ids)} tokens"
        )
    rows = np.arange(log_probs.shape[0])
    return float(log_probs[rows, np.asarray(token_ids)].mean())


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the mean of *values*, resampling whole chains.

    Residues within a chain are not independent, so the resampling unit is the
    chain, never the residue.

    Returns:
        ``(mean, lo, hi)`` where *lo* and *hi* bound the central interval.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[draws].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return (float(arr.mean()), float(lo), float(hi))


def bootstrap_difference_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap ``mean(a) - mean(b)``, resampling each set independently.

    Returns:
        ``(difference, lo, hi)``. An interval excluding zero is the only thing
        that licenses saying one set scores above the other.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size == 0 or arr_b.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws_a = arr_a[rng.integers(0, arr_a.size, size=(n_resamples, arr_a.size))]
    draws_b = arr_b[rng.integers(0, arr_b.size, size=(n_resamples, arr_b.size))]
    diffs = draws_a.mean(axis=1) - draws_b.mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(diffs, [tail, 1.0 - tail])
    return (float(arr_a.mean() - arr_b.mean()), float(lo), float(hi))


@dataclass
class SequenceLikelihoodScorer:
    """Scores residue strings with an ESM-2 masked language model.

    The model is loaded on first use, so constructing a scorer costs nothing
    and needs no network.

    Attributes:
        checkpoint: Hugging Face model id, e.g. ``facebook/esm2_t12_35M_UR50D``.
        scheme: ``wt_marginals`` or ``masked_marginals``.
        device: ``cpu``, ``mps``, ``cuda``, or ``None`` to pick the best
            available.
        trim_termini: Residues to drop from each end before scoring. Terminal
            positions see less context; set this to check the conclusion does
            not depend on them.
        batch_size: Masked copies per forward pass under ``masked_marginals``.
            Affects speed only: the copies are independent, so the score does
            not depend on it.
    """

    checkpoint: str = DEFAULT_CHECKPOINT
    scheme: str = "wt_marginals"
    device: str | None = None
    trim_termini: int = 0
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {self.scheme!r}")
        if self.trim_termini < 0:
            raise ValueError("trim_termini must not be negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._model = None
        self._tokenizer = None

    # -------------------------------------------------------------- loading
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "sequence likelihood scoring needs torch and transformers: "
                "pip install torch transformers"
            ) from exc

        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        logger.info("Loading %s on %s", self.checkpoint, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        model = AutoModelForMaskedLM.from_pretrained(self.checkpoint)
        self._model = model.to(self.device).eval()

    # -------------------------------------------------------------- scoring
    def score(self, sequence: str) -> float:
        """Mean log-probability per residue for one sequence."""
        return self.score_many([sequence])[0]

    def score_many(self, sequences: Iterable[str]) -> list[float]:
        """Score several sequences, in order.

        Each sequence is scored on its own, so no result depends on what else
        was in the batch.
        """
        self._load()
        return [self._score_one(seq) for seq in sequences]

    def _score_one(self, sequence: str) -> float:
        import torch

        if not sequence:
            raise ValueError("cannot score an empty sequence")
        trim = self.trim_termini
        if trim and len(sequence) <= 2 * trim:
            raise ValueError(
                f"trim_termini={trim} leaves nothing of a {len(sequence)}-residue sequence"
            )

        tok = self._tokenizer(sequence, return_tensors="pt")
        input_ids = tok["input_ids"].to(self.device)
        # ESM tokenizers wrap the sequence in <cls> ... <eos>; residue i of the
        # sequence is token i + 1. Locate the residue span rather than assuming.
        special = set(self._tokenizer.all_special_ids) - {self._tokenizer.mask_token_id}
        residue_pos = [
            i for i, t in enumerate(input_ids[0].tolist()) if t not in special
        ]
        if len(residue_pos) != len(sequence):
            raise ValueError(
                f"tokenizer produced {len(residue_pos)} residue tokens for "
                f"{len(sequence)} residues"
            )
        if trim:
            residue_pos = residue_pos[trim : len(residue_pos) - trim]

        with torch.no_grad():
            if self.scheme == "wt_marginals":
                logits = self._model(input_ids).logits[0]
                log_probs = torch.log_softmax(logits.float(), dim=-1)
                rows = log_probs[residue_pos].cpu().numpy()
                tokens = input_ids[0, residue_pos].cpu().tolist()
                return mean_log_prob(rows, tokens)

            # masked_marginals: one masked copy per scored position. The copies
            # are independent, so they go through the model in batches; the
            # result is identical to scoring them one at a time.
            mask_id = self._tokenizer.mask_token_id
            tokens = input_ids[0, residue_pos].cpu().tolist()
            rows = []
            for start in range(0, len(residue_pos), self.batch_size):
                block = residue_pos[start : start + self.batch_size]
                batch = input_ids.repeat(len(block), 1)
                batch[torch.arange(len(block)), torch.tensor(block)] = mask_id
                logits = self._model(batch).logits
                picked = logits[torch.arange(len(block)), torch.tensor(block)]
                rows.append(torch.log_softmax(picked.float(), dim=-1).cpu().numpy())
            return mean_log_prob(np.concatenate(rows), tokens)


__all__ = [
    "AMINO_ACIDS",
    "DEFAULT_CHECKPOINT",
    "SCHEMES",
    "SequenceLikelihoodScorer",
    "bootstrap_difference_ci",
    "bootstrap_mean_ci",
    "mean_log_prob",
    "shuffled",
    "split_chains",
    "uniform_random",
]
