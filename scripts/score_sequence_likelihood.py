#!/usr/bin/env python3
"""Score the committed example's sequences with ESM-2, against three controls.

Reads ``designed_sequences.fasta``, splits each 1080-residue entry into its
twelve 90-residue chains, and scores those chains beside:

  - ``natural_reference``   natural chains of the same length (upper control)
  - ``shuffled_mock``       the mock chains permuted (composition held fixed)
  - ``uniform_random``      residues drawn uniformly from the 20 (floor)

Writes ``sequence_likelihood.csv`` (one row per chain per run) and
``sequence_likelihood_summary.json`` (per-set means with bootstrap intervals,
plus every setting that was varied). Nothing already in the example is read for
writing or regenerated: the script only creates the two new files.

Usage:
    python scripts/score_sequence_likelihood.py                # headline run only
    python scripts/score_sequence_likelihood.py --all-variants # every variation
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

from protein_cage.scoring.sequence_likelihood import (
    SequenceLikelihoodScorer,
    bootstrap_difference_ci,
    bootstrap_mean_ci,
    shuffled,
    split_chains,
    uniform_random,
)

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "examples" / "tetrahedral_cage" / "tetrahedral"
REFERENCES = REPO / "examples" / "tetrahedral_cage" / "references"

CHAIN_LENGTH = 90
SHUFFLE_SEED = 1234
RANDOM_SEED = 5678
BOOTSTRAP_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000

SETS = ("mock_design", "natural_reference", "shuffled_mock", "uniform_random")


def read_fasta(path: Path) -> dict[str, str]:
    """Read a FASTA file, skipping ``;`` comment lines."""
    records: dict[str, str] = {}
    name = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            name = line[1:]
            records[name] = ""
        elif name is not None:
            records[name] += line
    return records


def build_chain_sets(
    reference_fasta: Path,
    concatenated: bool = False,
    shuffle_seed: int = SHUFFLE_SEED,
    random_seed: int = RANDOM_SEED,
) -> dict[str, list[tuple[str, str]]]:
    """Assemble the four sets as ``(label, sequence)`` pairs.

    Args:
        reference_fasta: The natural chains to use as the upper control.
        concatenated: Score each design as one 1080-residue string instead of
            splitting it into chains. Only for the variation check that the
            concatenation changes the number.
    """
    designs = read_fasta(EXAMPLE / "designed_sequences.fasta")

    mock: list[tuple[str, str]] = []
    for seq_id, sequence in sorted(designs.items()):
        if concatenated:
            mock.append((f"{seq_id}|concatenated", sequence))
        else:
            for i, chain in enumerate(split_chains(sequence, CHAIN_LENGTH), start=1):
                mock.append((f"{seq_id}|chain{i:02d}", chain))

    natural = [
        (header.split("|")[0], seq) for header, seq in read_fasta(reference_fasta).items()
    ]

    shuffle_rng = random.Random(shuffle_seed)
    shuffles = [(f"{label}|shuffled", shuffled(seq, shuffle_rng)) for label, seq in mock]

    random_rng = random.Random(random_seed)
    randoms = [
        (f"random{i:03d}", uniform_random(len(seq), random_rng))
        for i, (_, seq) in enumerate(mock, start=1)
    ]

    return {
        "mock_design": mock,
        "natural_reference": natural,
        "shuffled_mock": shuffles,
        "uniform_random": randoms,
    }


def run_one(
    run_id: str,
    checkpoint: str,
    scheme: str,
    reference_fasta: Path,
    concatenated: bool = False,
    trim_termini: int = 0,
    shuffle_seed: int = SHUFFLE_SEED,
) -> tuple[list[dict], dict]:
    """Score every set under one configuration."""
    scorer = SequenceLikelihoodScorer(
        checkpoint=checkpoint, scheme=scheme, trim_termini=trim_termini
    )
    chain_sets = build_chain_sets(
        reference_fasta, concatenated=concatenated, shuffle_seed=shuffle_seed
    )

    rows: list[dict] = []
    scores: dict[str, list[float]] = {}
    started = time.time()
    for set_name in SETS:
        entries = chain_sets[set_name]
        values = scorer.score_many(seq for _, seq in entries)
        scores[set_name] = values
        for (label, seq), value in zip(entries, values):
            rows.append(
                {
                    "run": run_id,
                    "set": set_name,
                    "label": label,
                    "length": len(seq),
                    "mean_pll_per_residue": round(value, 6),
                }
            )
        print(f"  {set_name:18s} n={len(values):3d} mean={sum(values)/len(values):+.4f}")

    summary = {
        "run": run_id,
        "checkpoint": checkpoint,
        "scheme": scheme,
        "reference_set": reference_fasta.name,
        "chain_handling": "concatenated_1080" if concatenated else f"per_{CHAIN_LENGTH}aa_chain",
        "trim_termini": trim_termini,
        "shuffle_seed": shuffle_seed,
        "random_seed": RANDOM_SEED,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "seconds": round(time.time() - started, 1),
        "sets": {},
        "differences": {},
    }
    for set_name in SETS:
        mean, lo, hi = bootstrap_mean_ci(
            scores[set_name], BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        summary["sets"][set_name] = {
            "n": len(scores[set_name]),
            "mean": round(mean, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "min": round(min(scores[set_name]), 6),
            "max": round(max(scores[set_name]), 6),
        }
    for a, b in (
        ("natural_reference", "uniform_random"),
        ("natural_reference", "mock_design"),
        ("mock_design", "shuffled_mock"),
        ("mock_design", "uniform_random"),
    ):
        diff, lo, hi = bootstrap_difference_ci(
            scores[a], scores[b], BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        summary["differences"][f"{a} - {b}"] = {
            "difference": round(diff, 6),
            "ci95": [round(lo, 6), round(hi, 6)],
            "excludes_zero": bool(lo > 0 or hi < 0),
        }
    return rows, summary


def variants(all_variants: bool) -> list[dict]:
    """The headline run, and the hand-picked values varied around it."""
    ref_a = REFERENCES / "natural_bundles.fasta"
    ref_b = REFERENCES / "natural_bundles_set_b.fasta"
    headline = dict(
        run_id="headline",
        checkpoint="facebook/esm2_t12_35M_UR50D",
        scheme="wt_marginals",
        reference_fasta=ref_a,
    )
    if not all_variants:
        return [headline]
    return [
        headline,
        dict(headline, run_id="esm2_150M", checkpoint="facebook/esm2_t30_150M_UR50D"),
        dict(headline, run_id="esm2_650M", checkpoint="facebook/esm2_t33_650M_UR50D"),
        dict(headline, run_id="masked_marginals_35M", scheme="masked_marginals"),
        dict(
            headline,
            run_id="masked_marginals_150M",
            scheme="masked_marginals",
            checkpoint="facebook/esm2_t30_150M_UR50D",
        ),
        dict(headline, run_id="reference_set_b", reference_fasta=ref_b),
        dict(headline, run_id="concatenated_1080", concatenated=True),
        dict(headline, run_id="trim_termini_5", trim_termini=5),
        dict(headline, run_id="shuffle_seed_99", shuffle_seed=99),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="also vary checkpoint, scheme, reference set, chain handling, trimming and seed",
    )
    parser.add_argument(
        "--only", nargs="*", default=None, help="run only these run ids"
    )
    parser.add_argument("--out-dir", type=Path, default=EXAMPLE)
    args = parser.parse_args()

    configs = variants(args.all_variants)
    if args.only:
        configs = [c for c in configs if c["run_id"] in args.only]

    all_rows: list[dict] = []
    summaries: list[dict] = []
    for config in configs:
        print(f"[{config['run_id']}] {config['checkpoint']} {config['scheme']}")
        rows, summary = run_one(**config)
        all_rows.extend(rows)
        summaries.append(summary)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "sequence_likelihood.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["run", "set", "label", "length", "mean_pll_per_residue"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = args.out_dir / "sequence_likelihood_summary.json"
    json_path.write_text(json.dumps({"runs": summaries}, indent=2) + "\n")
    print(f"wrote {csv_path}\nwrote {json_path}")


if __name__ == "__main__":
    main()
