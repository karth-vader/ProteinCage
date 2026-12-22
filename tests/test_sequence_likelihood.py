"""Unit tests for sequence-level scoring: chain splitting, controls, arithmetic.

No model is loaded and no network is used. The one part that needs ESM-2 is
``SequenceLikelihoodScorer._score_one``; everything it relies on for the actual
number is :func:`mean_log_prob`, which is tested here against logits written by
hand.
"""

import math
import random

import numpy as np
import pytest

from protein_cage.scoring.sequence_likelihood import (
    AMINO_ACIDS,
    SCHEMES,
    SequenceLikelihoodScorer,
    bootstrap_difference_ci,
    bootstrap_mean_ci,
    mean_log_prob,
    shuffled,
    split_chains,
    uniform_random,
)


# ------------------------------------------------------------------
# split_chains
# ------------------------------------------------------------------

def test_splits_an_assembly_string_into_equal_chains():
    sequence = "A" * 90 + "C" * 90 + "D" * 90
    chains = split_chains(sequence, 90)
    assert len(chains) == 3
    assert [len(c) for c in chains] == [90, 90, 90]
    assert "".join(chains) == sequence


def test_a_partial_chain_is_an_error_not_a_short_chain():
    with pytest.raises(ValueError, match="whole number"):
        split_chains("A" * 95, 90)


def test_chain_length_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        split_chains("ACDE", 0)


# ------------------------------------------------------------------
# Controls
# ------------------------------------------------------------------

def test_shuffling_holds_composition_and_changes_order():
    sequence = "MKVLAAGIVGLNLWQRSTYPHDEFC" * 4
    permuted = shuffled(sequence, random.Random(7))
    assert sorted(permuted) == sorted(sequence)
    assert permuted != sequence


def test_shuffling_is_reproducible_from_the_seed():
    sequence = "MKVLAAGIVGLNLWQRSTYPHDEFC" * 4
    assert shuffled(sequence, random.Random(7)) == shuffled(sequence, random.Random(7))


def test_uniform_random_uses_only_the_twenty_amino_acids():
    sequence = uniform_random(500, random.Random(3))
    assert len(sequence) == 500
    assert set(sequence) <= set(AMINO_ACIDS)


# ------------------------------------------------------------------
# mean_log_prob: the arithmetic, against logits written by hand
# ------------------------------------------------------------------

def test_mean_log_prob_against_hand_computed_logits():
    # Two positions, three-token vocabulary. Row 0 is uniform, so every token
    # has log(1/3); row 1 puts all but a sliver on token 2.
    log_probs = np.log(
        np.array(
            [
                [1 / 3, 1 / 3, 1 / 3],
                [0.1, 0.1, 0.8],
            ]
        )
    )
    # Observed tokens: the uniform position, then the confident one.
    expected = (math.log(1 / 3) + math.log(0.8)) / 2
    assert mean_log_prob(log_probs, [0, 2]) == pytest.approx(expected)
    # Picking the unlikely token at the second position must score worse.
    assert mean_log_prob(log_probs, [0, 0]) < mean_log_prob(log_probs, [0, 2])


def test_a_perfect_prediction_scores_zero():
    log_probs = np.log(np.array([[1.0, 1e-12], [1e-12, 1.0]]))
    assert mean_log_prob(log_probs, [0, 1]) == pytest.approx(0.0, abs=1e-9)


def test_mean_log_prob_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="tokens"):
        mean_log_prob(np.zeros((3, 5)), [0, 1])
    with pytest.raises(ValueError, match="log-probabilities"):
        mean_log_prob(np.zeros(5), [0])


# ------------------------------------------------------------------
# Bootstrap intervals
# ------------------------------------------------------------------

def test_bootstrap_mean_interval_brackets_the_mean():
    values = [-1.0, -1.1, -0.9, -1.05, -0.95, -1.2, -0.85]
    mean, lo, hi = bootstrap_mean_ci(values, n_resamples=2000, seed=1)
    assert mean == pytest.approx(float(np.mean(values)))
    assert lo < mean < hi


def test_identical_values_give_a_zero_width_interval():
    mean, lo, hi = bootstrap_mean_ci([-0.5] * 10, n_resamples=500, seed=1)
    assert (mean, lo, hi) == pytest.approx((-0.5, -0.5, -0.5))


def test_a_clear_separation_gives_an_interval_excluding_zero():
    high = [-0.4 + 0.01 * i for i in range(20)]
    low = [-2.0 + 0.01 * i for i in range(20)]
    diff, lo, hi = bootstrap_difference_ci(high, low, n_resamples=2000, seed=1)
    assert diff > 0
    assert lo > 0, "separated sets must give an interval above zero"


def test_two_samples_of_one_distribution_do_not_separate():
    rng = np.random.default_rng(11)
    a = rng.normal(-1.0, 0.2, 40).tolist()
    b = rng.normal(-1.0, 0.2, 40).tolist()
    _, lo, hi = bootstrap_difference_ci(a, b, n_resamples=2000, seed=2)
    assert lo < 0 < hi, "no real difference must not come back as one"


# ------------------------------------------------------------------
# Scorer construction (no model is loaded)
# ------------------------------------------------------------------

def test_an_unknown_scheme_is_refused_at_construction():
    with pytest.raises(ValueError, match="scheme"):
        SequenceLikelihoodScorer(scheme="perplexity")


def test_both_documented_schemes_are_accepted():
    for scheme in SCHEMES:
        assert SequenceLikelihoodScorer(scheme=scheme).scheme == scheme


def test_bad_trim_and_batch_values_are_refused():
    with pytest.raises(ValueError, match="trim_termini"):
        SequenceLikelihoodScorer(trim_termini=-1)
    with pytest.raises(ValueError, match="batch_size"):
        SequenceLikelihoodScorer(batch_size=0)
