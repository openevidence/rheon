"""Fast numerical and CLI checks for terminal benchmarks, without fitting."""

import csv
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import terminal_fates
from terminal_stress import sample


def _score(labels, probabilities, *, sites=(), progress=None):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    model = SimpleNamespace(
        fate_probs_=probabilities,
        fate_sites_=np.asarray(sites, dtype=int),
        n_fates_=probabilities.shape[1],
    )
    progress = np.ones(len(labels)) if progress is None else np.asarray(progress)
    return terminal_fates.score(model, labels, progress)


def test_matching_is_one_to_one_and_invariant_to_column_order():
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.7, 0.3]])
    expected = {
        "truth": 2, "exact": 1, "mae": 0, "recall": 0, "minor_hit": None,
        "auroc": 1, "brier": (0.02 + 0.08 + 0.72 + 0.98) / 4,
    }
    # Both arms give most mass to column 0. The larger gain comes from arm 0.
    for columns in (probabilities, probabilities[:, ::-1]):
        assert _score([0, 0, 1, 1], columns) == pytest.approx(expected)


def test_extra_column_contributes_squared_probability_to_brier():
    result = _score([0, 1], [[0.7, 0.1, 0.2], [0.1, 0.6, 0.3]])

    assert (result["truth"], result["exact"], result["mae"]) == (2, 0, 1)
    assert result["auroc"] == pytest.approx(1)
    assert result["brier"] == pytest.approx((0.14 + 0.26) / 2)


def test_missing_arm_and_unassigned_cell_have_zero_probability():
    result = _score([0, 0, 1, 2], [[1, 0], [0, 0], [0, 1], [0, 0]])

    assert (result["truth"], result["exact"], result["mae"]) == (3, 0, 1)
    assert result["minor_hit"] is None  # Two arms tie for smallest.
    # Arm 0 wins half its comparisons and ties the rest. Arm 2 always ties.
    assert result["auroc"] == pytest.approx((0.75 + 1 + 0.5) / 3)
    assert result["brier"] == pytest.approx(2 / 4)


@pytest.mark.parametrize(("truth", "auroc"), [(1, None), (2, 0.5)])
def test_abstention_scores_zero_recall_and_unit_brier(truth, auroc):
    assert _score(np.arange(truth), np.empty((truth, 0))) == {
        "truth": truth, "exact": 0, "mae": truth, "recall": 0,
        "minor_hit": None, "auroc": auroc, "brier": 1,
    }


@pytest.mark.parametrize(("minor_progress", "hits"), [(np.nextafter(0.5, 0), 1), (0.5, 2)])
@pytest.mark.parametrize("minor", [0, 1])
def test_distal_recall_counts_distinct_arms_and_excludes_trunk(minor_progress, hits, minor):
    major = 1 - minor
    committed_labels = [major, major, minor, major]
    result = _score(
        [-1, *committed_labels],
        np.vstack(([0.5, 0.5], np.eye(2)[committed_labels])),
        sites=[0, 1, 2, 3],
        progress=[1, 0.8, 0.9, minor_progress, 1],
    )

    assert result["recall"] == pytest.approx(hits / 2)
    assert result["minor_hit"] == hits - 1
    assert result["brier"] == pytest.approx(0)
    assert result["auroc"] == pytest.approx(1)


def test_rare_fork_is_repeatable_and_prevalence_uses_all_cells():
    kind = "rare_02pct"
    first = sample(kind, 19)
    second = sample(kind, 19)
    x, stage, labels, progress = first

    assert x.shape == (600, 20)
    assert stage.shape == labels.shape == progress.shape == (600,)
    arms, counts = np.unique(labels, return_counts=True)
    np.testing.assert_array_equal(arms, [-1, 0, 1])
    np.testing.assert_array_equal(counts, [300, 288, 12])
    assert np.count_nonzero(progress[labels == 1] >= 0.5) == 6
    for actual, repeated in zip(first, second, strict=True):
        np.testing.assert_array_equal(actual, repeated)


def test_cli_rejects_duplicate_case_before_running(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["terminal_fates.py", "--case", "cloud", "--case", "cloud"])
    monkeypatch.setattr(terminal_fates, "run", lambda *_: pytest.fail("duplicate case ran"))

    with pytest.raises(SystemExit) as failure:
        terminal_fates.main()

    output = capsys.readouterr()
    assert failure.value.code == 2
    assert output.out == ""
    assert "--case cannot be repeated" in output.err


def test_cli_csv_has_full_header_when_null_case_comes_first(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "terminal_fates.py", "--case", "cloud", "--case", "fork", "--start", "3", "--seeds", "1",
    ])

    def run_case(kind, seed):
        if kind == "cloud":
            return {"kind": kind, "seed": seed, "family": "static_null"}
        return {"kind": kind, "seed": seed, "family": "branch", "truth": 2, "brier": 0.25}

    monkeypatch.setattr(terminal_fates, "run", run_case)
    terminal_fates.main()

    rows = csv.DictReader(capsys.readouterr().out.splitlines())
    assert rows.fieldnames == (
        "version kind family seed n d root inputs seconds fates cycles abstain static mode clocks "
        "output truth exact mae recall minor_hit auroc brier time_rho root_rho"
    ).split()
    assert [(row["kind"], row["seed"], row["truth"], row["brier"]) for row in rows] == [
        ("cloud", "3", "", ""), ("fork", "3", "2", "0.25"),
    ]


def test_rank_correlation_handles_missing_or_constant_stages():
    rho = terminal_fates.rho
    assert rho(np.array([1., np.nan, 3.]), np.array([3., 2., 1.])) == pytest.approx(-1)
    assert rho(np.ones(3), np.arange(3.)) == 0
    assert rho(np.arange(3.), np.array([np.inf, np.nan, 1.])) == 0
