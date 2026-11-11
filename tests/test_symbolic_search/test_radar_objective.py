"""Tests for the AUROC objective and the Mahalanobis projection of TheoryRadar."""

import numpy as np
import pytest

from symbolic_search._heuristic_dag import auroc_safe, exact_optimal_f1
from symbolic_search._ops import BINARY_OPS_MINIMAL, UNARY_OPS_MINIMAL
from symbolic_search._projections import PROJECTIONS, MahalanobisProjection
from symbolic_search.radar import TheoryRadar


@pytest.fixture
def weak_shift():
    """Balanced classes, a small shift carried by x0 - x1, and a noise column."""
    rng = np.random.RandomState(7)
    n = 4000
    X = rng.normal(size=(n, 3))
    p = 1.0 / (1.0 + np.exp(-0.4 * (X[:, 0] - X[:, 1])))
    y = rng.uniform(size=n) < p
    return X, y, ["x0", "x1", "noise"]


def minimal(X, y, names, **kw):
    return TheoryRadar(
        X, y, feature_names=names, binary_ops=BINARY_OPS_MINIMAL, unary_ops=UNARY_OPS_MINIMAL, **kw
    )


class TestAucObjective:
    def test_default_objective_is_f1(self, weak_shift):
        X, y, names = weak_shift
        r = minimal(X, y, names).search(mode="strict", max_depth=2, verbose=False)
        assert r.objective == "f1"
        assert r.score == r.f1
        assert 0.5 <= r.auc <= 1.0

    def test_auc_finds_the_difference(self, weak_shift):
        X, y, names = weak_shift
        r = minimal(X, y, names).search(mode="strict", max_depth=2, verbose=False, objective="auc")
        target = auroc_safe(X[:, 0] - X[:, 1], y)
        assert r.objective == "auc"
        assert r.score == r.auc
        assert r.auc >= target - 1e-12
        assert r.auc > max(auroc_safe(X[:, j], y) for j in range(3))
        assert not r.guaranteed

    def test_auc_result_reports_f1_of_its_formula(self, weak_shift):
        X, y, names = weak_shift
        r = minimal(X, y, names).search(mode="strict", max_depth=2, verbose=False, objective="auc")
        assert r.formula in ("(x0 - x1)", "(x1 - x0)")
        assert r.f1 == pytest.approx(exact_optimal_f1(X[:, 0] - X[:, 1], y))

    def test_f1_objective_is_blind_to_the_shift(self, weak_shift):
        """The case the AUROC objective was added for: near balance, F1 barely moves."""
        X, y, names = weak_shift
        radar = minimal(X, y, names)
        by_f1 = radar.search(mode="strict", max_depth=2, verbose=False)
        by_auc = radar.search(mode="strict", max_depth=2, verbose=False, objective="auc")
        say_yes = 2 * y.mean() / (1 + y.mean())
        assert by_f1.f1 - say_yes < 0.05
        assert by_auc.auc >= by_f1.auc

    def test_auc_target_stops_search(self, weak_shift):
        X, y, names = weak_shift
        r = minimal(X, y, names).search(
            mode="strict", max_depth=3, f1_target=0.55, verbose=False, objective="auc"
        )
        assert r.target_met
        assert r.auc >= 0.55

    @pytest.mark.parametrize("mode", ["fast", "adaptive", "auto"])
    def test_auc_in_other_modes(self, weak_shift, mode):
        X, y, names = weak_shift
        r = minimal(X, y, names).search(
            mode=mode, max_depth=2, max_expansions=500, verbose=False, objective="auc", timeout=30
        )
        assert r.objective == "auc"
        assert r.auc > 0.55

    def test_bad_objective_raises(self, weak_shift):
        X, y, names = weak_shift
        with pytest.raises(ValueError):
            minimal(X, y, names).search(mode="fast", verbose=False, objective="logloss")

    def test_youden_with_auc_raises(self, weak_shift):
        X, y, names = weak_shift
        with pytest.raises(ValueError):
            minimal(X, y, names).search(mode="youden", verbose=False, objective="auc")


@pytest.fixture
def correlated_classes():
    """Two strongly correlated columns; the classes differ along the narrow direction."""
    rng = np.random.RandomState(11)
    n = 3000
    y = rng.uniform(size=n) < 0.5
    long = rng.normal(scale=3.0, size=n)
    short = rng.normal(scale=0.3, size=n) + np.where(y, 0.3, -0.3)
    X = np.column_stack([long + short, long - short, rng.normal(size=n)])
    return X, y, ["a", "b", "noise"]


class TestMahalanobisProjection:
    def test_registered(self):
        assert PROJECTIONS["mahalanobis"] is MahalanobisProjection

    def test_needs_labels(self, correlated_classes):
        X, _, _ = correlated_classes
        with pytest.raises(ValueError):
            MahalanobisProjection().fit_transform(X)

    def test_columns_and_discriminant(self, correlated_classes):
        X, y, _ = correlated_classes
        proj = MahalanobisProjection()
        proj.set_labels(y)
        Z = proj.fit_transform(X)
        assert Z.shape == (len(X), 6)
        assert proj.names == MahalanobisProjection.NAMES
        assert np.isfinite(Z).all()
        assert (Z[:, [0, 1, 3, 4]] >= 0).all()
        lin = Z[:, 2]
        assert auroc_safe(lin, y) > 0.8
        assert max(auroc_safe(X[:, j], y) for j in range(3)) < 0.6
        # positives sit nearer the positive centroid, so the discriminant is higher for them
        assert lin[y].mean() > lin[~y].mean()

    def test_matches_direct_formula(self, correlated_classes):
        X, y, _ = correlated_classes
        proj = MahalanobisProjection(shrinkage=0.0)
        proj.set_labels(y)
        Z = proj.fit_transform(X)
        pos, neg = X[y], X[~y]
        S = (len(pos) - 1) * np.cov(pos, rowvar=False) + (len(neg) - 1) * np.cov(neg, rowvar=False)
        P = np.linalg.inv(S / (len(X) - 2))
        d = X[0] - pos.mean(axis=0)
        assert Z[0, 0] == pytest.approx(float(np.sqrt(d @ P @ d)))

    def test_collinear_columns_do_not_fail(self):
        rng = np.random.RandomState(3)
        a = rng.normal(size=500)
        y = a + rng.normal(scale=0.5, size=500) > 0
        proj = MahalanobisProjection()
        proj.set_labels(y)
        Z = proj.fit_transform(np.column_stack([a, a, 2 * a]))
        assert np.isfinite(Z).all()

    def test_radar_uses_it_and_transforms_test_rows(self, correlated_classes):
        X, y, names = correlated_classes
        half = len(X) // 2
        radar = TheoryRadar(
            X[:half],
            y[:half],
            feature_names=names,
            binary_ops=BINARY_OPS_MINIMAL,
            unary_ops=UNARY_OPS_MINIMAL,
            projection="mahalanobis",
            subspace_k=9,
        )
        r = radar.search(mode="strict", max_depth=1, verbose=False, objective="auc")
        assert r.formula.startswith("maha_")
        Zte = radar.transform_test(X[half:])
        assert Zte.shape == (len(X) - half, 9)
        col = Zte[:, 3 + MahalanobisProjection.NAMES.index(r.formula)]
        assert auroc_safe(col, y[half:]) > 0.8
