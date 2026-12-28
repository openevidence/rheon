"""Packet pivot certificates preserve the original, order-sensitive tie set."""
import numpy as np

from rheon import geometry, support


def test_resolved_packets_do_not_project_all_rows(monkeypatch):
    # Orthogonal contrasts with one largest observation in each packet.
    n, d = 512, 5
    values = 4.0 ** -np.arange(d)
    x = np.zeros((n, d))
    x[:3*d] = np.kron(np.eye(d), np.array([[2.], [-1.], [-1.]])) * np.sqrt(values * n / 6)
    p = geometry.Projection(np.zeros(d), 1., np.eye(d), values, x, np.arange(n), 0.)
    norms = support.norms
    evaluated = []

    def count(rows, *args, **kwargs):
        evaluated.append(len(rows))
        return norms(rows, *args, **kwargs)

    monkeypatch.setattr(support, "norms", count)
    got = support._chart(p, None)
    np.testing.assert_allclose(got.scores, x, rtol=2e-15, atol=2e-15)
    assert not evaluated, "resolved packets still form every projected row"


def _wins(x, i, weight, basis, upper, radius):
    return support._packet_winner(x[i], weight, basis, upper.max(), lambda level: np.count_nonzero(upper >= level), radius)


def test_a_large_unprojected_length_is_not_a_certificate():
    x = np.array([[10., 0.], [0., 1.], [0., -0.25]])
    upper = np.sum(x * x, axis=1)
    assert _wins(x, 0, np.ones(2), np.zeros((0, 2)), upper, 0.)
    assert not _wins(x, 0, np.ones(2), x[:1] / 10, upper, 0.)


def test_hits_at_one_rounding_unit_of_the_boundary():
    r = 1. / 32
    border = 1. / (1. + 2. * r)
    for other in (border, np.nextafter(border, 0.), np.nextafter(border, 1.)):
        x = np.array([[1.], [other], [0.]])
        assert not _wins(x, 0, np.ones(1), x[:0], x[:, 0] ** 2, r)
    x[1] = 0.9 * border
    assert _wins(x, 0, np.ones(1), x[:0], x[:, 0] ** 2, r)


def test_pivot_proof_preserves_the_full_chart(monkeypatch):
    rng = np.random.default_rng(4831)
    x = rng.normal(size=(671, 12))
    u = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    pairs = np.vstack((x, -x))
    for a in (x, pairs, pairs[rng.permutation(len(pairs))] @ u, np.repeat(x, 2, axis=0)):
        p = geometry.project(a)
        for visits in (None, np.arange(len(a)) % 7 + 1):
            for residual in (False, True):
                with monkeypatch.context() as patch:
                    patch.setattr(support, "_packet_winner", lambda *args: False)
                    patch.setattr(support, "_packet_keys", lambda x, v: np.zeros(len(x), dtype=int))
                    expected = support._chart(p, visits, residual=residual)
                got = support._chart(p, visits, residual=residual)
                np.testing.assert_array_equal(got.scores, expected.scores)


def test_only_the_earliest_distance_class_can_win_a_packet(monkeypatch):
    from rheon import frame

    # Same first-axis leverage, different total lengths. Visits, when
    # present, order the rows before their distance classes do.
    n = 96
    x = np.zeros((n, 2))
    x[:, 0] = np.linspace(-1., 1., n)
    x[:2] = [[3., 0.], [-3., .5]]
    x[2, 1] = 1.
    p = geometry.Projection(np.zeros(2), 1., np.eye(2), np.array([4., 1.]), x, np.arange(n), 0.)
    calls = []
    full = frame.registered_order

    def record(*args):
        calls.append(True)
        return full(*args)

    monkeypatch.setattr(frame, "registered_order", record)
    for visits, sign in ((None, 1.), (np.r_[2, np.ones(n-1, dtype=int)], -1.)):
        got = support._chart(p, visits)
        np.testing.assert_array_equal(got.scores, x * [sign, 1.])
    assert not calls, "ordering distinct classes still enumerates the whole frame"
