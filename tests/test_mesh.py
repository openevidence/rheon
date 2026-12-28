"""Walks on a few neighbors per cell lead as far as walks on whole tracts."""
import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from rheon import Rheon, model
from rheon import graph as mesh_graph
from rheon.arrival import Arrival
from rheon.fate import mobility
from rheon.geometry import project, squared_norm
from rheon.graph import Contacts, lifetime, mesh, nearest, neighborhood, tract_size, transport
from rheon.kinetic import harmonics
from rheon.orientation import flow


def _path(n, noise, seed):
    rng = np.random.default_rng(seed)
    s = rng.random(n)
    frame = np.linalg.qr(rng.normal(size=(12, 2)))[0]
    return s, np.c_[np.cos(2 * s), np.sin(2 * s)] @ frame.T + noise * rng.normal(size=(n, 12))


def test_small_sets_keep_whole_tracts():
    _, x = _path(900, 0.1, 1)
    a, b = neighborhood(x), neighborhood(x, tract_size(900))
    assert mesh(900) == tract_size(900) and a.stride == 1.0
    np.testing.assert_array_equal(a.index, b.index)
    np.testing.assert_array_equal(a.directed.data, b.directed.data)
    field = np.random.default_rng(2).normal(size=(900, 3))
    np.testing.assert_array_equal(a.average(field), field[a.index].mean(axis=1))


@pytest.mark.parametrize("noise", [0.0, 0.02, 0.3])
def test_as_many_steps_as_lead_through_a_tract(noise):
    n = 6000
    s, x = _path(n, noise, 3)
    fine, whole = neighborhood(x), neighborhood(x, tract_size(n))
    assert fine.index.shape[1] == mesh(n) == 52 < tract_size(n) == 78
    far = np.sort(squared_norm(x[:50, None].repeat(n, axis=1).reshape(-1, 12) - np.tile(x, (50, 1))).reshape(50, n), axis=1)
    np.testing.assert_allclose(whole.radius[:50]**2, far[:, tract_size(n)], rtol=1e-6, atol=1e-12)
    assert fine.stride == pytest.approx(np.exp(np.mean(np.log(whole.radius**2 / fine.radius**2))), rel=1e-9)
    # On a line without noise the squared step falls with the square of the number of neighbors, in noise of many dimensions hardly at all.
    assert fine.stride == pytest.approx((78 / 52)**2, rel=0.1) if noise == 0 else 1 < fine.stride < (78 / 52)**2
    # An average of the noise covers as much ground on both.
    white = np.random.default_rng(4).normal(size=(n, 40))
    kept = [float(np.mean(squared_norm(a.average(white)))) for a in (fine, whole)]
    assert 0.5 < kept[0] / kept[1] < 1.5
    assert float(np.mean(abs(fine.average(s) - whole.average(s)))) < 0.02


@pytest.mark.parametrize("kind", ["path", "grid", "noise"])
def test_the_faster_search_finds_the_same(kind, monkeypatch):
    """A tree where it can exclude most cells, products of matrices elsewhere: neither neighbors nor distances depend on it."""
    n = 3000
    x = (np.random.default_rng(8).normal(size=(n, 20)) if kind == "noise" else _path(n, 0.02, 8)[1] if kind == "path" else
         np.stack(np.meshgrid(np.arange(50.0), np.arange(60.0)), axis=-1).reshape(n, 2))
    x = np.pad(x, ((0, 0), (0, 20 - x.shape[1])))
    assert (mesh_graph._tree_for(x, tract_size(n)) is None) == (kind == "noise")
    for rank in (49, tract_size(n)):
        with monkeypatch.context() as patched:
            found = nearest(x, 49, radius_at=rank)
            patched.setattr(mesh_graph, "_tree_for", lambda x, rank: cKDTree(x) if kind == "noise" else None)
            other = nearest(x, 49, radius_at=rank)
        for a, b in zip(found[1:], other[1:]):
            np.testing.assert_allclose(a, b, rtol=1e-12)
        # Of several at the distance of the last neighbor any may be the one that counts.
        inside = found[1] < found[1][:, -1:] * (1 - 1e-12) if kind == "grid" else np.ones_like(found[0], dtype=bool)
        np.testing.assert_array_equal(found[0][inside], other[0][inside])


def test_one_search_serves_every_graph_of_the_metric(monkeypatch):
    s, x = _path(2500, 0.05, 9)
    y = project(x).metric()
    near = Contacts.of(y)
    for k in (None, 12):
        a, b = neighborhood(y, k), neighborhood(y, k, near=near)
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_array_equal(a.directed.data, b.directed.data)
        assert a.stride == b.stride
    asked = []

    def count(points, k, query=None, **kwargs):
        if query is None:
            asked.append(points.shape)
        return nearest(points, k, query, **kwargs)

    monkeypatch.setattr(mesh_graph, "nearest", count)
    monkeypatch.setattr(model, "nearest", count)
    m = Rheon(device="cpu").fit(x, root=int(np.argmin(s)))
    assert not m.abstained_ and len(m.components_) == 1
    # To measure the noise twice a round, along those axes in either half that hold more. Then once in the metric, once in each of the two views that share its
    # axes, and once among the means of tracts, where the arms are told apart.
    noise, others = asked[:-4], asked[-4:]
    assert all(rows == 2500 for rows, _ in asked) and len(noise) in (2, 4) and all(axes <= x.shape[1] // 2 for _, axes in noise)
    assert others[0][1] == y.shape[1] == others[1][1] + others[2][1] == others[3][1]


def test_apart_only_if_apart_in_both():
    """Two groups 8 standard deviations apart in one of 40 dimensions fall apart in the metric, which shrinks the noise. Noise still joins them."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 40))
    x[:200, 0] += 8.0
    p = project(x)
    near = nearest(p.metric(), mesh(400))[0]
    raw = nearest(p.scores, mesh(400))[0]
    every = np.ones(400, dtype=bool)
    pieces = [len(np.unique(model._joined(found, every))) for found in (near, raw)]
    assert pieces == [2, 1] and len(model._partition_components(x, p)) == 1
    far = x + 1.0
    far[:200, 0] += 40.0
    assert len(model._partition_components(far, project(far))) == 2


def test_same_order_and_the_same_velocity():
    n = 6000
    s, x = _path(n, 0.15, 5)
    p = project(x)
    y, root = p.metric(), int(np.argmin(s[p.order]))
    found = []
    for local in (neighborhood(y), neighborhood(y, tract_size(n))):
        graph = transport(y, local)
        assert graph.life == local.stride * lifetime(n)
        walk = Arrival(graph, local)
        clock = local.average(walk.ranks([root]) / (n + 1))
        velocity, growth = flow(graph, clock, graph.stride * mobility(graph, clock, graph.life), p, local=local)
        found.append((clock, velocity, growth, harmonics(graph.symmetric, graph.degree, graph.life)))
    (a, u, _, first), (b, v, _, second) = found
    assert spearmanr(a, b)[0] > 0.999 and spearmanr(a, s[p.order])[0] > 0.95
    assert abs(first.rank - second.rank) <= 1
    assert np.median(np.sqrt(squared_norm(u))) == pytest.approx(np.median(np.sqrt(squared_norm(v))), rel=0.1)


@pytest.mark.parametrize("n", [900, 6000])
def test_velocity_points_along_the_path(n):
    """The displacement of a single cell to its neighbors is mostly noise: its mean cosine with the path was 0.55 at 900 cells and 0.46 at 6,000."""
    s, x = _path(n, 0.08, 6)
    m = Rheon(device="cpu").fit(x, root=int(np.argmin(s)))
    assert not m.abstained_
    later = np.array([x[(s > t) & (s < t + 0.1)].mean(axis=0) - x[(s < t) & (s > t - 0.1)].mean(axis=0) if 0.1 < t < 0.9 else np.zeros(12) for t in s])
    inside = (s > 0.1) & (s < 0.9)
    cosine = np.einsum("ij,ij->i", later, m.velocity_)[inside] / np.sqrt(squared_norm(later) * squared_norm(m.velocity_))[inside]
    assert cosine.mean() > 0.8, cosine.mean()
