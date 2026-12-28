"""One of CuPy and Torch is enough, and either runs the same programs."""
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

from rheon import graph, model


def test_selects_the_device_by_size(cp):
    assert model._backend("auto", 5000) == "cuda"
    assert model._backend("cpu", 5000) == "cpu"
    assert model._backend("auto", 10) == "cpu"


def test_search_without_the_domain_of_the_device(cp):
    from scipy.spatial.distance import cdist

    for n, d in ((101, 3), (201, 1025)):
        x = np.random.default_rng(n).normal(size=(n, d))
        y = x[::-5].copy()
        j, distance = graph.nearest(x, 10, query=y, device="cuda")
        ref = cdist(y, x, "sqeuclidean")
        np.testing.assert_array_equal(j, np.argsort(ref, axis=1)[:, :10])
        np.testing.assert_allclose(distance, np.take_along_axis(ref, j, axis=1), rtol=1e-12, atol=0)


@pytest.mark.parametrize("without", ["cupy", "torch"])
def test_a_fit_with_either_runtime(cp, without, tmp_path):
    """The other one cannot even be imported."""
    script = tmp_path / "fit.py"
    script.write_text(f"""
import sys
class Without:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == {without!r}:
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Without())
import numpy as np
from rheon import Rheon
from rheon.device import cuda_array
rng = np.random.default_rng(3)
t = rng.random(5000)
x = np.c_[np.cos(3 * t), np.sin(3 * t), np.zeros((5000, 8))] * 12 + rng.normal(size=(5000, 10))
if cuda_array("cuda") is None:
    print("missing")
else:
    a, b = (Rheon(device=device, random_state=0).fit(x, root=int(np.argmin(t))) for device in ("cpu", "cuda"))
    assert not a.abstained_ and b.device_ == "cuda" and a.n_fates_ == b.n_fates_
    for name in ("pseudotime_", "root_distance_", "fate_probs_"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=0, atol=1e-9)
    p, q = (m.transform(x[:200] + 0.01) for m in (a, b))
    np.testing.assert_allclose(p["p_id"], q["p_id"], rtol=0, atol=1e-12)
""")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    if "missing" in done.stdout:
        pytest.skip("The other runtime is not installed")


def test_positive_systems(cp):
    """Every column is solved on its own scale, and a zero one at once."""
    from rheon._positive import refine, solve
    from rheon.device import upload

    n = 911
    links = np.full(n - 1, -0.15)
    h = sparse.diags((links, np.ones(n), links), (-1, 0, 1), format="csr")
    rng = np.random.default_rng(3248)

    class Matrix:
        def __init__(self):
            self.cp, self.shape, self.dense = cp, h.shape, upload(cp, h.toarray())

        def multiply(self, x, out):
            from rheon._walks import combine

            combine(cp, self.dense, x.get(), out)

    y = rng.normal(size=(n, 6))
    y[:, 2] = 0
    scale = np.ldexp(1.0, np.resize([-650, 0, 650], y.shape[1]))
    x, ok = solve(Matrix(), y * scale, np.finfo(float).eps, 2000)
    assert ok.all() and np.isfinite(x).all()
    np.testing.assert_allclose(h @ (x / scale), y, atol=1e-13, rtol=1e-13)
    _, first = solve(Matrix(), y, np.finfo(float).eps, 1)
    assert first.sum() == 1 and first[2]
    for exponent in (-670, 510):
        t = np.ldexp(y[:, 0], exponent)
        assert refine(Matrix(), t, np.ldexp(np.finfo(float).eps, exponent), 1) is None
        v = refine(Matrix(), t, np.ldexp(np.finfo(float).eps, exponent), n)
        np.testing.assert_allclose(np.ldexp(h @ v, -exponent), y[:, 0], atol=5e-13)


@pytest.mark.parametrize("kind", ["i4", "u4", "i8", "u8"])
def test_numbers_are_sorted_with_and_without_a_sign(cp, kind):
    from rheon.device import upload

    info = np.iinfo(kind)
    x = np.random.default_rng(5).integers(info.min, info.max, 5000, dtype=kind, endpoint=True)
    np.testing.assert_array_equal(cp.sort(upload(cp, x, kind)).get(), np.sort(x))
    np.testing.assert_array_equal(cp.argsort(upload(cp, x, kind)).get(), np.argsort(x, kind="stable"))
    y = upload(cp, x, kind)
    y.sort()
    np.testing.assert_array_equal(y.get(), np.sort(x))
