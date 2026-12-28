"""Physical placement of a row must not change any floating-point operation."""
import numpy as np
import pytest


@pytest.fixture
def cp():
    gpu = pytest.importorskip('cupy')
    if not gpu.is_available() or gpu.cuda.runtime.is_hip or int(gpu.cuda.Device().compute_capability) < 80:
        pytest.skip('CUDA matrix instructions required')
    return gpu


def _read(h):
    ptr, col, words = h.ptr.get(), h.col.get().astype(np.int64), h.data.get().view(np.uint64)
    if h.borrowed:
        col |= ((words >> (64-h.borrowed)) << 16).astype(np.int64)
        words = (words & np.uint64((1 << (64-h.borrowed))-1)) + h.base
    return ptr, col, words


@pytest.mark.parametrize('layout', ['random', 'tied', 'permuted', 'duplicates', 'zero'])
def test_spatial_product(cp, layout):
    from rheon import _mesh
    from rheon.device import ColumnPowers, upload

    rng = np.random.default_rng(144)
    n = 832
    z = rng.normal(size=(n, 11))
    if layout == 'tied':
        z = z.round()
    if layout == 'permuted':
        z = z[::-1, ::-2]
    if layout == 'duplicates':
        z[::4] = z[9]
    if layout == 'zero':
        z.fill(0.)
    with cp.cuda.Stream(non_blocking=True):
        a = _mesh.Nominations.of(cp, z)
        assert a is not None
        with a.expand() as h, a.expand(spatial=True) as v:
            assert v.borrowed and v.csr_bytes == h.data.nbytes+h.col.nbytes
            assert v.data.nbytes+v.col.nbytes < v.csr_bytes
            assert v.connected == h.connected
            np.testing.assert_array_equal(v.stationary, h.stationary)
            scheduled = v.site.get()
            np.testing.assert_array_equal(scheduled, np.argsort(z[:, 0], kind='stable'))
            pa, ca, wa = _read(h)
            pb, cb, wb = _read(v)
            np.testing.assert_array_equal(np.diff(pa)[scheduled], np.diff(pb))
            starts = pa[scheduled] - pb[:-1]
            back = np.arange(int(pb[-1])) + np.repeat(starts, np.diff(pb))
            np.testing.assert_array_equal(ca[back], cb)
            np.testing.assert_array_equal(wa[back], wb)
            for width in (1, 3, 5, 13, 32, 37):
                x = upload(cp, rng.normal(size=(n, width+2)))[:, 1:-1]
                outputs = []
                for op in (h, v):
                    full = cp.zeros((n, width+1), dtype=cp.float64)
                    op.multiply(x, full[:, 1:])
                    outputs.append(full.get().tobytes())
                assert outputs[0] == outputs[1]
            t = rng.normal(size=(n, 9))
            a, b = (ColumnPowers(op, op.stationary, t) for op in (h, v))
            for steps in (1, 3, 4, 9):
                assert a.go(steps).tobytes() == b.go(steps).tobytes()
        assert v.site is v.col is v.data is v.ptr is None


def test_site_bits_and_lossless_fallback(cp):
    from rheon import _mesh, device

    n = 2**18+1
    rng = np.random.default_rng(35)
    ids = rng.permutation(n).astype(np.int32)
    values = rng.uniform(.25, 1., n)
    for fits in (True, False):
        if not fits:
            values[0] = 0.
            values[-1] = np.finfo(float).max
        with cp.cuda.Stream(non_blocking=True):
            p = cp.arange(n+1, dtype=cp.int32)
            c = device.upload(cp, ids, np.int32)
            a = _mesh._Operator(cp, p, c, device.upload(cp, values), np.ones(n), True)
            a._compact(_mesh._module(19))
            assert bool(a.borrowed) == fits
            _, col, words = _read(a)
            np.testing.assert_array_equal(words, values.view(np.uint64))
            np.testing.assert_array_equal(col, ids)
            x = rng.choice([-1., 1.], n)
            # A signed zero plus a zero accumulator need not keep
            # its sign. The reference is the same sparse product.
            from scipy import sparse
            direct = device.DeviceCSR(cp, sparse.csr_matrix((values, ids, np.arange(n+1)), shape=(n, n)))
            np.testing.assert_array_equal((a @ x).get().view(np.uint64),
                                          (direct @ x).get().view(np.uint64))


def test_compressed_mode_placement(cp):
    from rheon import _mesh, _cuda_modes

    z = np.random.default_rng(45).normal(size=(1414, 7))
    with cp.cuda.Stream(non_blocking=True):
        a = _mesh.Nominations.of(cp, z)
        assert a is not None
        with a.expand() as direct, a.expand(spatial=True) as coded:
            u, v = (_cuda_modes.leading(h, h.stationary, 7) for h in (direct, coded))
            assert u is not None and v is not None
            assert u.values.tobytes() == v.values.tobytes()
            assert u.vectors.get().tobytes() == v.vectors.get().tobytes()
            assert u.spare.size == v.spare.size


def test_planning_uses_logical_lengths(cp, monkeypatch):
    from rheon import _mesh, _cuda_modes

    rng = np.random.default_rng(1030)
    z = rng.normal(size=(1098, 3))
    z[::2] = z[1]
    plan = []

    def record(h, stationary, count, width, cap, accelerate, residual):
        plan.append(cap)
        return True

    monkeypatch.setattr(_cuda_modes, '_attempt', record)
    a = _mesh.Nominations.of(cp, z)
    assert a is not None
    with a.expand() as direct, a.expand(spatial=True) as coded:
        for op in (direct, coded):
            assert _cuda_modes.leading(op, op.stationary, 7)
        assert len(plan) == 2 and plan[0] == plan[1]
        logical = direct.data.nbytes + direct.col.nbytes
        physical = coded.data.nbytes + coded.col.nbytes
        assert plan[1] >= logical//(8*len(z)) > physical//(8*len(z))
