"""A storage change must not change the fitted coordinates."""
from __future__ import annotations

from threading import get_ident
from time import sleep

import numpy as np
import pytest
from scipy import sparse

from rheon import device, geometry


def _identical(a, b):
    for key, value in vars(a).items():
        other = getattr(b, key)
        if isinstance(value, np.ndarray):
            assert other.dtype == value.dtype and other.shape == value.shape
            assert other.tobytes() == value.tobytes()
        else:
            assert value == other


@pytest.mark.parametrize('shape', [(317, 17), (19, 231)])
@pytest.mark.parametrize('storage', ['C', 'F', 'negative'])
def test_parallel_blocks_in_canonical_order(monkeypatch, shape, storage):
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 2048)
    z = np.random.default_rng(110).normal(size=shape)
    z[::5] = z[3]
    if storage == 'F':
        z = np.asfortranarray(z)
    if storage == 'negative':
        z = z[::-1, ::-1]
    before = z.copy()
    main = get_ident()
    calls = set()
    dense = geometry.dense

    def reader(x):
        calls.add(get_ident())
        sleep(0.002)                    # or else one thread is done before the next begins
        return dense(x)

    monkeypatch.setattr(geometry, 'dense', reader)
    monkeypatch.setattr(device, 'cores', lambda: 1)
    original = geometry.project(z)
    assert calls == {main}
    monkeypatch.setattr(device, 'cores', lambda: 4)
    _identical(original, geometry.project(z))
    assert calls - {main}
    np.testing.assert_array_equal(z, before)


def test_single_reader_and_error_policy(monkeypatch):
    monkeypatch.setattr(device, 'cores', lambda: 4)
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', 4096)
    z = np.random.default_rng(5).normal(size=(83, 11))
    main = get_ident()

    class Backed:
        shape, dtype = z.shape, z.dtype

        def __getitem__(self, item):
            assert get_ident() == main
            return z[item]

    a = geometry.project(z)
    _identical(a, geometry.project(Backed()))
    _identical(a, geometry.project(sparse.csr_matrix(z)))
    with np.errstate(invalid='raise'):
        policy = geometry._slices(z, range(15), lambda i: (i, np.geterr()['invalid']))
        assert policy == [(i, 'raise') for i in range(15)]
    callback = np.seterrcall(lambda *args: None)
    try:
        assert geometry._slices(z, range(15), lambda _: get_ident()) == [main] * 15
    finally:
        np.seterrcall(callback)
    z[0, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        geometry.project(z)


def test_full_column_pivots_in_small_workspace(monkeypatch):
    x = np.random.default_rng(48).normal(size=(73, 17))
    x[10] = -x[4]
    x[4, 2], x[10, 2] = -100., 100.
    signs = np.sign(x[np.argmax(abs(x), axis=0), np.arange(x.shape[1])])
    y = x.copy()
    axes = np.eye(x.shape[1])
    shape = y.shape
    monkeypatch.setattr(geometry, 'BLOCK_BYTES', shape[0] * y.itemsize)
    argmax = np.argmax

    def bounded(a, *args, **kwargs):
        if a.ndim == 2 and len(a) == shape[0]:
            assert a.shape[1] == 1
        return argmax(a, *args, **kwargs)

    monkeypatch.setattr(geometry.np, 'argmax', bounded)
    geometry._canonical_axes(y, axes, np.arange(17., 0., -1), 0., None)
    np.testing.assert_array_equal(y, x * signs)
    np.testing.assert_array_equal(axes, np.diag(signs))
