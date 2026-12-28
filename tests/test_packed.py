"""Shared, compressed contacts represent the full sorted nominations."""
import numpy as np
import pytest

from rheon import graph, model
from rheon.geometry import project


@pytest.fixture
def gpu():
    cp = pytest.importorskip('cupy')
    if not cp.is_available() or cp.cuda.runtime.is_hip or int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip('integer matrix instructions required')
    return cp


def _inputs():
    rng = np.random.default_rng(312)
    a = rng.normal(size=(258, 17))
    b = rng.integers(-3, 4, size=(518, 7)).astype(float)
    b[::7] = 0.
    far = np.vstack((a, a+1e5, a-1e5))
    return [a[:129], a[::-1, 1::2], b, far, np.zeros((200, 3)), rng.normal(size=(2150, 8))]


@pytest.mark.parametrize('x', _inputs(), ids=['short', 'stride', 'ties', 'separate', 'same', 'long'])
def test_every_prefix(gpu, x):
    n = len(x)
    k = graph.mesh(n)
    with gpu.cuda.Stream(non_blocking=True):
        ref = graph.Contacts.of(x, device='cuda')
        table = graph.Contacts.shared(x, device='cuda')
        assert table.packed is not None and table.index is table.squared is None
        assert table.width == k+1 == ref.width
        np.testing.assert_array_equal(table.far, ref.far)
        for count in (1, (n-1).bit_length()+1, k, k+1):
            index, distance = ref.prefix(x, count)
            np.testing.assert_array_equal(table.packed.ids(count), index)
            for get in (table.prefix, table.packed._host):
                a, b = get(x, count)
                np.testing.assert_array_equal(a, index)
                np.testing.assert_array_equal(b, distance)
        for mask in (np.ones(n, bool), np.zeros(n, bool), np.arange(n) % 2 > 0):
            labels = table.packed.components(mask)
            np.testing.assert_array_equal(labels, model._joined(ref.index[:, :k], mask))
        for count in (None, (n-1).bit_length()):
            a = graph.neighborhood(x, count, device='cuda', near=ref)
            b = graph.neighborhood(x, count, device='cuda', near=table)
            assert a.stride == b.stride
            for name in ('index', 'squared', 'radius', 'tied'):
                np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
            for name in ('directed', 'tie_mass'):
                if getattr(a, name) is None:
                    assert getattr(b, name) is None
                else:
                    assert (getattr(a, name) != getattr(b, name)).nnz == 0
        with pytest.raises(ValueError):
            table.prefix(x, k+2)
        with pytest.raises(ValueError):
            table.packed.components(np.zeros(n-1))


def test_allocations(gpu, monkeypatch):
    from rheon import _mesh

    rng = np.random.default_rng(9221)
    x = rng.normal(size=(713, 7))
    x[:, 0] += 25*(np.arange(len(x))%5)
    x = np.repeat(x, 1 + 30*(np.arange(len(x))%19 == 0), axis=0)
    p = project(x)
    y = model.locations(x, p)[0].metric()
    ref = graph.Contacts.of(y, device='cuda')
    target = model._partition_components(x, p, device='cuda', near=ref)
    assert len(target) == 5
    pool = gpu.cuda.MemoryPool()
    monkeypatch.setattr(gpu.cuda, 'MemoryPool', lambda: pool)
    table = graph.Contacts.shared(y, device='cuda')
    assert table.packed is not None and pool.total_bytes() == 0

    def check():
        other = model._partition_components(x, p, device='cuda', near=table)
        for a, b in zip(target, other, strict=True):
            np.testing.assert_array_equal(a, b)
        a, b = table.prefix(y, table.width)
        np.testing.assert_array_equal(a, ref.index)
        np.testing.assert_array_equal(b, ref.squared)

    check()
    assert pool.total_bytes() == 0

    def reject(*args, **kwargs):
        raise gpu.cuda.memory.OutOfMemoryError(1, 1)

    monkeypatch.setattr(_mesh, 'upload', reject)
    check()
    assert pool.total_bytes() == 0


def test_without_packing(gpu):
    for x in (np.zeros((128, 3)), np.ones((179, 129))):
        a = graph.Contacts.of(x, device='cuda')
        b = graph.Contacts.shared(x, device='cuda')
        assert b.packed is None
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_array_equal(a.squared, b.squared)


@pytest.mark.parametrize("tied", [False, True])
def test_boxes_leave_the_table_as_it_is(gpu, monkeypatch, tied):
    """A box can exclude only pairs, never a shell or a rank."""
    from rheon import _mesh, _near

    rng = np.random.default_rng(611)
    n = 65539
    order = rng.permutation(n)
    # In the second table a full shell is larger than a sort page.
    a = order // 320 if tied else order
    x = np.column_stack((a, np.zeros(n), np.zeros(n))).astype(float)[:, ::-1]
    original, used = _near.Tree.of, []

    def traced(*args):
        tree = original(*args)
        used.append(tree is not None)
        return tree

    with gpu.cuda.Stream(non_blocking=True):
        monkeypatch.setattr(_near.Tree, 'of', traced)
        monkeypatch.setattr(_near, 'BLOCK_BYTES', 1 << 20)
        boxes = _mesh.Packed.of(gpu, x)
        assert used == [True]
        wide = _mesh.Packed.of(gpu, rng.normal(size=(n, 12)))
        assert wide is not None and used == [True, False]
        monkeypatch.setattr(_near.Tree, 'of', lambda *args: None)
        reference = _mesh.Packed.of(gpu, x)
    for key in ('packed', 'following', 'far', 'cut', 'tied'):
        np.testing.assert_array_equal(getattr(boxes, key), getattr(reference, key))
