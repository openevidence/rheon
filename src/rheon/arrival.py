"""First-passage ordering and uncertainty in a choice of boundary."""
from __future__ import annotations

from functools import cached_property, partial

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax

from .device import DeviceCSR, action, cuda_array, to_cuda_csr
from .geometry import EPS, blocks, midrank
from .graph import Neighborhood, StagedTransfer, Transfer
from .kinetic import Harmonics
from .solve import positive_factor
from ._transit import Resident


def unit_interval(x):
    """Return a monotone affine chart, constant zero at zero spread."""
    y = x - np.min(x)
    high = np.max(y)
    return y / high if high > 0 else np.zeros_like(y)


def _gpu_batched_cg(mat_csr, rhs_mat: np.ndarray, tol: float = EPS, max_iter: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 batched Conjugate Gradient on CUDA for SPD M-matrix systems (I - alpha H) U = B."""
    if cuda_array("cuda") is not None:
        from ._positive import solve

        matrix = mat_csr if isinstance(mat_csr, DeviceCSR) else to_cuda_csr(mat_csr)
        return solve(matrix, rhs_mat, tol, max_iter)
    import torch

    n, m = rhs_mat.shape
    mat = mat_csr.tocsr()
    with torch.no_grad():
        A_gpu = torch.sparse_csr_tensor(
            torch.as_tensor(mat.indptr, dtype=torch.int64, device="cuda"),
            torch.as_tensor(mat.indices, dtype=torch.int64, device="cuda"),
            torch.as_tensor(mat.data, dtype=torch.float64, device="cuda"),
            size=mat.shape, dtype=torch.float64, device="cuda",
        )
        B = torch.as_tensor(rhs_mat, dtype=torch.float64, device="cuda")
        X = torch.zeros_like(B)
        R = B.clone()
        P = R.clone()
        rz_old = (R * R).sum(dim=0)
        b_norm2 = torch.clamp(rz_old, min=1e-300)
        tol2 = (tol * tol) * b_norm2
        active = rz_old > tol2
        for _ in range(max_iter):
            if not bool(active.any()):
                break
            AP = torch.sparse.mm(A_gpu, P)
            pAp = (P * AP).sum(dim=0)
            valid = active & (pAp > 1e-300)
            if not bool(valid.any()):
                break
            alpha = torch.where(valid, rz_old / torch.clamp(pAp, min=1e-300), torch.zeros_like(rz_old))
            X = X + P * alpha[None, :]
            R = R - AP * alpha[None, :]
            rz_new = (R * R).sum(dim=0)
            active = valid & (rz_new > tol2)
            beta = torch.where(active, rz_new / torch.clamp(rz_old, min=1e-300), torch.zeros_like(rz_old))
            P = R + P * beta[None, :]
            rz_old = rz_new
        ok = (~active).cpu().numpy()
        return X.cpu().numpy(), ok


def _log_resolvent(p, index, decay):
    """Log-sum the discounted path measure for a single root or root set, including subnormal tails.

    A shortest path in negative log probability is a lower bound on the
    full path sum. Bellman updates add in all alternative paths. The linear
    equation is contractive in unlogged values because exp(-decay) < 1.
    """
    cost = p.copy()
    cost.data = decay - np.log(p.data)
    idx_arr = np.atleast_1d(np.asarray(index, dtype=np.int64))
    z = -dijkstra(cost.T.tocsr(), directed=True, indices=idx_arr, min_only=True)
    if not np.all(np.isfinite(z)):
        raise ArithmeticError("A root is unreachable in the transition graph")
    log_p = np.log(p.data) - decay
    while True:
        next_z = np.logaddexp.reduceat(log_p + z[p.indices], p.indptr[:-1])
        next_z[idx_arr] = np.logaddexp(0.0, next_z[idx_arr])
        tol = EPS * np.maximum(1.0, abs(next_z))
        if np.all(next_z <= z + tol):
            return next_z
        z = next_z


class _Waves:
    """Waves on a graph for `_settled`, with NumPy or PyTorch: the last two, their sum, and its log where it is settled. `product` multiplies by 1 - a H."""

    def __init__(self, product, start, xp):
        self.product, self.xp = product, xp
        self.now, self.last, self.total, self.found = start, xp.zeros_like(start), start, xp.full_like(start, np.nan)

    def go(self, twice, q):
        new = twice * (self.now - self.product(self.now)) - self.last
        self.now, self.last, self.total = new, self.now, self.total / q + new

    def settle(self, enough, offset, everywhere):
        """Is any cell left whose sum is not large enough yet? If the waves have been everywhere, not one that none has reached."""
        live = self.found != self.found
        done = live & (self.total > enough)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.found = self.xp.where(done, self.xp.log(self.total) + offset, self.found)
        live = live & ~done
        self.total = self.total * live
        return bool((live & (self.total != 0) if everywhere else live).any())


def _settled(waves, gap):
    """Log of the solutions u of (1 - a H) u = start, also where they are too small for a double. The eigenvalues of H are in [-1, 1] and a = 1 - gap.

    With q + 1/q = 2/a they are (1 + 2 sum_k q^k T_k(H)) start / sqrt(1 - a^2). These waves T_k(H) start travel through the graph, and nowhere is one larger
    than the start is long, here at most one. So all that come after the k-th add less than q^(k+1) / (1 - q), and a cell is settled once it has 1/EPS times as
    much. A wave comes to a cell when q^k is about as small as the value there: nothing cancels. (The steps of conjugate gradients fit most of the spectrum.
    What lies apart from it, as a pair of cells with hardly a link to all others, first grows by orders of magnitude and is then lost to rounding.) The sum is
    kept in units of q^k.
    """
    a = 1 - gap
    root = np.sqrt(gap * (1 + a))
    q = a / (1 + root)
    waves.go(1 / a, 2 * q)                      # The first wave is half as large as the rule for all others has it, and the start counts half.
    left, steps = True, 1
    while left:
        for _ in range(16):
            waves.go(2 / a, q)
        steps += 16
        left = waves.settle(q / (1 - q) / EPS, steps * np.log(q) + np.log(2 / root), steps > len(waves.now))
    return waves.found


def _scaled_green(matrix, index, gap):
    """Log of columns of the positive inverse of a matrix with all eigenvalues between gap and 2 - gap, where the matrix is; one column for a single index. What
    cannot be reached is nan."""
    poles = np.atleast_1d(np.asarray(index, dtype=np.int64))
    n = matrix.shape[0]
    out = np.empty((n, len(poles)))
    for sl in blocks(len(poles), n):
        start = np.zeros((n, sl.stop - sl.start))
        start[poles[sl], np.arange(start.shape[1])] = 1.0
        if gap >= 1.0:
            out[:, sl] = np.where(start > 0, np.log(np.maximum(start, np.finfo(float).tiny)), np.nan)
        else:
            out[:, sl] = _log_solve(matrix, start, gap)
    return out if np.ndim(index) else out[:, 0]


def _log_solve(matrix, start, gap):
    """The same for any start without negative values whose columns are no longer than one."""
    if isinstance(matrix, DeviceCSR):
        from ._cosine import _workspace
        from ._positive import Waves

        with _workspace(matrix.cp):
            return _settled(Waves(matrix, start), gap).get()
    if type(matrix).__module__ == "torch":
        import torch

        with torch.no_grad():
            return _settled(_Waves(partial(torch.sparse.mm, matrix), torch.as_tensor(start, device="cuda"), torch), gap).cpu().numpy()
    return _settled(_Waves(matrix.__matmul__, start, np), gap)


def _log_error(p, index, decay, z, *, p_op=None):
    """Largest log-relative mismatch of the killed walk equation."""
    height = z.max()
    if z.min() - height >= np.log(np.finfo(float).tiny):
        u = np.exp(z - height)
        expected = np.exp(-decay) * ((p_op if p_op is not None else p) @ u)
        expected[index] += np.exp(-height)
        return float(np.max(abs(np.log(expected / u))))
    if p is None:
        p = p_op.csr.host()
    value = np.log(p.data) - decay + z[p.indices]
    expected = np.logaddexp.reduceat(value, p.indptr[:-1])
    expected[index] = np.logaddexp(0.0, expected[index])
    return float(np.max(abs(expected - z)))


class Arrival:
    """A killed random walk that reaches a specified observation."""

    def __init__(self, graph: Transfer, local: Neighborhood, *, device: str = "cpu"):
        self.graph = graph
        self.local = local
        self.device = device
        self.n = len(graph.degree)
        self.decay = 1.0 / graph.life
        self.alpha = np.exp(-self.decay)
        self.scale = np.sqrt(graph.degree)
        self.log_scale = np.log(self.scale)
        # A single memory-accounted sparse elimination serves every arrival query.
        self._a_gpu = None
        self._p_op = None
        if isinstance(graph, StagedTransfer) and device == "cuda" and self.n > 4096:
            from ._positive import shifted

            if isinstance(graph, Resident):
                from ._motion import Tracts

                self._a_gpu = graph.shift(self.alpha)
                if self._a_gpu is not None and isinstance(local, Tracts):
                    local.retain()
            else:
                self._a_gpu = shifted(graph.weight, graph.degree, np.ones(self.n), self.alpha, device)
        self.factor = positive_factor(self.matrix) if self._a_gpu is None else None

    @cached_property
    def matrix(self):
        if isinstance(self._a_gpu, DeviceCSR):
            return self._a_gpu.host()
        return (sparse.eye(self.n, format="csr") - self.alpha * self.graph.symmetric).tocsr()

    def _shifted(self):
        """The matrix of the killed walk where it is multiplied."""
        if self.device == "cuda" and self.n > 4096:
            if self._a_gpu is None:
                self._a_gpu = to_cuda_csr(self.matrix)
            return self._a_gpu
        return action(self.matrix, "cpu")

    def _transition(self):
        if self._p_op is None:
            if isinstance(self.graph, Resident) and isinstance(self._a_gpu, DeviceCSR):
                p = self.graph.transfer()
                if p is not None:
                    self._p_op = action(p, self.device)
            elif isinstance(self.graph, StagedTransfer) and isinstance(self._a_gpu, DeviceCSR):
                from ._cosine import _workspace
                from .device import device_product

                w, cp = self.graph.weight, self._a_gpu.cp
                if device_product(w.data.nbytes + w.indices.nbytes):
                    try:
                        with _workspace(cp):
                            transition = DeviceCSR(cp, w)._normalize(1.0 / self.graph.degree)
                            self._p_op = action(transition, self.device)
                    except cp.cuda.memory.OutOfMemoryError:
                        pass
            if self._p_op is None:
                self._p_op = action(self.graph.p, self.device)
        return self._p_op

    def _resolved(self, z, index):
        op = self._transition()
        p = None if isinstance(op.matrix, DeviceCSR) else self.graph.p
        return np.all(np.isfinite(z)) and _log_error(p, index, self.decay, z, p_op=op) <= np.sqrt(EPS)

    def log_green(self, index: int) -> np.ndarray:
        return self.log_green_batch([index])[:, 0]

    def log_green_batch(self, indices: np.ndarray) -> np.ndarray:
        """Log Green's functions of several poles: by the factor if there is one, otherwise as sums of waves. So is what is too small for the factor. What
        fails the equation of the killed walk even then is summed path by path on the logarithmic scale."""
        poles = np.asarray(indices, dtype=np.int64)
        shift = self.log_scale[poles] - self.log_scale[:, None]
        if self.factor is None:
            out = _scaled_green(self._shifted(), poles, 1.0 - self.alpha) + shift
        else:
            out = np.full((self.n, len(poles)), np.nan)
            for j, index in enumerate(poles):
                rhs = np.zeros(self.n)
                rhs[index] = 1.0
                u = self.factor.solve(rhs)
                if np.all(u > 0):
                    out[:, j] = np.log(u) + shift[:, j]
        failed = [j for j, index in enumerate(poles) if not self._resolved(out[:, j], index)]
        if failed and self.factor is not None:
            out[:, failed] = _scaled_green(self._shifted(), poles[failed], 1.0 - self.alpha) + shift[:, failed]
            failed = [j for j in failed if not self._resolved(out[:, j], poles[j])]
        for j in failed:
            out[:, j] = _log_resolvent(self.graph.p, poles[j], self.decay)
        return out

    def _arriving(self, z: np.ndarray, index: int) -> np.ndarray:
        """Log chance to be there after the next step. At the pole itself this is the average over its neighbors, not the pole."""
        if isinstance(self.graph, Resident):
            columns, values = self.graph.row(index)
        else:
            staged = isinstance(self.graph, StagedTransfer)
            p = self.graph.weight if staged else self.graph.p
            row = slice(p.indptr[index], p.indptr[index + 1])
            columns, values = p.indices[row], p.data[row]
            if staged:
                values = values * (1.0 / self.graph.degree[index])
        source = z + self.decay
        source[index] = np.logaddexp.reduce(z[columns] + np.log(values))
        return source

    def depth(self, indices) -> np.ndarray:
        """How far every cell is from each of the given ones: the fall of the log chance of arriving there, from its highest value on."""
        z = self.log_green_batch(indices)
        for j, index in enumerate(indices):
            source = self._arriving(z[:, j], int(index))
            z[:, j] = source.max() - source
        return z

    def _work(self, source: np.ndarray) -> np.ndarray:
        """The mean depth of every cell's neighbors: the fall of the log chance of arriving, from its highest value on."""
        return self._transition() @ (np.max(source) - source)

    def chart(self, z: np.ndarray, index: int):
        """The walk from one cell: ranks of arrival and depth, both averaged over neighborhoods."""
        work = self._work(self._arriving(z, index))
        return self.local.average(np.column_stack((midrank(work, device=self.device) / (self.n + 1), work))).T

    def ranks(self, indices) -> np.ndarray:
        """Ranks of arrival at the nearest of the given cells, not averaged over neighborhoods."""
        start = np.asarray(indices, dtype=np.int64)
        if len(start) == 1:
            index = int(start[0])
            return midrank(self._work(self._arriving(self.log_green(index), index)), device=self.device)
        # The chance to reach the set at all: every member is a source of the same weight.
        rhs = np.zeros(self.n, dtype=np.float64)
        rhs[start] = self.scale[start]
        if self.factor is None:
            length = np.sqrt(rhs @ rhs)
            z = _log_solve(self._shifted(), rhs[:, None] / length, 1.0 - self.alpha)[:, 0] + np.log(length) - self.log_scale
        else:
            u = self.factor.solve(rhs)
            z = np.log(u) - self.log_scale if np.all(u > 0) else np.full(self.n, np.nan)
        if not self._resolved(z, start):
            z = _log_resolvent(self.graph.p, start, self.decay)
        return midrank(self._work(z), device=self.device)


class Axes:
    """The axes between the ends of the slow modes.

    Any two ends span an axis: a cell lies on it where the difference of its ranks of arrival at both says. How badly the cell itself is connected is in both
    ranks and not in their difference. No axis is chosen. Each counts by the time the way between its ends takes, e times as much if the way is one nat longer:
    so much deeper is the walk from one end around the other than around itself. That holds nothing of how isolated the two cells are that happen to be the
    ends. Cells at the same end share one vote, the more so the nearer they are to each other.
    """

    def __init__(self, arrival: Arrival, modes: Harmonics):
        poles = self.poles = modes.poles
        self.charts, way = np.empty((arrival.n, len(poles))), np.empty((len(poles), len(poles)))
        z = arrival.log_green_batch(poles)
        for j, pole in enumerate(poles):
            self.charts[:, j], depth = arrival.chart(z[:, j], int(pole))
            way[j] = depth[poles] - depth[pole]
        way = (way + way.T) / 2
        crowd = np.log(np.exp(-np.maximum(way, 0.0)).sum(axis=1))
        way -= crowd + crowd[:, None]
        np.fill_diagonal(way, -np.inf)
        self.count = 2 * softmax(way) if len(poles) > 1 else np.zeros_like(way)

    def beside(self, root) -> np.ndarray:
        """How far every cell is from these on the axes. One that has them in its middle tells nothing."""
        place = self.charts[root].mean(axis=0)
        return self.charts @ np.sum(self.count * (place - place[:, None]), axis=1) / 2

    def main(self, *, need_sign: bool = True) -> np.ndarray:
        """Without a root: the order on which most of all axes agree. There is none if another agrees as well, to within one rank. It starts on the side that
        reaches farther out, and in a figure with a mirror there is no such side unless an external prior orients it."""
        y = np.zeros(len(self.charts))
        if len(self.poles) < 2:
            return y
        values, turn = np.linalg.eigh(np.diag(self.count.sum(axis=1)) - self.count)
        part = (self.charts - self.charts.mean(axis=0)) @ (turn * np.sqrt(np.maximum(values, 0.0)))
        values, turn = np.linalg.eigh(part.T @ part)
        if values[-1] - values[-2] > values[-1] / len(y):
            y = part @ turn[:, -1]
            farther = y[self.poles].max() + y[self.poles].min()
            if abs(farther) > np.sqrt(EPS) * np.ptp(y):
                y *= -np.sign(farther)
            elif need_sign:
                y = np.zeros_like(y)
        return y
