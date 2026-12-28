"""Leading modes of a symmetric transfer, retaining boundary multiplicities."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh

from .device import action, inner, less, pieces, share, turned
from .geometry import EPS, blocks, squared_norm

SMALL = 512         # The whole spectrum of so few cells takes no longer than its leading part.
LARGE = 16 * SMALL  # From here on the cores share every step of the walks (`_walks`). Below they would wait for each other.
RESIDUAL = 2.0**-26 # Enough where only sums over modes are asked for: an eigenvalue is wrong by the square of it over the distance to the next, a rounding error.


def _dense(h, stationary):
    a = h.toarray()
    if stationary is not None:
        a -= np.outer(stationary, stationary)
    e, u = np.linalg.eigh(a)                                    # unlike the one of SciPy it leaves the other threads at work
    return e[::-1], np.ascontiguousarray(u[:, ::-1])


def _insert_stationary_zero(e, x, stationary):
    """Insert the exact deflated stationary eigenpair (0.0, stationary) into sorted modes of H on stationary^perp."""
    pos = int(np.searchsorted(-e, 0.0, side="left"))
    e_out = np.concatenate((e[:pos], np.array([0.0], dtype=np.float64), e[pos:]))
    x_out = np.column_stack((x[:, :pos], stationary[:, None], x[:, pos:]))
    return e_out, np.ascontiguousarray(x_out)


def _sparse_eigsh(h, stationary, count):
    """Restarted sparse ARPACK fallback for large n when block Krylov needs a restart (avoids O(n^3) dense eigh)."""
    n = h.shape[0]
    k_req = min(count, n - 2)
    if k_req < 1:
        return None
    if stationary is None:
        op = LinearOperator((n, n), matvec=lambda v: h @ v, dtype=np.float64)
    else:
        s = np.asarray(stationary, dtype=np.float64)
        op = LinearOperator((n, n), matvec=lambda v: (h @ v) - s * float(s @ v), dtype=np.float64)
    # Strictly row-permutation-equivariant deterministic starting vector
    r1 = np.asarray(h.sum(axis=1)).ravel()
    r2 = np.asarray(h.power(2).sum(axis=1)).ravel()
    v0 = r1 + r2 + 1.0
    if stationary is not None:
        v0 = v0 - stationary * float(stationary @ v0)
    nrm = float(np.linalg.norm(v0))
    if nrm > 0.0:
        v0 = v0 / nrm
    else:
        v0 = None
    ncv = min(n - 1, max(2 * k_req + 1, k_req + 32))
    try:
        e, x = eigsh(op, k=k_req, which="LA", tol=max(n * EPS * 0.25, 1e-13), ncv=ncv, v0=v0)
    except Exception:
        return None
    order = np.argsort(-e, kind="stable")
    return e[order].copy(), np.ascontiguousarray(x[:, order])


def _blocks(h, count, stationary, members, solvers):
    """Eigenvectors of a direct sum, followed by one global deflation."""
    n = h.shape[0]
    precision = n * EPS
    # Lowering a single eigenvalue can remove at most one leading mode.
    requested = count + int(stationary is not None)
    parts, spectrum = [], []
    for ix, solve in zip(members, solvers):
        values, vectors = solve(requested)
        parts.append((ix, vectors))
        spectrum.append(values)
    values = np.concatenate(spectrum)
    order = np.argsort(-values, kind="stable")
    e = values[order]
    needed = e >= e[requested - 1] - precision
    e = e[needed]
    dest = np.full(len(values), -1, dtype=int)
    dest[order[needed]] = np.arange(len(e))
    basis = np.zeros((n, len(e)))
    offset = 0
    for ix, block in parts:
        columns = dest[offset:offset + block.shape[1]]
        used = columns >= 0
        basis[np.ix_(ix, columns[used])] = block[:, used]
        offset += block.shape[1]
    if stationary is not None:
        # Reflect the stationary combination of component Perron vectors
        # onto a single basis vector. Its eigenvalue alone decreases by 1.
        value = stationary @ (h @ stationary)
        idx = np.flatnonzero(abs(e - value) <= precision)
        if len(idx):
            u = basis[:, idx].T @ stationary
            u[0] += np.copysign(np.linalg.norm(u), u[0])
            u /= np.linalg.norm(u)
            basis[:, idx] -= np.outer(2 * (basis[:, idx] @ u), u)
            # Near a second slow mode the computed stationary subspace
            # may be tilted by residual / gap. Substitution alone leaves
            # that tilt in the other modes. Reflect the entire basis so
            # its first Perron column lies on the exact stationary line.
            axis = basis[:, idx[0]]
            normal = axis + np.copysign(1., axis @ stationary) * stationary
            normal /= np.linalg.norm(normal)
            coeff = 2 * (normal @ basis)
            for sl in blocks(len(coeff), n):
                basis[:, sl] -= np.outer(normal, coeff[sl])
            basis[:, idx[0]] = stationary
            e[idx[0]] = value - 1.
            order = np.argsort(-e, kind="stable")
            e, basis = e[order], basis[:, order]
    return e, basis


def _tall_qr(x):
    """QR of a block of columns through its Gram matrix, which is much faster; by reflections if the columns are nearly dependent."""
    try:
        r = np.linalg.cholesky(inner(x, x)).T
        if np.diag(r).min() > EPS**0.25 * np.diag(r).max():
            return turned(x, np.linalg.inv(r)), r
    except np.linalg.LinAlgError:
        pass
    return np.linalg.qr(x)


class _Krylov:
    """A growing orthonormal basis for the leading modes of one symmetric operator.

    A block of vectors is multiplied at once, which costs little more than a single product. A request for more modes goes on where the last one ended. The
    basis is restarted by contracting it to its best approximations. The restart size follows the operator storage and the number of modes requested.
    """

    def __init__(self, h, stationary, width=8, product=None, residual=RESIDUAL):
        self.stationary, self.n = stationary, h.shape[0]
        self.enough = max(self.n * EPS / 2, residual)
        self.capacity = (h.data.nbytes + h.indices.nbytes) // (8 * self.n)
        self.product = action(h) if product is None else product
        self.begin(width)

    def begin(self, width):
        self.width, self.size, self.recent = width, 0, 0
        self.projected = np.empty((0, 0))
        self.basis = np.empty((self.n, 4 * width), order="F")
        self.next, self.link = self.orthonormal(self.probe(width, 0))[0], None

    def probe(self, width, offset):
        # Irrational turns give a reproducible start to which no mode of the operator is orthogonal.
        i = np.arange(1, self.n + 1, dtype=float)
        return np.sin(np.outer(i, np.arange(offset, offset + width)) + (i * i)[:, None])

    def orthonormal(self, x, first=0):
        """Orthonormal q, orthogonal to the basis, with x = basis @ c + q @ r. All but rounding that x has in common with the basis is in its columns from
        `first` on.

        What a projection leaves has an error as large as rounding of what it takes away. So the last one must leave at least half of the energy of every
        combination of columns of unit length (Kahan and Parlett). Twice is enough, unless next to nothing of a column was new.
        """
        turns, step = 0, None
        total, r = np.zeros((self.size, x.shape[1])), np.eye(x.shape[1])
        while turns < 2 or self.n * EPS < np.linalg.norm(step, -2) < np.sqrt(0.5):
            start, turns = 0 if turns else first, turns + 1
            near = self.basis[:, start:self.size]
            c = inner(near, x)
            less(x, near, c)
            if self.stationary is not None:
                less(x, self.stationary[:, None], (self.stationary @ x)[None])
            total[start:] += c @ r
            x, step = _tall_qr(x)
            r = step @ r
        return x, r, total

    def grow(self):
        """Append the next block, and find the one after it."""
        old, self.size = self.size, self.size + self.next.shape[1]
        if self.size > self.basis.shape[1]:
            wider = np.empty((self.n, self.size + self.size // 2), order="F")
            wider[:, :old] = self.basis[:, :old]
            self.basis = wider

        def put(sl):
            self.basis[sl, old:self.size] = self.next[sl]
        share(put, pieces(self.n, 2 * self.width, 4 << 20))
        after, self.link, column = self.orthonormal(self.product @ self.next, self.recent)
        self.recent = old
        ended = np.abs(np.diag(self.link)) <= self.n * EPS
        if ended.any():
            self.link[ended] = 0.0
            after = self.orthonormal(np.column_stack((after[:, ~ended], self.probe(int(ended.sum()), self.size))))[0]
        self.next = after

        projected = np.empty((self.size, self.size))
        projected[:old, :old] = self.projected
        projected[:, old:], projected[old:, :old] = column, column[:old].T
        projected[old:, old:] = (column[old:] + column[old:].T) / 2
        self.projected = projected

    def _turn(self, vectors):
        """Contract the basis to these combinations of its columns."""
        def part(sl):
            self.basis[sl, :vectors.shape[1]] = self.basis[sl, :self.size] @ vectors
        share(part, pieces(self.n, self.size + vectors.shape[1], 4 << 20))

    def leading(self, count):
        """At least `count` leading modes and all that cannot be told from the last of them; None if the basis would have to span half the space. How often zero
        is an eigenvalue does not matter: a walk forgets such a mode in its first step."""
        precision, enough = self.n * EPS, self.enough
        check, before, grown = max(self.size, 2 * (count + self.width)), None, 0
        while True:
            limit = max(4 * (count + self.width), self.capacity)
            while self.size < check or self.link is None:
                self.grow()
                grown += self.width
            if 2 * (self.size + self.width) >= self.n:
                return None
            values, vectors = np.linalg.eigh(self.projected)
            # A product with an array of negative stride would not go through BLAS.
            values, vectors = values[::-1], np.ascontiguousarray(vectors[:, ::-1])
            error = np.sqrt(squared_norm((self.link @ vectors[-self.link.shape[1]:]).T))
            lower = values + error < values[count - 1] - precision
            last = count + int(np.argmax(lower[count:])) if lower[count:].any() else self.size
            left = np.max(error[:last])
            if left <= enough:
                # A block of this width may not span an entire multiple
                # eigenvalue. Compare the ends of each block: a numerical
                # tie spans at most precision, as do the errors of both ends.
                # Small successive gaps do not make the two ends
                # indistinguishable.
                width = self.width
                values[abs(values) <= precision] = 0.0
                gap_tol = max(precision, enough)
                if last < width or np.all((values[:last-width+1] - values[width-1:last] > 2 * gap_tol) | (values[width-1:last] <= 0.0)):
                    return values[:last].copy(), turned(self.basis[:, :self.size], vectors[:, :last])
                self.begin(2 * self.width)
                check, before = 2 * (count + self.width), None
                continue
            # With every block the largest error falls by about the same factor. There is no need to look before it can be small enough.
            pause = max(self.width, self.size // 5)
            if before is not None and before[1] / left > 1.0:
                pause = max(self.width, int((grown - before[0]) * np.log(left / enough) / np.log(before[1] / left)))
            before = grown, left
            if self.size + self.width > limit:
                kept = (limit + count) // 2
                self._turn(vectors[:, :kept])
                self.size, self.recent, self.projected = kept, 0, np.diag(values[:kept])
            check = min(limit, self.size + pause)


def spectrum(h, stationary=None, *, connected=False, product=None, residual=RESIDUAL):
    """Leading modes of one fixed symmetric operator, for one request after another. `product` multiplies with it if that has been prepared. The vectors are
    exact to this residual, or to rounding if that is more."""
    n = h.shape[0]
    # Compressed storage that exceeds the original array saves nothing over a dense decomposition.
    compressed = h.data.nbytes + h.indices.nbytes < n * n * h.dtype.itemsize
    kept = {}

    def request(count):
        # A basis for so many modes would span a quarter of the space or more. Then the whole spectrum of a few thousand cells takes no longer.
        if compressed and 2 * count < n and (8 * (count + 8) < n or n > 4 * SMALL):
            if "members" not in kept:
                if connected:
                    kept["members"] = [np.arange(n, dtype=np.int64)]
                else:
                    labels = connected_components(h, directed=False)[1]
                    kept["members"] = np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels))[:-1])
                if len(kept["members"]) > 1:
                    kept["solvers"] = [spectrum(h[ix][:, ix].tocsr(), residual=residual) for ix in kept["members"]]
                else:
                    kept["basis"] = _Krylov(h, stationary, product=product, residual=residual)
            if len(kept["members"]) > 1:
                return _whole_modes(*_blocks(h, count, stationary, kept["members"], kept["solvers"]), count, n)
            basis = kept["basis"]
            found = basis.leading(count)
            # The stationary mode has eigenvalue 0 on H - s s^T and is orthogonal to the Krylov basis.
            if found is not None:
                e, x = found
                if stationary is not None and e[-1] <= 0.0:
                    e, x = _insert_stationary_zero(e, x, stationary)
                e, x = _whole_modes(e, x, min(count, len(e)), n)
                left = basis.product @ x - x * e
                if stationary is not None:
                    left -= np.outer(stationary, stationary @ x)
                if np.max(squared_norm(left.T)) <= (2 * basis.enough)**2:
                    return e, x
            # The whole spectrum of some thousand cells takes less time than this.
            if n > LARGE:
                sp_found = _sparse_eigsh(h, stationary, count)
                if sp_found is not None:
                    e, x = sp_found
                    left = h @ x - x * e
                    if stationary is not None:
                        left -= np.outer(stationary, stationary @ x)
                    if float(np.max(squared_norm(left.T))) <= (2 * basis.enough)**2:
                        return _whole_modes(e, x, min(count, len(e)), n)
        if "all" not in kept:
            kept["all"] = _dense(h, stationary)
        return kept["all"] if 2 * count >= n else _whole_modes(*kept["all"], count, n)
    return request


def _whole_modes(e, x, count, n):
    """The leading modes without a cut through a multiple eigenvalue."""
    keep = e >= e[count - 1] - n * EPS
    return e[keep], x[:, keep]


def leading(h, count, stationary=None):
    """Descending symmetric spectrum, optionally without the stationary mode.

    On a cut through a multiple eigenvalue return the entire numerical eigenspace. Only a request spanning half the ambient space returns all modes
    unconditionally.
    """
    return spectrum(h, stationary)(count)
