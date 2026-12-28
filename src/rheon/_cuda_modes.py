"""A row-contiguous restarted Krylov basis for a symmetric device CSR."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import eigh

from .device import _product_module, upload
from .geometry import EPS, rows_per_block
from .spectral import RESIDUAL


def _product(cp, x, y, out=None, alpha=1., beta=0., transpose=False):
    """Multiply two panels of double rows without packing a strided basis."""
    m, k = x.shape[::-1] if transpose else x.shape
    n = y.shape[1]
    if out is None:
        out = cp.empty((m, n), cp.float64)
    if not (y.shape[0] == k and out.shape == (m, n)):
        raise ValueError('Incompatible product')
    if any(v.dtype != cp.float64 or v.strides[1] != 8 for v in (x, y, out)):
        raise ValueError('Expected panels of double rows')
    a, b = np.array(alpha), np.array(beta)
    # cuBLAS is column-major: C.T = B.T @ A.T, using row pitches as lda.
    handle = cp.cuda.device.get_cublas_handle()
    cp.cuda.cublas.dgemm(handle, 0, int(transpose), n, m, k, a.ctypes.data,
                          y.data.ptr, y.strides[0]//8, x.data.ptr, x.strides[0]//8,
                          b.ctypes.data, out.data.ptr, out.strides[0]//8)
    return out


def _angle(moments, fraction):
    """Quantile of an angular measure from its Jackson-smoothed cosine series."""
    degree = len(moments)-1
    j = np.arange(1, degree+1)
    unit = np.pi / (degree+2)
    phase = j*unit
    taper = ((degree-j+2)*np.cos(phase) + np.sin(phase)/np.tan(unit)) / (degree+2)
    coeff = 2*taper*moments[1:] / j
    # The smoothed density is nonnegative; invert its integral.
    lo, hi = 0., np.pi
    while True:
        theta = (lo + hi)/2
        if theta == lo or theta == hi:
            return theta
        if theta + coeff @ np.sin(j*theta) < np.pi*fraction:
            lo = theta
        else:
            hi = theta


def _retained(count, width, capacity):
    """Divide the spare columns equally between extra Ritz pairs and new blocks."""
    return ((count + capacity) // (2*width))*width


class _Unresolved(ArithmeticError):
    """Use the ordinary full solver when the compact factorization breaks down."""


class _Widen(Exception):
    """A multiple eigenvalue may fill the current block."""


@dataclass
class Columns:
    values: np.ndarray
    vectors: object
    spare: object


class _Map:
    """Chebyshev endpoint map with one strictly increasing outer branch.

    On the interior [-1, edge] its magnitude is at most 1/cosh(A).
    Above edge it strictly increases to one. A rejected interval or
    unresolved residual calls for the identity, never a shorter prefix.
    """

    def __init__(self, degree=1, amplitude=0.):
        self.degree = degree
        self.shift = math.sinh(amplitude/(2*degree))**2
        self.scale = 1. + self.shift
        self.norm = math.cosh(amplitude)
        self.edge = (1.-self.shift) / self.scale
        # The absolute derivative is largest at one. This bounds the
        # image of a numerical tie even at the end of the interval.
        self.slope = (self.scale * degree * math.tanh(amplitude) / math.sinh(amplitude/degree)
                      if degree > 1 else 1.)

    def inverse(self, values):
        if self.degree == 1:
            return values
        scaled = self.norm * values
        if not np.all(scaled > 1):
            raise _Unresolved
        return (np.cosh(np.arccosh(scaled)/self.degree) - self.shift) / self.scale

    @classmethod
    def from_basis(cls, basis, count):
        """Choose an angular width only to schedule matrix products.

        A sweep of j products determines the first 2j cosine moments
        of the initial block by the double-angle identities. Choose the
        band to cover as many modes as we retain, and attenuate its
        complement to the Ritz tolerance over one restart. The edge
        angle theta satisfies cosh(A/(2d)) = sec(theta/2).
        """
        cp, b = basis.cp, basis.width
        # Estimate the angular band at the original polynomial order.
        # Only two recurrence terms, not the full basis, are needed
        # for this measurement, so its precision need not depend on
        # how many columns can stay resident between restarts.
        cap = _bandwidth(basis.h, count, b)
        keep = _retained(count, b, cap)
        steps = cap//b
        x, y = basis.work
        x[:] = basis.basis[:, :b]
        moments = cp.empty((steps, 2, b, b))
        identity = cls()
        for i in range(steps):
            basis._advance(x, y, identity, i == 0)
            _product(cp, x, x, moments[i, 0], transpose=True)
            _product(cp, x, y, moments[i, 1], transpose=True)
            x, y = y, x
        dots = np.trace(moments.get(), axis1=2, axis2=3)
        cog = (2*dots - dots[0]) / dots[0, 0]
        theta = _angle(cog.ravel(), keep/(basis.n-basis.skip))
        per = (cap-keep)//b
        amplitude = math.acosh((1./basis.enough)**(1./per))
        angle = 2.*math.asinh(math.tan(theta/2))
        if not angle > 0:
            return cls()
        degree = math.floor(amplitude/angle)
        # T_d at a unit endpoint amplifies input rounding by d^2.
        if degree <= 1 or degree*degree > basis.n:
            return cls()
        return cls(degree, amplitude)


class _Basis:
    def __init__(self, h, stationary, width, capacity, residual):
        self.h, self.n, self.width, self.capacity = h, h.shape[0], width, capacity
        self.enough = max(self.n*EPS/2, residual)
        self.cp = cp = h.cp
        self.skip = int(stationary is not None)
        # Extra leading columns keep the working rows aligned even when
        # the stationary vector is represented in front of the basis.
        offset = width if self.skip else 0
        space = cp.empty((self.n, capacity + width + offset), cp.float64)
        self.space = space
        self.all, self.basis = space[:, offset-self.skip:], space[:, offset:]
        # A polynomial product uses the two recurrence terms; the
        # following projection uses one. A restart or final packing
        # is the only consumer of the row strip. None overlap in time.
        height = min(self.n, rows_per_block(capacity))
        space = cp.empty(max(2*self.n*width, height*capacity), cp.float64)
        self.work = space[:2*self.n*width].reshape(2, self.n, width)
        self.buf = self.work[0]
        self.scratch = space[:height*capacity].reshape(height, capacity)
        self.size, self.recent = 0, 0
        self.projected = np.empty((capacity, capacity))
        if self.skip:
            self.all[:, 0] = upload(cp, stationary)
        rows = cp.arange(1, self.n+1, dtype=cp.float64)[:, None]
        cp.multiply(rows, cp.arange(width, dtype=cp.float64), out=self.buf)
        self.buf += rows*rows
        cp.sin(self.buf, out=self.buf)
        self.step = _product_module(h.large, h.borrowed).get_function(f"advance<{width}>")
        self._orthogonalize()

    def _cross(self, x, y):
        return _product(self.cp, x, y, transpose=True)

    def _orthogonalize(self):
        """Two projections and two Cholesky factorizations of the panel.

        Return the coefficients C and R in A = basis @ C + next @ R.
        A dependence loss is an exit to the original QR implementation.
        """
        cp, m, b = self.cp, self.size, self.width
        x, out = self.buf, self.basis[:, m:m+b]
        total, r = np.zeros((m+self.skip, b)), np.eye(b)
        for start in (self.recent, 0):
            near = self.all[:, start:m+self.skip]
            if near.shape[1]:
                c = self._cross(near, x)
                _product(cp, near, c, x, -1., 1.)
                total[start:] += c.get() @ r
            factor = np.linalg.cholesky(self._cross(x, x).get()).T
            if np.diag(factor).min() <= EPS**.25*np.diag(factor).max():
                raise _Unresolved
            _product(cp, x, upload(cp, np.linalg.inv(factor)), out)
            r = factor @ r
            x, out = out, x
        out[:] = x
        return r, total[self.skip:]

    def _advance(self, x, y, mapping, first):
        h = self.h
        scale = 1. if first else 2.
        self.step(((self.n+3)//4,), (128,), (
            h.ptr, h.col, h.data, x, y, np.int64(self.n),
            np.float64(mapping.scale * scale), np.float64(mapping.shift * scale), np.int32(first),
            h.site, h.base))

    def _apply(self, x):
        if self.mapping.degree == 1:
            self.h.multiply(x, self.buf)
            return
        current, older = self.work
        current[:] = x
        for j in range(self.mapping.degree):
            self._advance(current, older, self.mapping, j == 0)
            current, older = older, current
        self.cp.divide(current, self.mapping.norm, out=self.buf)

    def grow(self):
        old, b = self.size, self.width
        self.size = stop = old + b
        self._apply(self.basis[:, old:stop])
        self.link, c = self._orthogonalize()
        if np.any(np.abs(np.diag(self.link)) <= self.n * EPS):
            raise _Unresolved
        self.recent = old + self.skip
        self.projected[:old, old:stop] = c[:old]
        self.projected[old:stop, :old] = c[:old].T
        self.projected[old:stop, old:stop] = (c[old:] + c[old:].T)/2

    def _rotate(self, v):
        n, k = self.n, v.shape[1]
        right = upload(self.cp, v)
        rows = len(self.scratch)
        for start in range(0, n, rows):
            block = self.basis[start:start+rows, :v.shape[0]]
            panel = self.scratch[:len(block), :k]
            _product(self.cp, block, right, panel)
            block[:, :k] = panel
        return self.basis[:, :k]

    def restart(self, e, v, count):
        k = _retained(count, self.width, self.capacity)
        self._rotate(v[:, :k])
        self.basis[:, k:k+self.width] = self.basis[:, self.size:self.size+self.width]
        self.size, self.recent = k, 0
        self.projected[:k, :k] = np.diag(e[:k])

    def _check(self, e, x):
        """Reapply H itself to every returned column and inspect the Gram."""
        cp, b = self.cp, self.width
        orth = np.linalg.norm(self._cross(x, x).get() - np.eye(len(e)), 2)
        if not orth <= self.n * EPS:
            raise _Unresolved
        if self.skip:
            station = self.all[:, :1]
        for j in range(0, len(e), b):
            cols = x[:, j:j+b]
            y = self.h.multiply(cols, self.buf[:, :cols.shape[1]])
            if self.skip:
                dot = self._cross(station, cols)
                _product(cp, station, dot, y, -1., 1.)
            y -= cols * upload(cp, e[j:j+b])
            if not self._cross(y, y).get().diagonal().max() <= (2*self.enough)**2:
                raise _Unresolved

    def _pack(self, columns):
        """Compact left to right in storage order, freeing one contiguous workspace.

        Each output row ends no later than its input row. Stage a strip
        before writing it, so later strips are never overwritten.
        """
        n, k = columns.shape
        raw = self.space.reshape(-1)
        packed = raw[:n*k].reshape(n, k)
        for first in range(0, n, len(self.scratch)):
            block = columns[first:first+len(self.scratch)]
            panel = self.scratch[:len(block), :k]
            panel[:] = block
            packed[first:first+len(block)] = panel
        return packed, raw[n*k:]

    def _finish(self, e, vectors, count):
        """Undo the polynomial by recomputing Rayleigh quotients on H."""
        tol, b = self.n * EPS, self.width
        expected = self.mapping.inverse(e)
        m = len(e)
        x = self._rotate(vectors)
        gram = self._cross(x, x).get()
        rayleigh = np.empty_like(gram)
        for j in range(0, m, b):
            sl = slice(j, min(j+b, m))
            block = x[:, sl]
            y = self.h.multiply(block, self.buf[:, :block.shape[1]])
            if self.skip:
                station = self.all[:, :1]
                _product(self.cp, station, self._cross(station, block), y, -1., 1.)
            rayleigh[:, sl] = self._cross(x, y).get()
        levels, rot = eigh((rayleigh + rayleigh.T)/2, gram, driver='gvd')
        levels = levels[::-1]
        if not np.max(abs(expected-levels)) <= 2*self.enough:
            raise _Unresolved
        if self.mapping.degree > 1 and levels[count-1]-tol <= self.mapping.edge:
            raise _Unresolved
        if m >= b and np.any(levels[:m-b+1] - levels[b-1:] <= 2*tol):
            raise _Widen
        keep = int(np.count_nonzero(levels >= levels[count-1]-tol))
        if keep < count or (self.skip and levels[keep-1] <= 0):
            raise _Unresolved
        result = levels[:keep].copy()
        columns = self._rotate(rot[:, ::-1][:, :keep])
        self._check(result, columns)
        return Columns(result, *self._pack(columns))

    def solve(self, count, accelerate):
        b, cap, tol = self.width, self.capacity, self.n * EPS
        self.mapping = _Map.from_basis(self, count) if accelerate else _Map()
        previous = None
        while True:
            while self.size < cap:
                self.grow()
            values, vectors = eigh(self.projected, driver='evd')
            e, v = values[::-1], vectors[:, ::-1]
            errors = np.linalg.norm(self.link @ v[-b:], axis=0)
            if not np.all(np.isfinite(errors)):
                raise _Unresolved
            # A Ritz value before convergence is merely a lower bound.
            # An interior pair at the requested residual tolerance, even
            # one with no lower guard, cannot certify the outer branch.
            if (self.mapping.degree > 1 and errors[count-1] <= self.enough and
                    e[count-1] <= 1./self.mapping.norm + tol*self.mapping.slope):
                raise _Unresolved
            # Resolve the entire last eigenspace and protect against a
            # guard pair whose own error may still reach this prefix.
            cutoff = e[count-1] - tol * max(1., self.mapping.slope)
            below = np.flatnonzero(e[count:] + errors[count:] < cutoff)
            if len(below):
                end = count + int(below[0])
                if np.all(errors[:end] <= self.enough):
                    return self._finish(e[:end], v[:, :end], count)
            if previous is not None and np.array_equal(previous, e):
                raise _Unresolved
            previous = e
            self.restart(e, v, count)


def _attempt(h, stationary, count, width, cap, accelerate, residual):
    from ._cosine import _workspace

    try:
        with _workspace(h.cp) as pool:
            basis = _Basis(h, stationary, width, cap, residual)
            try:
                pool.free_all_blocks()
                return basis.solve(count, accelerate)
            finally:
                basis = None
    except (_Unresolved, np.linalg.LinAlgError):
        return None


def _bandwidth(h, count, b):
    """Angular measurement order; only two terms reside on device."""
    n = h.shape[0]
    space = min(rows_per_block(n), math.isqrt(n*(count+b)))
    columns = max(2*(count+b), h.csr_bytes//(8*n), space)
    return ((columns+b-1)//b)*b


def _capacity(h, count, b):
    """Balance the live restart window with the width of a memory tile.

    A window with p retained blocks and p new blocks amortizes a
    rotation of all r wanted blocks across p new ones, while the extra
    projections grow like p. Minimize r/p + 2p, rounding each of the
    two windows up. Let a full memory tile fit on smaller matrices.
    Neither storage choice reduces the requested eigenspace.
    """
    n = h.shape[0]
    cap = _bandwidth(h, count, b)
    if b <= rows_per_block(n):
        return cap
    extra = 2 * math.ceil(math.sqrt(count/(2*b))) * b
    return min(cap, ((count+extra+b-1)//b)*b)


def leading(h, stationary, count, residual=RESIDUAL):
    """Checked columns of a connected walk to this residual, or None for the ordinary solver."""
    n = h.shape[0]
    # Four doubles fill a memory sector. Widen only to cover a multiple
    # eigenvalue. A warp holds at most 32 independent output columns.
    b = 4
    while b <= 32:
        cap = _capacity(h, count, b)
        if 2*(cap+b) >= n:
            return None
        try:
            for accelerate in (True, False):
                solution = _attempt(h, stationary, count, b, cap, accelerate, residual)
                if solution is not None:
                    return solution
            return None
        except _Widen:
            b *= 2
        except h.cp.cuda.memory.OutOfMemoryError:
            return None
    return None
