"""Finite-mass local transfer, including exact ties and component interfaces."""
from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .device import cores, cuda_array, share
from .geometry import BLOCK_BYTES, EPS, blocks, squared_norm


CACHE_BYTES = 1 << 20       # of temporary arrays that one core works on
LEAF = 32                   # cells in a leaf of a search tree


def tract_size(n: int) -> int:
    """Balance the number of tracts n/k with the sample mass k per tract."""
    return min(n - 1, int(np.ceil(np.sqrt(n))))



def mesh(n: int) -> int:
    """Neighbors of every cell in the graphs that walkers move on. About log2 n of them keep all cells in one piece; with four times as many, walks do not
    depend on the number any more. Never more than a tract."""
    return min(tract_size(n), 4 * int(np.ceil(np.log2(n))))


def lifetime(n: int) -> float:
    """A diffusing particle survives a tract of k steps with probability 1/k."""
    k = tract_size(n)
    if k <= 1:
        raise ValueError("At least three observations are required")
    return float(k / np.log(k))

def _candidates(x, query, count):
    """The nearest cells by matrix products, in any order."""
    if len(x) * len(query) > 1 << 24:
        from sklearn.neighbors import NearestNeighbors

        return NearestNeighbors(n_neighbors=count, algorithm="brute", metric="sqeuclidean").fit(x).kneighbors(query, return_distance=False)
    # A table of all distances is small. But for the lengths of the queries these are halves of the squares.
    half = squared_norm(x) / 2

    def part(sl):
        far = query[sl] @ x.T
        np.subtract(half, far, out=far)
        return np.argpartition(far, count - 1, axis=1)[:, :count] if count < len(x) else np.broadcast_to(np.arange(count), far.shape)
    return np.concatenate(share(part, _pieces(len(query), len(x))))


def _pieces(n, width):
    """Rows of a table in pieces that fit into the cache of a core."""
    step = max(1, CACHE_BYTES // (8 * width))
    return [slice(a, min(n, a + step)) for a in range(0, n, step)]


def _dense_search(x, query, count, leave_out):
    """Matrix products find the neighbors; their distances are then taken directly, since a product loses those of near matches."""
    n = len(query)
    if not x.shape[1]:
        x, query = np.zeros((len(x), 1)), np.zeros((n, 1))
    idx = _candidates(x, query, count + int(leave_out)).astype(np.int32)
    if leave_out:
        # Among more exact copies than neighbors the row itself may be missing.
        own = idx == np.arange(n)[:, None]
        own[~own.any(axis=1), -1] = True
        idx = idx[~own].reshape(n, count)
    idx.sort(axis=1)
    d2 = np.empty(idx.shape)

    def measure(sl):
        near = x[idx[sl]]
        near -= query[sl, None]
        d = np.einsum("ijk,ijk->ij", near, near)
        rank = np.argsort(d, axis=1, kind="stable")
        idx[sl], d2[sl] = np.take_along_axis(idx[sl], rank, axis=1), np.take_along_axis(d, rank, axis=1)
    share(measure, _pieces(n, count * x.shape[1]))
    return idx, d2


def _tree_search(tree, query, count, leave_out):
    distance, index = tree.query(query, k=count + int(leave_out), workers=cores())
    distance = distance.reshape(len(query), -1)
    index = index.reshape(len(query), -1)
    same = np.flatnonzero((distance[:, 1:] == distance[:, :-1]).any(axis=1))
    index[same] = np.take_along_axis(index[same], np.lexsort((index[same], distance[same])), axis=1)
    if leave_out:
        keep = index != np.arange(len(query))[:, None]
        keep[:, -1] &= keep.sum(axis=1) <= count
        distance = distance[keep].reshape(len(query), count)
        index = index[keep].reshape(len(query), count)
    return index.astype(np.int32), distance**2



_SHORTLIST_SQDIST_KERNEL = None


def _exact_sqdist_shortlist(ref, q64, top_cand):
    """Exact FP64 direct squared Euclidean distances for shortlisted (m, K) candidates without 3D VRAM allocation."""
    import torch

    m_sl, k_cand = top_cand.shape
    d = ref.shape[1]
    if torch.version.cuda and d <= 128 and m_sl * k_cand >= 16384:
        try:
            import triton
            import triton.language as tl

            global _SHORTLIST_SQDIST_KERNEL
            if _SHORTLIST_SQDIST_KERNEL is None:
                @triton.jit
                def _sqdist_kernel(
                    q_ptr, ref_ptr, idx_ptr, out_ptr,
                    M, K, D,
                    sq_m, sq_d, sr_n, sr_d, si_m, si_k, so_m, so_k,
                    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
                ):
                    row = tl.program_id(0)
                    blk = tl.program_id(1)
                    offs_k = blk * BLOCK_K + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    offs_d = tl.arange(0, BLOCK_D)
                    mask_d = offs_d < D
                    q_row = tl.load(q_ptr + row * sq_m + offs_d * sq_d, mask=mask_d, other=0.0).to(tl.float64)
                    c_idx = tl.load(idx_ptr + row * si_m + offs_k * si_k, mask=mask_k, other=0).to(tl.int64)
                    r_blk = tl.load(
                        ref_ptr + c_idx[:, None] * sr_n + offs_d[None, :] * sr_d,
                        mask=mask_k[:, None] & mask_d[None, :],
                        other=0.0,
                    ).to(tl.float64)
                    diff = r_blk - q_row[None, :]
                    acc = tl.sum(diff * diff, axis=1)
                    tl.store(out_ptr + row * so_m + offs_k * so_k, acc, mask=mask_k)

                _SHORTLIST_SQDIST_KERNEL = _sqdist_kernel

            block_d = 1 << max(4, (d - 1).bit_length())
            block_k = 32 if block_d >= 64 else 64
            out = torch.empty((m_sl, k_cand), dtype=torch.float64, device=ref.device)
            grid = (m_sl, (k_cand + block_k - 1) // block_k)
            _SHORTLIST_SQDIST_KERNEL[grid](
                q64, ref, top_cand, out,
                m_sl, k_cand, d,
                q64.stride(0), q64.stride(1),
                ref.stride(0), ref.stride(1),
                top_cand.stride(0), top_cand.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_K=block_k, BLOCK_D=block_d,
            )
            return out
        except (ImportError, RuntimeError, ValueError, TypeError) as _triton_err:
            if isinstance(_triton_err, MemoryError) or "out of memory" in str(_triton_err).lower():
                raise

    sub_step = max(1, (128 * 1024 * 1024) // max(1, k_cand * d * 8))
    sq_cand = torch.empty((m_sl, k_cand), dtype=torch.float64, device=ref.device)
    for s0 in range(0, m_sl, sub_step):
        s1 = min(m_sl, s0 + sub_step)
        diff = ref[top_cand[s0:s1]] - q64[s0:s1, None, :]
        diff.square_()
        sq_cand[s0:s1] = diff.sum(dim=2)
        del diff
    return sq_cand


def _stable_topk_indices(costs, count, col_ids=None):
    """Select exact top-k indices with deterministic ascending original-index tie breaking (O(n) boundary tie handling)."""
    import torch

    n_ref = costs.shape[1]
    span = min(count + 1, n_ref)
    vals, top = torch.topk(costs, span, largest=False, dim=1)
    out = top[:, :count].contiguous()
    if span > count:
        # Only a tie AT the k-th / (k+1)-th boundary can affect which indices belong in the top-k set;
        # interior ties are ordered deterministically by _stable_sort_pairs on exact FP64 distances.
        btie = vals[:, count - 1] == vals[:, count]
        if bool(btie.any()):
            tied = torch.nonzero(btie, as_tuple=False).view(-1)
            for r in tied.tolist():
                row_c = costs[r]
                bval = vals[r, count - 1]
                strict = torch.nonzero(row_c < bval, as_tuple=False).view(-1)
                need = count - int(strict.numel())
                if need > 0:
                    eq = torch.nonzero(row_c == bval, as_tuple=False).view(-1)
                    if col_ids is not None and eq.numel() > 1:
                        _, eord = torch.sort(col_ids[eq])
                        eq = eq[eord]
                    out[r] = torch.cat((strict, eq[:need]))
                else:
                    out[r] = strict[:count]
    return out


def _stable_sort_pairs(sq, cand_idx):
    """Sort shortlisted squared distances ascending, breaking exact ties by ascending index."""
    import torch

    _, idx_ord = torch.sort(cand_idx, dim=1)
    cand_s = torch.gather(cand_idx, 1, idx_ord)
    sq_s = torch.gather(sq, 1, idx_ord)
    sq_out, dist_ord = torch.sort(sq_s, dim=1, stable=True)
    idx_out = torch.gather(cand_s, 1, dist_ord)
    return sq_out, idx_out


def _exact_sqdist_one(ref, q64, pos_1d):
    """Exact direct FP64 squared distance between each row q64[i] and ref[pos_1d[i]]."""
    diff = ref[pos_1d] - q64
    return (diff * diff).sum(dim=1)


def _cuda_windowed_self_search(x, count, rank):
    """Certified sorted-axis coordinate-window self-search in pure PyTorch CUDA.

    Sorts rows along the widest coordinate axis and uses the exact triangle inequality
    ``(x[i, ax] - x[j, ax])^2 <= ||x[i] - x[j]||^2`` to prune columns outside each
    row tile's certified radius bound. Returns ``(idx, d2, far)`` (exact FP64 distances,
    deterministic tie breaking) or ``None`` if the data is high-D isotropic (> 50% window).
    """
    import torch

    n, d = x.shape
    if d < 1 or n < 16384:
        return None
    need = max(count, rank)
    if 2 * need >= n:
        return None

    ptp = np.ptp(x, axis=0)
    ax = int(np.argmax(ptp))
    if not np.isfinite(ptp[ax]) or ptp[ax] <= 0.0:
        return None

    ord_idx = np.argsort(x[:, ax], kind="mergesort")
    x_s = np.ascontiguousarray(x[ord_idx], dtype=np.float64)
    c0 = x_s[:, ax]

    # Fast pilot check on 3 evenly spaced tiles to confirm coordinate pruning saves >= 2x work
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)
    fast_fp64 = cap in ((8, 0), (9, 0), (10, 0))
    max_abs = float(np.max(np.abs(x_s), initial=0.0))
    use_f32 = (not fast_fp64) and max_abs > 0.0 and np.isfinite(max_abs)
    if use_f32:
        exp_sc = int(np.frexp(max_abs)[1])
        f32_eps = float(np.finfo(np.float32).eps)
        g32 = (d + 4) * f32_eps
        if 2.0 * g32 >= 0.25 or abs(exp_sc) >= 500:
            use_f32 = False
        else:
            err_coeff = float(4.0 * g32 / (1.0 - g32))
            err_abs = float(8.0 * d * f32_eps)
            keep_k = min(n - 1, count + max(32, int(np.sqrt(count)) + 1))

    tile_rows = 256
    pad = min(n, max(2 * need + 64, 1024))
    with torch.no_grad():
        ref = torch.as_tensor(x_s, dtype=torch.float64, device=device)
        norm64 = (ref * ref).sum(dim=1)
        ord_g = torch.as_tensor(ord_idx, dtype=torch.int64, device=device)
        if use_f32:
            ref32 = torch.as_tensor(np.ascontiguousarray(np.ldexp(x_s, -exp_sc)), dtype=torch.float32, device=device)
            norm32 = (ref32 * ref32).sum(dim=1)
            scale2 = float(np.ldexp(1.0, 2 * exp_sc))

        pilot_fracs = []
        for s0 in (0, max(0, (n - tile_rows) // 2), max(0, n - tile_rows)):
            s1 = min(n, s0 + tile_rows)
            w0 = max(0, s0 - pad)
            w1 = min(n, s1 + pad)
            if use_f32:
                q32, c32 = ref32[s0:s1], ref32[w0:w1]
                c_mat = torch.addmm(norm32[w0:w1][None, :], q32, c32.T, alpha=-2.0)
                c_mat.add_(norm32[s0:s1][:, None]).clamp_min_(0.0)
            else:
                q, cand = ref[s0:s1], ref[w0:w1]
                c_mat = torch.addmm(norm64[w0:w1][None, :], q, cand.T, alpha=-2.0)
                c_mat.add_(norm64[s0:s1][:, None]).clamp_min_(0.0)
            local_diag = torch.arange(s1 - s0, device=device)
            c_mat[local_diag, (s0 - w0) + local_diag] = torch.inf
            r2_init = float(torch.kthvalue(c_mat, need, dim=1).values.max().item())
            if use_f32:
                r2_init = (r2_init + err_coeff * float(norm32[s0:s1].max().item() + norm32[w0:w1].max().item()) + err_abs) * scale2
            rad = float(np.sqrt(max(r2_init, 0.0))) * (1.0 + 1e-4) + 1e-11
            if not np.isfinite(rad):
                del c_mat, ref, norm64, ord_g
                if use_f32:
                    del ref32, norm32
                return None
            j_lo = int(np.searchsorted(c0, c0[s0] - rad, side="left"))
            j_hi = int(np.searchsorted(c0, c0[s1 - 1] + rad, side="right"))
            pilot_fracs.append((j_hi - j_lo) / float(n))
            del c_mat
        if float(np.mean(pilot_fracs)) > 0.50:
            del ref, norm64, ord_g
            if use_f32:
                del ref32, norm32
            return None

        idx_s = np.empty((n, count), dtype=np.int32)
        d2_s = np.empty((n, count), dtype=np.float64)
        far_s = np.empty(n, dtype=np.float64) if rank > count else None

        avg_win = max(1, int(float(np.mean(pilot_fracs)) * n))
        item_b = 4 if use_f32 else 8
        tile_cap = 2048 if fast_fp64 else 1024
        budget_b = (512 if fast_fp64 else 256) * 1024 * 1024
        tile_rows = max(32, min(tile_cap, budget_b // max(avg_win * item_b, 1)))

        for s0 in range(0, n, tile_rows):
            s1 = min(n, s0 + tile_rows)
            m_sl = s1 - s0
            w0 = max(0, s0 - pad)
            w1 = min(n, s1 + pad)
            q = ref[s0:s1]
            qn = norm64[s0:s1]
            if use_f32:
                q32, c32 = ref32[s0:s1], ref32[w0:w1]
                c_init = torch.addmm(norm32[w0:w1][None, :], q32, c32.T, alpha=-2.0)
                c_init.add_(norm32[s0:s1][:, None]).clamp_min_(0.0)
            else:
                c_init = torch.addmm(norm64[w0:w1][None, :], q, ref[w0:w1].T, alpha=-2.0)
                c_init.add_(qn[:, None]).clamp_min_(0.0)
            ld = torch.arange(m_sl, device=device)
            c_init[ld, (s0 - w0) + ld] = torch.inf
            r2_val = float(torch.kthvalue(c_init, need, dim=1).values.max().item())
            if use_f32:
                rad_sq = (r2_val + err_coeff * float(norm32[s0:s1].max().item() + norm32[w0:w1].max().item()) + err_abs) * scale2
            else:
                rad_sq = r2_val + 32.0 * (d + 2) * EPS * float(qn.max().item() + norm64[w0:w1].max().item())
            rad = float(np.sqrt(max(rad_sq, 0.0))) * (1.0 + 1e-5) + 1e-11
            del c_init

            j_lo = int(np.searchsorted(c0, c0[s0] - rad, side="left"))
            j_hi = int(np.searchsorted(c0, c0[s1 - 1] + rad, side="right"))
            win_len = j_hi - j_lo
            sub_rows = max(1, min(m_sl, budget_b // max(win_len * item_b, 1)))
            for sub0 in range(0, m_sl, sub_rows):
                sub1 = min(m_sl, sub0 + sub_rows)
                qs = q[sub0:sub1]
                qns = qn[sub0:sub1]
                lds = torch.arange(sub1 - sub0, device=device)
                diag_col = (s0 + sub0 - j_lo) + lds
                if use_f32 and keep_k < win_len - 1:
                    qs32 = ref32[s0 + sub0:s0 + sub1]
                    qn32 = norm32[s0 + sub0:s0 + sub1]
                    cand32 = ref32[j_lo:j_hi]
                    costs32 = torch.addmm(norm32[j_lo:j_hi][None, :], qs32, cand32.T, alpha=-2.0)
                    costs32.add_(qn32[:, None])
                    costs32[lds, diag_col] = torch.inf
                    span_k = min(keep_k + 1, win_len)
                    vals32, pos32 = torch.topk(costs32, span_k, largest=False, dim=1)
                    row_err = err_coeff * (qn32 + float(norm32[j_lo:j_hi].max().item())) + err_abs
                    unc = (vals32[:, keep_k] - row_err) <= (vals32[:, count - 1] + row_err)
                    top_sorted = pos32[:, :keep_k] + j_lo
                    sq_cand = _exact_sqdist_shortlist(ref, qs, top_sorted)
                    sq_all, idx_all = _stable_sort_pairs(sq_cand, ord_g[top_sorted])
                    idx_sl = idx_all[:, :count].contiguous()
                    d2_sl = sq_all[:, :count].contiguous()
                    del vals32, pos32, top_sorted, sq_cand, sq_all, idx_all

                    if far_s is not None:
                        f_vals = torch.kthvalue(costs32, rank, dim=1)
                        f_pos = f_vals.indices + j_lo
                        f_d2 = _exact_sqdist_one(ref, qs, f_pos)
                        band = (costs32 >= (f_vals.values - 2.0 * row_err)[:, None]) & (costs32 <= (f_vals.values + 2.0 * row_err)[:, None])
                        far_unc = band.sum(dim=1) > 1
                        del band, f_vals, f_pos
                    else:
                        far_unc = torch.zeros(sub1 - sub0, dtype=torch.bool, device=device)
                    del costs32

                    both_unc = torch.nonzero(unc | far_unc, as_tuple=False).view(-1)
                    if len(both_unc):
                        qu = qs[both_unc]
                        cand64 = ref[j_lo:j_hi]
                        c64 = torch.addmm(norm64[j_lo:j_hi][None, :], qu, cand64.T, alpha=-2.0)
                        c64.add_(qns[both_unc][:, None])
                        c64[torch.arange(len(both_unc), device=device), diag_col[both_unc]] = torch.inf
                        tu = _stable_topk_indices(c64, count, col_ids=ord_g[j_lo:j_hi]) + j_lo
                        squ = _exact_sqdist_shortlist(ref, qu, tu)
                        sq_u, idx_u = _stable_sort_pairs(squ, ord_g[tu])
                        idx_sl[both_unc] = idx_u
                        d2_sl[both_unc] = sq_u
                        if far_s is not None:
                            fu_pos = torch.kthvalue(c64, rank, dim=1).indices + j_lo
                            f_d2[both_unc] = _exact_sqdist_one(ref, qu, fu_pos)
                            del fu_pos
                        del c64, tu, squ, sq_u, idx_u
                    idx_s[s0 + sub0:s0 + sub1] = idx_sl.to(torch.int32).cpu().numpy()
                    d2_s[s0 + sub0:s0 + sub1] = d2_sl.cpu().numpy()
                    if far_s is not None:
                        far_s[s0 + sub0:s0 + sub1] = f_d2.cpu().numpy()
                        del f_d2
                    del idx_sl, d2_sl
                else:
                    cand = ref[j_lo:j_hi]
                    costs = torch.addmm(norm64[j_lo:j_hi][None, :], qs, cand.T, alpha=-2.0)
                    costs.add_(qns[:, None])
                    costs[lds, diag_col] = torch.inf

                    top_loc = _stable_topk_indices(costs, count, col_ids=ord_g[j_lo:j_hi])
                    top_sorted = top_loc + j_lo
                    sq_k = _exact_sqdist_shortlist(ref, qs, top_sorted)
                    orig_ids = ord_g[top_sorted]
                    sq_out, idx_out = _stable_sort_pairs(sq_k, orig_ids)
                    idx_s[s0 + sub0:s0 + sub1] = idx_out.to(torch.int32).cpu().numpy()
                    d2_s[s0 + sub0:s0 + sub1] = sq_out.cpu().numpy()

                    if far_s is not None:
                        far_loc = torch.kthvalue(costs, rank, dim=1).indices + j_lo
                        far_d2 = _exact_sqdist_one(ref, qs, far_loc)
                        far_s[s0 + sub0:s0 + sub1] = far_d2.cpu().numpy()
                    del costs, top_loc, top_sorted, sq_k, orig_ids, sq_out, idx_out

        del ref, norm64, ord_g
        if use_f32:
            del ref32, norm32

    inv_ord = np.empty(n, dtype=np.int64)
    inv_ord[ord_idx] = np.arange(n, dtype=np.int64)
    idx_out_np = np.ascontiguousarray(idx_s[inv_ord])
    d2_out_np = np.ascontiguousarray(d2_s[inv_ord])
    if far_s is None:
        return idx_out_np, d2_out_np, d2_out_np[:, rank - 1].copy()
    return idx_out_np, d2_out_np, np.ascontiguousarray(far_s[inv_ord])


def _cuda_search(x, query, count, leave_out, *, indices_only=False, radius_at=None):
    import math
    import torch

    rank = count if radius_at is None else int(radius_at)
    want_far = radius_at is not None

    # 1. Certified sorted-axis windowed self-search (20-35x faster on manifolds & low-D discs; exact FP64!)
    if query is x and leave_out and not indices_only and len(x) >= 16384:
        win = _cuda_windowed_self_search(x, count, rank)
        if win is not None:
            return win if want_far else win[:2]

    # 2. Certified boxed Triton self-search when radius_at is not separate
    if query is x and not want_far and len(x) ** 2 * 8 > BLOCK_BYTES and torch.version.cuda:
        try:
            import triton
        except ImportError:
            pass
        else:
            if int(triton.__version__.split(".")[0]) >= 3:
                from .frontier import search

                result = search(x, count, leave_out)
                if result is not None:
                    return result

    # 3. Single-upload tiled exact CUDA search:
    #    - On datacenter FP64 Tensor Core GPUs (A100/H100/B200: sm_80/90/100), run direct exact FP64 GEMM
    #      in one pass (avoids wasted FP32 screen + uncertain fallback!).
    #    - On FP32-dominant GPUs (L4/T4/consumer), use certified FP32-screen -> FP64-exact shortlist.
    device = torch.device("cuda")
    n_ref, d = x.shape
    n_q = len(query)
    idx = np.empty((n_q, count), np.int32)
    d2 = np.empty((n_q, count), dtype=np.float64)
    far = np.empty(n_q, dtype=np.float64) if want_far else None

    cap = torch.cuda.get_device_capability(device)
    fast_fp64 = cap in ((8, 0), (9, 0), (10, 0))

    max_abs = float(max(np.max(np.abs(x), initial=0.0), 0.0 if query is x else np.max(np.abs(query), initial=0.0)))
    use_f32_screen = False
    if (not fast_fp64) and (not want_far) and d > 0 and max_abs > 0.0 and np.isfinite(max_abs):
        exp_sc = int(np.frexp(max_abs)[1])
        f32 = np.finfo(np.float32)
        g32 = (d + 4) * float(f32.eps)
        if 2.0 * g32 < 0.25 and abs(exp_sc) < 900:
            use_f32_screen = True

    with torch.no_grad():
        ref = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=device)
        ref_T = ref.T.contiguous()
        norm64 = (ref * ref).sum(dim=1)
        if use_f32_screen:
            ref_sc = torch.as_tensor(np.ascontiguousarray(np.ldexp(x, -exp_sc)), dtype=torch.float32, device=device)
            ref_sc_T = ref_sc.T.contiguous()
            norm32 = (ref_sc * ref_sc).sum(dim=1)
            err_coeff = float(4.0 * g32 / (1.0 - g32))
            err_abs = float(8.0 * d * float(f32.eps))
            avail = n_ref - int(leave_out)
            keep_base = min(avail, count + max(32, math.isqrt(count) + 1))

        # Tile rows so costs matrix fits cleanly in ~256 MiB VRAM
        row_tile = max(1, min(n_q, (256 * 1024 * 1024) // max(n_ref * (4 if use_f32_screen else 8), 1)))
        for s0 in range(0, n_q, row_tile):
            s1 = min(n_q, s0 + row_tile)
            sl = slice(s0, s1)
            q64 = ref[sl] if leave_out else torch.as_tensor(np.ascontiguousarray(query[sl]), dtype=torch.float64, device=device)
            if use_f32_screen and keep_base < avail:
                q32 = ref_sc[sl] if leave_out else torch.as_tensor(np.ascontiguousarray(np.ldexp(query[sl], -exp_sc)), dtype=torch.float32, device=device)
                qn32 = (q32 * q32).sum(dim=1)
                costs32 = torch.addmm(norm32[None, :], q32, ref_sc_T, alpha=-2.0)
                costs32.add_(qn32[:, None])
                if leave_out:
                    costs32[:, sl].diagonal().fill_(torch.inf)
                span = min(keep_base + 1, n_ref)
                vals, pos = torch.topk(costs32, span, largest=False, dim=1)
                max_ref_norm = float(norm32.max().item())
                row_err = err_coeff * (qn32 + max_ref_norm) + err_abs
                uncertain = (vals[:, keep_base] - row_err) <= (vals[:, count - 1] + row_err)
                if indices_only:
                    unc_set = (vals[:, count] - row_err) <= (vals[:, count - 1] + row_err)
                    if float(unc_set.float().mean().item()) < 0.05:
                        idx_sl = pos[:, :count].to(torch.int32)
                        del costs32, vals, pos
                        unc_rows = torch.nonzero(unc_set, as_tuple=False).view(-1)
                        if len(unc_rows):
                            q_u = q64[unc_rows]
                            costs64 = torch.addmm(norm64[None, :], q_u, ref_T, alpha=-2.0)
                            if leave_out:
                                orig_u = sl.start + unc_rows
                                costs64[torch.arange(len(unc_rows), device=device), orig_u] = torch.inf
                            idx_sl[unc_rows] = _stable_topk_indices(costs64, count).to(torch.int32)
                            del costs64
                        idx[sl] = idx_sl.cpu().numpy()
                        continue
                top_cand = pos[:, :keep_base]
                del costs32, vals, pos

                sq_cand = _exact_sqdist_shortlist(ref, q64, top_cand)
                sq_all_s, idx_all_s = _stable_sort_pairs(sq_cand, top_cand)
                idx_sl = idx_all_s[:, :count].contiguous()
                d2_sl = sq_all_s[:, :count].contiguous()
                del top_cand, sq_cand, sq_all_s, idx_all_s

                unc_rows = torch.nonzero(uncertain, as_tuple=False).view(-1)
                if len(unc_rows):
                    q_u = q64[unc_rows]
                    costs64 = torch.addmm(norm64[None, :], q_u, ref_T, alpha=-2.0)
                    if leave_out:
                        orig_u = sl.start + unc_rows
                        costs64[torch.arange(len(unc_rows), device=device), orig_u] = torch.inf
                    top_u = _stable_topk_indices(costs64, count)
                    del costs64
                    sq_u = _exact_sqdist_shortlist(ref, q_u, top_u)
                    sq_us, idx_us = _stable_sort_pairs(sq_u, top_u)
                    idx_sl[unc_rows] = idx_us
                    d2_sl[unc_rows] = sq_us
                    del top_u, sq_u, sq_us, idx_us

                idx[sl] = idx_sl.to(torch.int32).cpu().numpy()
                d2[sl] = d2_sl.cpu().numpy()
                del idx_sl, d2_sl
            else:
                costs = torch.addmm(norm64[None, :], q64, ref_T, alpha=-2.0)
                if leave_out:
                    costs[:, sl].diagonal().fill_(torch.inf)
                top = _stable_topk_indices(costs, count)
                if want_far and rank > count:
                    far_pos = torch.kthvalue(costs, rank, dim=1).indices
                    far[sl] = _exact_sqdist_one(ref, q64, far_pos).cpu().numpy()
                    del far_pos
                del costs
                if indices_only:
                    idx[sl] = top.to(torch.int32).cpu().numpy()
                    del top
                    continue
                sq = _exact_sqdist_shortlist(ref, q64, top)
                sq_s, idx_s = _stable_sort_pairs(sq, top)
                idx[sl] = idx_s.to(torch.int32).cpu().numpy()
                d2[sl] = sq_s.cpu().numpy()
                if want_far and rank <= count:
                    far[sl] = d2[sl, rank - 1]
                del top, sq, sq_s, idx_s

    if want_far:
        return idx, d2, far
    return idx, d2


def _in_few_dimensions(x):
    """The tree has exact pruning; dense blocks are cheaper in many dimensions."""
    return 0 < x.shape[1] and 2 ** min(x.shape[1], len(x).bit_length()) < len(x)


def _tree_for(x, rank):
    """A tree of all cells if it finds this many neighbors of each sooner than a comparison of all pairs does, else None.

    It has to look into all leaves that hold a place as near as the last neighbor. A few cells tell how many these are. A cell in a leaf takes it four times as
    long as a matrix product takes for one with twelve more axes, but it keeps the neighbors in order much sooner. Both find the same.
    """
    n, d = x.shape
    if not d:
        return None
    tree, begin = cKDTree(x, leafsize=LEAF), np.arange(0, n, LEAF)
    some = x[np.linspace(0, n - 1, min(n, 32)).astype(np.int64)]
    far = np.partition(squared_norm(x) + squared_norm(some)[:, None] - 2 * some @ x.T, min(rank, n - 1), axis=1)[:, min(rank, n - 1), None]
    low, high = (extreme.reduceat(x[tree.indices], begin) for extreme in (np.minimum, np.maximum))
    leaves = 0
    for sl in blocks(len(begin), len(some) * d):
        off = np.maximum(low[sl] - some[:, None], some[:, None] - high[sl]).clip(0)
        leaves += np.count_nonzero(np.einsum("ijk,ijk->ij", off, off) <= far)
    return tree if 4 * (d + 12) * leaves * LEAF / len(some) < n * d + 600 * rank * np.log2(rank + 1) else None


def nearest(x, k, query=None, *, device="cpu", indices_only=False, radius_at=None):
    """Exact indices and squared distances of the `k` nearest points in `x`, excluding the point itself when `query` is omitted.

    With `radius_at=r`, also return the squared distance to the `r`-th nearest point without storing all `r` neighbors.
    """
    leave_out = query is None
    query = x if leave_out else query
    k = operator.index(k)
    available = len(x) - int(leave_out)
    if not 0 < k <= available:
        raise ValueError("Invalid neighborhood size")
    rank = k if radius_at is None else operator.index(radius_at)
    if not 0 < rank <= available:
        raise ValueError("Invalid radius rank")
    search_device = device
    if device == "cuda":
        from ._contacts import accelerated

        result = accelerated(x, query, k, rank, leave_out)
        if result is not None:
            return result[:2] if radius_at is None else result
        try:
            import torch

            has_torch_cuda = bool(torch.cuda.is_available())
        except ImportError:
            has_torch_cuda = False
        if not has_torch_cuda:
            search_device = "cpu"
    if search_device == "cuda":
        return _cuda_search(x, query, k, leave_out, indices_only=indices_only, radius_at=radius_at)
    if radius_at is not None:
        if not leave_out or rank < k:
            need = max(k, rank)
            i, d = nearest(x, need, None if leave_out else query, device=search_device)
            return i[:, :k].copy(), d[:, :k].copy(), d[:, rank - 1].copy()
        n = len(x)
        idx, d2, far = np.empty((n, k), np.int32), np.empty((n, k)), np.empty(n)
        tree = _tree_for(x, rank)
        for sl in blocks(n, 2 * rank):
            i, d = _dense_search(x, x[sl], rank + 1, False) if tree is None else _tree_search(tree, x[sl], rank + 1, False)
            own = i == np.arange(sl.start, sl.start + len(i))[:, None]
            own[~own.any(axis=1), 0] = True
            i, d = i[~own].reshape(-1, rank), d[~own].reshape(-1, rank)
            idx[sl], d2[sl], far[sl] = i[:, :k], d[:, :k], d[:, -1]
        return idx, d2, far
    tree = _tree_for(x, k) if leave_out else cKDTree(x) if _in_few_dimensions(x) else None
    return _dense_search(x, query, k, leave_out) if tree is None else _tree_search(tree, query, k, leave_out)


def _kernel(d2, a, b):
    # Independent Gaussian localizations add their variances. The common
    # scale limit is exp(-distance² / radius²). The exponent of a directed
    # neighbor is never below -2, including an isolated point near an atom.
    scale = (a*a + b*b) / 2
    cost = np.divide(d2, scale, out=np.full_like(d2, np.inf), where=scale > 0)
    cost[d2 == 0] = 0.0
    return np.exp(-cost)


@dataclass
class Neighborhood:
    index: np.ndarray
    squared: np.ndarray
    radius: np.ndarray
    directed: sparse.csr_matrix
    tied: np.ndarray
    tie_mass: sparse.csr_matrix | None
    stride: float = 1.0

    def average(self, field):
        """Average over a tract: over the neighbors, as many times as steps between them lead to its edge."""
        whole = int(self.stride)
        for _ in range(whole):
            field = self._mean(field)
        part = self.stride - whole
        return (1 - part) * field + part * self._mean(field) if part else field

    def _mean(self, field):
        """Integrate over the neighbors including every tied one."""
        n, k = self.index.shape
        field, pieces = np.asarray(field, dtype=float), _pieces(n, 2 * k)
        out, one, ends = np.empty(field.shape), np.ones(k * pieces[0].stop), np.arange(0, k * pieces[0].stop + 1, k)

        def part(sl):
            own = self.index[sl]
            out[sl] = sparse.csr_matrix((one[:own.size], own.ravel(), ends[:len(own) + 1]), shape=(len(own), n)) @ field / k

        share(part, pieces)
        if len(self.tied):
            out[self.tied] = self.tie_mass @ field
        return out


@dataclass
class Contacts:
    """The nearest others of every cell, the closest first: those on the mesh and one more. `far` holds the squared distance to the edge of a tract, if a
    tract reaches farther."""

    index: np.ndarray | None
    squared: np.ndarray | None
    far: np.ndarray | None
    packed: object | None = None

    @property
    def width(self):
        return self.packed.width if self.packed is not None else self.index.shape[1]

    def prefix(self, x, count):
        if self.packed is not None:
            return self.packed.prefix(x, count)
        return self.index[:, :count], self.squared[:, :count]

    @classmethod
    def shared(cls, x, *, device):
        """Store only neighbor IDs between uses, when the search supports it."""
        cp = cuda_array(device)
        if cp is not None:
            from ._mesh import Packed

            table = Packed.of(cp, x)
            if table is not None:
                return cls(None, None, table.far, table)
        return cls.of(x, device=device)

    @classmethod
    def of(cls, x, *, device="cpu"):
        n = len(x)
        k, tract = mesh(n), tract_size(n)
        count = min(k + 1, n - 1)
        return cls(*(nearest(x, count, device=device, radius_at=tract) if k < tract else (*nearest(x, count, device=device), None)))


def neighborhood(x, k=None, *, device="cpu", mapped_error=0.0, near=None) -> Neighborhood:
    """A fractional last shell gives exactly k observations before weighting.

    Without k these are the neighbors on the mesh. Then `stride` is the number of steps between them that lead as far as one step to the cells of a whole
    tract: a walk covers ground with the square of its steps. `near` holds the contacts of these cells if they have been found already.
    """
    n, d = x.shape
    far, count = None, min((mesh(n) if k is None else k) + 1, n - 1)
    if k is None and near is None:
        near = Contacts.of(x, device=device)
    if near is not None and near.width >= count:
        idx, d2 = near.prefix(x, count)
        far = near.far if k is None else None
    else:
        idx, d2 = nearest(x, count, device=device)
    k = mesh(n) if k is None else k
    # Projection can map distinct observations to the same point. Before
    # normalizing by a local radius, collapse distances below the combined
    # error of the two coordinates (each a length-max(n,d) reduction).
    err = max(n, d) * EPS * np.sqrt(np.max(squared_norm(x))) + mapped_error
    zero = (2 * err) ** 2
    d2[d2 <= zero] = 0.0
    radius, stride = np.sqrt(d2[:, k - 1]), 1.0
    if far is not None and np.any(radius):
        near = radius > 0
        stride = float(np.exp(np.mean(np.log(far[near] / d2[near, k - 1]))))
    # A squared distance is at most 4 times the largest squared radius.
    # Compare *two* of them, allowing for subtraction, squaring and the
    # dimension-d reduction in the usual floating point gamma bound.
    gamma = (d + 2) * EPS / (1 - (d + 2) * EPS)
    tol = 2 * 4 * np.max(squared_norm(x)) * gamma
    ambiguous = (np.flatnonzero(d2[:, k] - d2[:, k - 1] <= tol)
                 if k < count else np.empty(0, dtype=np.int64))
    idx, d2 = np.ascontiguousarray(idx[:, :k]), np.ascontiguousarray(d2[:, :k])
    wt = np.empty((n, k), dtype=np.float64)
    idx_csr = None
    pre_sorted = False
    if device == "cuda" and n * k > 1_000_000 and cuda_array(device) is None:
        import torch
        sort_on_gpu = len(ambiguous) == 0 and n < (1 << 31)
        if sort_on_gpu:
            idx_csr = np.empty((n, k), dtype=np.int32)
        with torch.no_grad():
            r2_g = torch.as_tensor(radius * radius, dtype=torch.float64, device="cuda")
            for sl in blocks(n, k, item_bytes=32):
                d2_g = torch.as_tensor(d2[sl], dtype=torch.float64, device="cuda")
                ix_g = torch.as_tensor(idx[sl], dtype=torch.long, device="cuda")
                sc_g = 0.5 * (r2_g[sl, None] + r2_g[ix_g])
                cost_g = torch.where(sc_g > 0.0, d2_g / torch.clamp(sc_g, min=1e-300), torch.full_like(d2_g, torch.inf))
                cost_g.masked_fill_(d2_g == 0.0, 0.0)
                w_g = torch.exp(-cost_g)
                if sort_on_gpu:
                    ix_s, ord_s = torch.sort(ix_g.to(torch.int32), dim=1)
                    idx_csr[sl] = ix_s.cpu().numpy()
                    wt[sl] = torch.gather(w_g, 1, ord_s).cpu().numpy()
                    del ix_s, ord_s
                else:
                    wt[sl] = w_g.cpu().numpy()
                del d2_g, ix_g, sc_g, cost_g, w_g
            del r2_g
        pre_sorted = sort_on_gpu
    else:
        for sl in blocks(n, k):
            wt[sl] = _kernel(d2[sl], radius[sl, None], radius[idx[sl]])
    wt[ambiguous] = 0.0
    if idx_csr is None:
        idx_csr = idx.astype(np.int32, copy=True) if n < (1 << 31) else idx.copy()
    indptr = np.arange(0, n * k + 1, k, dtype=np.int64 if n * k >= (1 << 31) else np.int32)
    edges = sparse.csr_matrix((wt.ravel(), idx_csr.ravel(), indptr), shape=(n, n))
    if pre_sorted:
        edges._has_sorted_indices = True
    del wt
    ties = None
    if len(ambiguous):
        ii, jj, data, shell_mass = [], [], [], []
        for row in ambiguous:
            dist = squared_norm(x - x[row])
            dist[dist <= zero] = 0.0
            dist[row] = np.inf
            cut = d2[row, -1]
            interior = dist < cut - tol
            shell = np.abs(dist - cut) <= tol
            fraction = (k - int(interior.sum())) / int(shell.sum())
            selected = np.flatnonzero(interior | shell)
            prob = _kernel(dist[selected], radius[row], radius[selected])
            mass = np.where(shell[selected], fraction, 1.0)
            prob *= mass
            shell_mass.append(mass / k)
            ii.append(np.full(len(selected), row, np.int32))
            jj.append(selected)
            data.append(prob)
        ids = np.concatenate(jj)
        edges += sparse.csr_matrix((np.concatenate(data), (np.concatenate(ii), ids)),
                                   shape=edges.shape)
        starts = np.cumsum([0] + list(map(len, jj)))
        ties = sparse.csr_matrix((np.concatenate(shell_mass), ids, starts),
                                 shape=(len(ambiguous), n))
    if len(ambiguous) or (edges.nnz and not np.all(edges.data)):
        edges.eliminate_zeros()
    if not edges.has_sorted_indices:
        edges.sort_indices()
    return Neighborhood(idx, d2, radius, edges, ambiguous, ties, stride)


def _closest_pair(x, a, b, *, device="cpu"):
    """Exact closest pair of observations between two disjoint components."""
    i = a[int(np.argmin(squared_norm(x[a] - x[b].mean(axis=0))))]
    j = b[0]
    bound = np.inf
    while True:
        j = b[int(np.argmin(squared_norm(x[b] - x[i])))]
        i = a[int(np.argmin(squared_norm(x[a] - x[j])))]
        new = float(squared_norm((x[i] - x[j])[None])[0])
        if not new < bound:
            break
        bound = new
    if bound == 0.0:
        return 0.0, int(i), int(j)
    root = float(np.sqrt(bound))
    along = (x[j] - x[i]) / root
    pa = x[a] @ along
    pb = x[b] @ along
    reach = root * (1.0 + float(np.sqrt(EPS)))
    a_f = a[pa >= pb.min() - reach]
    b_f = b[pb <= pa.max() + reach]
    best = (bound, int(i), int(j))
    if not len(a_f) or not len(b_f):
        return best
    there = x[b_f]
    if device == "cuda" and len(a_f) * len(b_f) * there.itemsize > BLOCK_BYTES:
        # Only a row that is as near to the other side as any, but for rounding, can belong to the closest pair.
        least = nearest(there, 1, x[a_f], device=device)[1][:, 0]
        a_f = a_f[least <= least.min() * (1.0 + float(np.sqrt(EPS)))]

    def closest(sl):
        d = cdist(x[a_f[sl]], there, "sqeuclidean")
        r, c = np.unravel_index(np.argmin(d), d.shape)
        return float(d[r, c]), int(a_f[sl][r]), int(b_f[c])

    return min(best, *share(closest, _pieces(len(a_f), len(b_f))))


def _pairs_within(x, a, b, cap, hint):
    """All pairs between disjoint components a and b with squared distance <= cap."""
    d2_min, i0, j0 = hint
    if d2_min > cap:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    if d2_min > 0.0:
        along = (x[j0] - x[i0]) / float(np.sqrt(d2_min))
        pa = x[a] @ along
        pb = x[b] @ along
        reach = float(np.sqrt(cap)) * (1.0 + float(np.sqrt(EPS)))
        a_f = a[pa >= pb.min() - reach]
        b_f = b[pb <= pa.max() + reach]
    else:
        a_f, b_f = a, b
    if not len(a_f) or not len(b_f):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    ii, jj, vv = [], [], []
    for sl in blocks(len(a_f), len(b_f)):
        d = cdist(x[a_f[sl]], x[b_f], "sqeuclidean")
        r, c = np.nonzero(d <= cap)
        if len(r):
            ii.append(a_f[sl][r])
            jj.append(b_f[c])
            vv.append(d[r, c])
    if not ii:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(vv)


def _interfaces(x, labels, groups, local):
    """All nearest outgoing pairs of each component, including ties.

    A contact i -> j is a candidate for *both* components. A still
    unknown pair must be absent from both lists: its distance must be
    at least the last listed distance at each end. Consequently only
    those rows, on both sides of a cut, need a geometric pair search.
    """
    n = len(x)

    def nominations(cap=None):
        for sl in blocks(n, local.index.shape[1], item_bytes=32):
            other = labels[local.index[sl]] != labels[sl, None]
            row, rank = np.nonzero(other)
            i = row + sl.start
            yield i, local.index[i, rank], local.squared[i, rank]

    best = np.full(groups, np.inf)
    for i, j, dist in nominations():
        np.minimum.at(best, labels[i], dist)
        np.minimum.at(best, labels[j], dist)
    return _complete_interfaces(x, labels, local.squared[:, -1], best, nominations)


def _complete_interfaces(x, labels, kth, best, nominations):
    """Expand the shortlist by every other pair that can set an outgoing radius."""
    groups = len(best)
    n, d = x.shape
    error = 2 * max(n, d) * EPS * np.sqrt(np.max(squared_norm(x)))

    def limit(distance):
        # Each of two distances can move by the error of both endpoints.
        return (np.sqrt(distance) + 2 * error) ** 2

    cap = limit(best)
    source, target, values = [], [], []

    def collect(i, j, dist):
        keep = dist <= cap[labels[i]]
        source.append(i[keep])
        target.append(j[keep])
        values.append(dist[keep])

    for i, j, dist in nominations(cap):
        collect(i, j, dist)
        collect(j, i, dist)

    least = np.full(groups, np.inf)
    np.minimum.at(least, labels, kth)
    first = np.argmin(least)
    opposite = np.full(groups, least[first])
    opposite[first] = np.min(least[np.arange(groups) != first], initial=np.inf)
    # Expand once more for comparison of a listed and a recomputed distance.
    reach = limit(cap)
    need = np.flatnonzero(np.maximum(least, opposite) <= reach)
    if len(need):
        by_radius = np.argsort(kth, kind="stable")
        radii = kth[by_radius]
        for g in need:
            rows = by_radius[:np.searchsorted(radii, reach[g], side="right")]
            inside = labels[rows] == g
            a, b = rows[inside], rows[~inside]
            hint = _closest_pair(x, a, b)
            best[g] = min(best[g], hint[0])
            cap[g] = limit(best[g])
            collect(*_pairs_within(x, a, b, cap[g], hint))
    i, j, dist = map(np.concatenate, (source, target, values))
    keep = dist <= cap[labels[i]]
    i, j, dist = i[keep], j[keep], dist[keep]
    # A pair may be listed at both ends, or also found by the pair search.
    # It contributes exactly once to each component's outgoing mass.
    order = np.lexsort((dist, j, i, labels[i]))
    new = np.ones(len(order), dtype=bool)
    new[1:] = (np.diff(i[order]) != 0) | (np.diff(j[order]) != 0)
    take = order[new]
    return i[take], j[take], dist[take]


def _bridging(pairs, labels, groups, radius):
    a, b, dist = pairs
    length = np.sqrt(dist)
    wt = _kernel(dist, np.maximum(radius[a], length), np.maximum(radius[b], length))
    # One unit of bridge mass per component, divided over the shell.
    wt /= np.bincount(labels[a], minlength=groups)[labels[a]]
    return a, b, wt


def connected(x, matrix, local):
    """Extend bandwidth only enough to make each required bridge reciprocal."""
    graph = matrix.tocsr()
    groups, labels = csgraph.connected_components(graph)
    initial = groups
    while groups > 1:
        pairs = _interfaces(x, labels, groups, local)
        a, b, wt = _bridging(pairs, labels, groups, local.radius)
        # Reciprocal nominations describe one edge, not two bridges.
        edge = sparse.csr_matrix((wt, (a, b)), shape=graph.shape)
        graph = graph + edge.maximum(edge.T)
        previous = groups
        groups, labels = csgraph.connected_components(graph)
        if groups >= previous:
            raise ArithmeticError("Unable to connect the observation geometry")
    return graph, initial


def closed(x, weight, radius, rings):
    """Let walkers go all the way round every ring; `rings` holds the phases of its cells, nan for all others.

    Pieces of the graph are joined where they are nearest to each other. Such links form a tree, which leaves a ring open at its widest gap, and from there on
    its cells would be ordered in one direction. So a place of a ring that no edge leads across gets the link between the closest two cells on its two sides,
    each of which reaches as far as a quarter of the ring.
    """
    first, second, squares = [], [], []
    for phase in rings:
        on = np.flatnonzero(np.isfinite(phase))
        if len(on) < 3:
            continue
        by = on[np.argsort(phase[on], kind="stable")]
        turn, place, m = phase[by] / (2 * np.pi), np.full(len(x), -1), len(by)
        place[by] = np.arange(m)
        steps = np.zeros(m, dtype=np.int64)     # the edges that lead across the place behind a cell are the sum up to it

        def lead(a, b):
            """Edges from the cells a on to the cells b."""
            np.add.at(steps, a, 1)
            np.add.at(steps, b, -1)
            steps[0] += np.count_nonzero(a > b)

        for sl in blocks(m, max(1, weight.nnz // len(x))):
            part = weight[by[sl]]
            a, b = np.repeat(np.arange(m)[sl], np.diff(part.indptr)), place[part.indices]
            on = (b >= 0) & ((turn[b] - turn[a]) % 1.0 < 0.5)       # the shorter way round
            lead(a[on], b[on])
        idx_m = np.arange(m)
        while len(at := np.flatnonzero(np.cumsum(steps) == 0)):
            k0, k1 = int(at[0]), (int(at[0]) + 1) % m
            before, after = (turn[k0] - turn) % 1.0, (turn - turn[k1]) % 1.0
            left_arc = (idx_m == k0) | (((k0 - idx_m) % m <= m // 2) & (before <= 0.25))
            right_arc = (idx_m == k1) | (((idx_m - k1) % m < m - m // 2) & (after <= 0.25) & ~left_arc)
            near = _closest_pair(x, by[left_arc], by[right_arc])
            for held, value in zip((squares, first, second), near):
                held.append(value)
            lead(*place[[[near[1]], [near[2]]]])
    if not first:
        return weight
    a, b, squares = np.array(first), np.array(second), np.array(squares)
    length = np.sqrt(squares)
    link = sparse.csr_matrix((_kernel(squares, np.maximum(radius[a], length), np.maximum(radius[b], length)), (a, b)), shape=weight.shape)
    return weight.maximum(link.maximum(link.T)).tocsr()


def scale_csr_rows_inplace(data: np.ndarray, indptr: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR row i in data by scale[i] in bounded chunks (zero O(nnz) temp)."""
    n = len(scale)
    step = 4096
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        p0, p1 = int(indptr[i0]), int(indptr[i1])
        if p1 > p0:
            counts = np.diff(indptr[i0 : i1 + 1])
            data[p0:p1] *= np.repeat(scale[i0:i1], counts)


def scale_csr_cols_inplace(data: np.ndarray, indices: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR entry by scale[col] in bounded chunks (zero O(nnz) temp)."""
    nnz = len(data)
    step = 1 << 20
    for p0 in range(0, nnz, step):
        p1 = min(nnz, p0 + step)
        data[p0:p1] *= scale[indices[p0:p1]]


def normalized(w, *, inplace: bool = False):
    degree = np.asarray(w.sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Zero degree in transfer operator")
    inv_sqrt = 1.0 / np.sqrt(degree)
    if inplace and sparse.isspmatrix_csr(w):
        h = w
        if h.nnz:
            h.data = h.data.astype(np.float64, copy=False)
    else:
        src = w if sparse.isspmatrix_csr(w) else w.tocsr()
        h = sparse.csr_matrix(
            (src.data.astype(np.float64, copy=True), src.indices, src.indptr),
            shape=src.shape,
            copy=False,
        )
    if h.nnz:
        scale_csr_cols_inplace(h.data, h.indices, inv_sqrt)
        scale_csr_rows_inplace(h.data, h.indptr, inv_sqrt)
    return h, degree


def reversible(local):
    w = (local.directed + local.directed.T).tocsr()
    if w.nnz:
        w.data *= 0.5
    return w


@dataclass
class Transfer:
    weight: sparse.csr_matrix
    p: sparse.csr_matrix
    symmetric: sparse.csr_matrix
    degree: np.ndarray
    components: int
    stride: float = 1.0

    def saved_transition(self):
        return self.p.tocsr()

    def for_modes(self, device):
        return self.symmetric

    def for_flow(self):
        return self

    @property
    def life(self):
        """Steps that a walker lives."""
        return self.stride * lifetime(len(self.degree))


def transport(x, local, *, consume_directed: bool = False, rings=()) -> Transfer:
    """Mutual affinity and the symmetric Fokker-Planck density correction."""
    mutual = local.directed.minimum(local.directed.T)
    if consume_directed:
        local.directed = None
    w, components = connected(x, mutual, local)
    del mutual
    return _transfer(closed(x, w, local.radius, rings), components, local.stride)


def _transfer(w, components, stride):
    w, _ = normalized(w, inplace=True)
    h, degree = normalized(w)
    p = _transition(w, degree)
    return Transfer(w, p, h, degree, components, stride)


def _transition(w, degree):
    p = sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if p.nnz:
        scale_csr_rows_inplace(p.data, p.indptr, 1.0 / degree)
    return p


class StagedTransfer(Transfer):
    """An owned connected graph. Retain one host matrix until flow.

    The density-corrected affinity suffices for all three products. A
    fallback that needs a host transition or symmetric operator can
    materialize it on demand. Once the last affinity consumer finishes,
    reuse its storage for the transition saved with the fitted model.
    """

    def __init__(self, weight, components, stride):
        self.weight, _ = normalized(weight, inplace=True)
        self.degree = np.asarray(self.weight.sum(axis=1)).ravel()
        if np.any(self.degree <= 0):
            raise ValueError("Zero degree in transfer operator")
        self.components = components
        self.stride = stride

    @cached_property
    def symmetric(self):
        return normalized(self.weight)[0]

    @cached_property
    def p(self):
        return _transition(self.weight, self.degree)

    def for_modes(self, device):
        from ._cosine import _workspace
        from .device import Connected, cuda_array, device_product

        cp, w = cuda_array(device), self.weight
        if cp is not None and device_product(w.data.nbytes + w.indices.nbytes):
            try:
                with _workspace(cp):
                    return Connected(cp, w, self.degree)
            except cp.cuda.memory.OutOfMemoryError:
                pass
        return self.symmetric

    def for_flow(self):
        """Consume the last affinity, reusing it as a Markov matrix."""
        if "p" not in self.__dict__:
            w = self.weight
            scale_csr_rows_inplace(w.data, w.indptr, 1.0 / self.degree)
            self.p = w
        self.weight = None
        return Transfer(None, self.p, None, self.degree, self.components, self.stride)


def edge_blocks(w, width):
    """Contiguous row ranges, bounded by an edge block or one long row."""
    from .geometry import rows_per_block

    count, ptr = rows_per_block(width), w.indptr
    lo = 0
    while lo < w.shape[0]:
        cap = int(ptr[lo]) + count
        hi = max(lo + 1, int(np.searchsorted(ptr, cap, side="right")) - 1)
        yield slice(lo, hi), slice(ptr[lo], ptr[hi])
        lo = hi
