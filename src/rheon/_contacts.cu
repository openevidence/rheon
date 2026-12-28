// Exact order statistics of squared Euclidean distance. Integer tensor
// products are used only to exclude pairs; every returned value is a
// direct sum in feature order with round-to-nearest binary64 operations.
// Lanes own all columns in a 16 x 8 signed-byte matrix product.
__device__ __forceinline__ int4 madd(int4 c, int4 a, int2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return c;
}
__device__ __forceinline__ int4 scale(int4 c) {
    return make_int4(c.x * 128, c.y * 128, c.z * 128, c.w * 128);
}
__device__ __forceinline__ int2 word(const int *a, int n, int r, int lane) {
    return make_int2(a[(r * 4) + lane], a[(r * 4) + lane + n * 4]);
}
__device__ __forceinline__ void combine(unsigned &a, unsigned &b, unsigned x, unsigned y) {
    unsigned p = min(x, y), q = max(x, y);
    b = min(min(q, b), max(a, p));
    a = min(a, p);
}
__device__ __forceinline__ unsigned key(int v, int id) {
    return ((unsigned)(v & ~31) << 1) | id;
}

// Scale to at most 127*128 before rounding. For each signed integer q,
// q = 128*h + l with |h| <= 127 and -64 <= l <= 63. The memory order
// spreads successive reference indices across tiles; it is a bijection.
// Padding is the zero vector with a separate norm outside the valid range.
extern "C" __global__ void encode(const double *X, const double *origin, int *Y, int *S,
                                  short *qT, int n, int nx, int d, double factor) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n)
        return;
    int u = 0, j0 = (i % TILE) * (n / TILE) + i / TILE;
#pragma unroll
    for (int t = 0; t < COL; t++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned a = 0, b = 0;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                int v = t * 32 + j * 4 + l;
                int q = v < d && j0 < nx
                            ? __double2int_rn((X[j0 * d + v] - origin[v]) * factor)
                            : 0;
                if (v < d)
                    qT[v * n + i] = (short)q;
                u += q * q;
                int h = ((q + 64) >> 7), l1 = q - h * 128;
                a |= (h & 255u) << (l * 8);
                b |= (l1 & 255u) << (l * 8);
            }
            int addr = n * 4 * (2 * t + j / 4) + 4 * i + j % 4;
            Y[addr] = a;
            Y[addr + 8 * COL * n] = b;
        }
    }
    S[i] = j0 < nx ? u : 1 << 30;
}

// Compute four exact byte products per coordinate, including both cross
// terms. The two smallest packed values in each tile of 64 suffice. The key
// keeps the squared distance rounded down by at most 31 and the six-bit
// address in the tile. A second record above the bound excludes the rest.
extern "C" __global__ void tile_records(const int *__restrict__ A, const int *__restrict__ B,
                                        const int *__restrict__ DA,
                                        const int *__restrict__ DB, uint2 *__restrict__ out,
                                        const int *__restrict__ bound,
                                        unsigned long long *__restrict__ mask,
                                        int n, int m, int from, int rows, int groups) {
    int tile = blockIdx.y + blockIdx.z * gridDim.y;
    if (tile >= groups) return;
    int lane = threadIdx.x % 32, r = lane / 4, v = lane % 4;
    int i0 = blockIdx.x * 16 * NW + threadIdx.x / 32 * 16 + r;
    int i = i0 + from, j = tile * TILE + r;
    int4 a[COL], a1[COL];
#pragma unroll
    for (int t = 0; t < COL; t++) {
        int2 y = word(A + 8 * n * t, n, i, v), z = word(A + 8 * n * t, n, i + 8, v);
        a[t] = make_int4(y.x, z.x, y.y, z.y);
        {
            y = word(A + 8 * n * (t + COL), n, i, v);
            z = word(A + 8 * n * (t + COL), n, i + 8, v);
            a1[t] = make_int4(y.x, z.x, y.y, z.y);
        }
    }
    int d0 = DA[i] & ((1 << 30) - 1), d1 = DA[i + 8] & ((1 << 30) - 1);
    unsigned p0 = ~0u, p1 = ~0u, q0 = ~0u, q1 = ~0u;
    unsigned long long m0 = 0, m1 = 0;
#pragma unroll
    for (int b = 0; b < TILE; b += 8) {
        int4 c = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int t = 0; t < COL; t++)
            c = madd(c, a[t], word(B + 8 * m * t, m, j + b, v));
        {
            c = scale(c);
#pragma unroll
            for (int t = 0; t < COL; t++) {
                c = madd(c, a1[t], word(B + 8 * m * t, m, j + b, v));
                c = madd(c, a[t], word(B + 8 * m * (t + COL), m, j + b, v));
            }
            c = scale(c);
#pragma unroll
            for (int t = 0; t < COL; t++)
                c = madd(c, a1[t], word(B + 8 * m * (t + COL), m, j + b, v));
        }
        int at = j - r + b + 2 * v;
        int dx = DB[at], dy = DB[at + 1];
        int addr = b + 2 * v;
        int w = dx + d0 - 2 * c.x, x = dy + d0 - 2 * c.y;
        int y = dx + d1 - 2 * c.z, z = dy + d1 - 2 * c.w;
        combine(p0, q0, key(w, addr), key(x, addr + 1));
        combine(p1, q1, key(y, addr), key(z, addr + 1));
        // The same product screens the opposite direction. A bit set
        // here always receives a direct squared-distance check later.
        if constexpr (REVERSE) {
            int a = bound[at], b1 = bound[at + 1];
            m0 |= (unsigned long long)((w <= a) | ((x <= b1) << 1)) << addr;
            m1 |= (unsigned long long)((y <= a) | ((z <= b1) << 1)) << addr;
        }
    }
#pragma unroll
    for (int dist = 2; dist; dist /= 2) {
        combine(p0, q0, __shfl_xor_sync(0xffffffff, p0, dist),
                __shfl_xor_sync(0xffffffff, q0, dist));
        combine(p1, q1, __shfl_xor_sync(0xffffffff, p1, dist),
                __shfl_xor_sync(0xffffffff, q1, dist));
        if constexpr (REVERSE) {
            m0 |= __shfl_xor_sync(0xffffffff, m0, dist);
            m1 |= __shfl_xor_sync(0xffffffff, m1, dist);
        }
    }
    if (!v) {
        if (i0 < rows) {
            out[i0 * groups + tile] = make_uint2(p0, q0);
            if constexpr (REVERSE) mask[i0 * groups + tile] = m0;
        }
        if (i0 + 8 < rows) {
            out[(i0 + 8) * groups + tile] = make_uint2(p1, q1);
            if constexpr (REVERSE) mask[(i0 + 8) * groups + tile] = m1;
        }
    }
}

#define LIM (1 << 30)

// Integer-exponent histogram, 128 bins per octave. Add 128 before finding
// the exponent; all small distances then have unit bin width in packed
// units. Bounds below include the complete interval, not its midpoint.
__device__ __forceinline__ int bucket(int sq) {
    unsigned a = (unsigned)(sq >> 5) + 128;
    int e = 24 - __clz(a);
    return e * 128 + (a >> e) - 128;
}
__device__ __forceinline__ int upper_bound(int rank, int slack) {
    int hi = ((((rank % 128) + 129) << (rank / 128)) - 128) * 32 - 1;
    int p = (int)ceil(sqrt((double)hi)) + slack;
    return min(LIM, p * p);
}
__device__ __forceinline__ int lower_bound(int rank, int slack) {
    int lo = ((((rank % 128) + 128) << (rank / 128)) - 128) * 32;
    int p = max(0, (int)floor(sqrt((double)lo)) - slack);
    return p * p;
}
__device__ __forceinline__ void emit(unsigned mask, int &take, int t, int2 *list, int q,
                                     int j, int cap) {
    int lane = t % 32;
    int base = 0;
    if (!lane)
        base = atomicAdd(&take, __popc(mask));
    base = __shfl_sync(0xffffffff, base, 0);
    int at = base + __popc(mask & ((1u << lane) - 1u));
    if ((mask >> lane) & 1u && at < cap)
        list[at] = make_int2(q, j);
}
// A rank among any subset is an upper bound on that rank among all items.
// Reserve a position for self, even if many equal records have displaced it.
// E bounds each length error; 2E covers both the bound and a putative match.
// A count larger than the output width causes an exact re-run on a taller
// workspace. No truncated candidate list is ever passed to select_pairs.
extern "C" __global__ __launch_bounds__(THREADS) void candidates(const short *Q, const short *B, const uint2 *U,
                                      int2 *list, int *counts, int n, int nq, int m, int nx,
                                      int start, int g, int d, int s, int E, int cap,
                                      int self) {
    int t = threadIdx.x, lane = t % 32, r = blockIdx.x, iq = start + r,
        i = (iq % TILE) * (n / TILE) + iq / TILE;
    if (i >= nq) {
        if (!t)
            counts[r] = 0;
        return;
    }
    __shared__ int hist[NBIN], warp[32], rank[2], count;
    __shared__ short q0[32 * COL];
    list += r * cap;
    for (int b = t; b < NBIN; b += THREADS)
        hist[b] = 0;
    for (int z = t; z < d; z += THREADS)
        q0[z] = Q[z * n + iq];
    if (!t) {
        count = 0;
        rank[0] = rank[1] = 0;
    }
    __syncthreads();
    U += r * g;
    for (int b = t; b < g; b += THREADS) {
        uint2 u = U[b];
        atomicAdd(hist + bucket((u.x >> 6) * 32), 1);
        if ((u.y >> 31) == 0)
            atomicAdd(hist + bucket((u.y >> 6) * 32), 1);
    }
    rank_bins(hist, warp, s + self, s + self, rank);
    int clip = 2 * g < s + self ? LIM : upper_bound(rank[1], 2 * E);
    for (int from = t - lane; from < g; from += THREADS) {
        int b = from + lane;
        uint2 u = b < g ? U[b] : make_uint2(~0u, ~0u);
        int p = (u.x >> 6) * 32, w = (u.y >> 6) * 32;
        int j0 = (u.x & 63u) * g + b;
        unsigned mask =
            __ballot_sync(0xffffffff, p <= clip && w > clip && (!self || j0 != i) && j0 < nx);
        if (mask)
            emit(mask, count, t, list, p, j0, cap);
        mask = __ballot_sync(0xffffffff, b < g && w <= clip);
        while (mask) {
            int h = __ffs(mask) - 1;
            mask &= mask - 1;
            int a = from + h;
#pragma unroll
            for (int v = 0; v < TILE; v += 32) {
                int x = a * TILE + v + lane, j = (v + lane) * g + a, dist = 0;
#pragma unroll 4
                for (int z = 0; z < d; ++z) {
                    int y = (int)q0[z] - (int)B[z * m + x];
                    dist += y * y;
                }
                int y = dist & ~31;
                unsigned ok =
                    __ballot_sync(0xffffffff, (!self || j != i) && j < nx && y <= clip);
                if (ok)
                    emit(ok, count, t, list, y, j, cap);
            }
        }
    }
    __syncthreads();
    if (!t)
        counts[r] = count;
}

// Keep every possible neighbor and every pair that could occupy rank s.
// Each omitted pair strictly before rank s lowers the rank in this union
// by one. Merge all qualifying pairs through a two-batch circular buffer.
// Each page returns the next THREADS pairs after a strict (distance,id)
// lower bound. The bound advances to the last output on that page. A
// large distant rank therefore never requires a large thread block.
extern "C" __global__ __launch_bounds__(THREADS) void select_pairs(const double *Y, const double *X, const int2 *list,
                                        const int *counts, int *J, double *D, double *R,
                                        int4 *L, int nq, int start, int groups, int d, int k,
                                        int s, int E, int cap, int stream) {
    int t = threadIdx.x, r = blockIdx.x, iq = start + r, i = (iq % TILE) * groups + iq / TILE;
    if (i >= nq)
        return;
    int count = counts[r];
    list += r * cap;
    if (count > cap || count < s) {
        // A streamed reduction may read this slab before the final
        // consistency check raises. Its addresses must remain valid.
        if (stream)
            for (int j = t; j < k; j += THREADS) J[k * r + j] = 0;
        if (!t)
            L[i] = make_int4(count, 0, 0, 0);
        return;
    }
    __shared__ int hist[NBIN], warp[32], rank[2], skip, kept, ids[THREADS],
        stage[2 * THREADS];
    __shared__ double scratch[THREADS];
    for (int q = t; q < NBIN; q += THREADS)
        hist[q] = 0;
    if (!t) {
        rank[0] = rank[1] = 0;
    }
    __syncthreads();
    for (int j = t; j < count; j += THREADS)
        atomicAdd(hist + bucket(list[j].x), 1);
    rank_bins(hist, warp, k, s, rank);
    int last = upper_bound(rank[0], 2 * E), lo = lower_bound(rank[1], 2 * E),
        hi = upper_bound(rank[1], 2 * E);
    double previous = -1.;
    int previous_id = -1;
    for (int first = 0; ; first += THREADS) {
        if (!t) skip = kept = 0;
        __syncthreads();
        int fallen = 0, done = 0, hold = 2147483647;
        double best = INF64;
        for (int b = 0; b < count; b += THREADS) {
            if (b + t < count) {
                int2 el = list[b + t];
                if (el.x <= last || (el.x + 31 >= lo && el.x <= hi)) {
                    int a = atomicAdd(&kept, 1);
                    stage[a % (2 * THREADS)] = el.y;
                } else if (el.x + 31 < lo)
                    fallen++;
            }
            __syncthreads();
            int pending = kept - done;
            while (pending >= THREADS || (b + THREADS >= count && pending > 0)) {
                int j = t < pending ? stage[(done + t) % (2 * THREADS)] : 2147483647;
                double z = INF64;
                if (t < pending) {
                    z = 0.;
#pragma unroll 4
                    for (int c = 0; c < d; c++) {
                        double p = __dsub_rn(Y[i * d + c], X[j * d + c]);
                        z = __dadd_rn(z, __dmul_rn(p, p));
                    }
                }
                if (z < previous || (z == previous && j <= previous_id)) {
                    z = INF64;
                    j = 2147483647;
                }
                sort_pairs(z, j, t, scratch, ids, done != 0);
                if (!done) {
                    best = z;
                    hold = j;
                } else {
                    if (z < best || (z == best && j < hold)) {
                        best = z;
                        hold = j;
                    }
                    merge_pairs(best, hold, t, scratch, ids);
                }
                done += THREADS;
                pending -= THREADS;
            }
            __syncthreads();
        }
        if (fallen)
            atomicAdd(&skip, fallen);
        __syncthreads();
        int pos = s - skip;
        if (!t && !first)
            L[i] = make_int4(count, kept, pos, done / THREADS);
        if (first + t == pos - 1)
            R[i] = best;
        if (first + t < k) {
            int row = stream ? r : i;
            D[k * row + first + t] = best;
            J[k * row + first + t] = stream && hold == 2147483647 ? 0 : hold;
        }
        if (pos <= first + THREADS) return;
        // There is at least one more complete or partial page. Reuse
        // the shared sort storage only after the final comparison.
        __syncthreads();
        if (t == THREADS-1) {
            scratch[0] = best;
            ids[0] = hold;
        }
        __syncthreads();
        previous = scratch[0];
        previous_id = ids[0];
        __syncthreads();
    }
}

// Union the eligible nominations without storing the adjacency. Link only
// a root, always to a smaller label. On a concurrent or previous join,
// follow the old parent: the larger endpoint decreases on every retry.
extern "C" __global__ void join(const int *near, const unsigned char *eligible,
                               int *parent, int n, int k, int offset, int groups,
                               int length, const int *order) {
    int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge >= length) return;
    int row = offset + edge / k;
    int a = order ? order[row] : (row % TILE) * groups + row / TILE;
    if (a >= n || !eligible[a]) return;
    int b = near[edge];
    while (a != b) {
        int root = max(a, b), other = min(a, b);
        int previous = atomicCAS(parent + root, root, other);
        if (previous == root) return;
        a = previous;
        b = other;
    }
}
