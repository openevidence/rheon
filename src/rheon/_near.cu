// Nearest neighbors among cells that lie in the order of a balanced tree.
//
// Single precision finds a few cells among which the neighbors must be, and
// a direct sum of squares in double precision orders these. Cells y are kept
// as the rounded (x - center) * factor. For the true distance r of two cells,
// in these units, and its value z = r'^2 in single precision
//     r' (1 - GAMMA) - eta <= r <= r' (1 + GAMMA) + eta .
// GAMMA covers the d differences, squares and sums, eta the rounding of both
// cells. A box around every tile of cells is made of the rounded cells. The
// terms of its sum are rounded in the same way and added in the same order.
// All of this is monotone: no cell has a smaller value than its box, to the
// last bit. So nothing has to be allowed for between boxes and cells.
#define NONE 2147483647
#define INF32 __int_as_float(0x7f800000)
#define UP 1.000001f  // more than a few roundings

template <typename T> __device__ __forceinline__ T sum_square(T z, T a) { return z + a * a; }

// Cell j is number j % TILE of its tile, and there the coordinates of all cells along one axis follow each other.
__device__ __forceinline__ const float *cell(const float *y, int j, int d) { return y + (size_t)(j / TILE) * d * TILE + j % TILE; }

__device__ __forceinline__ float cell_sq(const float *y, const float *q, int j, int d) {
    const float *a = cell(y, j, d);
    float z = 0.f;
#pragma unroll 4
    for (int c = 0; c < d; ++c) z = sum_square(z, q[c] - a[c * TILE]);
    return z;
}
__device__ __forceinline__ double exact_sq(const double *x, const double *q, int id, int d) {
    double z = 0.;
#pragma unroll 4
    for (int c = 0; c < d; ++c) z = sum_square(z, q[c] - x[(size_t)id * d + c]);
    return z;
}
// The nearest corner of a box. Stop as soon as it is out of reach.
__device__ __forceinline__ float box_sq(const float *lo, const float *hi, const float *q, int b, int g, int d,
                                        float reach) {
    float z = 0.f;
    for (int c = 0; c < d && z <= reach; ++c)
        z = sum_square(z, fmaxf(0.f, fmaxf(lo[c * g + b] - q[c], q[c] - hi[c * g + b])));
    return z;
}

// If as many cells as wanted have at most the value z, no other can be
// among the nearest unless its value is at most this.
__device__ __forceinline__ float beyond(float z, float eta) {
    float r = sqrtf(z) * (1.f + 2.f * GAMMA) + 2.f * eta;
    return r * r * UP;
}
// And one with no more than this is nearer than any with at least z.
__device__ __forceinline__ float inside(float z, float eta) {
    float r = sqrtf(z) * (1.f - 2.f * GAMMA) - 2.f * eta;
    return r > 0.f ? r * r / UP : -1.f;
}

// Boxes around tiles of consecutive cells.
template <typename T>
__device__ __forceinline__ void around(const T *x, const int *order, T *lo, T *hi, int n, int d, int g) {
    int b = blockIdx.x, c = blockIdx.y * 4 + threadIdx.x / 32, t = threadIdx.x % 32;        // one warp for an axis
    if (b >= g || c >= d) return;
    T l = T(INF64), h = -T(INF64);
    for (int j = b * TILE + t; j < min(n, (b + 1) * TILE); j += 32) {
        T v = x[(size_t)(order ? order[j] : j) * d + c];
        l = fmin(l, v);
        h = fmax(h, v);
    }
#pragma unroll
    for (int s = 16; s; s /= 2) {
        l = fmin(l, __shfl_xor_sync(0xffffffff, l, s));
        h = fmax(h, __shfl_xor_sync(0xffffffff, h, s));
    }
    if (!t) {
        lo[c * g + b] = l;
        hi[c * g + b] = h;
    }
}
extern "C" __global__ void extent(const double *x, double *lo, double *hi, int n, int d, int g) {
    around<double>(x, nullptr, lo, hi, n, d, g);
}
extern "C" __global__ void boxes(const float *y, const int *order, float *lo, float *hi, int n, int d, int g) {
    around(y, order, lo, hi, n, d, g);
}
// Boxes around consecutive boxes.
extern "C" __global__ void enclose(const float *lo, const float *hi, float *Lo, float *Hi, int g, int d, int G) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G * d) return;
    int c = i / G, S = i % G;
    float l = INF32, h = -INF32;
    for (int b = S * WIDE; b < min(g, (S + 1) * WIDE); ++b) {
        l = fminf(l, lo[c * g + b]);
        h = fmaxf(h, hi[c * g + b]);
    }
    Lo[i] = l;
    Hi[i] = h;
}

// The axes along which cells differ most come first.
extern "C" __global__ void shorten(const double *x, const double *center, const int *axis, float *y, double factor, int n, int d) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < n)
        for (int c = 0; c < d; ++c) y[(size_t)i * d + c] = (x[(size_t)i * d + axis[c]] - center[axis[c]]) * factor;
}
// The part of the tree a cell is in, followed by its place on the widest axis of that part.
extern "C" __global__ void keys(const float *y, const int *order, const int *part, const int *axis,
                                unsigned long long *key, int n, int d) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= n) return;
    unsigned v = __float_as_uint(y[(size_t)order[i] * d + axis[i / TILE]]);
    key[i] = (unsigned long long)part[i / TILE] << 32 | (v >> 31 ? ~v : v | 1u << 31);
}
extern "C" __global__ void follow(const long long *step, const int *order, int *next, int n) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < n) next[i] = order[step[i]];
}
// The last tile is filled up with cells that are infinitely far away.
extern "C" __global__ void arrange(const float *y, const int *order, float *a, int n, int d) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= (n + TILE - 1) / TILE * TILE) return;
    float *to = a + (size_t)(i / TILE) * d * TILE + i % TILE;
    for (int c = 0; c < d; ++c) to[c * TILE] = i < n ? y[(size_t)order[i] * d + c] : INF32;
}

// All cells of a tile look for their neighbors together. A warp compares GROUP of them with half a tile at a time.
// Each cell first finds a distance that is far enough, by those that come before and after it in the order; then, by a
// histogram, between which values its last neighbors lie; and then lists the cells that may be as near.
//
// The sums are rounded once a term here, for a box as for a cell. So again no cell has a smaller value than its box.
__device__ __forceinline__ float add_square(float z, float a) { return fmaf(a, a, z); }

// How near any cell of box b can be to any cell of another box. Stop as soon as it is out of reach.
__device__ __forceinline__ float apart(const float *lo, const float *hi, int b, int g, const float *low, const float *high,
                                       int d, float reach) {
    float z = 0.f;
    for (int c = 0; c < d && z <= reach; ++c)
        z = add_square(z, fmaxf(0.f, fmaxf(lo[c * g + b] - high[c], low[c] - hi[c * g + b])));
    return z;
}

// The distances of GROUP cells from those of the lanes of a warp. No more axes are added once all are out of reach.
template <typename Use>
__device__ __forceinline__ void compare(const float *cells, const float4 *q, int d, int lane, const float *bound, Use use) {
    float z[GROUP];
#pragma unroll
    for (int j = 0; j < GROUP; ++j) z[j] = 0.f;
    for (int c = 0; c < d;) {
#pragma unroll 2
        for (int stop = min(d, c + SOME); c < stop; ++c) {
            float v = cells[c * TILE + lane];
#pragma unroll
            for (int m = 0; m < GROUP / 4; ++m) {
                float4 a = q[c * (TILE / 4) + m];
                z[4 * m] = add_square(z[4 * m], a.x - v);
                z[4 * m + 1] = add_square(z[4 * m + 1], a.y - v);
                z[4 * m + 2] = add_square(z[4 * m + 2], a.z - v);
                z[4 * m + 3] = add_square(z[4 * m + 3], a.w - v);
            }
        }
        if (bound && c < d) {
            bool near = false;
#pragma unroll
            for (int j = 0; j < GROUP; ++j) near |= z[j] <= bound[j];
            if (!__any_sync(0xffffffff, near)) return;
        }
    }
#pragma unroll
    for (int j = 0; j < GROUP; ++j) use(j, z[j]);
}

// Counts of 16 bits, two to a word, in BINS bins for every cell of a tile.
__device__ __forceinline__ void add_one(unsigned *hist, int i, int m) {
    atomicAdd(hist + i * (BINS / 2) + m / 2, 1u << (16 * (m & 1)));
}
// The bins of number a and number b (from one), or -1 if there are not so many. Four lanes share the bins of a cell.
__device__ __forceinline__ void bins_of(const unsigned *hist, int (*part)[4], int a, int b, int *first, int *last) {
    constexpr int words = BINS / 8;
    int i = threadIdx.x / 4, j = threadIdx.x % 4, sum = 0;
    const unsigned *h = hist + i * (BINS / 2) + j * words;
    if (!j) first[i] = last[i] = -1;
    for (int w = 0; w < words; ++w) sum += (h[w] & 65535) + (h[w] >> 16);
    part[i][j] = sum;
    __syncthreads();
    int below = 0;
    for (int m = 0; m < j; ++m) below += part[i][m];
    for (int m = 0; m < 2 * words; ++m) {
        int c = m & 1 ? h[m / 2] >> 16 : h[m / 2] & 65535;
        if (a > below && a <= below + c) first[i] = 2 * words * j + m;
        if (b > below && b <= below + c) last[i] = 2 * words * j + m;
        below += c;
    }
    __syncthreads();
}
// As many bins for every power of two from 2^-54 to 2^10, whatever the unit: four if there are 256, and two if there are 128.
constexpr int SHIFT = BINS < 256 ? 22 : 21, COARSE = (127 - 54) << (23 - SHIFT);
__device__ __forceinline__ int coarse(float z) { return min(BINS - 1, max(0, (__float_as_int(z) >> SHIFT) - COARSE)); }
__device__ __forceinline__ float coarse_end(int m) { return __int_as_float((m + 1 + COARSE) << SHIFT); }

extern "C" __global__ __launch_bounds__(THREADS) void gather(
    const float *y, const float *lo, const float *hi, const float *Lo, const float *Hi, int d, int g, int G, int k, int s,
    float eta, int offset, int rows, int *list, int *found, int *omitted) {
    __shared__ float4 q[DIM * TILE / 4];
    __shared__ float low[TILE / GROUP + 1][DIM], high[TILE / GROUP + 1][DIM];  // boxes around every GROUP and around all
    __shared__ float bound[TILE], unit[TILE], sure[TILE], first[TILE], most[TILE / GROUP + 1];
    __shared__ unsigned hist[TILE * BINS / 2];
    __shared__ int part[TILE][4], ka[TILE], sa[TILE], total[TILE], left[TILE], sets[THREADS], near[THREADS], take, fill;
    constexpr int ALL = TILE / GROUP;
    int t = threadIdx.x, lane = t % 32, own = offset / TILE + blockIdx.x, group = t / 64, half = t / 32 % 2 * 32;
    const float4 *mine = q + group * (GROUP / 4);
    float *place = reinterpret_cast<float *>(q);
    for (int h = t; h < d * TILE; h += THREADS) place[h] = y[(size_t)own * d * TILE + h];
    for (int h = t; h < TILE * BINS / 2; h += THREADS) hist[h] = 0;
    if (t < TILE) total[t] = left[t] = 0;
    __syncthreads();
    for (int h = t; h < d * ALL; h += THREADS) {
        int c = h / ALL, m = h % ALL;
        float l = INF32, u = -INF32;
        for (int j = m * GROUP; j < (m + 1) * GROUP; ++j) {
            float v = place[c * TILE + j];
            if (v < INF32) {
                l = fminf(l, v);
                u = fmaxf(u, v);
            }
        }
        low[m][c] = l;
        high[m][c] = u;
    }
    __syncthreads();
    if (t < d) {
        low[ALL][t] = low[0][t];
        high[ALL][t] = high[0][t];
        for (int m = 1; m < ALL; ++m) {
            low[ALL][t] = fminf(low[ALL][t], low[m][t]);
            high[ALL][t] = fmaxf(high[ALL][t], high[m][t]);
        }
    }
    int wide = min(g, 2 * s / TILE + 3), begin = max(0, min(g - wide, own - wide / 2));
    for (int b = begin; b < begin + wide; ++b)
        compare(y + (size_t)b * d * TILE + half, mine, d, lane, nullptr, [&](int j, float z) {
            if (z < INF32) add_one(hist, group * GROUP + j, coarse(z));
        });
    __syncthreads();
    bins_of(hist, part, s + 1, s + 1, ka, sa);  // the cell itself is counted as well
    for (int round = 0; round < 2; ++round) {
        if (t < TILE) {
            if (sa[t] < 0 || ka[t] < 0 || total[t] > 65535) {
                bound[t] = sure[t] = first[t] = -1.f;
                left[t] = -1;
            } else if (!round) {
                bound[t] = coarse_end(sa[t]);
                unit[t] = BINS / bound[t];
            } else {
                // Of the cells between the first k and number s it is enough to know how many there are.
                float reach = bound[t];
                first[t] = beyond(fminf(reach, (ka[t] + 1) / unit[t] * UP), eta);
                sure[t] = inside(sa[t] / unit[t] / UP, eta);
                bound[t] = beyond(fminf(reach, (sa[t] + 1) / unit[t] * UP), eta);
            }
            total[t] = 0;
        }
        for (int h = t; h < TILE * BINS / 2; h += THREADS) hist[h] = 0;
        __syncthreads();
        if (t < ALL) {
            float z = -1.f;
            for (int j = t * GROUP; j < (t + 1) * GROUP; ++j) z = fmaxf(z, bound[j]);
            most[t] = z;
        }
        __syncthreads();
        if (!t) {
            float z = most[0];
            for (int m = 1; m < ALL; ++m) z = fmaxf(z, most[m]);
            most[ALL] = z;
        }
        for (int from = 0; from < G; from += THREADS) {
            __syncthreads();
            if (!t) take = 0;
            __syncthreads();
            int S = from + t;
            if (S < G && apart(Lo, Hi, S, G, low[ALL], high[ALL], d, most[ALL]) <= most[ALL]) sets[atomicAdd(&take, 1)] = S;
            __syncthreads();
            int tiles = take * WIDE;
            for (int u = t; u - t < tiles; u += THREADS) {
                __syncthreads();
                if (!t) fill = 0;
                __syncthreads();
                int m = u < tiles ? sets[u / WIDE] * WIDE + u % WIDE : g;
                if (m < g && apart(lo, hi, m, g, low[ALL], high[ALL], d, most[ALL]) <= most[ALL]) near[atomicAdd(&fill, 1)] = m;
                __syncthreads();
                for (int v = 0; v < fill; v += 32) {
                    bool hit = v + lane < fill
                               && apart(lo, hi, near[v + lane], g, low[group], high[group], d, most[group]) <= most[group];
                    for (unsigned todo = __ballot_sync(0xffffffff, hit); todo; todo &= todo - 1) {
                        int b = near[v + __ffs(todo) - 1], p = b * TILE + half + lane;
                        compare(y + (size_t)b * d * TILE + half, mine, d, lane, bound + group * GROUP, [&](int j, float z) {
                            int i = group * GROUP + j;
                            bool in = z <= bound[i];
                            unsigned some = __ballot_sync(0xffffffff, in);
                            if (!some) return;
                            if (!round) {
                                if (!lane) atomicAdd(total + i, __popc(some));
                                if (in) add_one(hist, i, min(BINS - 1, int(z * unit[i])));
                                return;
                            }
                            in = in && p != own * TILE + i;
                            bool out = in && z > first[i] && z <= sure[i];
                            unsigned skip = __ballot_sync(0xffffffff, out);
                            if (skip && !lane) atomicAdd(left + i, __popc(skip));
                            if (in && !out) {
                                int at = atomicAdd(total + i, 1);
                                if (at < LIST) list[(size_t)(blockIdx.x * TILE + i) * LIST + at] = p;
                            }
                        });
                    }
                }
            }
        }
        __syncthreads();
        if (!round) bins_of(hist, part, k + 1, s + 1, ka, sa);
    }
    int r = blockIdx.x * TILE + t;
    if (t < TILE && r < rows) {
        bool whole = left[t] >= 0 && k <= total[t] && total[t] <= LIST && s - left[t] <= total[t];
        found[r] = whole ? total[t] : -1;
        omitted[r] = left[t];
    }
}

// Put the cells of a list in order.
extern "C" __global__ __launch_bounds__(THREADS) void arrange_near(
    const double *x, const int *order, const int *list, const int *found, const int *omitted, int d, int k, int s,
    int offset, int *ids, double *dist, double *far, int place) {
    int r = blockIdx.x, t = threadIdx.x, i = offset + r, m = found[r];
    if (m < 0) return;
    __shared__ double exact[128], value[THREADS];
    __shared__ int addr[THREADS];
    if (t < d) exact[t] = x[(size_t)i * d + t];
    __syncthreads();
    double v = INF64;
    int id = NONE;
    if (t < m) {
        int j = list[(size_t)r * LIST + t];
        id = order[j];
        v = exact_sq(x, exact, j, d);
    }
    sort_pairs(v, id, t, value, addr, false);
    if (t < k) {
        size_t at = (size_t)(place ? order[i] : r) * k + t;
        ids[at] = id;
        dist[at] = v;
    }
    if (t == s - omitted[r] - 1) far[order[i]] = v;
}

// The k nearest others of a cell, and the distance to number s >= k, however many are as near.
//
// The cells before and after it in the order tell a distance that is far
// enough. A box within that may hold a neighbor. A histogram over the cells of
// these boxes, begun with the nearest, tells between which values the last
// neighbors lie. Only the cells that may be as near are ordered, a page of
// lanes at a time. With `count` tell only how many boxes are within reach.
extern "C" __global__ __launch_bounds__(THREADS) void nearest(
    const double *x, const float *y, const int *order, const float *lo, const float *hi, const float *Lo,
    const float *Hi, int n, int d, int g, int G, int k, int s, float eta, const int *rows, int offset, int *ids,
    double *dist, double *far, int *flag, int *count, int place) {
    int r = blockIdx.x, t = threadIdx.x, i = rows ? rows[r] : offset + r;
    __shared__ float q[128], near[LISTED], top[THREADS / 32];
    __shared__ double exact[128], page[2 * THREADS], value[THREADS];
    __shared__ int hist[NBIN], warp[32], rank[2], stage[2 * THREADS], addr[THREADS], list[LISTED], take, listed, omit;
    if (t < d) {
        q[t] = cell(y, i, d)[t * TILE];
        exact[t] = x[(size_t)i * d + t];
    }
    if (!t) listed = omit = 0;
    for (int h = t; h < NBIN; h += THREADS) hist[h] = 0;
    __syncthreads();
    int begin = max(0, min(n - 2 * s - 1, i - s)), end = min(n, begin + 2 * s + 1);
    float most = 0.f;
    for (int j = begin + t; j < end; j += THREADS) most = fmaxf(most, cell_sq(y, q, j, d));
#pragma unroll
    for (int v = 16; v; v /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, v));
    if (!(t % 32)) top[t / 32] = most;
    __syncthreads();
    for (int v = 0; v < THREADS / 32; ++v) most = fmaxf(most, top[v]);
    // Products with a positive number keep the order: bins never contradict values. Below 1e-30 one bin holds all.
    float unit = most > 1e-30f ? NBIN / most : 0.f;
    for (int j = begin + t; j < end; j += THREADS)
        if (j != i) atomicAdd(hist + min(NBIN - 1, int(cell_sq(y, q, j, d) * unit)), 1);
    rank_bins(hist, warp, s, s, rank);
    float reach = unit > 0.f ? fminf(most, (rank[1] + 1) / unit * UP) : most, bound = beyond(reach * UP, eta);
    for (int from = 0; from < G; from += THREADS) {
        __syncthreads();
        if (!t) take = 0;
        __syncthreads();
        int S = from + t;
        if (S < G && box_sq(Lo, Hi, q, S, G, d, bound) <= bound) stage[atomicAdd(&take, 1)] = S;
        __syncthreads();
        for (int u = t; u < take * WIDE; u += THREADS) {
            int b = stage[u / WIDE] * WIDE + u % WIDE;
            float z = b < g ? box_sq(lo, hi, q, b, g, d, bound) : INF32;
            if (z <= bound) {
                int at = atomicAdd(&listed, 1);
                if (at < LISTED) {
                    list[at] = b;
                    near[at] = z;
                }
            }
        }
    }
    __syncthreads();
    bool all = listed > LISTED;  // look into every box, and find again how near it is
    int tiles = all ? g : listed;
    if (count) {
        if (!t) count[r] = listed;
        return;
    }
    // Values within the first of growing balls that holds enough cells.
    float ball = reach / 16;
    for (;; ball *= 4) {
        if (ball == 0.f || !(ball < reach)) ball = reach;
        for (int h = t; h < NBIN; h += THREADS) hist[h] = 0;
        if (t < 2) rank[t] = -1;
        unit = ball > 1e-30f ? NBIN / ball : 0.f;
        __syncthreads();
        for (int u = t; u < tiles * TILE; u += THREADS) {
            int m = u / TILE, j = (all ? m : list[m]) * TILE + u % TILE;
            if (j < n && j != i && (all ? box_sq(lo, hi, q, m, g, d, ball) : near[m]) <= ball) {
                float z = cell_sq(y, q, j, d);
                if (z <= ball) atomicAdd(hist + min(NBIN - 1, int(z * unit)), 1);
            }
        }
        rank_bins(hist, warp, k, s, rank);
        if (rank[1] >= 0 || ball >= reach) break;
    }
    int low = rank[0], high = rank[1];
    if (high < 0) {
        if (!t) atomicExch(flag, 1);
        return;
    }
    // Of the cells between the first k and number s it is enough to know how many there are.
    float first_k = beyond(unit > 0.f ? fminf(ball, (low + 1) / unit * UP) : ball, eta);
    float upto_s = beyond(unit > 0.f ? fminf(ball, (high + 1) / unit * UP) : ball, eta);
    float surely = unit > 0.f ? inside(high / unit / UP, eta) : -1.f;
    double previous = -1.;
    int previous_id = -1, pos = s;
    for (int first = 0;; first += THREADS) {
        __syncthreads();
        if (!t) take = 0;
        __syncthreads();
        double best = INF64;
        int hold = NONE, done = 0, skipped = 0;
        for (int from = 0; from < tiles * TILE; from += THREADS) {
            int u = from + t, m = u / TILE;
            if (u < tiles * TILE) {
                int j = (all ? m : list[m]) * TILE + u % TILE;
                if (j < n && j != i && (all ? box_sq(lo, hi, q, m, g, d, upto_s) : near[m]) <= upto_s) {
                    float z = cell_sq(y, q, j, d);
                    if (z <= first_k || (z > surely && z <= upto_s)) {
                        int id = order[j];
                        double v = exact_sq(x, exact, j, d);
                        if (before(previous, previous_id, v, id)) {
                            int slot = atomicAdd(&take, 1) % (2 * THREADS);
                            stage[slot] = id;
                            page[slot] = v;
                        }
                    } else if (z <= surely)
                        ++skipped;
                }
            }
            __syncthreads();
            int pending = take - done;
            while (pending >= THREADS || (from + THREADS >= tiles * TILE && pending > 0)) {
                int at = (done + t) % (2 * THREADS);
                double v = t < pending ? page[at] : INF64;
                int id = t < pending ? stage[at] : NONE;
                sort_pairs(v, id, t, value, addr, done != 0);
                if (!done || before(v, id, best, hold)) {
                    best = v;
                    hold = id;
                }
                if (done) merge_pairs(best, hold, t, value, addr);
                done += THREADS;
                pending -= THREADS;
            }
            __syncthreads();
        }
        if (!first) {
            if (skipped) atomicAdd(&omit, skipped);
            __syncthreads();
            pos = s - omit;
        }
        int row = place ? order[i] : i - offset;
        if (first + t < k) {
            ids[(size_t)row * k + first + t] = hold;
            dist[(size_t)row * k + first + t] = best;
            if (hold == NONE) atomicExch(flag, 1);
        }
        if (first + t == pos - 1) {
            far[order[i]] = best;
            if (hold == NONE) atomicExch(flag, 1);
        }
        if (first + THREADS >= pos) return;
        if (t == THREADS - 1) {
            value[0] = best;
            addr[0] = hold;
        }
        __syncthreads();
        previous = value[0];
        previous_id = addr[0];
        __syncthreads();
    }
}
