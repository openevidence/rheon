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

__device__ __forceinline__ float cell_sq(const float *y, const float *q, int j, int n, int d) {
    float z = 0.f;
#pragma unroll 4
    for (int c = 0; c < d; ++c) z = sum_square(z, q[c] - y[(size_t)c * n + j]);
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
    int b = blockIdx.x, c = blockIdx.y * blockDim.y + threadIdx.y, t = threadIdx.x;
    if (b >= g || c >= d) return;
    T l = T(INF64), h = -T(INF64);
    for (int j = b * TILE + t; j < min(n, (b + 1) * TILE); j += blockDim.x) {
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

extern "C" __global__ void shorten(const double *x, const double *center, float *y, double factor, int n, int d) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < n)
        for (int c = 0; c < d; ++c) y[(size_t)i * d + c] = (x[(size_t)i * d + c] - center[c]) * factor;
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
extern "C" __global__ void arrange(const float *y, const int *order, float *a, int n, int d) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < n)
        for (int c = 0; c < d; ++c) a[(size_t)c * n + i] = y[(size_t)order[i] * d + c];
}

// The k nearest others of every cell, and the distance to number s >= k.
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
        q[t] = y[(size_t)t * n + i];
        exact[t] = x[(size_t)order[i] * d + t];
    }
    if (!t) listed = omit = 0;
    for (int h = t; h < NBIN; h += THREADS) hist[h] = 0;
    __syncthreads();
    int begin = max(0, min(n - 2 * s - 1, i - s)), end = min(n, begin + 2 * s + 1);
    float most = 0.f;
    for (int j = begin + t; j < end; j += THREADS) most = fmaxf(most, cell_sq(y, q, j, n, d));
#pragma unroll
    for (int v = 16; v; v /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, v));
    if (!(t % 32)) top[t / 32] = most;
    __syncthreads();
    for (int v = 0; v < THREADS / 32; ++v) most = fmaxf(most, top[v]);
    // Products with a positive number keep the order: bins never contradict values. Below 1e-30 one bin holds all.
    float unit = most > 1e-30f ? NBIN / most : 0.f;
    for (int j = begin + t; j < end; j += THREADS)
        if (j != i) atomicAdd(hist + min(NBIN - 1, int(cell_sq(y, q, j, n, d) * unit)), 1);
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
                float z = cell_sq(y, q, j, n, d);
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
                    float z = cell_sq(y, q, j, n, d);
                    if (z <= first_k || (z > surely && z <= upto_s)) {
                        int id = order[j];
                        double v = exact_sq(x, exact, id, d);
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
        int row = place ? order[i] : r;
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
