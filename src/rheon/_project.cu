// Centered coordinates of all cells in twice the working precision.
//
// A number is the exact sum hi + lo, with |lo| at most half a unit in the last
// place of hi (Dekker; Knuth). Rows are read one at a time, whatever their place:
// the same row always has the same result.

using T = INPUT;                // the type of the observations

struct Two {
    double hi, lo;
};
__device__ __forceinline__ Two quick(double a, double b) {
    double s = a + b;
    return {s, b - (s - a)};
}
__device__ __forceinline__ Two sum(double a, double b) {
    double s = a + b, t = s - a;
    return {s, (a - (s - t)) + (b - t)};
}
__device__ __forceinline__ Two operator+(Two a, Two b) {
    Two s = sum(a.hi, b.hi), t = sum(a.lo, b.lo);
    s = quick(s.hi, s.lo + t.hi);
    return quick(s.hi, s.lo + t.lo);
}
__device__ __forceinline__ Two operator*(Two a, double b) {
    double p = a.hi * b;
    return quick(p, __fma_rn(a.hi, b, -p) + a.lo * b);
}
__device__ __forceinline__ Two square(Two a) {
    double p = a.hi * a.hi;
    return quick(p, __fma_rn(a.hi, a.hi, -p) + 2 * a.hi * a.lo);
}
__device__ __forceinline__ Two operator/(Two a, double b) {
    double q = a.hi / b;
    return quick(q, (__fma_rn(-q, b, a.hi) + a.lo) / b);
}

#define EACH(count)                                                          \
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;         \
    if (at >= (count)) return;

// Every column by itself, for sorting.
extern "C" __global__ void columns(const T *x, double *c, int *wrong, long long n, int d) {
    EACH(n * d)
    double v = x[at % n * d + at / n];
    if (!isfinite(v)) atomicExch(wrong, 1);
    c[at] = v + 0.;  // no negative zero
}

// The sum of what every sorted column has beyond its middle entry, over a piece of it.
extern "C" __global__ void beyond(const double *c, const double *middle, Two *out, long long n, int d) {
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= d) return;
    Two s = {0., 0.};
    long long first = (long long)blockIdx.x * PIECE, last = min(n, first + PIECE);
    for (long long i = first; i < last; ++i) s = s + sum(c[j * n + i], -middle[j]);
    out[(long long)blockIdx.x * d + j] = s;
}

extern "C" __global__ void radii(const T *x, const Two *center, double *hi, double *lo, long long n, int d) {
    EACH(n)
    Two s = {0., 0.};
    for (int c = 0; c < d; ++c) s = s + square(sum(double(x[at * d + c]), -center[c].hi) + Two{-center[c].lo, 0.});
    hi[at] = s.hi;
    lo[at] = s.lo;
}

// One column in an order found so far, as the key of the next stable sort.
extern "C" __global__ void key(const T *x, const long long *order, double *out, long long n, int d, int c) {
    EACH(n)
    out[at] = double(x[order[at] * d + c]) + 0.;
}
extern "C" __global__ void follow(const double *v, const long long *order, double *out, long long n) {
    EACH(n)
    out[at] = v[order[at]];
}
extern "C" __global__ void compose(const long long *step, const long long *order, long long *next, long long n) {
    EACH(n)
    next[at] = order[step[at]];
}

// Whether a cell has nearly the radius of the one before it in the order, and whether it is a copy of it.
extern "C" __global__ void same(const T *x, const long long *order, const double *hi, unsigned char *tie, unsigned char *copy,
                     long long n, int d) {
    EACH(n)
    tie[at] = copy[at] = 0;
    if (!at) return;
    long long i = order[at], j = order[at - 1];
    if (hi[i] != hi[j]) return;
    tie[at] = 1;
    int c = 0;
    while (c < d && x[i * d + c] == x[j * d + c]) ++c;
    copy[at] = c == d;
}

extern "C" __global__ void total(const double *hi, const double *lo, const long long *order, Two *out, long long n) {
    EACH((n + PIECE - 1) / PIECE)
    Two s = {0., 0.};
    for (long long i = at * PIECE; i < min(n, (at + 1) * PIECE); ++i) s = s + Two{hi[order[i]], lo[order[i]]};
    out[at] = s;
}

// The coordinates in units of the scale, a column at a time.
extern "C" __global__ void standard(const T *x, const long long *order, const Two *center, double scale, double *c, long long n, int d) {
    EACH(n * d)
    int j = at / n;
    c[at] = ((sum(double(x[order[at % n] * d + j]), -center[j].hi) + Two{-center[j].lo, 0.}) / scale).hi;
}

// Their products with the axes, and the sums of the squares of these over a piece of rows.
extern "C" __global__ void turn(const T *x, const long long *order, const Two *center, double scale, const double *axes,
                     double *scores, Two *power, long long n, int d, int m) {
    __shared__ Two row[128];
    int t = threadIdx.x;
    Two s = {0., 0.};
    long long first = (long long)blockIdx.x * PIECE, last = min(n, first + PIECE);
    for (long long i = first; i < last; ++i) {
        if (t < d) row[t] = (sum(double(x[order[i] * d + t]), -center[t].hi) + Two{-center[t].lo, 0.}) / scale;
        __syncthreads();
        if (t < m) {
            Two z = {0., 0.};
            for (int c = 0; c < d; ++c) z = z + row[c] * axes[c * m + t];
            if (scores) scores[i * m + t] = z.hi;
            s = s + square(z);
        }
        __syncthreads();
    }
    if (t < m) power[(long long)blockIdx.x * m + t] = s;
}
