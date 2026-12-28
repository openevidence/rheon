// Operations on tables with a row for every cell. Sums over cells are made in
// pieces of PIECE rows here and over the pieces on the host: the same on every
// device and in every run.

#define EACH(count)                                                          \
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;         \
    if (at >= (count)) return;

// Threads of a block share the columns of a piece of rows.
#define PIECES                                                               \
    int j = blockIdx.y * blockDim.x + threadIdx.x;                           \
    if (j >= d) return;                                                      \
    long long first = (long long)blockIdx.x * PIECE, last = min(n, first + PIECE), slot = (long long)blockIdx.x * d + j;

extern "C" __global__ void scaled(const double *x, double *out, const int *column, const double *by, const double *row,
                                  const double *less, long long n, int d, int m) {
    EACH(n * m)
    long long i = at / m;
    int j = at % m;
    double v = x[i * d + (column ? column[j] : j)];
    if (by) v *= by[j];
    if (row) v *= row[i];
    if (less) v -= less[j];
    out[at] = v;
}

extern "C" __global__ void products(const double *x, const double *a, double *out, long long n, int d, int m, int square) {
    EACH(n * m)
    const double *row = x + at / m * d;
    int j = at % m;
    double s = 0.;
    for (int c = 0; c < d; ++c) s = __fma_rn(square ? row[c] * row[c] : row[c], a[c * m + j], s);
    out[at] = s;
}

extern "C" __global__ void norms(const double *x, const double *by, const double *from, double *out, long long n, int d) {
    EACH(n)
    double s = 0.;
    for (int c = 0; c < d; ++c) {
        double v = from ? x[at * d + c] - from[c] : x[at * d + c];
        s = __fma_rn(by ? by[c] * v : v, v, s);
    }
    out[at] = s;
}

extern "C" __global__ void beside(const double *x, const double *axis, const double *from, double *out, long long n, int d) {
    EACH(n)
    double s = 0., along = 0.;
    for (int c = 0; c < d; ++c) {
        double v = from ? x[at * d + c] - from[c] : x[at * d + c];
        s = __fma_rn(v, v, s);
        along = __fma_rn(v, axis[c], along);
    }
    out[at] = along;
    out[n + at] = s - along * along;
}

extern "C" __global__ void whole(const double *x, const unsigned char *part, long long *out, long long n, int d, double unit) {
    PIECES
    long long s = 0;
    for (long long i = first; i < last; ++i)
        if (!part || part[i]) s += (long long)rint(x[i * d + j] * unit);
    out[slot] = s;
}

template <typename T>
__device__ __forceinline__ void sums(const T *x, const T *y, const double *weight, double *out, long long n, int d) {
    PIECES
    double s = 0.;
    for (long long i = first; i < last; ++i) {
        double v = x[i * d + j];
        if (y) v *= y[i * d + j];
        s = weight ? __fma_rn(v, weight[i], s) : s + v;
    }
    out[slot] = s;
}
extern "C" __global__ void sums_4(const float *x, const float *y, const double *weight, double *out, long long n, int d) {
    sums(x, y, weight, out, n, d);
}
extern "C" __global__ void sums_8(const double *x, const double *y, const double *weight, double *out, long long n, int d) {
    sums(x, y, weight, out, n, d);
}

// The largest value of sign * x, or of its size if there is no sign, with its own sign, and the first row that has it.
extern "C" __global__ void peaks(const double *x, double *value, int *place, long long n, int d, int sign) {
    PIECES
    double most = -__longlong_as_double(0x7ff0000000000000ll), found = 0.;
    int row = 0;
    for (long long i = first; i < last; ++i) {
        double v = x[i * d + j], size = sign ? sign * v : fabs(v);
        if (isnan(v)) {
            found = v;
            row = i;
            break;
        }
        if (size > most) {
            most = size;
            found = v;
            row = i;
        }
    }
    value[slot] = found;
    place[slot] = row;
}

extern "C" __global__ void above(const double *x, const double *level, int *count, long long n, int d) {
    PIECES
    int c = 0;
    for (long long i = first; i < last; ++i) c += x[i * d + j] >= level[j];
    count[slot] = c;
}

extern "C" __global__ void take(const double *x, const int *order, double *out, long long n, int d) {
    EACH(n * d)
    out[at] = x[(long long)order[at / d] * d + at % d];
}

extern "C" __global__ void columns(const double *x, double *out, long long n, int d) {
    EACH(n * d)
    out[at] = x[at % n * d + at / n];
}

extern "C" __global__ void count_up(int *to, long long n) {
    EACH(n)
    to[at] = at;
}

// Entries of four or of eight bytes, whatever they mean.
template <typename V> __device__ __forceinline__ void fill(V *to, V value, long long n) {
    EACH(n)
    to[at] = value;
}
template <typename V> __device__ __forceinline__ void pick(const V *from, const int *index, V *to, long long n) {
    EACH(n)
    to[at] = from[index[at]];
}
template <typename V> __device__ __forceinline__ void put(const V *from, const int *index, V *to, long long n) {
    EACH(n)
    to[index[at]] = from[at];
}
template <typename V>
__device__ __forceinline__ void paste(const V *from, long long pitch, V *to, long long other, long long n, int d) {
    EACH(n * d)
    to[at / d * other + at % d] = from[at / d * pitch + at % d];
}
#define SIZED(bytes, V)                                                                                                     \
    extern "C" __global__ void fill_##bytes(V *to, V value, long long n) { fill(to, value, n); }                            \
    extern "C" __global__ void pick_##bytes(const V *from, const int *index, V *to, long long n) { pick(from, index, to, n); } \
    extern "C" __global__ void put_##bytes(const V *from, const int *index, V *to, long long n) { put(from, index, to, n); }   \
    extern "C" __global__ void paste_##bytes(const V *from, long long pitch, V *to, long long other, long long n, int d) {  \
        paste(from, pitch, to, other, n, d);                                                                                \
    }
SIZED(4, unsigned)
SIZED(8, unsigned long long)

// cos(m phase) for m = 1 .. d and every column of phases, and a last column of ones.
extern "C" __global__ void cosines(const double *phase, double *out, long long n, int columns, int d) {
    int width = columns * d + 1;
    EACH(n * width)
    int c = at % width;
    out[at] = c + 1 < width ? cos(phase[at / width * columns + c / d] * (c % d + 1)) : 1.;
}
