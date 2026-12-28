// What walks on a graph need besides their steps and products. All sums over cells are made in double precision, over strips
// of rows.

// The sums of a table over its rows, one block for a column: the same on every device.
extern "C" __global__ void add_up(const double *part, double *out, int rows, int columns) {
    __shared__ double sum[THREADS];
    int c = blockIdx.x, t = threadIdx.x;
    double s = 0.;
    for (int i = t; i < rows; i += THREADS) s += part[(size_t)i * columns + c];
    sum[t] = s;
    for (int h = THREADS / 2; h; h /= 2) {
        __syncthreads();
        if (t < h) sum[t] += sum[t + h];
    }
    __syncthreads();
    if (!t) out[c] = sum[0];
}

// x -= s (dot' * by): remove one direction from every column.
template <typename V> __device__ __forceinline__ void remove(V *x, const double *s, const double *dot, int n, int width) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at < (long long)n * width) x[at] -= s[at / width] * dot[at % width];
}
extern "C" __global__ void remove_float(float *x, const double *s, const double *dot, int n, int width) {
    remove(x, s, dot, n, width);
}
extern "C" __global__ void remove_double(double *x, const double *s, const double *dot, int n, int width) {
    remove(x, s, dot, n, width);
}

// to[row] = from[order[row]], less a number for every column, times one for every row. Columns that are not there are zero.
template <typename A, typename B>
__device__ __forceinline__ void place(const A *from, int pitch, int columns, const int *cols, const int *order, const double *less,
                                      const double *by, B *to, int n, int width) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * width) return;
    int row = at / width, c = at % width;
    double v = 0.;
    if (c < columns) {
        v = from[(size_t)(order ? order[row] : row) * pitch + (cols ? cols[c] : c)];
        if (less) v -= less[c];
        if (by) v *= by[row];
    }
    to[at] = v;
}
#define PLACE(A, B)                                                                                                                           \
    extern "C" __global__ void place_##A##_##B(const A *from, int pitch, int columns, const int *cols, const int *order, const double *less,  \
                                               const double *by, B *to, int n, int width) {                                                   \
        place(from, pitch, columns, cols, order, less, by, to, n, width);                                                         \
    }
PLACE(float, float)
PLACE(float, double)
PLACE(double, float)
PLACE(double, double)

// A normal random number for every cell and column, from the number of the cell and of the column alone.
template <typename V> __device__ __forceinline__ void normal(V *to, const int *order, int n, int width, unsigned first) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * width) return;
    int row = at / width;
    unsigned long long z = ((unsigned long long)(first + at % width) << 32) + (order ? order[row] : row) + 1;
    z *= 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    double u = ((z >> 32) + .5) * 0x1p-32, v = (z & 0xffffffffull) * 0x1p-32;
    to[at] = sqrt(-2. * log(u)) * cospi(2. * v);
}
extern "C" __global__ void normal_float(float *to, const int *order, int n, int width, unsigned first) {
    normal(to, order, n, width, first);
}
extern "C" __global__ void normal_double(double *to, const int *order, int n, int width, unsigned first) {
    normal(to, order, n, width, first);
}

// A warp takes `tile` columns of a table, and 32 / tile lanes share the edges of a row. The compiler has to know this number,
// otherwise it reads the edges one after another.
#define TILED(name, parameters, arguments)                                                                                  \
    extern "C" __global__ void name parameters {                                                                            \
        if (tile == 8)                                                                                                      \
            name##_of<8> arguments;                                                                                         \
        else if (tile == 16)                                                                                                \
            name##_of<16> arguments;                                                                                        \
        else                                                                                                                \
            name##_of<32> arguments;                                                                                        \
    }

// How far columns are from modes with these values, the rounding of every product included, and their largest size compared
// with the root of the stationary share: the sum of squares and the maximum over a strip of rows.
template <int Tile>
__device__ __forceinline__ void residual_of(const int *ptr, const int *col, const double *weight, const double *x,
                                            const double *value, const double *scale, double *square, double *size, int n,
                                            int width) {
    int strip = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, c = blockIdx.y * Tile + lane % Tile;
    double both = 0., most = 0.;
    for (int row = strip * STRIP; row < min(n, (strip + 1) * STRIP); ++row) {
        double sum = 0., all = 0., round = (ptr[row + 1] - ptr[row] + 2) * 0x1p-52;
        if (c < width)
            for (int e = ptr[row] + lane / Tile; e < ptr[row + 1]; e += 32 / Tile) {
                double v = weight[e] * x[(size_t)col[e] * width + c];
                sum += v;
                all += fabs(v);
            }
        for (int s = 16; s >= Tile; s /= 2) {
            sum += __shfl_down_sync(0xffffffffu, sum, s);
            all += __shfl_down_sync(0xffffffffu, all, s);
        }
        if (lane >= Tile || c >= width) continue;
        double own = x[(size_t)row * width + c], want = own * value[c];
        double off = fabs(sum - want) + round / (1. - round) * (all + fabs(want));
        both += off * off;
        most = fmax(most, fabs(own) / scale[row]);
    }
    if (strip * STRIP < n && lane < Tile && c < width) {
        square[(size_t)strip * width + c] = both;
        size[(size_t)strip * width + c] = most;
    }
}
TILED(residual,
      (const int *ptr, const int *col, const double *weight, const double *x, const double *value, const double *scale,
       double *square, double *size, int n, int width, int tile),
      (ptr, col, weight, x, value, scale, square, size, n, width))

// One thread adds up the entries of a row in their order, as the host does.
extern "C" __global__ void row_sums(const int *ptr, const double *weight, double *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0.;
    for (int e = ptr[i]; e < ptr[i + 1]; ++e) sum += weight[e];
    out[i] = sum;
}

// Every entry times a number for its row, and one for its column if there is any.
extern "C" __global__ void balance(const int *ptr, const int *col, const double *from, const double *row, const double *column,
                                   double *to, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    for (int e = ptr[i] + threadIdx.x % 32; e < ptr[i + 1]; e += 32) {
        double v = from[e];
        if (column) v *= column[col[e]];
        to[e] = v * row[i];
    }
}

// The same graph with its rows in another order and every entry times numbers for both of its cells. At the end of a row
// there may be places left.
extern "C" __global__ void rearrange(const int *ptr, const int *col, const double *from, const double *by, const int *order,
                                     const int *place, const int *start, int *next, double *to, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    int i = order[row];
    for (int e = threadIdx.x % 32; e < start[row + 1] - start[row]; e += 32) {
        bool there = e < ptr[i + 1] - ptr[i];
        int j = there ? col[ptr[i] + e] : i;
        next[start[row] + e] = place[j];
        to[start[row] + e] = there ? from[ptr[i] + e] * by[j] * by[i] : 0.;
    }
}

// What a cell expects at its next step, or with `level` the mean of (level of the next - level here) (x of the next - x here).
template <int Tile>
__device__ __forceinline__ void expected_of(const int *ptr, const int *col, const double *weight, const double *inverse,
                                            const double *level, const double *x, double *out, int n, int width) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, c = blockIdx.y * Tile + lane % Tile;
    if (row >= n) return;
    double sum = 0., own = c < width ? x[(size_t)row * width + c] : 0.;
    if (c < width)
        for (int e = ptr[row] + lane / Tile; e < ptr[row + 1]; e += 32 / Tile) {
            double v = x[(size_t)col[e] * width + c];
            sum += level ? weight[e] * (level[col[e]] - level[row]) * (v - own) : weight[e] * v;
        }
    for (int s = 16; s >= Tile; s /= 2) sum += __shfl_down_sync(0xffffffffu, sum, s);
    if (lane < Tile && c < width) out[(size_t)row * width + c] = sum * inverse[row];
}
TILED(expected,
      (const int *ptr, const int *col, const double *weight, const double *inverse, const double *level, const double *x,
       double *out, int n, int width, int tile),
      (ptr, col, weight, inverse, level, x, out, n, width))

// For every two labels that meet at an edge, the largest height of a cell there. Then, `again`, the first cell that has it.
extern "C" __global__ void borders(const int *ptr, const int *col, const int *label, const double *height, double *most,
                                   int *first, double equal, int n, int kinds, int again) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    int own = label[i], last = -1;
    for (int e = ptr[i] + threadIdx.x % 32; e < ptr[i + 1]; e += 32) {
        int other = label[col[e]];
        if (other == own || other == last) continue;
        last = other;
        int pair = min(own, other) * kinds + max(own, other);
        if (again) {
            if (height[i] >= most[pair] - equal) atomicMin(first + pair, i);
        } else {
            // Heights are not negative. So their order is that of their bits.
            atomicMax((unsigned long long *)most + pair, (unsigned long long)__double_as_longlong(height[i] + 0.));
        }
    }
}

// The sum of all affinities times the squared differences between their two cells, row by row.
extern "C" __global__ void roughness(const int *ptr, const int *col, const double *weight, const double *u, double *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0.;
    for (int e = ptr[i]; e < ptr[i + 1]; ++e) {
        double d = u[col[e]] - u[i];
        sum += weight[e] * d * d;
    }
    out[i] = sum;
}

// A sum that no later wave can change is settled: its log is stored, and it is kept at zero. If the waves have been
// everywhere, one that is still zero belongs to a cell none can reach.
extern "C" __global__ void settle(double *total, double *found, int *left, double enough, double offset, int everywhere,
                                  int n, int width) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * width || !isnan(found[at])) return;
    if (total[at] > enough) {
        found[at] = log(total[at]) + offset;
        total[at] = 0.;
    } else if (!everywhere || total[at] != 0.) *left = 1;
}

// Every column begins at some cells.
extern "C" __global__ void begin(double *start, const int *row, const int *column, const double *value, int count, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) start[(size_t)row[i] * width + column[i]] = value[i];
}

// The log chance to be at the pole after one more step. At the pole itself that is the mean over its neighbors. A walk
// that begins at many cells has no pole.
extern "C" __global__ void arriving(const int *ptr, const int *col, const double *weight, const double *z, const double *root,
                                    const int *pole, double *out, int n, int width, double decay) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)n * width) return;
    int row = at / width, c = at % width;
    double v = z[at] + decay;
    if (pole && row == pole[c]) {
        double sum = 0.;
        for (int e = ptr[row]; e < ptr[row + 1]; ++e) sum += weight[e] * exp(z[(size_t)col[e] * width + c] - z[at]);
        v = log(sum) + z[at];
    }
    out[at] = v - log(root[row]);
}

extern "C" __global__ void set_column(const double *from, double *to, int n, int width, int c, double by) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[(size_t)i * width + c] = from[i] * by;
}

// How far logs z are from the walk that dies with probability 1 - alive and begins at one cell for every column, or as
// `start` says: there alive sum_j H_ij exp(z_j - z_i) + start_i exp(-z_i) is one. The largest size of its log for a strip.
template <int Tile>
__device__ __forceinline__ void mismatch_of(const int *ptr, const int *col, const double *weight, const double *z,
                                            const int *pole, const double *start, double *out, double alive, int n,
                                            int width) {
    int strip = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32, c = blockIdx.y * Tile + lane % Tile;
    double worst = 0.;
    for (int row = strip * STRIP; row < min(n, (strip + 1) * STRIP); ++row) {
        double sum = 0., own = c < width ? z[(size_t)row * width + c] : 0.;
        if (c < width)
            for (int e = ptr[row] + lane / Tile; e < ptr[row + 1]; e += 32 / Tile)
                sum += weight[e] * exp(z[(size_t)col[e] * width + c] - own);
        for (int s = 16; s >= Tile; s /= 2) sum += __shfl_down_sync(0xffffffffu, sum, s);
        if (lane >= Tile || c >= width) continue;
        double from = start ? start[(size_t)row * width + c] : double(row == pole[c]), off = fabs(log(alive * sum + from * exp(-own)));
        if (!(off <= worst) && !isnan(worst)) worst = off;
    }
    if (strip * STRIP < n && lane < Tile && c < width) out[(size_t)strip * width + c] = worst;
}
TILED(mismatch,
      (const int *ptr, const int *col, const double *weight, const double *z, const int *pole, const double *start,
       double *out, double alive, int n, int width, int tile),
      (ptr, col, weight, z, pole, start, out, alive, n, width))
