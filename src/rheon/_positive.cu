// The block owns 256 rows. A warp is divided into equal lanes per
// column and rows are distributed among the lane groups. All sums
// use a fixed binary tree within a warp and then increasing warp order.
constexpr int Block = 256;
constexpr int Warps = Block / 32;

__device__ double within_warp(double x, int tile) {
    for (int step = 16; step >= tile; step >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, step);
    return x;
}

// First pass: column products p' A p. Second pass: add the search
// direction, subtract its image and accumulate squared residuals.
extern "C" __global__ void move(
    const double *direction, const double *image, double *residual,
    double *value, double *partial, const double *gain, const double *amplitude,
    long long n, int m, int tile, int update
) {
    int t = threadIdx.x, j = t % tile;
    long long start = (long long)blockIdx.x * Block;
    double sum = 0.;
    if (j < m) {
        double rate = update ? gain[j] : 0.;
        double change = update ? rate * amplitude[j] : 0.;
        for (long long i = start + t / tile; i < min(start + Block, n); i += Block / tile) {
            long long a = i * m + j;
            double p = direction[a], v = image[a];
            if (update) {
                double r = __fma_rn(-rate, v, residual[a]);
                residual[a] = r;
                value[a] = __fma_rn(change, p, value[a]);
                sum = __fma_rn(r, r, sum);
            } else {
                sum = __fma_rn(p, v, sum);
            }
        }
    }
    sum = within_warp(sum, tile);
    __shared__ double cache[Block];
    if (t % 32 < tile) cache[t / 32 * tile + j] = sum;
    __syncthreads();
    if (t < m) {
        sum = 0.;
        for (int w = 0; w < Warps; ++w) sum += cache[w * tile + t];
        partial[(long long)blockIdx.x * m + t] = sum;
    }
}

extern "C" __global__ void reduce_columns(
    const double *partial, double *out, long long blocks, int m, int norm
) {
    int t = threadIdx.x, j = blockIdx.x;
    double sum = 0.;
    for (long long b = t; b < blocks; b += Block) sum += partial[b * m + j];
    sum = within_warp(sum, 1);
    __shared__ double cache[Warps];
    if (t % 32 == 0) cache[t / 32] = sum;
    __syncthreads();
    if (t == 0) {
        sum = 0.;
        for (int w = 0; w < Warps; ++w) sum += cache[w];
        out[j] = norm ? sqrt(sum) : (sum > 0. && isfinite(sum) ? 1. / sum : 0.);
    }
}

// For a column with unit residual norm and the new norm c the search
// direction becomes r/c + c*p. The iterate is kept in physical units.
extern "C" __global__ void rescale(
    double *direction, double *residual, double *value, double *result,
    const double *gain, const double *length, const double *amplitude,
    unsigned *active, long long n, int m, int tile, double tolerance,
    int last
) {
    int t = threadIdx.x, j = t % tile;
    long long start = (long long)blockIdx.x * Block;
    unsigned live = 0;
    if (j < m) {
        double c = length[j], scale = amplitude[j];
        bool valid = gain[j] > 0. && isfinite(gain[j]) && isfinite(c) && isfinite(scale);
        bool stop = !valid || c == 0. || scale * c <= tolerance;
        for (long long i = start + t / tile; i < min(start + Block, n); i += Block / tile) {
            long long a = i * m + j;
            if (result[a] == -1. / 0.) {
                if (!stop) live = 1;
                if (stop || last) result[a] = valid ? value[a] : 0. / 0.;
            }
            if (stop) {
                residual[a] = direction[a] = 0.;
            } else {
                double r = residual[a] / c;
                residual[a] = r;
                direction[a] = __fma_rn(direction[a], c, r);
            }
        }
    }
    __shared__ unsigned need[Block];
    need[t] = live;
    __syncthreads();
    if (t < m) {
        unsigned any = 0;
        for (int a = t; a < Block; a += tile) any |= need[a];
        if (any) atomicOr(active + t, 1u);
    }
}

extern "C" __global__ void advance(double *scale, const double *length, int m) {
    int j = threadIdx.x;
    if (j < m && length[j] > 0.) scale[j] *= length[j];
}

// The next wave takes the place of the last, and joins the sum, which
// is kept in units of the next power of q.
extern "C" __global__ void wave(
    const double *now, const double *image, double *last, double *total,
    double twice, double q, long long size
) {
    long long step = (long long)gridDim.x * blockDim.x;
    for (long long a = (long long)blockIdx.x * blockDim.x + threadIdx.x; a < size; a += step) {
        double next = twice * (now[a] - image[a]) - last[a];
        last[a] = next;
        total[a] = total[a] / q + next;
    }
}

// A sum that no later wave can change is settled: its log is stored, and
// it is kept at zero. If the waves have been everywhere, one that is
// still zero belongs to a cell none can reach.
extern "C" __global__ void settle(
    double *total, double *found, int *left, double enough, double offset,
    int everywhere, long long size
) {
    long long step = (long long)gridDim.x * blockDim.x;
    for (long long a = (long long)blockIdx.x * blockDim.x + threadIdx.x; a < size; a += step) {
        if (isnan(found[a]) && !(total[a] > enough)) {
            if (!everywhere || total[a] != 0.) *left = 1;
        } else {
            if (isnan(found[a])) found[a] = log(total[a]) + offset;
            total[a] = 0.;
        }
    }
}

// Evaluate both scalar Markov products used by the physical residual.
// Preserve CSR order and independent rounding of multiplication and
// addition, even where cancellation makes a residual only a few ulps.
extern "C" __global__ void drift(
    const int *ptr, const int *ids, const double *weight, const double *field,
    double *out, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0., absolute = 0.;
    for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
        double x = field[ids[j]], w = weight[j];
        sum = __dadd_rn(sum, __dmul_rn(w, x));
        absolute = __dadd_rn(absolute, __dmul_rn(w, fabs(x)));
    }
    out[i] = sum;
    out[(long long)n + i] = absolute;
}
