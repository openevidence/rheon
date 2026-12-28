// How much of the variance along an axis other cells explain that are near along the axes of the other half.

// The sum over 32 cells of the product of what a cell has along an axis and what it has beyond the mean of its neighbors. The farther one of these is the less
// it counts, and the last not at all. The rows are those that asked, in the order in which a search gives them; `cell` tells which cells these are if not all
// did. Then the cell itself is among its neighbors, and is left out.
extern "C" __global__ void beside(const double *x, const int *column, const int *ids, double *dist, const double *share,
                                  const int *order, const int *cell, double *out, double error, long long n, long long begin,
                                  long long rows, int d, int m, int k, int groups) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x, at = begin + r;
    long long i = r >= rows ? n : order ? order[at] : (at % 64) * groups + at / 64, own = i;
    if (r - r % 32 >= rows) return;
    double *weight = dist + r * k;
    const int *near = ids + r * k;
    if (i < n) {
        if (cell) own = cell[i];
        double last = weight[k - 1], sum = 0.;
        for (int c = 0; c < k; ++c) sum += weight[c] = cell && near[c] == own ? 0. : fmax(0., last - weight[c] - error);
        for (int c = 0; c < k; ++c) weight[c] /= fmax(sum, 2.2250738585072014e-308);
    }
    for (int j = 0; j < m; ++j) {
        double sum = 0.;
        if (i < n) {
            double v = x[own * d + column[j]], mean = 0.;
            for (int c = 0; c < k; ++c) mean += weight[c] * x[(long long)near[c] * d + column[j]];
            sum = share[i] * (v * (v - mean));
        }
#pragma unroll
        for (int s = 16; s; s /= 2) sum += __shfl_xor_sync(0xffffffff, sum, s);
        if (r % 32 == 0) out[r / 32 * m + j] = sum;
    }
}
