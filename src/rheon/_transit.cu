// Upper triangle with a proof of recovery for each reverse edge.
extern "C" __global__ void upper(
    const int *ptr, const int *col, int *size, int *fail, int n
) {
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    int lane = threadIdx.x & 31, count = 0;
    for (long long s = (long long)ptr[row]+lane; s < ptr[row+1]; s += 32) {
        int j = col[s];
        if (j < 0 || j >= n || j == row || (s != ptr[row] && col[s-1] >= j))
            atomicExch(fail, 1);
        count += j > row;
    }
    for (int h=16; h; h >>= 1) count += __shfl_down_sync(0xffffffff, count, h);
    if (!lane) size[row] = count;
}

__device__ inline bool normal_positive(double a) {
    return a >= 0x1p-1022 && isfinite(a);
}

extern "C" __global__ void record_edges(
    const int *ptr, const int *col, const double *value, const int *begin,
    const double *scale, unsigned *key, double *forward, int *fail, int bits, int shift, int n
) {
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    int offset = ptr[row+1] - begin[row+1];
    for (long long q = (long long)begin[row]+lane; q < begin[row+1]; q += 32) {
        int s = offset + q, j = col[s];
        int low = ptr[j], end = ptr[j+1];
        while (low < end) {
            int mid = low+(end-low)/2;
            if (col[mid] < row) low = mid+1;
            else end = mid;
        }
        if (low >= ptr[j+1] || col[low] != row) {
            atomicExch(fail, 1);
            continue;
        }
        double x = value[s];
        double w = __ddiv_rn(x, scale[row]);
        double z = __dmul_rn(w, scale[j]);
        if (!normal_positive(x) || !normal_positive(w) || !normal_positive(z) ||
            !normal_positive(value[low]) || !normal_positive(scale[row]) || !normal_positive(scale[j])) {
            atomicExch(fail, 1);
            continue;
        }
        long long gap = __double_as_longlong(value[low]) - __double_as_longlong(z);
        long long limit = 1LL << (31-shift);
        if (gap < -limit || gap >= limit) {
            atomicExch(fail, 1);
            continue;
        }
        key[q] = unsigned(j) | (unsigned(low - ptr[j]) << bits) | (unsigned(gap) << shift);
        forward[q] = x;
    }
}
