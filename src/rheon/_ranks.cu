// Ranks and order among the lanes of a block, shared by both searches for
// neighbors. NBIN and THREADS are powers of two.
#define INF64 __longlong_as_double(0x7ff0000000000000ll)

__device__ __forceinline__ int prefix_sum(int x) {
    int t = threadIdx.x % 32;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int v = __shfl_up_sync(0xffffffff, x, s);
        if (t >= s) x += v;
    }
    return x;
}

// Where the ranks a and b fall in a histogram (from one, with multiplicity).
// Unchanged if there are not so many entries.
__device__ __forceinline__ void rank_bins(int *hist, int *warp, int a, int b, int *found) {
    constexpr int block = NBIN / THREADS;
    int t = threadIdx.x, l = t % 32, r = t / 32;
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int v = 0; v < block; v++) n += hist[t * block + v];
    int p = prefix_sum(n);
    if (l == 31) warp[r] = p;
    __syncthreads();
    if (!r) {
        int u = l < THREADS / 32 ? warp[l] : 0, v = prefix_sum(u);
        if (l < THREADS / 32) warp[l] = v - u;
    }
    __syncthreads();
    int below = warp[r] + p - n;
#pragma unroll
    for (int v = 0; v < block; v++) {
        int m = t * block + v, c = hist[m];
        if (a > below && a <= below + c) found[0] = m;
        if (b > below && b <= below + c) found[1] = m;
        below += c;
    }
    __syncthreads();
}

__device__ __forceinline__ bool before(double x, int i, double y, int j) { return x < y || (x == y && i < j); }

// Trade places with the lane at this distance if the order asks for it.
__device__ __forceinline__ void trade(double &x, int &ix, int t, int d, bool low, double *val, int *id) {
    double y;
    int iy;
    if (d < 32) {
        y = __shfl_xor_sync(0xffffffff, x, d);
        iy = __shfl_xor_sync(0xffffffff, ix, d);
    } else {
        val[t] = x;
        id[t] = ix;
        __syncthreads();
        y = val[t ^ d];
        iy = id[t ^ d];
        __syncthreads();
    }
    if (low != before(x, ix, y, iy)) {
        x = y;
        ix = iy;
    }
}
__device__ __forceinline__ void sort_pairs(double &x, int &ix, int t, double *val, int *id, bool reverse) {
#pragma unroll
    for (int w = 2; w <= THREADS; w <<= 1)
#pragma unroll
        for (int d = w / 2; d; d >>= 1)
            trade(x, ix, t, d, ((t & w) == 0) ^ ((t & d) != 0) ^ (w == THREADS && reverse), val, id);
}
__device__ __forceinline__ void merge_pairs(double &x, int &ix, int t, double *val, int *id) {
#pragma unroll
    for (int d = THREADS / 2; d; d >>= 1) trade(x, ix, t, d, (t & d) == 0, val, id);
}
