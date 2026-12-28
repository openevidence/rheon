// Keep the runner-up as a numerical certificate. Identical winning
// keys have a zero gap even when the tie spans different blocks.
struct Pair {
    double key, second;
    int index;

    __device__ void add(double other, double rival, int row) {
        if (other > key) {
            second = fmax(key, rival);
            key = other;
            index = row;
        } else second = fmax(second, other);
    }
    __device__ void warp() {
        for (int step=16; step; step >>= 1) {
            double a = __shfl_down_sync(0xffffffff, key, step);
            double b = __shfl_down_sync(0xffffffff, second, step);
            int i = __shfl_down_sync(0xffffffff, index, step);
            if ((threadIdx.x & 31) + step < 32) add(a, b, i);
        }
    }
    __device__ void reduce(Pair *slot, double absent) {
        warp();
        if (!(threadIdx.x & 31)) slot[threadIdx.x >> 5] = *this;
        __syncthreads();
        if (threadIdx.x < 32) {
            *this = (threadIdx.x * 32 < blockDim.x) ? slot[threadIdx.x] : Pair{absent, absent, -1};
            warp();
        }
    }
};
static_assert(sizeof(Pair) == 3*sizeof(double));

extern "C" __global__ void improve(
    const double *x, const double *s, double *dist, const int *pick, Pair *peaks,
    int t, int n, int d, double absent
) {
    __shared__ Pair slot[32];
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    Pair u = {absent, absent, -1};
    if (i < n) {
        int j = pick[t];
        double dot = 0.;
        for (int c=0; c<d; ++c) dot = __fma_rn(x[c*n+i], x[c*n+j], dot);
        double p = (s[i]+s[j])-2.*dot;
        if (t) p = fmin(dist[i], p);
        dist[i] = u.key = i == j ? absent : p;
        u.index = i;
    }
    u.reduce(slot, absent);
    if (!threadIdx.x) peaks[blockIdx.x] = u;
}

extern "C" __global__ void choose(
    const Pair *peaks, int *pick, int *fail, int t, int m, double gap, double absent
) {
    __shared__ Pair slot[32];
    Pair u = {absent, absent, -1};
    for (int j=threadIdx.x; j<m; j+=blockDim.x) {
        Pair v = peaks[j];
        u.add(v.key, v.second, v.index);
    }
    u.reduce(slot, absent);
    if (!threadIdx.x) {
        if (!(u.key - u.second > gap)) *fail = 1;
        pick[t+1] = max(u.index, 0);
    }
}

// In the no-overlap case return ordinary ordinal ranks, including
// when a rounded endpoint would itself land on a neighboring value.
extern "C" __global__ void rank_rows(
    const double *data, const double *sorted, double *out, int n,
    double tol, int overlap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = data[i], a = overlap ? x - tol : x;
    int left = 0, right = n;
    while (left < right) {
        int mid = left + (right-left)/2;
        if (sorted[mid] < a) left = mid+1;
        else right = mid;
    }
    if (!overlap) {out[i] = left + 1.; return;}
    int start = left;
    right = n;
    double b = x + tol;
    while (left < right) {
        int mid = left + (right-left)/2;
        if (sorted[mid] <= b) left = mid+1;
        else right = mid;
    }
    out[i] = (double(start) + left + 1.) / 2.;
}

// Whether any two values that follow each other are no farther apart than this.
extern "C" __global__ void close(const double *sorted, int *found, int n, double tol) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 < n && !(sorted[i + 1] - sorted[i] > tol)) *found = 1;
}

// Sums over PIECE cells at a time: of the ranks from their middle, of the squares of these, and of their products with a direction.
extern "C" __global__ void correlate(const double *rank, const double *direction, double *out, int n, double middle) {
    int piece = blockIdx.x * blockDim.x + threadIdx.x;
    if (piece >= (n + PIECE - 1) / PIECE) return;
    double total = 0., square = 0., product = 0.;
    for (int i = piece * PIECE; i < min(n, (piece + 1) * PIECE); ++i) {
        double r = rank[i] - middle;
        total += r;
        square += r * r;
        product += r * direction[i];
    }
    out[3 * piece] = total;
    out[3 * piece + 1] = square;
    out[3 * piece + 2] = product;
}
