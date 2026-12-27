// Bound pass and peak balls from above. For a nonnegative squared
// distance, the high 16 bits of its double representation are a
// monotone bin number. Advance to the upper edge of the bin containing
// the desired rank before expanding for rounding. Exact distances are
// compared on the host, including all points at the boundary.
// Four simultaneous queries share each read of a site coordinate.
constexpr int Lanes = 4;
extern "C" __global__ void number(const int *basin, const int *number, int *label, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) label[i] = number[basin[i]];
}
extern "C" __global__ void bins(
    const double *x, const int *owner, const double *point, const int *limits,
    int *counts, int n, int d, int m
) {
    int base = blockIdx.y*Lanes, i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    int id=owner[i];
    double sum[Lanes]={};
    #pragma unroll 2
    for (int c=0;c<d;++c) {
        double z=x[(long long)c*n+i];
        #pragma unroll
        for (int j=0;j<Lanes;++j) {
            double diff=z-point[min(base+j,m-1)*d+c];
            sum[j]=__fma_rn(diff,diff,sum[j]);
        }
    }
    #pragma unroll
    for (int t=0;t<Lanes;++t) {
        int row=base+t;
        if (row<m && id>=limits[4*row] && id<limits[4*row+2]) {
            unsigned bin=unsigned(__double_as_longlong(sum[t]) >> 48);
            atomicAdd(counts+row*32768+bin,1);
        }
    }
}
__device__ int scan(int v) {
    int lane = threadIdx.x % 32;
    #pragma unroll
    for (int j = 1; j < 32; j <<= 1) {
        int z = __shfl_up_sync(0xffffffff, v, j);
        if (lane >= j) v += z;
    }
    return v;
}
// A block covers 32768 bins: 32 consecutive bins per thread.
extern "C" __global__ void cut(const int *hist, double *r, const int *limits, double guard) {
    hist+=blockIdx.x*32768; r+=blockIdx.x; int target=limits[4*blockIdx.x+3];
    __shared__ int offset[32];
    int t = threadIdx.x, l = t % 32, w = t / 32, sum = 0;
    hist += 32 * t;
    for (int j = 0; j < 32; ++j) sum += hist[j];
    int v = scan(sum);
    if (l == 31) offset[w] = v;
    __syncthreads();
    if (!w) {
        int z = offset[l];
        offset[l] = scan(z) - z;
    }
    __syncthreads();
    int end = offset[w] + v;
    if (end < target || end - sum >= target) return;
    int total = end - sum;
    for (int j = 0; j < 32; ++j) {
        total += hist[j];
        if (total >= target) {
            *r = __longlong_as_double((long long)(t * 32 + j + 1) << 48) * guard;
            return;
        }
    }
}

// One ballot each for the pass and the lower peak, in site order.
extern "C" __global__ void select_sites(
    const double *x, const int *owner, const double *point, const double *peak,
    const int *limits, const double *radius,
    unsigned *bits, int *length, int n, int d, int m, int w
) {
    int base = blockIdx.y*Lanes, i=blockIdx.x*blockDim.x+threadIdx.x;
    int a=min(n-1,i), id=owner[a];
    double sum[Lanes]={}, low[Lanes]={};
    unsigned active=0;
    #pragma unroll
    for (int t=0;t<Lanes;++t) {
        int row=base+t;
        if (row<m && id>=limits[4*row] && id<limits[4*row+1]) active|=1u<<t;
    }
    #pragma unroll 2
    for (int c=0;c<d;++c) {
        double z=x[(long long)c*n+a];
        #pragma unroll
        for (int t=0;t<Lanes;++t) {
            int j=min(base+t,m-1)*d+c;
            double diff=z-point[j];
            sum[t]=__fma_rn(diff,diff,sum[t]);
            if (active & (1u<<t)) {
                double y=z-peak[j];
                low[t]=__fma_rn(y,y,low[t]);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<Lanes;++t) {
        int row=base+t;
        if (row>=m) break;
        unsigned keep=__ballot_sync(0xffffffffu,i<n && sum[t]<=radius[row]);
        unsigned first=__ballot_sync(0xffffffffu,i<n && (active&(1u<<t)) && low[t]<=radius[row]);
        if (!(threadIdx.x%32) && i<n) {
            long long p=2LL*row*w+i/32;
            bits[p]=keep;bits[p+w]=first;
            length[p]=__popc(keep);length[p+w]=__popc(first);
        }
    }
}
// Expand only if the list is shorter than the bit vector.
extern "C" __global__ void gather(
    const unsigned *bits, const int *end, int *ids, int w, int words
) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=words) return;
    unsigned mask=bits[k];
    int pos=end[k]-__popc(mask);
    while (mask) {
        ids[pos++]=(k%w)*32+__ffs(mask)-1;
        mask &= mask-1;
    }
}
