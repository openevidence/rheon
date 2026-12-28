// Cells in balls around passes and peaks. They lie in tiles, with a box around each. No cell is nearer to a point than its
// box or farther than the far side of it, as rounded sums of squares too: each term is as large, and rounding keeps the order.
//
// Bound pass and peak balls from above. For a nonnegative squared
// distance, the high 16 bits of its double representation are a
// monotone bin number. Advance to the upper edge of the bin containing
// the desired rank before expanding for rounding. Exact distances are
// compared on the host, including all points at the boundary.
constexpr int Bins = 32768, Lanes = LANES, Tile = TILE;
__device__ int bin(double squared) { return unsigned(__double_as_longlong(squared) >> 48); }
__device__ bool in(int label, const int *range) { return label >= range[0] && label < range[1]; }
__device__ double distance(const double *cell, const double *point, int d) {
    double sum = 0.;
    for (int c=0;c<d;++c) {
        double diff = cell[c]-point[c];
        sum = __fma_rn(diff,diff,sum);
    }
    return sum;
}

extern "C" __global__ void number(const int *basin, const int *number, const int *order, int *label, int *place, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) {
        label[i] = number[basin[i]];
        place[i] = number[basin[order[i]]];
    }
}

// As many cells of its pieces as a tile holds are no farther from a pass than the far side of its box. `Lanes` passes share a look at a box.
extern "C" __global__ void spread(
    const double *low, const double *high, const int *label, const double *point, const int *range,
    int *counts, int n, int d, int m, int tiles
) {
    int base = blockIdx.y*Lanes, tile = blockIdx.x*blockDim.x + threadIdx.x;
    if (tile>=tiles) return;
    double far[Lanes]={};
    int own[Lanes]={};
    for (int c=0;c<d;++c) {
        double lo=low[c*tiles+tile], hi=high[c*tiles+tile];
        #pragma unroll
        for (int j=0;j<Lanes;++j) {
            double p=point[min(base+j,m-1)*d+c], a=fmax(p-lo,hi-p);
            far[j]=__fma_rn(a,a,far[j]);
        }
    }
    for (int i=tile*Tile;i<min(n,(tile+1)*Tile);++i) {
        int id=label[i];
        #pragma unroll
        for (int j=0;j<Lanes;++j) own[j]+=in(id,range+2*min(base+j,m-1));
    }
    #pragma unroll
    for (int j=0;j<Lanes;++j) if (base+j<m && own[j]) atomicAdd(counts+(base+j)*Bins+bin(far[j]),own[j]);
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
extern "C" __global__ void cut(const int *hist, double *r, const int *count, double guard) {
    hist+=blockIdx.x*Bins; r+=blockIdx.x; int target=count[blockIdx.x];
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

// One ballot for every point: which boxes are near enough. The warps are those of 32 boxes.
extern "C" __global__ void reach(
    const double *low, const double *high, const double *point, const double *radius,
    unsigned *bits, int *length, int d, int m, int tiles
) {
    int base = blockIdx.y*Lanes, i = blockIdx.x*blockDim.x + threadIdx.x, tile = min(i,tiles-1);
    double near[Lanes]={};
    for (int c=0;c<d;++c) {
        double lo=low[c*tiles+tile], hi=high[c*tiles+tile];
        #pragma unroll
        for (int j=0;j<Lanes;++j) {
            double p=point[min(base+j,m-1)*d+c], a=fmax(0.,fmax(lo-p,p-hi));
            near[j]=__fma_rn(a,a,near[j]);
        }
    }
    #pragma unroll
    for (int j=0;j<Lanes;++j) {
        int row=base+j;
        if (row>=m) break;
        unsigned keep=__ballot_sync(0xffffffffu,i<tiles && near[j]<=radius[row]);
        if (!(threadIdx.x%32) && i<tiles) {
            int p=row*((tiles+31)/32)+i/32;
            bits[p]=keep;
            length[p]=__popc(keep);
        }
    }
}
// The numbers of all marked bits, and the row each is from.
extern "C" __global__ void gather(const unsigned *bits, const int *end, int *ids, int *rows, int w, int words) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=words) return;
    unsigned mask=bits[k];
    for (int pos=end[k]-__popc(mask);mask;mask&=mask-1,++pos) {
        ids[pos]=(k%w)*32+__ffs(mask)-1;
        rows[pos]=k/w;
    }
}
// The distances from a pass of the cells of its pieces in all tiles near enough.
extern "C" __global__ void bins(
    const int *tile, const int *row, const double *x, const int *label, const int *range, const double *point,
    int *counts, int n, int d, int pairs
) {
    long long at = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (at >= (long long)pairs*Tile) return;
    int r = row[at/Tile], i = tile[at/Tile]*Tile + at%Tile;
    if (i<n && in(label[i],range+2*r)) atomicAdd(counts + r*Bins + bin(distance(x + (size_t)i*d, point + r*d, d)), 1);
}
// One ballot for every half of a tile: which of its cells are in the ball, and in the pieces that are asked for.
extern "C" __global__ void inside(
    const int *tile, const int *row, const double *x, const int *label, const int *range, const double *point,
    const double *radius, unsigned *bits, int *length, int n, int d, int pairs
) {
    long long at = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (at >= (long long)pairs*Tile) return;
    int r = row[at/Tile], i = tile[at/Tile]*Tile + at%Tile;
    unsigned keep = __ballot_sync(0xffffffffu, i<n && in(label[i],range+2*r) && distance(x + (size_t)i*d, point + r*d, d) <= radius[r]);
    if (at%32) return;
    bits[at/32] = keep;
    length[at/32] = __popc(keep);
}
extern "C" __global__ void cells(const unsigned *bits, const int *end, const int *tile, const int *order, int *ids, int words) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=words) return;
    unsigned mask=bits[k];
    for (int pos=end[k]-__popc(mask);mask;mask&=mask-1,++pos)
        ids[pos]=order[tile[k/(Tile/32)]*Tile + k%(Tile/32)*32 + __ffs(mask)-1];
}
