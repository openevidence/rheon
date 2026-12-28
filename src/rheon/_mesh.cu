// A row of k nominations holds their numbers, three bytes for each: they lie below 2^24.
using Index = unsigned char;
constexpr int Tile = TILE;
constexpr unsigned All = 0xffffffffu;

extern "C" __global__ void pack(
    const int *ids, const double *distance, Index *dest, double *cut, Index *split, int *next,
    int n, int k, int start, int groups, int rows, double zero, double tol, const int *order
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * k) return;
    int row = i / k, j = i % k, q = start + row;
    int a = order ? order[q] : (q % Tile) * groups + q / Tile;
    if (a >= n) return;
    int offset = row * (k + 1), id = ids[offset + j];
    Index *to = dest + ((long long)a * k + j) * 3;
    to[0] = id;
    to[1] = id >> 8;
    to[2] = id >> 16;
    if (!j) {
        double p = distance[offset + k-1], r = distance[offset + k];
        if (p <= zero) p = 0.;
        if (r <= zero) r = 0.;
        if (next) next[a] = ids[offset+k];
        cut[a] = p;
        split[a] = r - p <= tol;
    }
}

// Same distance as in select_pairs: each subtraction, product and
// addition rounded separately, in feature order. No distance is coded.
__device__ double separation(const double *x, int a, int b, int d, double zero) {
    double sum = 0.;
#pragma unroll 4
    for (int j = 0; j < d; ++j) {
        double v = x[a*d+j] - x[b*d+j];
        sum += v * v;
    }
    return sum <= zero ? 0. : sum;
}

__device__ int unpack(const Index *list, int i, int j, int k) {
    const Index *p = list + ((long long)i * k + j) * 3;
    return p[0] | p[1] << 8 | p[2] << 16;
}

// Parent pointers only decrease. Components meet at the least site ID.
__device__ void merge(int *parent, int a, int b) {
    while (a != b) {
        int high = max(a, b), low = min(a, b);
        int old = atomicCAS(parent+high, high, low);
        if (old == high) break;
        a = old;
        b = low;
    }
}

extern "C" __global__ void connect_sites(
    const Index *list, const Index *eligible, int *parent, int n, int k
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n*k && eligible[i/k]) merge(parent, i/k, unpack(list, i/k, i%k, k));
}

extern "C" __global__ void prefix(
    const Index *list, const int *next, const double *x, int *out, double *distance,
    int d, int k, int count, int start, int rows
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows*count) return;
    int a = start + i/count, j = i%count;
    int b = j == k ? next[a] : unpack(list, a, j, k);
    out[i] = b;
    distance[i] = separation(x, a, b, d, 0.);
}

// Rows with a fractional last shell replace their k nominations with a
// sparse table. Their IDs are in increasing order for reverse lookups.
struct Shells {
    const int *ptr, *id;
    const double *value;
    __device__ bool split(int i) const {return ptr[i+1] > ptr[i];}
    __device__ int count(int i, int k) const {return split(i) ? ptr[i+1]-ptr[i] : k;}
    __device__ int at(const Index *list, int i, int j, int k) const {
        if (split(i)) return id[ptr[i]+j];
        return unpack(list, i, j, k);
    }
    __device__ double weight(int i, int j) const {
        int low = ptr[i], end = ptr[i+1], high = end;
        while (low < high) {
            int mid = low + (high-low)/2;
            if (id[mid] < j) low = mid+1;
            else high = mid;
        }
        return low < end && id[low] == j ? value[low] : 0.;
    }
};

// The squared radius decides membership unless a shell was split.
// Append just those incoming edges not already in the receiving row.
// During counting, link component roots monotonically to smaller IDs.
extern "C" __global__ void neighbors(
    const Index *list, const double *x, const double *cut,
    const int *p, const int *j, const double *v, int *parent,
    int *offset, int *cursor, int *col, int n, int d, int k, double zero, int count
) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (a >= n) return;
    Shells shells = {p, j, v};
    int width = shells.count(a, k);
    for (int i = t; i < width; i += 32) {
        int b = shells.at(list, a, i, k);
        bool back = shells.split(b) ? shells.weight(b, a) > 0.
                                   : separation(x, a, b, d, zero) <= cut[b];
        if (!count) col[offset[a]+i] = b;
        if (!back) {
            int slot = atomicAdd(cursor+b, 1);
            if (!count) col[slot] = a;
        }
        if (count && (!back || a < b)) merge(parent, a, b);
    }
}

// Atomic placement does not choose a floating point summation order.
// Sort every row before computing any weights. A heap also handles
// vertices with more incoming links than a block can hold.
__device__ void sift(int *x, int root, int length) {
    int v = x[root];
    while (root < length/2) {
        int child = 2*root + 1;
        if (child+1 < length && x[child] < x[child+1]) ++child;
        if (x[child] <= v) break;
        x[root] = x[child];
        root = child;
    }
    x[root] = v;
}

extern "C" __global__ void order(const int *ptr, int *col) {
    int i = blockIdx.x, t = threadIdx.x, n = ptr[i+1] - ptr[i];
    int *x = col + ptr[i];
    if (n > blockDim.x) {
        if (t) return;
        for (int a = n/2; a; --a) sift(x, a-1, n);
        for (int a = n-1; a; --a) {
            int v = x[0];
            x[0] = x[a];
            x[a] = v;
            sift(x, 0, a);
        }
        return;
    }
    int id = t < n ? x[t] : 2147483647;
    __shared__ int swap[1024];
    for (int m = 2; m/2 < n; m *= 2) {
        for (int h = m/2; h; h /= 2) {
            int peer;
            if (h < 32) peer = __shfl_xor_sync(All, id, h);
            else {
                swap[t] = id;
                __syncthreads();
                peer = swap[t^h];
                __syncthreads();
            }
            bool low = ((t&m) == 0) ^ ((t&h) != 0);
            id = low ? min(id, peer) : max(id, peer);
        }
    }
    if (t < n) x[t] = id;
}

extern "C" __global__ void weights(
    const int *ptr, const int *col, const double *x, const double *cut,
    const double *radius, const int *p, const int *j, const double *values,
    double *weight, double *degree, int n, int d, double zero
) {
    Shells shells = {p, j, values};
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (i >= n) return;
    double sum = 0.;
    for (int f = ptr[i]+t; f < ptr[i+1]; f += 32) {
        int b = col[f];
        if (b >= n) {                   // a place that is left at the end of a row
            weight[f] = 0.;
            continue;
        }
        double z = separation(x, i, b, d, zero);
        double variance = (radius[i]*radius[i] + radius[b]*radius[b]) * .5;
        double base = z == 0. ? 1. : exp(-z/variance);
        double a = shells.split(i) ? shells.weight(i, b) : (z <= cut[i] ? base : 0.);
        double c = shells.split(b) ? shells.weight(b, i) : (z <= cut[b] ? base : 0.);
        weight[f] = .5*(a+c);
        sum += weight[f];
    }
#pragma unroll
    for (int h = 16; h; h >>= 1) sum += __shfl_down_sync(All, sum, h);
    if (!t) degree[i] = sum;
}

extern "C" __global__ void scale(
    const int *ptr, int *col, double *w, const double *inv, int n
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (i < n)
        for (int f = ptr[i]+t; f < ptr[i+1]; f += 32)
            if (col[f] >= n) col[f] = i;
            else w[f] *= inv[col[f]]*inv[i];
}

// Density order uses only the radius at one rank, not an edge table.
extern "C" __global__ void level(
    const Index *list, const double *x, double *squared,
    int n, int d, int width, int k, double zero
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = unpack(list, i, k-1, width);
        squared[i] = separation(x, i, j, d, zero);
    }
}

extern "C" __global__ void ascent(
    const Index *list, const int *rank, int *up, int n, int width, int k
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n*k) return;
    int i = e/k, j = unpack(list, i, e%k, width);
    if (rank[i] > rank[j]) atomicMin(up+i, rank[j]);
    else atomicMin(up+j, rank[i]);
}

extern "C" __global__ void links(
    const Index *list, const int *rank, const int *label,
    unsigned long long *best, int n, int width, int k
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n*k) return;
    int i = e/k, j = unpack(list, i, e%k, width);
    int a = label[i], b = label[j];
    if (a != b) {
        unsigned long long key = (unsigned long long)max(rank[i],rank[j])*n + min(rank[i],rank[j]);
        atomicMin(best+a, key);
        atomicMin(best+b, key);
    }
}

// Row means on the original ordered k nominations. The contiguous
// scalar reduction has eight accumulators and a short tail (k <= 128);
// along a strided feature axis the reference accumulates in order.
// Rows with a split shell use the complete sparse distribution instead.
extern "C" __global__ void average(
    const Index *list, const int *ptr, const int *col, const double *mass,
    const double *x, double *y, int n, int k, int d, double fraction
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n*d) return;
    int i = t/d, c = t%d;
    double sum = 0.;
    if (ptr[i+1] > ptr[i]) {
        for (int j = ptr[i]; j < ptr[i+1]; ++j)
            sum += mass[j] * x[col[j]*d+c];
    } else {
        int j = 0;
        if (d == 1 && k >= 8) {
            double v[8] = {};
            for (; j+7 < k; j += 8) {
#pragma unroll
                for (int s = 0; s < 8; ++s) v[s] += x[unpack(list, i, j+s, k)];
            }
            sum = ((v[0]+v[1])+(v[2]+v[3])) + ((v[4]+v[5])+(v[6]+v[7]));
        }
        for (; j < k; ++j) sum += x[unpack(list, i, j, k)*d+c];
        sum /= double(k);
    }
    y[t] = fraction == 1. ? sum : (1.-fraction)*x[t] + fraction*sum;
}

// Reciprocal nominations produce two directed entries of the mutual
// graph. Count and merge first; in the next pass each warp writes only
// to its row. A split shell supersedes the stored k names in that row.
extern "C" __global__ void mutual(
    const Index *list, const double *x, const double *cut,
    const int *p, const int *col, const double *v, int *parent,
    int *ptr, int *out, int n, int d, int k, double zero, int count
) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (a >= n) return;
    Shells shells = {p, col, v};
    int width = shells.count(a, k), position = count ? 0 : ptr[a];
    for (int start = 0; start < width; start += 32) {
        int at = start+t;
        int b = at < width ? shells.at(list, a, at, k) : a;
        bool back = at < width && (shells.split(b) ? shells.weight(b, a) > 0.
                                      : separation(x, a, b, d, zero) <= cut[b]);
        unsigned take = __ballot_sync(All, back);
        if (back) {
            if (count) {
                if (a < b) merge(parent, a, b);
            } else out[position + __popc(take & ((1u << t)-1u))] = b;
        }
        position += __popc(take);
    }
    if (count && !t) ptr[a] = position;
}

// The outgoing bound of either endpoint can be set by a nomination
// from the other. Collect both directions if either bound admits it;
// the final comparisons, including pairs near ties, are on the host.
extern "C" __global__ void outgoing(
    const Index *list, const double *x, const int *label, double *limit,
    int *count, int *origin, int *target, double *cost,
    int n, int d, int k, double zero, int capacity
) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n*k) return;
    int i = at/k, j = unpack(list, i, at%k, k), a = label[i], b = label[j];
    if (a == b) return;
    double z = separation(x, i, j, d, zero);
    if (!capacity) {
        // Unsigned bit order and value order agree for nonnegative doubles.
        auto key = (unsigned long long)__double_as_longlong(z);
        atomicMin((unsigned long long*)(limit+a), key);
        atomicMin((unsigned long long*)(limit+b), key);
    } else if (z <= max(limit[a], limit[b])) {
        int slot = atomicAdd(count, 1);
        if (slot < capacity) {
            origin[slot] = i;
            target[slot] = j;
            cost[slot] = z;
        }
    }
}

extern "C" __global__ void affinities(
    const int *ptr, const int *col, const double *x, const double *radius,
    double *w, int n, int d, double zero
) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (a >= n) return;
    for (int s = ptr[a]+t; s < ptr[a+1]; s += 32) {
        int b = col[s];
        double z = separation(x, a, b, d, zero);
        double scale = (radius[a]*radius[a] + radius[b]*radius[b]) * .5;
        w[s] = z == 0. ? 1. : exp(-z/scale);
    }
}

// Replace a direction by its exact shell weight before taking the
// minimum. If both shells were split, neither uses the ordinary weight.
extern "C" __global__ void fractional(
    const int *ptr, const int *col, double *w,
    const int *p, const int *id, const double *mass, int n
) {
    int a = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (a >= n) return;
    Shells shells = {p, id, mass};
    for (int s = ptr[a]+t; s < ptr[a+1]; s += 32) {
        int b = col[s];
        if (shells.split(a) || shells.split(b)) {
            double u = shells.split(a) ? shells.weight(a, b) : w[s];
            double v = shells.split(b) ? shells.weight(b, a) : w[s];
            w[s] = min(u, v);
        }
    }
}

// Distinct upper-triangle edges in the same order as a stable sort of
// their depths. Scan only these edges, updating both incident cuts.
using Pass = unsigned long long;
constexpr Pass Missing = ~Pass(0);

extern "C" __global__ void terminal_cuts(
    const int *ptr, const int *col, const long long *depth,
    const int *label, Pass *best, int n
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x & 31;
    if (i >= n) return;
    int a = label[i];
    Pass own = Missing;
    for (int k = ptr[i]+t; k < ptr[i+1]; k += 32) {
        int j = col[k];
        if (i < j) {
            int b = label[j];
            if (a != b) {
                Pass key = (Pass(max(depth[i], depth[j]))*n + i)*n + j;
                own = min(own, key);
                atomicMin(best+b, key);
            }
        }
    }
#pragma unroll
    for (int h = 16; h; h >>= 1) own = min(own, __shfl_down_sync(All, own, h));
    if (!t && own != Missing) atomicMin(best+a, own);
}

// A component chooses its least outgoing edge. A directed cycle of
// length >2 would require strictly decreasing keys around the cycle.
// Emit a mutually chosen edge once; its lower root remains a root.
extern "C" __global__ void terminal_join(
    const Pass *best, const int *label, int *parent, Pass *tree, int *count, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    parent[i] = label[i];
    Pass key = best[i];
    if (key == Missing) return;
    int u = (key/n)%n, v = key%n;
    int other = label[u] == i ? label[v] : label[u];
    if (i < other && best[other] == key) return;
    parent[i] = other;
    int slot = atomicAdd(count, 1);
    if (slot < n) tree[slot] = key;
}

extern "C" __global__ void double_path(const int *parent, int *out, int *changed, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = parent[i], q = parent[p];
    out[i] = q;
    if (q != p) atomicExch(changed, 1);
}

// A crossing edge has no entry among the reciprocal contacts. After
// arranging each row in column order, recover its slot for the stored
// bridge weight (the ordinary neighborhood affinity does not apply).
extern "C" __global__ void locate(
    const int *ptr, const int *col, const int *a, const int *b,
    int *out, int count
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int i = a[k], j = b[k];
    int first = ptr[i], end = ptr[i+1];
    while (first < end) {
        int middle = first + (end-first)/2;
        if (col[middle] < j) first = middle+1;
        else end = middle;
    }
    out[k] = (first < ptr[i+1] && col[first] == j) ? first : -1;
}
