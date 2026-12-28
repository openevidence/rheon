// A step of a walk on a graph with weights of type WEIGHT for vectors of type VECTOR. Sums over cells are made in double
// precision, over strips of rows.
using V = VECTOR;
using W = WEIGHT;

// So many numbers of a row, which a thread reads at once.
template <typename T, int Count> struct Few;
template <> struct Few<float, 2> { using type = float2; };
template <> struct Few<float, 4> { using type = float4; };
template <> struct Few<double, 2> { using type = double2; };
__device__ __forceinline__ void add(float2 &s, float w, float2 v) {
    s.x += w * v.x;
    s.y += w * v.y;
}
__device__ __forceinline__ void add(double2 &s, double w, double2 v) {
    s.x += w * v.x;
    s.y += w * v.y;
}
__device__ __forceinline__ void add(float4 &s, float w, float4 v) {
    s.x += w * v.x;
    s.y += w * v.y;
    s.z += w * v.z;
    s.w += w * v.w;
}
// Weights 4 q to 4 q + 3.
__device__ __forceinline__ void four(const float *weight, int q, float *w) {
    float4 v = ((const float4 *)weight)[q];
    w[0] = v.x;
    w[1] = v.y;
    w[2] = v.z;
    w[3] = v.w;
}
__device__ __forceinline__ void four(const double *weight, int q, double *w) {
    double2 u = ((const double2 *)weight)[2 * q], v = ((const double2 *)weight)[2 * q + 1];
    w[0] = u.x;
    w[1] = u.y;
    w[2] = v.x;
    w[3] = v.y;
}

// before := scale P now + shift now - before, without the last term at first, and what both have in common, column by
// column: now' before and before' before. It is added to the sum of all steps, after that is divided by `fade`. Rows may
// have a shift of their `own`.
//
// What limits this is how many reads a processor can issue. So a row of the graph is filled up to a multiple of four edges
// and read four at a time, and a thread takes Count columns. Lanes of them share the edges they read. The warps of a block
// take the rows of a strip in turns: rows that are read at the same time are near each other.
extern "C" __global__ void step(const int *ptr, const int *col, const W *weight, const V *now, V *before, double *common, V *total,
                                const double *own_shift, int n, int width, double scale, double shift, double fade, int first) {
    using F = typename Few<V, COUNT>::type;
    constexpr int Lanes = LANES, Count = COUNT, Tile = Lanes * Count, groups = 32 / Lanes, warps = THREADS / 32;
    __shared__ double part[warps][2][Tile];
    int strip = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, own = lane % Lanes * Count, c = blockIdx.y * Tile + own;
    double both[Count] = {}, square[Count] = {};
    for (int row = strip * STRIP + warp; row < min(n, (strip + 1) * STRIP); row += warps) {
        F sum = {};
        if (c < width) {
            const V *x = now + c;
            for (int q = ptr[row] / 4 + lane / Lanes; q < ptr[row + 1] / 4; q += groups) {
                int4 id = ((const int4 *)col)[q];
                W w[4];
                four(weight, q, w);
                F a = *(const F *)(x + (size_t)id.x * width), b = *(const F *)(x + (size_t)id.y * width);
                F d = *(const F *)(x + (size_t)id.z * width), e = *(const F *)(x + (size_t)id.w * width);
                add(sum, w[0], a);
                add(sum, w[1], b);
                add(sum, w[2], d);
                add(sum, w[3], e);
            }
        }
        V *s = (V *)&sum;
#pragma unroll
        for (int k = 0; k < Count; ++k)
#pragma unroll
            for (int h = 16; h >= Lanes; h /= 2) s[k] += __shfl_down_sync(0xffffffffu, s[k], h);
        if (c >= width || lane >= Lanes) continue;
        size_t i = (size_t)row * width + c;
        F x = *(const F *)(now + i), y = *(const F *)(before + i), all = {};
        if (total) all = *(const F *)(total + i);
        V more = own_shift ? own_shift[row] : shift;
#pragma unroll
        for (int k = 0; k < Count; ++k) {
            V u = ((V *)&x)[k], v = V(scale) * s[k] + more * u;
            if (!first) v -= ((V *)&y)[k];
            ((V *)&y)[k] = v;
            ((V *)&all)[k] = ((V *)&all)[k] / V(fade) + v;
            both[k] += double(u) * double(v);
            square[k] += double(v) * double(v);
        }
        *(F *)(before + i) = y;
        if (total) *(F *)(total + i) = all;
    }
    if (!common) return;
    if (lane < Lanes)
        for (int k = 0; k < Count; ++k) {
            part[warp][0][own + k] = both[k];
            part[warp][1][own + k] = square[k];
        }
    __syncthreads();
    int t = threadIdx.x, column = blockIdx.y * Tile + t % Tile;
    if (t >= 2 * Tile || column >= width) return;
    double sum = 0.;
    for (int a = 0; a < warps; ++a) sum += part[a][t / Tile][t % Tile];
    common[((size_t)strip * 2 + t / Tile) * width + column] = sum;
}
