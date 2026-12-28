// The products of the columns of a table of type LEFT and one of type RIGHT, in double precision.

// Four numbers of a row: at once if there are as many and the table is `even`, that is if the rows of it are aligned.
__device__ __forceinline__ void load(const float *from, bool even, int have, float *to) {
    if (even && have >= 4) {
        *(float4 *)to = *(const float4 *)from;
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) to[k] = k < have ? from[k] : 0.f;
}
__device__ __forceinline__ void load(const double *from, bool even, int have, double *to) {
    if (even && have >= 4) {
        *(double2 *)to = *(const double2 *)from;
        *(double2 *)(to + 2) = *(const double2 *)(from + 2);
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) to[k] = k < have ? from[k] : 0.;
}

// a'b for `piece` rows. A thread has four columns of a and eight of b, and `turns` threads that have the same ones take
// the rows in turns. Products of two singles are summed in single precision over four rows only.
template <typename A, typename B> struct Sum { using type = double; };
template <> struct Sum<float, float> { using type = float; };
using A = LEFT;
using B = RIGHT;

extern "C" __global__ void cross(const A *a, int columns, int pitch, const B *b, int width, int other, double *out, int n, int piece,
                                 int tall, int wide, int turns, int even) {
    int t = threadIdx.x, own = t % turns, group = t / turns;
    int first = (blockIdx.y * tall + group % tall) * 4, base = (blockIdx.z * wide + group / tall) * 8;
    if (first >= columns || base >= width) return;
    int begin = blockIdx.x * piece, end = min(n, begin + piece);
    double sum[4][8] = {};
    for (int row = begin + own; row < end; row += 4 * turns) {
        typename Sum<A, B>::type four[4][8] = {};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int at = row + s * turns;
            if (at >= end) break;
            __align__(16) A v[4];
            __align__(16) B w[8];
            const B *with = b + (size_t)at * other + base;
            load(a + (size_t)at * pitch + first, even & 1, columns - first, v);
            load(with, even & 2, width - base, w);
            if (base + 4 < width) load(with + 4, even & 2, width - base - 4, w + 4);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) four[i][j] += v[i] * w[j];
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) sum[0][i] += four[0][i];
    }
    unsigned mask = turns == 32 ? 0xffffffffu : (((1u << turns) - 1u) << ((t & 31) & ~(turns - 1)));
    for (int h = turns / 2; h; h /= 2)
#pragma unroll
        for (int i = 0; i < 32; ++i) sum[0][i] += __shfl_down_sync(mask, sum[0][i], h);
    if (own) return;
    double *to = out + ((size_t)blockIdx.x * columns + first) * width + base;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (first + i < columns && base + j < width) to[i * width + j] = sum[i][j];
}
