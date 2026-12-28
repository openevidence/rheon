// One block per row of the selected slab. Columns are accumulated in
// ascending neighbor order. The input order within a tile is the same
// as in the contact screen; the moments are returned in observation order.
extern "C" __global__ void moments(
    const double *x, const int *near, const double *cost,
    double *out, double *shift, double *edge,
    int m, int d, int k, int width, int start, int groups, int train, const int *order
) {
    int at = start + blockIdx.x, i = order ? order[at] : (at % 64) * groups + at / 64;
    if (i >= m) return;
    near += blockIdx.x * width;
    cost += blockIdx.x * width;
    __shared__ double square[1024];
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        double origin = train ? 0. : x[near[0] * d + c];
        double center = 0.;
        #pragma unroll 4
        for (int t = 0; t < k; ++t) center += x[near[t] * d + c] - origin;
        center /= k;
        double total = 0.;
        #pragma unroll 4
        for (int t = 0; t < k; ++t) {
            double delta = (x[near[t] * d + c] - origin) - center;
            total += delta * delta;
        }
        square[c] = total;
        if (train) {
            shift[i * d + c] = x[i * d + c] - center;
            edge[i * d + c] = x[near[k - 1] * d + c];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.;
        for (int j = 0; j < d; ++j) sum += square[j];
        out[4 * i] = cost[k - 2];
        out[4 * i + 1] = cost[k - 1];
        out[4 * i + 2] = width > k ? cost[k] : __longlong_as_double(0x7ff0000000000000ll);
        out[4 * i + 3] = sum / k;
    }
}

// A set bit is one potential reverse neighbor, in the same tile order
// as the contact screen. Check it in the original feature order, with
// no contraction. Each affected ball changes a count by -1, 0 or 1.
extern "C" __global__ void changes(
    const double *x, const double *y, const unsigned long long *mask,
    const double *moments, const double *residual, const double *shift,
    const double *edge, const double *border, const double *previous,
    const double *equal, const double *variance, const double *score,
    int *delta, unsigned *uncertain, int m, int d, int k, int start, int groups,
    int tiles, double error, double rounding, double guard, double zero
) {
    int at = start + blockIdx.x, t = (at % 64) * groups + at / 64;
    if (t >= m) return;
    int block = blockIdx.y * blockDim.x + threadIdx.x;
    int step = 0;
    unsigned long long active = block < tiles ? mask[blockIdx.x * tiles + block] : 0;
    if (active) {
        y += t * d;
        double extra = residual[t];
        double radius = moments[4 * t + 1] + extra;
        double spread = radius > zero ? moments[4 * t + 3] / radius : 1.;
        double bound = min(1., max(0., spread)) + guard;
        while (active) {
            int i = (__ffsll(active) - 1) * tiles + block;
            active &= active - 1;
            double cost = 0.;
            #pragma unroll 4
            for (int c = 0; c < d; ++c) {
                double b = x[i * d + c] - y[c];
                cost += b * b;
            }
            double z = cost + extra;
            if (z > border[i] + error) continue;
            double a = (z < border[i] - error ? 1. : equal[i]) / k;
            double projection = 0., length = 0., magnitude = 0.;
            #pragma unroll 4
            for (int c = 0; c < d; ++c) {
                double v = (edge[i * d + c] - y[c]) * a;
                double p = shift[i * d + c] * v;
                projection += p;
                length += v * v;
                magnitude += fabs(p);
            }
            double gain = a * (z - border[i]), loss = a * a * extra;
            double change = gain - 2. * projection - length - loss;
            double scale = min(border[i], max(previous[i], z));
            double updated = scale > 0. ? (variance[i] + change) / scale : 1.;
            updated = min(1., max(0., updated));
            // If a different reduction order could put this score on
            // the other side of the query, defer it to direct insertion.
            // The score of the query itself is known to a quarter of the
            // guard. So a copy of a cell, whose score is that of the
            // cell but for rounding, lies below the bound for sure.
            double absolute = variance[i] + fabs(gain) + 2. * magnitude + length + loss;
            double width = scale > 0. ? rounding * absolute / scale : 0.;
            if (fabs(updated - bound) <= guard / 2. + width) atomicOr(uncertain + t, 1u);
            step += (updated <= bound) - (score[i] <= bound);
        }
    }
    int sum = __reduce_add_sync(0xffffffffu, step);
    if (threadIdx.x % 32 == 0 && sum) atomicAdd(delta + t, sum);
}
