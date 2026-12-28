// A mixture of centers with the same variance everywhere, for many cells. See `conditional`.

#define LOWEST -__longlong_as_double(0x7ff0000000000000ll)
#define EACH(count)                                                          \
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;         \
    if (at >= (count)) return;

// The log of how likely a cell belongs to each center, and in the last column that of its likelihood. The best geometric
// score is taken off before the priors are added: at nearly no variance it dwarfs them.
extern "C" __global__ void posteriors(const double *x, const double *scaled, const double *bias, const double *prior, double *a,
                                      long long n, int d, int k) {
    EACH(n)
    const double *cell = x + at * d;
    double *row = a + at * (k + 1), best = LOWEST, peak = LOWEST, s = 0.;
    for (int j = 0; j < k; ++j) {
        double v = 0.;
        for (int c = 0; c < d; ++c) v = __fma_rn(scaled[j * d + c], cell[c], v);
        row[j] = v += bias[j];
        best = fmax(best, v);
    }
    for (int j = 0; j < k; ++j) peak = fmax(peak, row[j] = row[j] - best + prior[j]);
    for (int j = 0; j < k; ++j) s += exp(row[j] -= peak);
    s = log(s);
    for (int j = 0; j < k; ++j) row[j] -= s;
    row[k] = best + (peak + s);
}

// From logs to numbers on a scale of its own for every center, whose largest one is one.
extern "C" __global__ void relative(double *a, const double *shift, long long n, int k) {
    EACH(n * k)
    double *v = a + at / k * (k + 1) + at % k;
    *v = exp(*v - shift[at % k]);
}

// The squares of a row, each with a number for its column added before, divided by their sum.
extern "C" __global__ void shares(double *x, const double *more, long long n, int d) {
    EACH(n)
    double *row = x + at * d, sum = 0.;
    for (int c = 0; c < d; ++c) {
        double v = row[c] + more[c];
        sum += row[c] = v * v;
    }
    for (int c = 0; c < d; ++c) row[c] /= sum;
}

// For the cells of a piece: how much the squared distance to the center varies with the center, once as a share of the
// whole scatter and once in units of the scatter along every axis; and the mean of the latter times the mean squared
// distance from that center to all others.
extern "C" __global__ void spread(const double *x, const double *p, const double *center, const double *share,
                                  const double *between, double *out, long long n, int d, int k) {
    EACH(n)
    const double *cell = x + at * d, *q = p + at * k;
    double first = 0., second = 0., square = 0., whole = 0., both = 0.;
    for (int pass = 0; pass < 2; ++pass)
        for (int j = 0; j < k; ++j) {
            double raw = 0., dist = 0.;
            for (int c = 0; c < d; ++c) {
                double v = cell[c] - center[j * d + c];
                dist += v * v;
                raw += share[c] * v * v;
            }
            if (!pass) {
                first += q[j] * raw;
                second += q[j] * dist;
                double far = 0.;
                for (int i = 0; i < k; ++i) far += q[i] * between[i * k + j];
                both += q[j] * dist * far;
            } else {
                square += q[j] * (raw - first) * (raw - first);
                whole += q[j] * (dist - second) * (dist - second);
            }
        }
    out[at * 3] = square;
    out[at * 3 + 1] = whole;
    out[at * 3 + 2] = both;
}
