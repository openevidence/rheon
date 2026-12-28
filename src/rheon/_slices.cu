// All sites of a planned pass. The host uses counts only when every
// certificate, including component identity, succeeds. No kernel tests a dip.
// See _slices.py for the roundoff bounds. Host signed indices and sums fit
// because a batch holds at most one block of double distances.

typedef long long Int;

// The cells of a ball are dealt out to several blocks: `job` holds the ball of every block, its number among those of this
// ball, and how many these are. In a block every thread has one cell, or it has one axis of a cell and as many cells as
// fit have their axes side by side.
struct Deal {
    int row, axis, first, step;
    __device__ Deal(const int *job, int d) {
        int side = blockDim.x / d, t = threadIdx.x;
        job += 3 * blockIdx.x;
        row = job[0];
        axis = t % d;
        first = t / d < side ? job[1] * side + t / d : 0x7fffffff;
        step = job[2] * side;
    }
};
#define DEAL(j, deal, lo, hi) for (Int j = (Int)(lo) + deal.first; j < (hi); j += deal.step)

// Separate a pass's members, its neighbors and its lower peak. Radial
// keys drop a few low bits; verify the proposed order on the full words.
extern "C" __global__ void keys(const int *job, const double *x, const int *label, const int *site, const int *end,
                                const double *point, const double *peak, const int *limits, double *dst,
                                unsigned long long *key, int d, int bits, int *group) {
    Deal own(job, 1);
    int r = own.row, low = r & 1;
    const double *ref = (low ? peak : point) + (r >> 1) * d;
    DEAL(a, own, r ? end[r - 1] : 0, end[r]) {
        int i = site[a], marker = label[i];
        double s = 0.;
        for (int c = 0; c < d; ++c) {
            double u = x[(Int)i * d + c] - ref[c];
            s = __fma_rn(u, u, s);
        }
        int own = marker >= limits[4 * (r >> 1)] && marker < limits[4 * (r >> 1) + 2];
        int tag = 3 * (r >> 1) + (low ? 2 : !own);
        dst[a] = s;
        group[a] = tag;
        key[a] = ((unsigned long long)tag << (64 - bits)) +
                 ((unsigned long long)__double_as_longlong(s) >> bits);
    }
}
extern "C" __global__ void arrange(const int *site, const double *dist, const long long *order, int *ids,
                                   double *sorted, const int *group, int *tags, int count) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < count) {
        int s = order[a];
        ids[a] = site[s];
        sorted[a] = dist[s];
        tags[a] = group[s];
    }
}
extern "C" __global__ void segments(const int *group, const long long *order, int *begin, int rows,
                                    int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > rows) return;
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (group[order[mid]] < t)
            lo = mid + 1;
        else
            hi = mid;
    }
    begin[t] = lo;
}
__device__ int take_until(const double *sorted, int lo, int hi, double cut) {
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (sorted[mid] <= cut)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
// Both sides together must fill precisely the requested rank. The order
// inside a ball does not matter.
extern "C" __global__ void radius(const int *begin, const int *limits, const double *sorted,
                                  double *squared, int *rows, int *bad, double same, double guard,
                                  double tiny) {
    int r = blockIdx.x, top = limits[4 * r + 3], lo = begin[3 * r], hi = begin[3 * r + 1];
    if (hi - lo < top) {
        if (!threadIdx.x) bad[r] = 1;
        return;
    }
    double a = sorted[lo + top - 1], rad = a / same;
    if (!(rad > sqrt(tiny) && rad < sqrt(1. / tiny)) ||
        (hi - lo > top && sorted[lo + top] * same <= a * (1 + guard))) {
        if (!threadIdx.x) bad[r] = 1;
        return;
    }

    for (int g = 0; g < 3; ++g) {
        int first = begin[3 * r + g], end = begin[3 * r + g + 1],
            stop = take_until(sorted, first, end, rad);
        if (!threadIdx.x) {
            rows[6 * r + 2 * g] = first;
            rows[6 * r + 2 * g + 1] = stop;
        }
        int error = 0;
        for (int t = first + threadIdx.x; t < end; t += blockDim.x) {
            double d = sorted[t];
            if (t < stop) {
                if (!(d < rad * (1 - guard)) || (g == 0 && d > a)) error = 1;
            } else if (!(d > rad * (1 + guard)))
                error = 1;
        }
        if (error) atomicExch(bad + r, 1);
    }
    if (!threadIdx.x) {
        if (rows[6 * r + 1] - lo != top || rows[6 * r + 5] <= rows[6 * r + 4]) atomicExch(bad + r, 1);
        squared[r] = rad;
    }
}

constexpr int Threads = 128;
__device__ void add(Int *to, Int v) { atomicAdd((unsigned long long *)to, (unsigned long long)v); }
__device__ double sum_warp(double a) {
    for (int j = 16; j; j /= 2) a += __shfl_down_sync(0xffffffff, a, j);
    return a;
}
// The sum over all threads, for the first one.
__device__ double add_all(double a) {
    __shared__ double partial[4];
    int t = threadIdx.x;
    a = sum_warp(a);
    if (!(t % 32)) partial[t / 32] = a;
    __syncthreads();
    a = sum_warp(t < 4 ? partial[t] : 0.);
    __syncthreads();
    return a;
}
__device__ double least(double a) {
    __shared__ double all[Threads];
    int t = threadIdx.x;
    all[t] = a;
    __syncthreads();
    for (int b = Threads / 2; b; b /= 2) {
        if (t < b) all[t] = fmin(all[t], all[t + b]);
        __syncthreads();
    }
    return all[0];
}
// Displacements from the center of a ball as whole numbers. Their sums are those of the host.
__device__ Int whole(double x, double center, double unit) { return (Int)rint((x - center) * unit); }

// The sums over the cells on both sides, and their numbers.
extern "C" __global__ void halves(const int *job, const double *x, const int *ids, const int *window, const int *label,
                                  const int *limits, const double *point, const double *unit, Int *total, int d) {
    Deal own(job, d);
    int r = own.row;
    Int sum[2] = {0, 0}, count[2] = {0, 0};
    DEAL(j, own, window[6 * r], window[6 * r + 1]) {
        int i = ids[j], side = label[i] >= limits[4 * r + 1];
        sum[side] += whole(x[(Int)i * d + own.axis], point[r * d + own.axis], unit[r]);
        ++count[side];
    }
    total += (Int)r * 2 * (d + 1);
    for (int side = 0; side < 2; ++side) {
        if (count[side]) add(total + side * (d + 1) + own.axis, sum[side]);
        if (count[side] && !own.axis) add(total + side * (d + 1) + d, count[side]);
    }
}
// The products of any two coordinates around a peak, or of one and a one, as whole numbers.
extern "C" __global__ void scatter(const int *job, const double *x, const int *ids, const int *window, const double *peak,
                                   const double *unit, Int *total, int d, int pairs) {
    int r = job[3 * blockIdx.x], task = blockIdx.y * Threads + threadIdx.x;
    if (task >= pairs) return;
    int a = 0, b = task;
    while (b > d - a) b -= d + 1 - a++;
    b += a;
    peak += r * d;
    Int sum = 0;
    for (int j = window[6 * r + 4] + job[3 * blockIdx.x + 1]; j < window[6 * r + 5]; j += job[3 * blockIdx.x + 2]) {
        const double *cell = x + (Int)ids[j] * d;
        sum += (a < d ? whole(cell[a], peak[a], unit[r]) : 1) * (b < d ? whole(cell[b], peak[b], unit[r]) : 1);
    }
    add(total + (Int)r * pairs + task, sum);
}
// info holds the common scale, the separation of the means, an upper
// bound for a projection error and one for a transverse square error.
extern "C" __global__ void project(const double *x, const int *ids, const int *tags, const int *window,
                                   const double *point, const double *peak, const double *left,
                                   const double *axis, const double *principal, const double4 *info,
                                   double *position, double *key, int *bad, int d, int size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    int g = tags[j], r = g / 3, l = g % 3;
    // Projections in (-3,3) sort before the sentinel 4 in each
    // disjoint segment of width 8. A failed segment keeps its size.
    key[j] = 8. * r + 4.;
    if (j >= window[2 * g + 1] || atomicAdd(bad + r, 0)) return;
    const double *cell = x + (Int)ids[j] * d;
    double a = 0., scale = info[r].x;
    const double *origin = (l == 2 ? peak : point) + r * d;
    const double *dir = (l == 2 ? principal : axis) + r * d;
    for (int c = 0; c < d; ++c) {
        double v = (cell[c] - origin[c]) * scale;
        if (l != 2) v -= left[r * d + c];
        a = __fma_rn(v, dir[c], a);
    }
    if (!(fabs(a) < 3.)) {
        atomicExch(bad + r, 1);
        return;
    }
    position[j] = l == 2 ? fabs(a) : a;
    if (!l) key[j] = 8. * r + a;
}
__device__ int mass(int j, int k) { return j ? k << (j - 1) : 0; }
// Select the widest candidate among all possibly eligible slices. It
// must be surely eligible, wider than every rival, and separated at
// both boundaries from the cells inside. Interior ties do not matter.
extern "C" __global__ void slots(const int *window, const double4 *info, const double *pos,
                                 const long long *order, int *bad, int *chosen, double2 *edge, int k,
                                 int levels) {
    int s = blockIdx.x, r = s / levels, c = mass(s % levels, k), t = threadIdx.x;
    int lo = window[6 * r], hi = window[6 * r + 1];
    if (!t) chosen[s] = -1;
    __shared__ int skip;
    if (!t) skip = atomicAdd(bad + r, 0);
    __syncthreads();
    if (skip || !hi || c > (hi - lo) / 2) return;
    const double4 f = info[r];
    const double m = 2. * f.y, e = f.z;
    __shared__ double widths[Threads];
    __shared__ int loc[Threads];
    double best = -1.;
    int at = -1;
    for (int a = lo + t; a < hi - 1 - c; a += Threads) {
        double left = pos[order[a]], right = pos[order[a + c + 1]];
        if (left + right >= -4. * e && left + right <= m + 4. * e && right - left > best) {
            best = right - left;
            at = a;
        }
    }
    widths[t] = best;
    loc[t] = at;
    __syncthreads();
    for (int b = Threads / 2; b; b /= 2) {
        if (t < b && widths[t + b] > widths[t]) {
            widths[t] = widths[t + b];
            loc[t] = loc[t + b];
        }
        __syncthreads();
    }
    at = loc[0];
    best = widths[0];
    if (at == -1) return;
    double left = pos[order[at]], right = pos[order[at + 1 + c]];
    if (!t) {
        if (!(best > 2. * e) || left + right <= 4. * e || left + right >= m - 4. * e)
            atomicExch(bad + r, 1);
        if (c && (!(pos[order[at + 1]] - left > 2. * e) || !(right - pos[order[at + c]] > 2. * e)))
            atomicExch(bad + r, 1);
        chosen[s] = at;
        edge[s] = make_double2(left, right);
    }
    for (int a = lo + t; a < hi - 1 - c; a += Threads) {
        if (a == at) continue;
        double l = pos[order[a]], u = pos[order[a + c + 1]];
        if (l + u >= -4. * e && l + u <= m + 4. * e && !(u - l < best - 4. * e)) atomicExch(bad + r, 1);
    }
}

// The sums over the cells of every chosen slice, and over those of the peak that lie as near to it, with their number, after
// checking that it is certain which these are.
extern "C" __global__ void centers(const int *job, const double *x, const int *ids, const int *window,
                                   const double *point, const double *peak, const double4 *info, const double *pos,
                                   const long long *order, const int *chosen, const double2 *edge,
                                   const double *unit, int *bad, Int *total, int d, int k, int levels, double same) {
    Deal own(job, d);
    int s = own.row, r = s / levels, inside = mass(s % levels, k), a = chosen[s];
    Int sum = 0, count = 0;
    DEAL(j, own, 0, inside) sum += whole(x[(Int)ids[order[a + 1 + j]] * d + own.axis], point[r * d + own.axis], unit[r]);
    total += (Int)s * 2 * (d + 1) + own.axis;
    if (sum) add(total, sum);
    double half = (edge[s].y - edge[s].x) * (.5 * same);
    sum = 0;
    DEAL(j, own, window[6 * r + 4], window[6 * r + 5]) {
        if (!own.axis && !(fabs(pos[j] - half) > 2. * info[r].z)) atomicExch(bad + r, 1);
        if (pos[j] <= half) {
            sum += whole(x[(Int)ids[j] * d + own.axis], peak[r * d + own.axis], unit[r]);
            ++count;
        }
    }
    if (sum) add(total + d + 1, sum);
    if (count && !own.axis) add(total + 2 * d + 1, count);
}
// The squared distance of a cell from the line along the axis through this place.
__device__ double offset2(const double *cell, int d, const double *point, const double *mean, const double *axis,
                          double scale) {
    double dist = 0., along = 0.;
    for (int c = 0; c < d; ++c) {
        double u = (cell[c] - point[c]) * scale - (mean ? mean[c] : 0.);
        along = __fma_rn(u, axis[c], along);
        dist = __fma_rn(u, u, dist);
    }
    return dist - along * along;
}
// Where a way would cross a slice: among those of its cells that are nearer
// to the line through the pass than they are on average. The slices of a pass
// hold 0, k, 2k, 4k .. cells, together no more than its ball: so there is a
// place for each of their distances in the range of that ball.
extern "C" __global__ void away(const int *job, const double *x, const int *ids, const int *window, const double *point,
                                const double *peak, const double *axis, const double4 *info, const long long *order,
                                const int *chosen, double *far, double *part, int d, int k, int levels) {
    Deal own(job, 1);
    int s = own.row, r = s / levels, inside = mass(s % levels, k), a = chosen[s];
    far += window[6 * r] + inside - k;
    double sum = 0.;
    DEAL(j, own, 0, inside) {
        far[j] = offset2(x + (Int)ids[order[a + 1 + j]] * d, d, point + r * d, nullptr, axis + r * d, info[r].x);
        sum += far[j];
    }
    sum = add_all(sum);
    if (!threadIdx.x) part[blockIdx.x] = sum;
}
extern "C" __global__ void crossings(const int *job, const double *x, const int *ids, const int *window,
                                     const double *point, const double *peak, const long long *order, const int *chosen,
                                     const double *far, const double *mean, const double *doubt, const double *unit,
                                     int *bad, Int *total, int d, int k, int levels) {
    Deal own(job, d);
    int s = own.row, r = s / levels, inside = mass(s % levels, k), a = chosen[s];
    far += window[6 * r] + inside - k;
    Int sum = 0, count = 0;
    DEAL(j, own, 0, inside) {
        if (!own.axis && !(fabs(far[j] - mean[s]) > doubt[s])) atomicExch(bad + r, 1);
        if (far[j] <= mean[s]) {
            sum += whole(x[(Int)ids[order[a + 1 + j]] * d + own.axis], point[r * d + own.axis], unit[r]);
            ++count;
        }
    }
    total += (Int)s * (d + 1);
    if (sum) add(total + own.axis, sum);
    if (count && !own.axis) add(total + d, count);
}
// The sum of the squared distances from the line of the cells of both sides.
extern "C" __global__ void widths(const int *job, const double *x, const int *ids, const int *window,
                                  const double *point, const double *peak, const double *left, const double *axis,
                                  const double4 *info, double *part, int d) {
    Deal own(job, 1);
    int r = own.row;
    double sum = 0.;
    DEAL(j, own, window[6 * r], window[6 * r + 1])
        sum += offset2(x + (Int)ids[j] * d, d, point + r * d, left + r * d, axis + r * d, info[r].x);
    sum = add_all(sum);
    if (!threadIdx.x) part[blockIdx.x] = sum;
}
// Whether a cell is nearer to a line than this, and that this is certain.
__device__ int nearer(double h, double limit, double doubt, int *bad) {
    if (!(fabs(h - limit) > doubt)) atomicExch(bad, 1);
    return h < limit;
}
// The minimum transverse square at the cells of other pieces between the
// endpoints of a slice. About the place where a way would cross all cells
// between them count that are no farther than those of both sides on average.
extern "C" __global__ void others(const int *job, const double *x, const int *ids, const int *window,
                                  const double *point, const double *peak, const double *axis, const double4 *info,
                                  const double *pos, const double2 *edge, const double *center, const double *place,
                                  const double *width, const double *doubt, int *bad, int *out, double *part, int d,
                                  int levels) {
    Deal own(job, 1);
    int s = own.row, r = s / levels, filled = 0;
    const double4 f = info[r];
    double lower = edge[s].x, upper = edge[s].y, limit = __longlong_as_double(0x7ff0000000000000LL);
    DEAL(j, own, window[6 * r + 2], window[6 * r + 3]) {
        double w = pos[j];
        if (fabs(w - lower) <= 2. * f.z || fabs(w - upper) <= 2. * f.z) atomicExch(bad + r, 1);
        if (!(w > lower && w < upper)) continue;
        const double *cell = x + (Int)ids[j] * d;
        limit = fmin(limit, offset2(cell, d, point + r * d, center + (Int)s * 2 * d, axis + r * d, f.x));
        filled += nearer(offset2(cell, d, point + r * d, place + (Int)s * d, axis + r * d, f.x), width[r], doubt[r], bad + r);
    }
    if (filled) atomicAdd(out + 4 * s + 1, filled);
    limit = least(limit);
    if (!threadIdx.x) part[blockIdx.x] = limit;
}
// The cells of both volumes: in the slice, and at the peak.
extern "C" __global__ void volumes(const int *job, const double *x, const int *ids, const int *window,
                                   const double *point, const double *peak, const double *axis, const double *direction,
                                   const double4 *info, const double *pos, const long long *order, const int *chosen,
                                   const double2 *edge, const double *center, const double *place, const double *width,
                                   const double *doubt, const double *limit, int *bad, int *out, int d, int k,
                                   int levels, double same) {
    Deal own(job, 1);
    int s = own.row, r = s / levels, inside = mass(s % levels, k), a = chosen[s], count[4] = {0, 0, 0, 0};
    const double4 f = info[r];
    center += (Int)s * 2 * d;
    DEAL(j, own, 0, inside) {
        const double *cell = x + (Int)ids[order[a + 1 + j]] * d;
        count[0] += nearer(offset2(cell, d, point + r * d, center, axis + r * d, f.x), limit[s], 2. * f.w, bad + r);
        count[1] += nearer(offset2(cell, d, point + r * d, place + (Int)s * d, axis + r * d, f.x), width[r], doubt[r], bad + r);
    }
    double half = .5 * same * (edge[s].y - edge[s].x);
    DEAL(j, own, window[6 * r + 4], window[6 * r + 5])
        if (pos[j] <= half) {
            double h = offset2(x + (Int)ids[j] * d, d, peak + r * d, center + d, direction + r * d, f.x);
            count[2] += nearer(h, limit[s], 2. * f.w, bad + r);
            count[3] += nearer(h, width[r], doubt[r], bad + r);
        }
    for (int c = 0; c < 4; ++c)
        if (count[c]) atomicAdd(out + 4 * s + c, count[c]);
}
