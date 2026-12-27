// All sites of a planned pass. The host uses counts only when every
// certificate, including component identity, succeeds. No kernel tests a dip.
// See _slices.py for the roundoff bounds. Host signed indices and sums fit
// because a batch holds at most one block of double distances.

typedef long long Int;

// Separate a pass's members, its neighbors and its lower peak. Radial
// keys drop a few low bits; verify the proposed order on the full words.
extern "C" __global__ void keys(const double *x, const int *label, const int *site, const int *end,
                                const double *point, const double *peak, const int *limits, double *dst,
                                unsigned long long *key, int n, int d, int bits, int *group) {
    int r = blockIdx.x, low = r & 1, lo = r ? end[r - 1] : 0, hi = end[r];
    const double *ref = (low ? peak : point) + (r >> 1) * d;
    for (int a = lo + threadIdx.x + blockIdx.y * blockDim.x; a < hi; a += blockDim.x * gridDim.y) {
        int i = site[a], marker = label[i];
        double s = 0.;
        for (int c = 0; c < d; ++c) {
            double u = x[(Int)c * n + i] - ref[c];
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

constexpr double Eps = 0x1p-52;
constexpr int Threads = 128;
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
__device__ Int add_whole(Int a) {
    __shared__ Int partial[4];
    int t = threadIdx.x;
    for (int j = 16; j; j /= 2) a += __shfl_down_sync(0xffffffff, a, j);
    if (!(t % 32)) partial[t / 32] = a;
    __syncthreads();
    a = t ? 0 : partial[0] + partial[1] + partial[2] + partial[3];
    __syncthreads();
    return a;
}
// Displacements from the center of a ball as whole numbers. Their sums are those of the host.
__device__ Int whole(double x, double center, double unit) { return (Int)rint((x - center) * unit); }
extern "C" __global__ void means(const double *x, const int *ids, const int *window, const int *label,
                                 const int *limits, const double *point, const double *rad, const double *unit,
                                 int *bad, double *left, double *axis, int n, int d) {
    int r = blockIdx.x, c = blockIdx.y, t = threadIdx.x;
    int lo = window[6 * r], hi = window[6 * r + 1];
    if (lo >= hi || bad[r]) return;
    double scale = .5 / sqrt(rad[r]), p = point[r * d + c], u = unit[r];
    Int a = 0, b = 0, count = 0;
    for (int j = lo + t; j < hi; j += Threads) {
        int i = ids[j];
        Int v = whole(x[(Int)c * n + i], p, u);
        if (label[i] < limits[4 * r + 1]) {
            a += v;
            ++count;
        } else
            b += v;
    }
    a = add_whole(a);
    b = add_whole(b);
    count = add_whole(count);
    if (!t) {
        if (!(count > 0 && count < hi - lo)) {
            atomicExch(bad + r, 1);
            return;
        }
        double first = (double)a / ((double)count * u), second = (double)b / ((double)(hi - lo - count) * u);
        left[r * d + c] = first * scale;
        axis[r * d + c] = (second - first) * scale;
    }
}
extern "C" __global__ void accumulate(const double *part, Int *total, Int size) {
    Int t = (Int)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < size) total[t] += (Int)part[t];
}
// Rows of whole numbers, and a last column of ones, for the scatter around a peak.
extern "C" __global__ void rows(const double *x, const int *ids, const double *peak, double unit, double *to, int n,
                                int d, int size) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, c = t % (d + 1);
    if (t < size) to[t] = c < d ? rint((x[(Int)c * n + ids[t / (d + 1)]] - peak[c]) * unit) : 1.;
}
// info holds the common scale, the separation of the means, an upper
// bound for a projection error and one for a transverse square error.
extern "C" __global__ void direction(const double *rad, const double *principal,
                                     int *bad, double *axis, double4 *info, int m, int d) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m || bad[r]) return;
    axis += r * d;
    principal += r * d;
    double norm = 0., unit = 0.;
    for (int c = 0; c < d; ++c) {
        norm += axis[c] * axis[c];
        unit += principal[c] * principal[c];
    }
    double length = sqrt(norm), e = (2 * d + 4) * Eps;
    double mu = 4. * Eps;
    double delta = 2. * mu + 4. * Eps;
    double guard = delta + 6. * e;
    if (!(unit <= 4.) || !(length > guard)) {
        bad[r] = 1;
        return;
    }
    double angle = 2. * delta / (length - guard) + 4. * e;
    double proj = 2. * mu + 3. * angle + 16. * e;
    // Account also for adding a segment offset to the temporary sorting keys.
    double err = proj + 8. * (r + 1) * Eps;
    double cross = 8. * mu + 10. * proj + 64. * e;
    for (int c = 0; c < d; ++c) axis[c] /= length;
    info[r] = make_double4(.5 / sqrt(rad[r]), length, err, cross);
}
extern "C" __global__ void project(const double *x, const int *ids, const int *tags, const int *window,
                                   const double *point, const double *peak, const double *left,
                                   const double *axis, const double *principal, const double4 *info,
                                   double *position, double *key, int *bad, int n, int d, int size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    int g = tags[j], r = g / 3, l = g % 3;
    // Projections in (-3,3) sort before the sentinel 4 in each
    // disjoint segment of width 8. A failed segment keeps its size.
    key[j] = 8. * r + 4.;
    if (j >= window[2 * g + 1] || atomicAdd(bad + r, 0)) return;
    int site = ids[j];
    double a = 0., scale = info[r].x;
    const double *origin = (l == 2 ? peak : point) + r * d;
    const double *dir = (l == 2 ? principal : axis) + r * d;
    for (int c = 0; c < d; ++c) {
        double v = (x[(Int)c * n + site] - origin[c]) * scale;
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

// One warp per feature of each chosen slice. Compute the two means
// after checking the peak slice has unambiguous membership.
extern "C" __global__ void centers(const double *x, const int *ids, const int *window, const double *point,
                                   const double *peak, const double4 *info, const double *pos,
                                   const long long *order, const int *chosen, const double2 *edge,
                                   const double *unit, int *bad, double *sums, int n, int d, int k, int levels,
                                   double same, int jobs) {
    int lane = threadIdx.x % 32, task = blockIdx.x * 4 + threadIdx.x / 32;
    if (task >= jobs) return;
    int s = task / d, c = task % d, r = s / levels, inside = mass(s % levels, k);
    int t = chosen[s];
    if (t < 0) return;
    int lo = window[6 * r + 4], hi = window[6 * r + 5];
    double scale = info[r].x, u = unit[r];
    Int total = 0, count = 0;
    for (int i = lane; i < inside; i += 32) total += whole(x[(Int)c * n + ids[order[t + 1 + i]]], point[r * d + c], u);
    for (int j = 16; j; j /= 2) total += __shfl_down_sync(0xffffffff, total, j);
    if (!lane) sums[2 * s * d + c] = inside ? (double)total / ((double)inside * u) * scale : 0.;
    double half = (edge[s].y - edge[s].x) * (.5 * same);
    total = 0;
    for (int i = lo + lane; i < hi; i += 32) {
        if (c == 0 && !(fabs(pos[i] - half) > 2. * info[r].z)) atomicExch(bad + r, 1);
        if (pos[i] <= half) {
            total += whole(x[(Int)c * n + ids[i]], peak[r * d + c], u);
            ++count;
        }
    }
    for (int j = 16; j; j /= 2) {
        total += __shfl_down_sync(0xffffffff, total, j);
        count += __shfl_down_sync(0xffffffff, count, j);
    }
    if (!lane) {
        if (!count) {
            atomicExch(bad + r, 1);
            count = 1;
        }
        sums[(2 * s + 1) * d + c] = (double)total / ((double)count * u) * scale;
    }
}
// The squared distance of a cell from the line along the axis through this place.
__device__ double offset2(const double *x, int i, int n, int d, const double *point, const double *mean,
                          const double *axis, double scale) {
    double dist = 0., along = 0.;
    for (int c = 0; c < d; ++c) {
        double u = (x[(Int)c * n + i] - point[c]) * scale - (mean ? mean[c] : 0.);
        along = __fma_rn(u, axis[c], along);
        dist = __fma_rn(u, u, dist);
    }
    return dist - along * along;
}
// Where a way would cross a slice: among those of its cells that are nearer
// to the line through the pass than they are on average. The slices of a pass
// hold 0, k, 2k, 4k .. cells, together no more than its ball: so there is a
// place for each of their distances in the range of that ball.
extern "C" __global__ void away(const double *x, const int *ids, const int *window, const double *point,
                                const double4 *info, const double *axis, const long long *order,
                                const int *chosen, int *bad, double *far, double *mean, int n, int d, int k,
                                int levels) {
    int s = blockIdx.x, r = s / levels, inside = mass(s % levels, k), t = threadIdx.x, a = chosen[s];
    if (a < 0 || !inside) return;
    far += window[6 * r] + inside - k;
    double sum = 0.;
    for (int j = t; j < inside; j += Threads) {
        far[j] = offset2(x, ids[order[a + 1 + j]], n, d, point + r * d, nullptr, axis + r * d, info[r].x);
        sum += far[j];
    }
    sum = add_all(sum);
    if (!t) mean[s] = sum / inside;
    __shared__ double shared;
    if (!t) shared = sum / inside;
    __syncthreads();
    double doubt = 2. * info[r].w + ((double)inside / Threads + 64.) * Eps;
    for (int j = t; j < inside; j += Threads)
        if (!(fabs(far[j] - shared) > doubt)) atomicExch(bad + r, 1);
}
extern "C" __global__ void crossings(const double *x, const int *ids, const int *window, const double *point,
                                     const double4 *info, const long long *order, const int *chosen,
                                     const double *far, const double *mean, const double *unit, double *place, int n,
                                     int d, int k, int levels, int jobs) {
    int lane = threadIdx.x % 32, task = blockIdx.x * 4 + threadIdx.x / 32;
    if (task >= jobs) return;
    int s = task / d, c = task % d, r = s / levels, inside = mass(s % levels, k), a = chosen[s];
    if (a < 0) return;
    far += window[6 * r] + inside - k;
    Int total = 0, count = 0;
    for (int i = lane; i < inside; i += 32)
        if (far[i] <= mean[s]) {
            total += whole(x[(Int)c * n + ids[order[a + 1 + i]]], point[r * d + c], unit[r]);
            ++count;
        }
    for (int j = 16; j; j /= 2) {
        total += __shfl_down_sync(0xffffffff, total, j);
        count += __shfl_down_sync(0xffffffff, count, j);
    }
    // A slice without cells is crossed at the pass itself.
    if (!lane) place[(Int)s * d + c] = count ? (double)total / ((double)count * unit[r]) * info[r].x : 0.;
}
// Enclose the minimum transverse square at other cells between these
// endpoints, then compare each transverse square with that minimum; and
// about the place where a way would cross with the mean transverse square of
// the cells of both sides: there all cells between the endpoints count. A
// slice without cells has the mean of the first side for its center. A count
// of -1 denotes a missing slice.
extern "C" __global__ void volumes(const double *x, const int *ids, const int *window, const double *point,
                                   const double *peak, const double4 *info, const double *left,
                                   const double *axis, const double *direction, const double *pos,
                                   const long long *order, const int *chosen, const double2 *edge,
                                   const double *center, const double *place, int *bad, int *out, int n, int d,
                                   int k, int levels, double same) {
    int s = blockIdx.x, r = s / levels, inside = mass(s % levels, k), t = threadIdx.x;
    int a = chosen[s];
    out += 4 * s;
    if (a < 0) {
        if (t < 4) out[t] = -1;
        return;
    }
    const double4 f = info[r];
    axis += r * d;
    direction += r * d;
    left += r * d;
    point += r * d;
    peak += r * d;
    window += 6 * r;
    center += 2 * s * d;
    place += (Int)s * d;
    const double *middle = inside ? center : left;
    double width = 0.;
    for (int j = window[0] + t; j < window[1]; j += Threads) width += offset2(x, ids[j], n, d, point, left, axis, f.x);
    width = add_all(width);
    __shared__ double shared;
    if (!t) shared = width / (window[1] - window[0]);                   // Only the first thread has the whole sum.
    __syncthreads();
    width = shared;
    // The error of a transverse square on both sides of a comparison, and that of the two sums of their mean.
    double doubt = 2. * f.w + ((window[1] - window[0]) / Threads + 64.) * Eps;
    double lower = edge[s].x, upper = edge[s].y;
    double half = .5 * same * (upper - lower);
    double limit = __longlong_as_double(0x7ff0000000000000LL), few = 0., many = 0., filled = 0., broad = 0.;
    auto wide = [&](int i, const double *from, const double *to, const double *along) {
        double h = offset2(x, i, n, d, from, to, along, f.x);
        if (!(fabs(h - width) > doubt)) atomicExch(bad + r, 1);
        return h < width ? 1. : 0.;
    };
    for (int j = window[2] + t; j < window[3]; j += Threads) {
        double w = pos[j];
        if (fabs(w - lower) <= 2. * f.z || fabs(w - upper) <= 2. * f.z) atomicExch(bad + r, 1);
        if (w > lower && w < upper) {
            limit = fmin(limit, offset2(x, ids[j], n, d, point, middle, axis, f.x));
            filled += wide(ids[j], point, place, axis);
        }
    }
    __shared__ double best[Threads];
    best[t] = limit;
    __syncthreads();
    for (int b = Threads / 2; b; b /= 2) {
        if (t < b) best[t] = fmin(best[t], best[t + b]);
        __syncthreads();
    }
    limit = best[0] * same;
    auto close = [&](int i, const double *from, const double *to, const double *along) {
        double h = offset2(x, i, n, d, from, to, along, f.x);
        if (!(fabs(h - limit) > 2. * f.w)) atomicExch(bad + r, 1);
        return h < limit ? 1. : 0.;
    };
    for (int j = t; j < inside; j += Threads) {
        int i = ids[order[a + 1 + j]];
        few += close(i, point, center, axis);
        filled += wide(i, point, place, axis);
    }
    for (int j = window[4] + t; j < window[5]; j += Threads)
        if (pos[j] <= half) {
            many += close(ids[j], peak, center + d, direction);
            broad += wide(ids[j], peak, center + d, direction);
        }
    few = add_all(few);
    many = add_all(many);
    filled = add_all(filled);
    broad = add_all(broad);
    if (t) return;
    out[0] = int(few);
    out[1] = int(filled);
    out[2] = int(many) - 1;
    out[3] = int(broad) - 1;
}
