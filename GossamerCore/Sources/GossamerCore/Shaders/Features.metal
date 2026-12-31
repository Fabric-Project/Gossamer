// Finds points in photos that can be found again in others (SIFT, Lowe 2004). See Features.swift.

constant int kLevels = 3;            // Blur levels per octave. Each octave stores three more.
constant float kBaseBlur = 1.6f, kEdge = 10;
constant int kHistogramSize = 128;   // Numbers per keypoint. In threadgroup memory, for a thread's own is slow to add to.

/// Matches `Features.Keypoint` in Swift.
struct Keypoint {
    float x, y;
    float blur;  // In pixels of the octave
    float angle;
    uint octave;
    uint level;  // Of the blurred image to read
};

/// Matches `FeatureFinder.Octave` in Swift.
struct Octave {
    uint width, height;
    uint offset; // Of the first level, in floats
    uint index;
};

static float gray(device const uchar4 *photo, uint2 size, int2 at) {
    at = clamp(at, int2(0), int2(size) - 1);
    return dot(float3(photo[at.y * size.x + at.x].rgb), float3(0.299f, 0.587f, 0.114f)) / 255;
}

/// The photo's brightness, at twice its size if `zoom` is 2: output pixel u covers the source at (u + 0.5) / 2.
kernel void brightness(device const uchar4 *photo [[buffer(0)]], constant uint2 &size [[buffer(1)]], constant uint &zoom [[buffer(2)]],
                       device float *output [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    int2 near = int2(id / zoom);
    float value = gray(photo, size, near);
    if (zoom == 2) {
        int2 far = near + select(int2(1), int2(-1), id % 2 == 0);
        value = 0.75f * (0.75f * value + 0.25f * gray(photo, size, int2(far.x, near.y)))
              + 0.25f * (0.75f * gray(photo, size, int2(near.x, far.y)) + 0.25f * gray(photo, size, far));
    }
    output[id.y * size.x * zoom + id.x] = value;
}

constant int kRadius [[function_constant(0)]];
constant bool kIsUpright [[function_constant(1)]];

/// One direction of a blur. Pixels beyond the edge repeat it. Compiled for each radius, which takes about half as long as reading it.
kernel void blur(device const float *input [[buffer(0)]], constant uint2 &size [[buffer(1)]], constant float *weights [[buffer(2)]],
                 device float *output [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    float sum = 0;
    int along = kIsUpright ? id.y : id.x, end = kIsUpright ? size.y : size.x;
    int stride = kIsUpright ? int(size.x) : 1, here = int(id.y * size.x + id.x);
    if (along >= kRadius && along + kRadius < end) { // Most pixels are far from the edge
        device const float *first = input + here - kRadius * stride;
        #pragma clang loop unroll(full)
        for (int k = 0; k <= 2 * kRadius; k++) { sum += weights[k] * first[k * stride]; }
    } else {
        for (int k = -kRadius; k <= kRadius; k++) {
            sum += weights[k + kRadius] * input[here + (clamp(along + k, 0, end - 1) - along) * stride];
        }
    }
    output[here] = sum;
}

kernel void halve(device const float *input [[buffer(0)]], constant uint2 &size [[buffer(1)]], device float *output [[buffer(2)]],
                  uint2 id [[thread_position_in_grid]]) {
    output[id.y * (size.x / 2) + id.x] = input[2 * id.y * size.x + 2 * id.x];
}

/// Local extrema over position and blur of the difference between neighboring levels, refined below a pixel: moves to the
/// peak of a quadratic through the 26 neighbors. Drops weak peaks and points on straight edges.
kernel void extrema(device const float *pyramid [[buffer(0)]], constant Octave &octave [[buffer(1)]], constant uint &limit [[buffer(2)]],
                    device atomic_uint &count [[buffer(3)]], device Keypoint *found [[buffer(4)]], constant float &peak [[buffer(5)]], uint3 id [[thread_position_in_grid]]) {
    int w = octave.width, h = octave.height, plane = w * h;
    device const float *base = pyramid + octave.offset;
    auto d = [&](int s, int i) { return base[(s + 1) * plane + i] - base[s * plane + i]; };
    int x = id.x + 1, y = id.y + 1, s = id.z + 1, i = y * w + x;
    float v = d(s, i);
    if (!(abs(v) > 0.5f * peak)) { return; }
    float sign = v > 0 ? 1 : -1;
    // Row neighbors first: they reject most pixels.
    if (sign * v <= sign * d(s, i - 1) || sign * v <= sign * d(s, i + 1)) { return; }
    for (int l = s - 1; l <= s + 1; l++) {
        for (int row = i - w; row <= i + w; row += w) {
            for (int j = row - 1; j <= row + 1; j++) {
                if (!(l == s && j == i) && sign * v <= sign * d(l, j)) { return; }
            }
        }
    }
    for (int attempt = 0; attempt < 5; attempt++) {
        i = y * w + x;
        v = d(s, i);
        float3 g = float3(d(s, i + 1) - d(s, i - 1), d(s, i + w) - d(s, i - w), d(s + 1, i) - d(s - 1, i)) / 2;
        float xx = d(s, i + 1) + d(s, i - 1) - 2 * v, yy = d(s, i + w) + d(s, i - w) - 2 * v, ss = d(s + 1, i) + d(s - 1, i) - 2 * v;
        float xy = (d(s, i + w + 1) - d(s, i + w - 1) - d(s, i - w + 1) + d(s, i - w - 1)) / 4;
        float xs = (d(s + 1, i + 1) - d(s + 1, i - 1) - d(s - 1, i + 1) + d(s - 1, i - 1)) / 4;
        float ys = (d(s + 1, i + w) - d(s + 1, i - w) - d(s - 1, i + w) + d(s - 1, i - w)) / 4;
        float3 a = float3(xx, xy, xs), b = float3(xy, yy, ys), c = float3(xs, ys, ss);
        float determinant = dot(a, cross(b, c));
        if (!(abs(determinant) > 1e-20f)) { return; }
        float3 step = -float3(dot(g, cross(b, c)), dot(g, cross(c, a)), dot(g, cross(a, b))) / determinant;
        float largest = max3(abs(step.x), abs(step.y), abs(step.z));
        if (largest < 0.6f) {
            float trace = xx + yy, flat = xx * yy - xy * xy;
            if (!(abs(v + 0.5f * dot(g, step)) >= peak && flat > 0 && trace * trace * kEdge < (kEdge + 1) * (kEdge + 1) * flat)) { return; }
            float exact = s + step.z;
            uint at = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
            if (at < limit) {
                found[at] = {x + step.x, y + step.y, kBaseBlur * exp2(exact / kLevels), 0, octave.index, uint(clamp(int(round(exact)), 0, kLevels + 2))};
            }
            return;
        }
        if (!(largest < 1000)) { return; }
        int3 move = int3(round(step));
        x += move.x; y += move.y; s += move.z;
        if (x <= 0 || y <= 0 || x >= w - 1 || y >= h - 1 || s < 1 || s > kLevels) { return; }
    }
}

/// Calls `body` with the offset from the keypoint and the gradient, for every pixel in a square around it
/// that has a gradient.
template <typename Body> static void gradients(device const float *image, int2 size, float2 center, int radius, Body body) {
    int2 middle = int2(round(center)), first = max(middle - radius, 1), end = min(middle + radius + 1, size - 1);
    for (int y = first.y; y < end.y; y++) {
        for (int x = first.x; x < end.x; x++) {
            int i = y * size.x + x;
            float2 gradient = float2(image[i + 1] - image[i - 1], image[i + size.x] - image[i - size.x]);
            if (any(gradient != 0)) { body(float2(x, y) - center, gradient); } // atan2(0, 0) is not a number here
        }
    }
}

/// At most two strong gradient directions around a keypoint, strongest first. -100 stands for none.
kernel void orientations(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]], device const Keypoint *keypoints [[buffer(2)]],
                         device float2 *angles [[buffer(3)]], device const uint *order [[buffer(6)]], threadgroup float *histograms [[threadgroup(0)]],
                         uint place [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint id = order[place];
    Keypoint k = keypoints[id];
    Octave octave = octaves[k.octave];
    int2 size = int2(octave.width, octave.height);
    threadgroup float *histogram = histograms + lane * kHistogramSize;
    float old[36];
    for (int i = 0; i < 36; i++) { histogram[i] = 0; }
    float spread = 1.5f * k.blur;
    gradients(pyramid + octave.offset + k.level * size.x * size.y, size, float2(k.x, k.y), int(round(3 * spread)), [&](float2 d, float2 g) {
        int bin = int(round(atan2(g.y, g.x) / (2 * M_PI_F) * 36));
        histogram[(bin + 36) % 36] += length(g) * exp(-dot(d, d) / (2 * spread * spread));
    });
    for (int round = 0; round < 2; round++) {
        for (int i = 0; i < 36; i++) { old[i] = histogram[i]; }
        for (int i = 0; i < 36; i++) { histogram[i] = (old[(i + 35) % 36] + old[i] + old[(i + 1) % 36]) / 3; }
    }
    float highest = 0;
    for (int i = 0; i < 36; i++) { highest = max(highest, histogram[i]); }
    float2 strength = 0, result = -100;
    for (int i = 0; i < 36 && highest > 0; i++) {
        float left = histogram[(i + 35) % 36], here = histogram[i], right = histogram[(i + 1) % 36];
        if (here < 0.8f * highest || here <= left || here < right) { continue; }
        float angle = (i + 0.5f * (left - right) / (left - 2 * here + right)) * (M_PI_F / 18);
        if (here > strength.x) {
            strength = float2(here, strength.x);
            result = float2(angle, result.x);
        } else if (here > strength.y) {
            strength.y = here;
            result.y = angle;
        }
    }
    angles[id] = result;
}

/// As `gradients`, but only where a square of 5 x 5 cells may be that is turned and scaled by `turn`. One loop over all rows, so that threads
/// whose rows differ in length don't wait for each other.
template <typename Body> static void turnedGradients(device const float *image, int2 size, float2 center, int radius, float2 turn, Body body) {
    int2 middle = int2(round(center)), first = max(middle - radius, 1), end = min(middle + radius + 1, size - 1);
    float2 slopes = float2(-turn.y, turn.x) / select(turn, float2(1e-9f), abs(turn) < 1e-9f), reach = 2.51f / max(abs(turn), 1e-9f);
    int x = 0, last = 0, y = first.y - 1;
    while (true) {
        if (x >= last) {
            if (++y >= end.y) { return; }
            float2 centers = slopes * (y - center.y);
            float2 from = centers - reach, to = centers + reach;
            x = max(first.x, int(max(max(from.x, from.y) + center.x, -1.0f)));
            last = min(end.x, int(min(min(to.x, to.y) + center.x, float(size.x))) + 1);
            continue;
        }
        int i = y * size.x + x;
        float2 gradient = float2(image[i + 1] - image[i - 1], image[i + size.x] - image[i - size.x]);
        if (any(gradient != 0)) { body(float2(x, y) - center, gradient); } // atan2(0, 0) is not a number here
        x++;
    }
}

/// 4 x 4 cells of 8 gradient directions, relative to the keypoint's own direction and size, with the square root taken
/// (Arandjelovic and Zisserman, 2012).
kernel void descriptors(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]], device const Keypoint *keypoints [[buffer(2)]],
                        device uchar *output [[buffer(3)]], device const uint *order [[buffer(6)]],
                        threadgroup float *histograms [[threadgroup(0)]], uint place [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint id = order[place];
    Keypoint k = keypoints[id];
    Octave octave = octaves[k.octave];
    int2 size = int2(octave.width, octave.height);
    threadgroup float *bins = histograms + lane * kHistogramSize;
    for (int i = 0; i < kHistogramSize; i++) { bins[i] = 0; }
    float cell = 3 * k.blur, c = cos(k.angle) / cell, s = sin(k.angle) / cell;
    int radius = min(int(ceil(cell * 2.5f * M_SQRT2_F)), max(size.x, size.y));
    turnedGradients(pyramid + octave.offset + k.level * size.x * size.y, size, float2(k.x, k.y), radius, float2(c, s), [&](float2 d, float2 g) {
        float2 at = float2(c * d.x + s * d.y, -s * d.x + c * d.y), place = at + 2.5f;
        if (any(place < 0) || any(place >= 5)) { return; } // After adding, which may round up to 5
        float weight = length(g) * exp(-dot(at, at) / 8), turn = (atan2(g.y, g.x) - k.angle) / (2 * M_PI_F);
        float3 where = float3(place, (turn - floor(turn)) * 8);
        int3 low = int3(where);
        float3 f = where - float3(low);
        for (int corner = 0; corner < 4; corner++) {
            int2 step = int2(corner & 1, corner >> 1);
            int2 to = low.xy + step - 1;
            if (any(to < 0) || any(to > 3)) { continue; }
            float amount = weight * (step.x ? f.x : 1 - f.x) * (step.y ? f.y : 1 - f.y);
            int first = (to.y * 4 + to.x) * 8;
            bins[first + low.z % 8] += amount * (1 - f.z);
            bins[first + (low.z + 1) % 8] += amount * f.z;
        }
    });
    // Limiting single directions makes lighting changes matter less.
    float squares = 0, sum = 0;
    for (int i = 0; i < kHistogramSize; i++) { squares += bins[i] * bins[i]; }
    float limit = 0.2f * sqrt(squares);
    for (int i = 0; i < kHistogramSize; i++) { sum += min(bins[i], limit); }
    sum = max(sum, 1e-12f);
    device uchar *own = output + id * 128;
    for (int i = 0; i < kHistogramSize; i++) { own[i] = uchar(min(512 * sqrt(min(bins[i], limit) / sum), 255.0f)); }
}


// Features on surfaces seen at a slant. Each gets the shape in which its surroundings look alike in all directions (Baumberg, 2000), so
// that it looks the same from elsewhere. Its descriptor is the mean over several sizes (domain-size pooling, Dong and Soatto, 2015).

/// Brightness around a feature. `u` is in units of the feature's size, before it was slanted.
struct Surroundings {
    device const float *pyramid;
    constant Octave *octaves;
    uint count;
    float2 center;     // In pixels of the first octave
    float2x2 shape;    // Takes `u` to those pixels
    float2 along;      // The slant blurs less in this direction, so blur more
    device const float *image;
    int2 size;
    float unit;

    /// `blur` is that of the picture before it was slanted, in units of the feature.
    Surroundings(device const float *pyramid, constant Octave *octaves, uint count, float2 center, float2x2 shape, float blur)
        : pyramid(pyramid), octaves(octaves), count(count), center(center), shape(shape) {
        float2x2 s = shape * transpose(shape);
        float mean = (s[0][0] + s[1][1]) / 2, spread = sqrt(max((s[0][0] - s[1][1]) * (s[0][0] - s[1][1]) / 4 + s[0][1] * s[0][1], 0.0f));
        float large = mean + spread, small = max(mean - spread, 1e-8f);
        float angle = spread > 1e-4f * mean ? atan2(2 * s[0][1], s[0][0] - s[1][1]) / 2 : 0;
        int level = max(int(round(log2(blur * sqrt(small) / kBaseBlur) * kLevels)), 0);
        int o = min(level / kLevels, int(count) - 1), l = min(level - o * kLevels, kLevels + 2);
        Octave octave = octaves[o];
        size = int2(octave.width, octave.height);
        image = pyramid + octave.offset + l * size.x * size.y;
        unit = 1 << o;
        along = blur * sqrt(large - small) * float2(cos(angle), sin(angle));
    }

    float read(float2 p) const {
        p = clamp(p / unit, float2(0), float2(size) - 1.001f);
        int2 at = int2(p);
        float2 f = p - float2(at);
        int i = at.y * size.x + at.x;
        return mix(mix(image[i], image[i + 1], f.x), mix(image[i + size.x], image[i + size.x + 1], f.x), f.y);
    }

    float at(float2 u) const {
        float2 p = center + shape * u;
        if (dot(along, along) < 0.01f * unit * unit) { return read(p); }
        float sum = 0, total = 0;
        for (int k = -3; k <= 3; k++) {
            float w = exp(-0.245f * k * k); // Steps of 0.7 standard deviations
            sum += w * read(p + 0.7f * k * along);
            total += w;
        }
        return sum / total;
    }
};

// One SIMD group works on each feature, and its threads share the samples. A thread's own memory is far slower for that many.
constant uint kLanes = 32;

/// Fills `patch` with n x n samples that are `step` apart.
template <uint n> static void fill(threadgroup float *patch, thread const Surroundings &s, float step, float2x2 turn, uint lane) {
    for (uint i = lane; i < n * n; i += kLanes) { patch[i] = s.at(turn * (step * (float2(i % n, i / n) - (n - 1) / 2.0f))); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

/// Calls `body` with the place and the gradient, for this thread's part of the samples.
template <uint n, typename Body> static void slopes(threadgroup const float *patch, float step, uint lane, Body body) {
    for (uint k = lane; k < (n - 2) * (n - 2); k += kLanes) {
        uint x = k % (n - 2) + 1, y = k / (n - 2) + 1, i = y * n + x;
        body(step * (float2(x, y) - (n - 1) / 2.0f), float2(patch[i + 1] - patch[i - 1], patch[i + n] - patch[i - n]));
    }
}

/// What all threads added to one of their `size` bins
static float total(threadgroup const float *bins, uint size, uint bin) {
    float sum = 0;
    for (uint lane = 0; lane < kLanes; lane++) { sum += bins[lane * size + bin]; }
    return sum;
}

static float2x2 shapeOf(Keypoint k, float4 shape) { return k.blur * float(1 << k.octave) * float2x2(shape.xy, shape.zw); }

/// Per feature, a matrix with determinant 1.
kernel void shapes(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]], device const Keypoint *keypoints [[buffer(2)]],
                   device float4 *output [[buffer(3)]], constant uint &octaveCount [[buffer(4)]], threadgroup float *patch [[threadgroup(0)]], uint id [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    Keypoint k = keypoints[id];
    float2 center = float2(k.x, k.y) * float(1 << k.octave);
    float2x2 shape = float2x2(1);
    for (int round = 0; round < 12; round++) {
        Surroundings s(pyramid, octaves, octaveCount, center, shapeOf(k, float4(shape[0], shape[1])), 1);
        fill<25>(patch, s, 0.6f, float2x2(1), lane);
        float3 m = 0;
        slopes<25>(patch, 0.6f, lane, [&](float2 u, float2 g) { m += exp(-dot(u, u) / 18) * float3(g.x * g.x, g.x * g.y, g.y * g.y); });
        m = simd_sum(m);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float determinant = m.x * m.z - m.y * m.y;
        if (!(determinant > 1e-6f * (m.x + m.z) * (m.x + m.z))) { shape = float2x2(1); break; }
        // The inverse square root of the matrix of slopes, with determinant 1
        float root = sqrt(determinant), scale = 1 / sqrt(root * (m.x + m.z + 2 * root));
        float2x2 change = scale * float2x2(float2(m.z + root, -m.y), float2(-m.y, m.x + root));
        shape = shape * change;
        float2x2 q = shape * transpose(shape);
        float mean = (q[0][0] + q[1][1]) / 2, large = mean + sqrt(max(mean * mean - 1, 0.0f));
        if (large > 6) { shape = float2x2(1); break; } // Slanted by more than 80 degrees: an edge
        float off = change[0][0] * change[0][0] + change[1][1] * change[1][1] + 2 * change[0][1] * change[0][1]; // 2 if nothing changed
        if (off < 2.005f) { break; }
    }
    if (lane != 0) { return; }
    // Any turn of the feature fits as well. Take the one that keeps up where it is.
    float2 up = normalize(float2(-shape[1][0], shape[0][0]));
    shape = shape * float2x2(float2(up.y, -up.x), up);
    output[id] = float4(shape[0], shape[1]);
}

/// As `orientations`, in the feature's shape.
kernel void slantedOrientations(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]], device const Keypoint *keypoints [[buffer(2)]],
                                device float2 *angles [[buffer(3)]], constant uint &octaveCount [[buffer(4)]], device const float4 *found [[buffer(5)]],
                                threadgroup float *patch [[threadgroup(0)]], threadgroup float *bins [[threadgroup(1)]],
                                uint id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Keypoint k = keypoints[id];
    Surroundings s(pyramid, octaves, octaveCount, float2(k.x, k.y) * float(1 << k.octave), shapeOf(k, found[id]), 1);
    fill<23>(patch, s, 0.42f, float2x2(1), lane);
    threadgroup float *own = bins + lane * 36;
    for (int i = 0; i < 36; i++) { own[i] = 0; }
    slopes<23>(patch, 0.42f, lane, [&](float2 u, float2 g) {
        if (all(g == 0)) { return; }
        float turn = atan2(g.y, g.x) / (2 * M_PI_F) * 36, low = floor(turn), weight = length(g) * exp(-dot(u, u) / 4.5f);
        own[(int(low) + 72) % 36] += weight * (1 - (turn - low));
        own[(int(low) + 73) % 36] += weight * (turn - low);
    });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0) { return; }
    float histogram[36], old[36];
    for (int i = 0; i < 36; i++) { histogram[i] = total(bins, 36, i); }
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < 36; i++) { old[i] = histogram[i]; }
        for (int i = 0; i < 36; i++) { histogram[i] = (old[(i + 35) % 36] + old[i] + old[(i + 1) % 36]) / 3; }
    }
    float highest = 0;
    for (int i = 0; i < 36; i++) { highest = max(highest, histogram[i]); }
    float2 strength = 0, result = -100;
    for (int i = 0; i < 36 && highest > 0; i++) {
        float left = histogram[(i + 35) % 36], here = histogram[i], right = histogram[(i + 1) % 36];
        if (here < 0.8f * highest || here <= left || here < right) { continue; }
        float angle = (i + 0.5f * (left - right) / (left - 2 * here + right)) * (M_PI_F / 18);
        if (here > strength.x) { strength = float2(here, strength.x); result = float2(angle, result.x); }
        else if (here > strength.y) { strength.y = here; result.y = angle; }
    }
    angles[id] = result;
}

kernel void slantedDescriptors(device const float *pyramid [[buffer(0)]], constant Octave *octaves [[buffer(1)]], device const Keypoint *keypoints [[buffer(2)]],
                               device uchar *output [[buffer(3)]], constant uint &octaveCount [[buffer(4)]], device const float4 *found [[buffer(5)]],
                               threadgroup float *patch [[threadgroup(0)]], threadgroup float *bins [[threadgroup(1)]],
                               uint id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Keypoint k = keypoints[id];
    float2x2 shape = shapeOf(k, found[id]), turn = float2x2(float2(cos(k.angle), sin(k.angle)), float2(-sin(k.angle), cos(k.angle)));
    threadgroup float *own = bins + lane * kHistogramSize;
    float4 sums = 0; // Every thread joins 4 of the 128 bins.
    const int sizes = 8, n = 28;
    for (int pass = 0; pass < sizes; pass++) {
        float scale = 0.4f + 2.6f * pass / (sizes - 1), step = 5.0f / (n - 3);
        // Units of the cells, which are 3 times the feature's size
        Surroundings s(pyramid, octaves, octaveCount, float2(k.x, k.y) * float(1 << k.octave), 3 * scale * shape, 1.0f / 3);
        fill<n>(patch, s, step, turn, lane);
        for (int i = 0; i < kHistogramSize; i++) { own[i] = 0; }
        slopes<n>(patch, step, lane, [&](float2 at, float2 g) {
            float2 place = at + 2.5f;
            if (any(place < 0) || any(place >= 5) || all(g == 0)) { return; }
            float weight = length(g) * exp(-dot(at, at) / 8), angle = atan2(g.y, g.x) / (2 * M_PI_F);
            float3 where = float3(place, (angle - floor(angle)) * 8);
            int3 low = int3(where);
            float3 f = where - float3(low);
            for (int corner = 0; corner < 4; corner++) {
                int2 move = int2(corner & 1, corner >> 1), to = low.xy + move - 1;
                if (any(to < 0) || any(to > 3)) { continue; }
                float amount = weight * (move.x ? f.x : 1 - f.x) * (move.y ? f.y : 1 - f.y);
                int first = (to.y * 4 + to.x) * 8;
                own[first + low.z % 8] += amount * (1 - f.z);
                own[first + (low.z + 1) % 8] += amount * f.z;
            }
        });
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 v;
        for (uint i = 0; i < 4; i++) { v[i] = total(bins, kHistogramSize, lane * 4 + i); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        v = min(v, 0.2f * sqrt(simd_sum(dot(v, v))));
        float limited = simd_sum(dot(v, v));
        if (limited > 0) { sums += v / sqrt(limited); }
    }
    float sum = 1e-12f + simd_sum(dot(sums, float4(1)));
    for (uint i = 0; i < 4; i++) { output[id * 128 + lane * 4 + i] = uchar(min(512 * sqrt(sums[i] / sum), 255.0f)); }
}
