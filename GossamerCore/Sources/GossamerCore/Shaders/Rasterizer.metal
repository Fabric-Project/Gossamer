// Forward and backward splatting for one view.
//
// A tile is 16x8 pixels, rendered by one 32-wide SIMD group: lane l owns the 4 vertically adjacent pixels at
// x = l % 16, y = 4 * (l / 16) ... + 3. Per-splat values are uniform across the SIMD group, so one simd_sum
// reduces a splat's gradient over the whole tile.

constant bool kStatistics [[function_constant(0)]];
// For projection, so that the compiler leaves out what is not needed.
constant bool kMoving [[function_constant(1)]];
constant uint kDegree [[function_constant(2)]];
constant float kUnobstructed = 0.9f; // Transmittance above which a splat counts as seen, for `Sums.hit`.

// MARK: Tile coverage

/// The ellipse that decides which tiles list a splat, walked in slices one tile thick along its shorter side.
/// Positions here put pixel centers on integers, so a tile's first pixel sits on the tile's edge.
struct Footprint {
    bool alongY;           // Slices are rows of tiles.
    float2 mean;           // In (slice axis, other axis) order, like everything below.
    float2 low, high;
    float2 extremes;       // Slice coordinates where the other coordinate is lowest and highest.
    float a, b, t, determinant; // Conic of the other axis and the mixed term; the ellipse is q <= t.
    int2 first, last;      // Tile bounds; last is exclusive.
    float2 tile;
};

static bool makeFootprint(constant Uniforms& u, Projected p, thread Footprint& f) {
    float2 conic = float2(p.conic[0], p.conic[2]);
    float b = p.conic[1], determinant = conic.x * conic.y - b * b;
    f.t = u.coverage * 2 * log(p.opacity / u.minAlpha);
    if (!(determinant > 0) || !(f.t >= 0)) return false;
    float2 mean = float2(p.mean) - 0.5f, extent = sqrt(f.t * conic.yx / determinant);
    float2 low = mean - extent, high = mean + extent;
    int2 first = int2(clamp(floor(low / float2(kTile)), 0.0f, float2(u.tiles)));
    int2 last = int2(clamp(floor(high / float2(kTile)) + 1, 0.0f, float2(u.tiles)));
    int2 size = last - first;
    if (any(size <= 0)) return false;

    f.alongY = size.y < size.x;
    f.mean = f.alongY ? mean.yx : mean;
    f.low = f.alongY ? low.yx : low;
    f.high = f.alongY ? high.yx : high;
    f.first = f.alongY ? first.yx : first;
    f.last = f.alongY ? last.yx : last;
    f.tile = f.alongY ? float2(kTile.yx) : float2(kTile);
    float2 c = f.alongY ? conic.yx : conic;
    f.a = c.y;
    f.b = b;
    f.determinant = determinant;
    float shift = -b * (f.high.y - f.mean.y) / c.x; // Where the derivative along the slice axis vanishes.
    f.extremes = float2(f.mean.x - shift, f.mean.x + shift);
    return true;
}

/// Tiles covered within one slice, as a half-open range along the other axis.
static int2 sliceTiles(thread const Footprint& f, int slice) {
    float2 edges = float2(slice, slice + 1) * f.tile.x;
    float low = INFINITY, high = -INFINITY;
    for (uint k = 0; k < 2; ++k) {
        if (edges[k] >= f.low.x && edges[k] <= f.high.x) {
            float h = edges[k] - f.mean.x, middle = f.mean.y - f.b * h / f.a;
            float root = sqrt(max(0.0f, f.t * f.a - f.determinant * h * h)) / f.a;
            low = min(low, middle - root);
            high = max(high, middle + root);
        }
        if (f.extremes[k] >= edges.x && f.extremes[k] < edges.y) {
            low = min(low, k == 0 ? f.low.y : f.high.y);
            high = max(high, k == 0 ? f.low.y : f.high.y);
        }
    }
    if (!(low <= high)) return 0;
    return int2(clamp(floor(low / f.tile.y), float(f.first.y), float(f.last.y)),
                clamp(floor(high / f.tile.y) + 1, float(f.first.y), float(f.last.y)));
}

// MARK: Projection and tile lists

static float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }

/// Fills in everything about one splat, and returns whether this view sees it.
static bool projectSplat(constant Uniforms& u, Splat s, device const Rest& rest, device Projected& projected,
                         device uint& tileCount, device uint& depthKey) {
    depthKey = 0xffffffff;
    tileCount = 0;
    projected.opacity = 0;
    View v = viewSplat(u, s.position);
    if (!(v.t.z > kNear)) return false;

    float3x2 a = projectedAxes(v, rotationColumns(normalize(float4(s.rotation))), exp(float3(s.logScale)));
    float3 covariance = filteredCovariance(a);
    float determinant = covariance.x * covariance.z - covariance.y * covariance.y;
    if (!(determinant > 0) || isinf(determinant)) return false;
    // The filter spreads the splat out, so dim it by the same factor to keep its total contribution.
    float c01 = cross2(a[0], a[1]), c02 = cross2(a[0], a[2]), c12 = cross2(a[1], a[2]);
    float unfiltered = max(1e-6f, c01 * c01 + c02 * c02 + c12 * c12);
    Projected p;
    p.opacity = min(sqrt(unfiltered / determinant) / (1 + exp(-s.opacityLogit)) / (1 - u.dropout), kMaxAlpha);
    p.mean = u.focal * v.t.xy / v.t.z + u.center;
    p.conic = float3(covariance.z, -covariance.y, covariance.x) / determinant;
    Footprint f;
    if (!(p.opacity > u.minAlpha) || !makeFootprint(u, p, f)) return false;
    uint count = 0;
    for (int slice = f.first.x; slice < f.last.x; ++slice) {
        int2 range = sliceTiles(f, slice);
        count += max(0, range.y - range.x);
    }
    if (count == 0) return false;

    float3 color = 0.5f + kSH0 * float3(s.dc);
    if (kDegree > 0) {
        float basis[kRestCoefficients];
        shBasis(normalize(float3(s.position) - u.eye.xyz), basis);
        for (uint k = 0; k < restCount(kDegree); ++k) color += basis[k] * float3(rest.c[k]);
    }
    p.color = half3(u.nearness > 0 ? float3(u.nearness / v.t.z, 0, 0) : max(color, 0.0f));
    projected = p;
    tileCount = count;
    depthKey = as_type<uint>(v.t.z); // Positive floats order like their bits.
    return true;
}

/// False only if the view sees nothing of what is in the box. A splat shows where its ellipse reaches the frame:
///
///     focal * x / z + center + deviations * (reach * focal / z * stretch + filter) >= 0,  and likewise at the other edges.
///
/// Times z, this is linear in the position, so it is enough to look at the corner of the box that is farthest inside.
static bool maySee(constant Uniforms& u, SplatBox box) {
    float3 middle = (float3(box.low) + float3(box.high)) / 2, size = (float3(box.high) - float3(box.low)) / 2;
    float3 farthest = max(abs(float3(box.low)), abs(float3(box.high)));
    if (!(dot(u.row2.xyz, middle) + dot(abs(u.row2.xyz), size) + u.row2.w + box.reach > kNear)) return false;
    float deviations = sqrt(max(0.0f, u.coverage * 2 * log(kMaxAlpha / u.minAlpha)));
    float2 end = float2(u.tiles * kTile), filter = deviations * sqrt(kFilterVariance) + 0.5f;
    float2 ratio = 1.3f * max(abs(u.center), abs(float2(u.size) - u.center)) / u.focal; // The steepest that `viewSplat` allows
    float2 reach = deviations * box.reach * sqrt(1 + ratio * ratio);
    float2 before = (u.center + filter) / u.focal, after = (end - u.center + filter) / u.focal;
    for (uint k = 0; k < 4; ++k) {
        uint axis = k / 2;
        float4 row = axis == 0 ? u.row0 : u.row1;
        float4 plane = k % 2 == 0 ? row + before[axis] * u.row2 : after[axis] * u.row2 - row;
        float inside = dot(plane.xyz, middle) + dot(abs(plane.xyz), size) + plane.w + reach[axis];
        float rounding = 1e-5f * (dot(abs(plane.xyz), farthest) + abs(plane.w));
        if (inside < -rounding) return false;
    }
    return true;
}

kernel void boxSplats(device const Splat* splats [[buffer(0)]], device const Motion* motion [[buffer(1)]],
                      device SplatBox* boxes [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    keepBox(boxes, i, splats[i], motion[i].logDuration);
}

/// Whether the view does without this splat. Even bits for any pair of numbers (PCG).
static bool isDropped(constant Uniforms& u, uint i) {
    if (u.dropout == 0) return false;
    uint state = (i ^ u.seed) * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
    return float((word >> 22) ^ word) < u.dropout * 4294967296.0f;
}

kernel void projectSplats(constant Uniforms& u [[buffer(0)]], device const Splat* splats [[buffer(1)]],
                          device Projected* projected [[buffer(2)]], device uint* tileCounts [[buffer(3)]],
                          device uint* depthKeys [[buffer(4)]], device uint* order [[buffer(5)]],
                          device const Rest* rest [[buffer(6)]], device atomic_uint& visible [[buffer(7)]],
                          device const Motion* motion [[buffer(8), function_constant(kMoving)]],
                          device const SplatBox* boxes [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    order[i] = i;
    if (!maySee(u, boxes[i / 32])) {
        projected[i].opacity = 0;
        tileCounts[i] = 0;
        depthKeys[i] = 0xffffffff;
        return;
    }
    Splat splat = splats[i];
    if (kMoving) splat = moveSplat(u, splat, motion[i]).splat;
    bool isVisible = false;
    if (isDropped(u, i)) {
        projected[i].opacity = 0;
        tileCounts[i] = 0;
        depthKeys[i] = 0xffffffff;
    } else {
        isVisible = projectSplat(u, splat, rest[i], projected[i], tileCounts[i], depthKeys[i]);
    }
    uint count = simd_sum(uint(isVisible));
    if (simd_is_first()) atomic_fetch_add_explicit(&visible, count, memory_order_relaxed);
}

kernel void countPairs(device const uint* order [[buffer(1)]],
                       device const uint* tileCounts [[buffer(2)]], device uint* counts [[buffer(3)]],
                       constant uint& count [[buffer(4)]], uint rank [[thread_position_in_grid]]) {
    if (rank < count) counts[rank] = rank + 1 < count ? tileCounts[order[rank]] : 0; // The last holds the total in the end.
}

kernel void emitPairs(constant Uniforms& u [[buffer(0)]], device const uint* order [[buffer(1)]],
                      device const Projected* projected [[buffer(2)]], device const uint* offsets [[buffer(3)]],
                      device uint* tileKeys [[buffer(4)]], device uint* pairSplats [[buffer(5)]],
                      uint rank [[thread_position_in_grid]]) {
    uint pair = offsets[rank], end = offsets[rank + 1], splat = order[rank];
    if (pair == end) return;
    Footprint f;
    if (makeFootprint(u, projected[splat], f))
        for (int slice = f.first.x; slice < f.last.x; ++slice) {
            int2 range = sliceTiles(f, slice);
            for (int k = range.x; k < range.y && pair < end; ++k, ++pair) {
                tileKeys[pair] = f.alongY ? slice * u.tiles.x + k : k * u.tiles.x + slice;
                pairSplats[pair] = splat;
            }
        }
    // Rounding may differ between kernels. Unused slots go to a tile past the last one.
    for (; pair < end; ++pair) {
        tileKeys[pair] = u.tiles.x * u.tiles.y;
        pairSplats[pair] = splat;
    }
}

kernel void findTileRanges(constant Uniforms& u [[buffer(0)]], device const uint* tileKeys [[buffer(1)]],
                           device packed_uint2* ranges [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint key = tileKeys[i];
    if (i == 0 || tileKeys[i - 1] != key) ranges[key][0] = i;
    if (i + 1 == u.pairCount || tileKeys[i + 1] != key) ranges[key][1] = i + 1;
}

// MARK: Slices of long lists
//
// A tile runs in one SIMD group, so without this the tile with the longest list holds up the whole GPU. Blending is
// associative: slices of a list are blended side by side, each as if it were the first, then joined front to back.
// Tiles with short lists skip all this.

struct Slice { uint tile, begin, end; };

/// What one thread group blends: a whole tile, or for groups past the last tile a slice of one.
struct Work {
    uint tile;
    uint2 range;
    bool isSlice;
    uint state;   // Where the slice keeps its 128 pixels.
};

static uint sliceCount(constant Uniforms& u, uint2 range) {
    uint length = range.y - range.x;
    return length > u.sliceLength ? (length + u.sliceLength - 1) / u.sliceLength : 0;
}

/// False if the group has nothing to do.
static bool makeWork(constant Uniforms& u, device const packed_uint2* ranges, device const Slice* slices,
                     device const uint* sliceOffsets, uint group, thread Work& work) {
    uint tiles = u.tiles.x * u.tiles.y;
    work.isSlice = group >= tiles;
    if (work.isSlice) {
        uint i = group - tiles;
        if (i >= sliceOffsets[tiles]) return false;
        Slice slice = slices[i];
        work.tile = slice.tile;
        work.range = uint2(slice.begin, slice.end);
        work.state = i * kTile.x * kTile.y;
        return true;
    }
    work.tile = group;
    work.range = ranges[group];
    work.state = 0;
    return sliceCount(u, work.range) == 0;
}

kernel void countSlices(constant Uniforms& u [[buffer(0)]], device const packed_uint2* ranges [[buffer(1)]],
                        device uint* counts [[buffer(2)]], uint tile [[thread_position_in_grid]]) {
    counts[tile] = tile < u.tiles.x * u.tiles.y ? sliceCount(u, ranges[tile]) : 0;
}

kernel void cutSlices(constant Uniforms& u [[buffer(0)]], device const packed_uint2* ranges [[buffer(1)]],
                      device const uint* sliceOffsets [[buffer(2)]], device Slice* slices [[buffer(3)]],
                      uint tile [[thread_position_in_grid]]) {
    uint2 range = ranges[tile];
    uint first = sliceOffsets[tile], count = sliceOffsets[tile + 1] - first;
    for (uint k = 0; k < count; ++k) {
        uint begin = range.x + k * u.sliceLength;
        slices[first + k] = {tile, begin, min(begin + u.sliceLength, range.y)};
    }
}

// MARK: Blending
//
// Opacity, color and transmittance have 16 bits, which the GPU gets through faster. Positions, sums and gradients need 32.

struct LanePixels {
    float x;
    float4 y;
    uint column;
    uint4 rows;
    bool4 inside;
};

static LanePixels lanePixels(constant Uniforms& u, uint tile, uint lane) {
    LanePixels p;
    p.column = (tile % u.tiles.x) * kTile.x + lane % 16;
    p.rows = (tile / u.tiles.x) * kTile.y + (lane / 16) * 4 + uint4(0, 1, 2, 3);
    p.x = float(p.column) + 0.5f;
    p.y = float4(p.rows) + 0.5f;
    p.inside = p.column < u.size.x && p.rows < u.size.y;
    return p;
}

/// Alpha of one splat at a lane's 4 pixels. Forward and backward must drop the same contributions.
static half4 splatAlpha(constant Uniforms& u, Projected s, float dx, float4 dy, half4 transmittance) {
    float4 q = s.conic[0] * dx * dx + dy * (2 * s.conic[1] * dx + s.conic[2] * dy);
    half4 alpha = s.opacity * exp(half4(-0.5f * q));
    return select(half4(0), alpha, alpha >= half(u.minAlpha) && transmittance > half(u.stopTransmittance));
}

kernel void renderTiles(constant Uniforms& u [[buffer(0)]], device const Projected* projected [[buffer(1)]],
                        device const packed_uint2* ranges [[buffer(2)]], device const uint* pairSplats [[buffer(3)]],
                        device float4* image [[buffer(4)]], device const Slice* slices [[buffer(5)]],
                        device const uint* sliceOffsets [[buffer(6)]], device float4* states [[buffer(7)]],
                        uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Work work;
    if (!makeWork(u, ranges, slices, sliceOffsets, group, work)) return;
    LanePixels p = lanePixels(u, work.tile, lane);
    float4 red = 0, green = 0, blue = 0;
    half4 transmittance = select(half4(0), half4(1), p.inside);
    uint2 range = work.range;
    for (uint i = range.x; i < range.y; ++i) {
        Projected s = projected[pairSplats[i]];
        half4 alpha = splatAlpha(u, s, p.x - s.mean[0], p.y - s.mean[1], transmittance);
        half4 weight = alpha * transmittance;
        red += float4(s.color[0] * weight);
        green += float4(s.color[1] * weight);
        blue += float4(s.color[2] * weight);
        transmittance *= 1 - alpha;
        if ((i & 7) == 7 && simd_all(all(transmittance <= half(u.stopTransmittance)))) break;
    }
    if (work.isSlice) {
        for (uint k = 0; k < 4; ++k) states[work.state + lane * 4 + k] = float4(red[k], green[k], blue[k], transmittance[k]);
        return;
    }
    for (uint k = 0; k < 4; ++k)
        if (p.inside[k])
            image[p.rows[k] * u.size.x + p.column] =
                float4(float3(red[k], green[k], blue[k]) + transmittance[k] * u.background.xyz, transmittance[k]);
}

/// Joins a tile's slices into the image, and turns each slice's state into what lies in front of it.
kernel void joinSlices(constant Uniforms& u [[buffer(0)]], device const uint* sliceOffsets [[buffer(1)]],
                       device float4* states [[buffer(2)]], device float4* image [[buffer(3)]],
                       uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint first = sliceOffsets[tile], last = sliceOffsets[tile + 1];
    if (first == last) return;
    LanePixels p = lanePixels(u, tile, lane);
    for (uint k = 0; k < 4; ++k) {
        float4 front = float4(0, 0, 0, 1);
        for (uint i = first; i < last; ++i) {
            device float4& state = states[(i * 32 + lane) * 4 + k];
            float4 slice = state;
            state = front;
            front = float4(front.xyz + front.w * slice.xyz, front.w * slice.w);
        }
        if (p.inside[k])
            image[p.rows[k] * u.size.x + p.column] = float4(front.xyz + front.w * u.background.xyz, front.w);
    }
}

// Walks front to back again. The color behind splat i is the finished pixel minus everything up to i, so no
// per-splat state has to be stored and no transmittance has to be divided back out.
//
// With g = dL/dC:  dL/dalpha_i = T_i * dot(c_i, g) - dot(color behind i, g) / (1 - alpha_i)
kernel void backwardTiles(constant Uniforms& u [[buffer(0)]], device const Projected* projected [[buffer(1)]],
                          device const packed_uint2* ranges [[buffer(2)]], device const uint* pairSplats [[buffer(3)]],
                          device const float4* image [[buffer(4)]], device const float4* imageGradient [[buffer(5)]],
                          device atomic_float* splatSums [[buffer(6)]], device const Slice* slices [[buffer(7)]],
                          device const uint* sliceOffsets [[buffer(8)]], device const float4* states [[buffer(9)]],
                          uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Work work;
    if (!makeWork(u, ranges, slices, sliceOffsets, group, work)) return;
    LanePixels p = lanePixels(u, work.tile, lane);
    half4 transmittance = select(half4(0), half4(1), p.inside);
    float4 gRed = 0, gGreen = 0, gBlue = 0, behind = 0;
    for (uint k = 0; k < 4; ++k) {
        if (!p.inside[k]) continue;
        uint pixel = p.rows[k] * u.size.x + p.column;
        float3 g = imageGradient[pixel].xyz;
        gRed[k] = g.x; gGreen[k] = g.y; gBlue[k] = g.z;
        float4 front = work.isSlice ? states[work.state + lane * 4 + k] : float4(0, 0, 0, 1);
        behind[k] = dot(image[pixel].xyz - front.xyz, g);
        transmittance[k] = front.w;
    }
    uint2 range = work.range;
    for (uint i = range.x; i < range.y; ++i) {
        uint splat = pairSplats[i];
        Projected s = projected[splat];
        float dx = p.x - s.mean[0];
        float4 dy = p.y - s.mean[1];
        half4 alpha = splatAlpha(u, s, dx, dy, transmittance);
        if (simd_any(any(alpha > 0))) {
            // Gradients would not fit 16 bits behind nearly opaque splats.
            float4 weight = float4(alpha * transmittance);
            float4 colorGradient = s.color[0] * gRed + s.color[1] * gGreen + s.color[2] * gBlue;
            behind -= weight * colorGradient;
            float4 e = weight * colorGradient - float4(alpha) * behind / float4(1 - alpha);
            float sum = dot(e, 1), sumY = dot(e, dy);
            float3 first = simd_sum(float3(sum, sum * dx, sumY));
            float3 second = simd_sum(float3(sum * dx * dx, sumY * dx, dot(e, dy * dy)));
            float3 color = simd_sum(float3(dot(weight, gRed), dot(weight, gGreen), dot(weight, gBlue)));
            float sums[kSumFloats] = {first.x, first.y, first.z, second.x, second.y, second.z, color.x, color.y, color.z, 0, 0, 0};
            if (kStatistics) {
                float2 absolute = simd_sum(float2(dot(abs(e), abs(s.conic[0] * dx + s.conic[1] * dy)),
                                                  dot(abs(e), abs(s.conic[1] * dx + s.conic[2] * dy))));
                sums[9] = absolute.x;
                sums[10] = absolute.y;
                sums[11] = simd_any(any(alpha > 0 && transmittance > kUnobstructed));
            }
            if (lane < (kStatistics ? kSumFloats : 9))
                atomic_fetch_add_explicit(&splatSums[splat * kSumFloats + lane], sums[lane], memory_order_relaxed);
            transmittance *= 1 - alpha;
        }
        if ((i & 7) == 7 && simd_all(all(transmittance <= half(u.stopTransmittance)))) break;
    }
}

// MARK: Splat gradients

/// Writes the full gradient: 14 geometry floats, the 45 harmonics coefficients, then 5 motion floats. Training goes straight from
/// `Sums` to the parameter update instead; this is for checking the math.
kernel void writeGradients(constant Uniforms& u [[buffer(0)]], device const Splat* splats [[buffer(1)]],
                           device const Rest* rest [[buffer(2)]], device const Projected* projected [[buffer(3)]],
                           device const Sums* sums [[buffer(4)]], device float* gradients [[buffer(5)]], device const Motion* motion [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    const uint stride = kSplatFloats + 3 * kRestCoefficients + kMotionFloats;
    device float* out = gradients + i * stride;
    for (uint k = 0; k < stride; ++k) out[k] = 0;
    if (projected[i].opacity == 0) return;
    Moved moved = moveSplat(u, splats[i], motion[i]);
    SplatGradient g = splatGradient(u, moved.splat, rest[i], projected[i], sums[i]);
    MotionGradient d = motionGradient(g, splats[i], motion[i], moved);
    for (uint k = 0; k < 3; ++k) out[59 + k] = d.velocity[k];
    out[62] = d.time;
    out[63] = d.logDuration;
    float basis[kRestCoefficients];
    shBasis(g.direction, basis);
    for (uint k = 0; k < 3; ++k) {
        out[k] = g.position[k];
        out[3 + k] = g.logScale[k];
        out[11 + k] = kSH0 * g.color[k];
        for (uint c = 0; c < restCount(u.degree); ++c) out[14 + c * 3 + k] = basis[c] * g.color[k];
    }
    for (uint k = 0; k < 4; ++k) out[6 + k] = g.rotation[k];
    out[10] = g.opacityLogit;
}
