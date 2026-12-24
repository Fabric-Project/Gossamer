#include <metal_stdlib>
using namespace metal;

// Forward and backward splatting for one view.
//
// A tile is 16x8 pixels, rendered by one 32-wide SIMD group: lane l owns the 4 vertically adjacent pixels at
// x = l % 16, y = 4 * (l / 16) ... + 3. Per-splat values are uniform across the SIMD group, so one simd_sum
// reduces a splat's gradient over the whole tile.

constant uint2 kTile = uint2(16, 8);
constant float kNear = 0.01f;
constant float kFilterVariance = 0.1f;   // Pixel low-pass added to every projected covariance.
constant float kMaxAlpha = 254.0f / 255; // Keeps 1 / (1 - alpha) bounded in the backward pass.
constant float kSH0 = 0.28209479177387814f;
constant uint kSplatFloats = 14;
constant uint kSumFloats = 9;
constant bool kAtomicAccumulation [[function_constant(0)]];

struct Uniforms {
    float4 row0, row1, row2; // World to camera: rotation row in xyz, translation in w.
    float2 focal, center;
    uint2 size, tiles;
    float4 background;
    float minAlpha, stopTransmittance;
    uint splatCount, pairCount;
};

struct Splat {
    packed_float3 position, logScale;
    packed_float4 rotation; // w, x, y, z
    float opacityLogit;
    packed_float3 dc;
};
static_assert(sizeof(Splat) == kSplatFloats * 4, "Splat must match Splat.floats in Swift");

struct Projected {
    packed_float2 mean;
    packed_float3 conic; // Inverse 2D covariance: xx, xy, yy.
    float opacity;
    packed_float3 color;
};

struct View {
    float3 t;       // Splat center in camera space.
    float3 m0, m1;  // Rows of J * W, which maps world offsets to pixels.
    float2 ratio;   // x/z and y/z, clamped where the projection is badly distorted.
    bool2 clamped;
};

static View viewSplat(constant Uniforms& u, float3 position) {
    View v;
    v.t = float3(dot(u.row0.xyz, position) + u.row0.w, dot(u.row1.xyz, position) + u.row1.w,
                 dot(u.row2.xyz, position) + u.row2.w);
    // Linearizing the projection far outside the frame gives huge, wrong footprints.
    float2 low = 1.3f * -u.center / u.focal, high = 1.3f * (float2(u.size) - u.center) / u.focal;
    float2 ratio = v.t.xy / v.t.z;
    v.ratio = clamp(ratio, low, high);
    v.clamped = ratio != v.ratio;
    float2 j = u.focal / v.t.z;
    v.m0 = j.x * (u.row0.xyz - v.ratio.x * u.row2.xyz);
    v.m1 = j.y * (u.row1.xyz - v.ratio.y * u.row2.xyz);
    return v;
}

static float3x3 rotationColumns(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
                    float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
                    float3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
}

/// 2x3 factor A of the projected covariance A * transpose(A); column k is splat axis k in pixels.
static float3x2 projectedAxes(View v, float3x3 r, float3 scale) {
    return float3x2(scale.x * float2(dot(v.m0, r[0]), dot(v.m1, r[0])),
                    scale.y * float2(dot(v.m0, r[1]), dot(v.m1, r[1])),
                    scale.z * float2(dot(v.m0, r[2]), dot(v.m1, r[2])));
}

// MARK: Projection and tile lists

kernel void projectSplats(constant Uniforms& u [[buffer(0)]], device const Splat* splats [[buffer(1)]],
                          device Projected* projected [[buffer(2)]], device ushort4* tileRects [[buffer(3)]],
                          device uint* depthKeys [[buffer(4)]], device uint* order [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    order[i] = i;
    depthKeys[i] = 0xffffffff;
    tileRects[i] = 0;
    Splat s = splats[i];
    View v = viewSplat(u, s.position);
    if (!(v.t.z > kNear)) return;

    float opacity = min(1 / (1 + exp(-s.opacityLogit)), kMaxAlpha);
    if (!(opacity > u.minAlpha)) return;
    float3x2 a = projectedAxes(v, rotationColumns(normalize(float4(s.rotation))), exp(float3(s.logScale)));
    float xx = a[0].x * a[0].x + a[1].x * a[1].x + a[2].x * a[2].x + kFilterVariance;
    float yy = a[0].y * a[0].y + a[1].y * a[1].y + a[2].y * a[2].y + kFilterVariance;
    float xy = a[0].x * a[0].y + a[1].x * a[1].y + a[2].x * a[2].y;
    float inverseDeterminant = 1 / (xx * yy - xy * xy);
    if (!(inverseDeterminant > 0) || isinf(inverseDeterminant)) return;
    float2 mean = u.focal * v.t.xy / v.t.z + u.center;

    // Bounding box of the ellipse where alpha falls to minAlpha.
    float2 extent = sqrt(2 * log(opacity / u.minAlpha) * float2(xx, yy));
    float2 low = floor((mean - extent) / float2(kTile)), high = floor((mean + extent) / float2(kTile)) + 1;
    low = clamp(low, 0.0f, float2(u.tiles));
    high = clamp(high, 0.0f, float2(u.tiles));
    if (!all(high > low)) return;

    projected[i] = {mean, float3(yy, -xy, xx) * inverseDeterminant, opacity, max(0.5f + kSH0 * float3(s.dc), 0.0f)};
    tileRects[i] = ushort4(ushort2(low), ushort2(high));
    depthKeys[i] = as_type<uint>(v.t.z); // Positive floats order like their bits.
}

kernel void countPairs(constant Uniforms& u [[buffer(0)]], device const uint* order [[buffer(1)]],
                       device const ushort4* tileRects [[buffer(2)]], device uint* counts [[buffer(3)]],
                       uint rank [[thread_position_in_grid]]) {
    ushort4 r = rank < u.splatCount ? tileRects[order[rank]] : ushort4(0);
    counts[rank] = uint(r.z - r.x) * uint(r.w - r.y);
}

kernel void emitPairs(constant Uniforms& u [[buffer(0)]], device const uint* order [[buffer(1)]],
                      device const ushort4* tileRects [[buffer(2)]], device const uint* offsets [[buffer(3)]],
                      device uint* tileKeys [[buffer(4)]], device uint* pairIds [[buffer(5)]],
                      device uint* pairSplats [[buffer(6)]], device packed_uint2* splatPairs [[buffer(7)]],
                      uint rank [[thread_position_in_grid]]) {
    uint splat = order[rank], pair = offsets[rank];
    splatPairs[splat] = uint2(pair, offsets[rank + 1]);
    ushort4 r = tileRects[splat];
    for (uint y = r.y; y < r.w; ++y)
        for (uint x = r.x; x < r.z; ++x, ++pair) {
            tileKeys[pair] = y * u.tiles.x + x;
            pairIds[pair] = pair;
            pairSplats[pair] = splat;
        }
}

kernel void findTileRanges(constant Uniforms& u [[buffer(0)]], device const uint* tileKeys [[buffer(1)]],
                           device packed_uint2* ranges [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint key = tileKeys[i];
    if (i == 0 || tileKeys[i - 1] != key) ranges[key][0] = i;
    if (i + 1 == u.pairCount || tileKeys[i + 1] != key) ranges[key][1] = i + 1;
}

// MARK: Blending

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
static float4 splatAlpha(constant Uniforms& u, Projected s, float dx, float4 dy, float4 transmittance) {
    float4 q = s.conic[0] * dx * dx + dy * (2 * s.conic[1] * dx + s.conic[2] * dy);
    float4 alpha = s.opacity * exp(-0.5f * q);
    return select(float4(0), alpha, alpha >= u.minAlpha && transmittance > u.stopTransmittance);
}

kernel void renderTiles(constant Uniforms& u [[buffer(0)]], device const Projected* projected [[buffer(1)]],
                        device const packed_uint2* ranges [[buffer(2)]], device const uint* pairIds [[buffer(3)]],
                        device const uint* pairSplats [[buffer(4)]], device float4* image [[buffer(5)]],
                        uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    LanePixels p = lanePixels(u, tile, lane);
    float4 red = 0, green = 0, blue = 0, transmittance = select(float4(0), float4(1), p.inside);
    uint2 range = ranges[tile];
    for (uint i = range.x; i < range.y; ++i) {
        Projected s = projected[pairSplats[pairIds[i]]];
        float4 alpha = splatAlpha(u, s, p.x - s.mean[0], p.y - s.mean[1], transmittance);
        float4 weight = alpha * transmittance;
        red += s.color[0] * weight;
        green += s.color[1] * weight;
        blue += s.color[2] * weight;
        transmittance *= 1 - alpha;
        if ((i & 7) == 7 && simd_all(all(transmittance <= u.stopTransmittance))) break;
    }
    for (uint k = 0; k < 4; ++k)
        if (p.inside[k])
            image[p.rows[k] * u.size.x + p.column] =
                float4(float3(red[k], green[k], blue[k]) + transmittance[k] * u.background.xyz, transmittance[k]);
}

// Walks front to back again. The color behind splat i is the finished pixel minus everything up to i, so no
// per-splat state has to be stored and no transmittance has to be divided back out.
//
// With g = dL/dC:  dL/dalpha_i = T_i * dot(c_i, g) - dot(color behind i, g) / (1 - alpha_i)
kernel void backwardTiles(constant Uniforms& u [[buffer(0)]], device const Projected* projected [[buffer(1)]],
                          device const packed_uint2* ranges [[buffer(2)]], device const uint* pairIds [[buffer(3)]],
                          device const uint* pairSplats [[buffer(4)]], device const float4* image [[buffer(5)]],
                          device const float4* imageGradient [[buffer(6)]],
                          device atomic_float* splatSums [[buffer(7), function_constant(kAtomicAccumulation)]],
                          device float* pairSums [[buffer(8)]],
                          uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    LanePixels p = lanePixels(u, tile, lane);
    float4 gRed = 0, gGreen = 0, gBlue = 0, behind = 0;
    for (uint k = 0; k < 4; ++k) {
        if (!p.inside[k]) continue;
        uint pixel = p.rows[k] * u.size.x + p.column;
        float3 g = imageGradient[pixel].xyz;
        gRed[k] = g.x; gGreen[k] = g.y; gBlue[k] = g.z;
        behind[k] = dot(image[pixel].xyz, g);
    }
    float4 transmittance = select(float4(0), float4(1), p.inside);
    uint2 range = ranges[tile];
    for (uint i = range.x; i < range.y; ++i) {
        uint pair = pairIds[i], splat = pairSplats[pair];
        Projected s = projected[splat];
        float dx = p.x - s.mean[0];
        float4 dy = p.y - s.mean[1];
        float4 alpha = splatAlpha(u, s, dx, dy, transmittance);
        if (simd_any(any(alpha > 0))) {
            float4 weight = alpha * transmittance;
            float4 colorGradient = s.color[0] * gRed + s.color[1] * gGreen + s.color[2] * gBlue;
            behind -= weight * colorGradient;
            // alpha * dL/dalpha, the factor shared by the opacity, mean and covariance gradients.
            float4 e = weight * colorGradient - alpha * behind / (1 - alpha);
            float sum = dot(e, 1), sumY = dot(e, dy);
            float3 first = simd_sum(float3(sum, sum * dx, sumY));
            float3 second = simd_sum(float3(sum * dx * dx, sumY * dx, dot(e, dy * dy)));
            float3 color = simd_sum(float3(dot(weight, gRed), dot(weight, gGreen), dot(weight, gBlue)));
            float sums[kSumFloats] = {first.x, first.y, first.z, second.x, second.y, second.z, color.x, color.y, color.z};
            if (lane < kSumFloats) {
                if (kAtomicAccumulation)
                    atomic_fetch_add_explicit(&splatSums[splat * kSumFloats + lane], sums[lane], memory_order_relaxed);
                else
                    pairSums[pair * kSumFloats + lane] = sums[lane];
            }
            transmittance *= 1 - alpha;
        }
        if ((i & 7) == 7 && simd_all(all(transmittance <= u.stopTransmittance))) break;
    }
}

// MARK: Splat gradients

// Runs in memory order, not depth order: neighboring threads then read neighboring splats.

kernel void backwardSplats(constant Uniforms& u [[buffer(0)]], device const Splat* splats [[buffer(1)]],
                           device const Projected* projected [[buffer(2)]], device const packed_uint2* splatPairs [[buffer(3)]],
                           device const float* sums [[buffer(4)]], device float* gradients [[buffer(5)]],
                           uint splat [[thread_position_in_grid]]) {
    device float* out = gradients + splat * kSplatFloats;
    uint begin = splatPairs[splat][0], end = splatPairs[splat][1];
    if (begin == end) {
        for (uint k = 0; k < kSplatFloats; ++k) out[k] = 0;
        return;
    }
    // Pairs were numbered splat by splat, so one splat's records are contiguous.
    uint first = kAtomicAccumulation ? splat : begin, last = kAtomicAccumulation ? splat + 1 : end;
    float total[kSumFloats] = {};
    for (uint r = first; r < last; ++r)
        for (uint k = 0; k < kSumFloats; ++k) total[k] += sums[r * kSumFloats + k];

    Splat s = splats[splat];
    Projected flat = projected[splat];
    View v = viewSplat(u, s.position);
    float4 q = float4(s.rotation);
    float inverseNorm = 1 / length(q);
    q *= inverseNorm;
    float3x3 r = rotationColumns(q);
    float3 scale = exp(float3(s.logScale));
    float3x2 a = projectedAxes(v, r, scale);

    // Moments of the pixel offsets give the gradients of the 2D mean and covariance.
    float2x2 conic = float2x2(float2(flat.conic[0], flat.conic[1]), float2(flat.conic[1], flat.conic[2]));
    float2 dMean = conic * float2(total[1], total[2]);
    float2x2 dCovariance = 0.5f * (conic * float2x2(float2(total[3], total[4]), float2(total[4], total[5])) * conic);

    float3x2 dA = 2.0f * (dCovariance * a);
    float3 dLogScale = float3(dot(dA[0], a[0]), dot(dA[1], a[1]), dot(dA[2], a[2]));
    float3 dM0 = 0, dM1 = 0;
    float3x3 dR;
    for (uint k = 0; k < 3; ++k) {
        dM0 += dA[k].x * scale[k] * r[k];
        dM1 += dA[k].y * scale[k] * r[k];
        dR[k] = scale[k] * (dA[k].x * v.m0 + dA[k].y * v.m1);
    }

    // The center moves the 2D mean and also changes the projection Jacobian J:
    // m0 = fx/z * (row0 - ratio.x * row2), and likewise m1.
    float2 j = u.focal / v.t.z, ratio = v.t.xy / v.t.z;
    float2 dRatio = -j * float2(dot(dM0, u.row2.xyz), dot(dM1, u.row2.xyz));
    dRatio = select(dRatio, float2(0), v.clamped);
    float2 dXY = j * dMean + dRatio / v.t.z;
    float dZ = -dot(ratio, dXY) - (dot(dM0, v.m0) + dot(dM1, v.m1)) / v.t.z;
    float3 dPosition = dXY.x * u.row0.xyz + dXY.y * u.row1.xyz + dZ * u.row2.xyz;

    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3 c0 = dR[0], c1 = dR[1], c2 = dR[2];
    float4 dQ = 2 * float4(z * c0.y - y * c0.z - z * c1.x + x * c1.z + y * c2.x - x * c2.y,
                           y * c0.y + z * c0.z + y * c1.x - 2 * x * c1.y + w * c1.z + z * c2.x - w * c2.y - 2 * x * c2.z,
                           -2 * y * c0.x + x * c0.y - w * c0.z + x * c1.x + z * c1.z + w * c2.x + z * c2.y - 2 * y * c2.z,
                           -2 * z * c0.x + w * c0.y + x * c0.z - w * c1.x - 2 * z * c1.y + y * c1.z + x * c2.x + y * c2.y);
    dQ = (dQ - q * dot(q, dQ)) * inverseNorm; // Only the direction of the quaternion matters.

    float3 dColor = select(float3(0), float3(total[6], total[7], total[8]), float3(flat.color) > 0);
    for (uint k = 0; k < 3; ++k) {
        out[k] = dPosition[k];
        out[3 + k] = dLogScale[k];
        out[11 + k] = kSH0 * dColor[k];
    }
    for (uint k = 0; k < 4; ++k) out[6 + k] = dQ[k];
    out[10] = total[0] * (1 - flat.opacity);
}
