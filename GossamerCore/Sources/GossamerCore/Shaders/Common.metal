#include <metal_stdlib>
using namespace metal;

// Shared by every kernel that looks at splats. Prepended to each .metal file when it is compiled.

constant uint2 kTile = uint2(16, 8);
constant float kNear = 0.2f;
constant float kFilterVariance = 0.1f;   // Pixel low-pass added to every projected covariance.
constant float kMaxAlpha = 255.0f / 256; // Keeps 1 / (1 - alpha) bounded in the backward pass.
constant float kSH0 = 0.28209479177387814f;
constant uint kSplatFloats = 14, kRestCoefficients = 15, kSumFloats = 12;

struct Uniforms {
    float4 row0, row1, row2; // World to camera: rotation row in xyz, translation in w.
    float2 focal, center;
    uint2 size, tiles;
    float4 background, eye;
    float minAlpha, stopTransmittance;
    float coverage;          // Scales the squared radius of the ellipse that decides which tiles list a splat.
    uint splatCount, pairCount, degree;
    uint sliceLength;        // Longer tile lists are cut into slices of this many splats.
    float time;              // Seconds into the clip at which the photo was taken.
    float nearness;          // Above 0, a splat's color is (nearness / depth, 0, 0) instead of its own.
    float dropout;           // The share of splats left out at random
    uint seed;               // Which ones those are
};

struct Splat {
    packed_float3 position, logScale;
    packed_float4 rotation; // w, x, y, z
    float opacityLogit;
    packed_float3 dc;
};
static_assert(sizeof(Splat) == kSplatFloats * 4, "Splat must match Splat.floats in Swift");

/// Matches `SplatModel.restStride`.
struct Rest { packed_half3 c[kRestCoefficients]; half unused; };

/// How a splat moves and when it shows: position + velocity * (t - time), and a Gaussian fade around `time`.
struct Motion {
    packed_float3 velocity;
    float time, logDuration;
};
constant uint kMotionFloats = 5;
constant float kStill = 5; // Splats with a longer log duration never move or fade.

struct Moved {
    Splat splat;
    float dt, inverseVariance; // 0 for still splats
};

/// The splat as it is at the view's time.
static inline Moved moveSplat(constant Uniforms& u, Splat s, Motion m) {
    if (m.logDuration > kStill) return { s, 0, 0 };
    float dt = u.time - m.time, inverseVariance = exp(-2 * m.logDuration);
    s.position = float3(s.position) + dt * float3(m.velocity);
    float opacity = clamp(exp(-0.5f * dt * dt * inverseVariance) / (1 + exp(-s.opacityLogit)), 1e-12f, 1 - 1e-6f);
    s.opacityLogit = log(opacity / (1 - opacity));
    return { s, dt, inverseVariance };
}

/// Where 32 splats next to each other in memory are, so that a view that sees none of them can tell at once.
struct SplatBox {
    packed_float3 low, high; // Of their centers
    float reach;             // The largest standard deviation along any axis. Infinite if any of them moves.
};

/// All threads of a SIMD group must take part, each with one of the 32 splats.
static inline void keepBox(device SplatBox* boxes, uint i, Splat s, float logDuration) {
    float3 position = s.position, scale = exp(float3(s.logScale));
    float reach = logDuration > kStill ? max3(scale.x, scale.y, scale.z) : INFINITY;
    SplatBox box = { simd_min(position), simd_max(position), simd_max(reach) };
    if (simd_is_first()) boxes[i / 32] = box;
}

/// Rendering reads these all over the place, so they are kept small.
struct Projected {
    packed_float2 mean;
    packed_float3 conic; // Inverse 2D covariance: xx, xy, yy.
    half opacity;        // 0 for splats this view does not see.
    packed_half3 color;
};
static_assert(sizeof(Projected) == 28, "Projected must match Rasterizer.projectedStride");

struct View {
    float3 t;       // Splat center in camera space.
    float3 m0, m1;  // Rows of J * W, which maps world offsets to pixels.
    float2 ratio;   // x/z and y/z, clamped where the projection is badly distorted.
    bool2 clamped;
};

static inline View viewSplat(constant Uniforms& u, float3 position) {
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

static inline float3x3 rotationColumns(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
                    float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
                    float3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
}

/// 2x3 factor A of the projected covariance A * transpose(A); column k is splat axis k in pixels.
static inline float3x2 projectedAxes(View v, float3x3 r, float3 scale) {
    return float3x2(scale.x * float2(dot(v.m0, r[0]), dot(v.m1, r[0])),
                    scale.y * float2(dot(v.m0, r[1]), dot(v.m1, r[1])),
                    scale.z * float2(dot(v.m0, r[2]), dot(v.m1, r[2])));
}

/// The covariance xx, xy, yy, including the pixel filter.
static inline float3 filteredCovariance(float3x2 a) {
    return float3(a[0].x * a[0].x + a[1].x * a[1].x + a[2].x * a[2].x + kFilterVariance,
                  a[0].x * a[0].y + a[1].x * a[1].y + a[2].x * a[2].y,
                  a[0].y * a[0].y + a[1].y * a[1].y + a[2].y * a[2].y + kFilterVariance);
}

// MARK: Spherical harmonics

static inline uint restCount(uint degree) { return degree * (degree + 2); }

/// Values of the degree 1 to 3 basis functions for a unit direction.
static inline void shBasis(float3 d, thread float (&b)[kRestCoefficients]) {
    float x = d.x, y = d.y, z = d.z, xx = x * x, yy = y * y, zz = z * z;
    b[0] = -0.4886025119f * y;
    b[1] = 0.4886025119f * z;
    b[2] = -0.4886025119f * x;
    b[3] = 1.0925484306f * x * y;
    b[4] = -1.0925484306f * y * z;
    b[5] = 0.3153915653f * (2 * zz - xx - yy);
    b[6] = -1.0925484306f * x * z;
    b[7] = 0.5462742153f * (xx - yy);
    b[8] = -0.5900435899f * y * (3 * xx - yy);
    b[9] = 2.8906114426f * x * y * z;
    b[10] = -0.4570457995f * y * (4 * zz - xx - yy);
    b[11] = 0.3731763326f * z * (2 * zz - 3 * xx - 3 * yy);
    b[12] = -0.4570457995f * x * (4 * zz - xx - yy);
    b[13] = 1.4453057213f * z * (xx - yy);
    b[14] = -0.5900435899f * x * (xx - 3 * yy);
}

/// Gradient of sum(weights[k] * basis[k]) by direction, ignoring that directions have unit length.
static inline float3 shBasisGradient(float3 d, uint degree, thread const float (&w)[kRestCoefficients]) {
    float x = d.x, y = d.y, z = d.z, xx = x * x, yy = y * y, zz = z * z;
    float3 g = 0;
    if (degree >= 1) g += 0.4886025119f * float3(-w[2], -w[0], w[1]);
    if (degree >= 2)
        g += 1.0925484306f * (w[3] * float3(y, x, 0) - w[4] * float3(0, z, y) - w[6] * float3(z, 0, x) + w[7] * float3(x, -y, 0))
           + 0.6307831306f * w[5] * float3(-x, -y, 2 * z);
    if (degree >= 3)
        g += -0.5900435899f * w[8] * float3(6 * x * y, 3 * (xx - yy), 0)
           + 2.8906114426f * w[9] * float3(y * z, x * z, x * y)
           - 0.4570457995f * w[10] * float3(-2 * x * y, 4 * zz - xx - 3 * yy, 8 * y * z)
           + 0.3731763326f * w[11] * float3(-6 * x * z, -6 * y * z, 6 * zz - 3 * xx - 3 * yy)
           - 0.4570457995f * w[12] * float3(4 * zz - 3 * xx - yy, -2 * x * y, 8 * x * z)
           + 1.4453057213f * w[13] * float3(2 * x * z, -2 * y * z, xx - yy)
           - 0.5900435899f * w[14] * float3(3 * (xx - yy), -6 * x * y, 0);
    return g;
}

// MARK: Gradients of one splat in one view

/// What the backward pass sums over pixels. e is alpha * dL/dalpha, and d the offset of the pixel from the mean.
struct Sums {
    float e;
    packed_float2 ed;         // e * d
    packed_float3 edd;        // e * d.x^2, e * d.x * d.y, e * d.y^2
    packed_float3 color;      // dL/dRGB
    packed_float2 absolute;   // |e| * |conic * d|, the mean gradient without cancellation
    float hit;                // Above 0 if some pixel sees the splat almost unobstructed
};
static_assert(sizeof(Sums) == kSumFloats * 4, "Sums must match kSumFloats");

struct SplatGradient {
    float3 position, logScale;
    float4 rotation;
    float opacityLogit;
    float3 color;             // dL/dRGB; harmonics gradients are this times their basis values
    float3 direction;
    float3 byDirection;       // The part of position that comes from harmonics seen from another side
};

static inline float2x2 conicMatrix(Projected p) {
    return float2x2(float2(p.conic[0], p.conic[1]), float2(p.conic[1], p.conic[2]));
}

static inline SplatGradient splatGradient(constant Uniforms& u, Splat s, device const Rest& rest, Projected flat, Sums sums) {
    SplatGradient g;
    View v = viewSplat(u, s.position);
    float4 q = float4(s.rotation);
    float inverseNorm = 1 / length(q);
    q *= inverseNorm;
    float3x3 r = rotationColumns(q);
    float3 scale = exp(float3(s.logScale));
    float3x2 a = projectedAxes(v, r, scale);

    // Moments of the pixel offsets give the gradients of the 2D mean and covariance.
    float2x2 conic = conicMatrix(flat);
    float2 dMean = conic * float2(sums.ed);
    float2x2 dCovariance = 0.5f * (conic * float2x2(float2(sums.edd[0], sums.edd[1]), float2(sums.edd[1], sums.edd[2])) * conic);

    float3x2 dA = 2.0f * (dCovariance * a);
    g.logScale = float3(dot(dA[0], a[0]), dot(dA[1], a[1]), dot(dA[2], a[2]));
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
    g.position = dXY.x * u.row0.xyz + dXY.y * u.row1.xyz + dZ * u.row2.xyz;

    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3 c0 = dR[0], c1 = dR[1], c2 = dR[2];
    float4 dQ = 2 * float4(z * c0.y - y * c0.z - z * c1.x + x * c1.z + y * c2.x - x * c2.y,
                           y * c0.y + z * c0.z + y * c1.x - 2 * x * c1.y + w * c1.z + z * c2.x - w * c2.y - 2 * x * c2.z,
                           -2 * y * c0.x + x * c0.y - w * c0.z + x * c1.x + z * c1.z + w * c2.x + z * c2.y - 2 * y * c2.z,
                           -2 * z * c0.x + w * c0.y + x * c0.z - w * c1.x - 2 * z * c1.y + y * c1.z + x * c2.x + y * c2.y);
    g.rotation = (dQ - q * dot(q, dQ)) * inverseNorm; // Only the direction of the quaternion matters.

    // InstantGS treats the filter-compensated opacity as if it changed one for one with the sigmoid.
    float opacity = 1 / (1 + exp(-s.opacityLogit));
    g.opacityLogit = sums.e / flat.opacity * opacity * (1 - opacity);

    g.color = select(float3(0), float3(sums.color), float3(flat.color) > 0);
    g.byDirection = 0;
    if (u.nearness > 0) {
        g.position -= g.color.x * u.nearness / (v.t.z * v.t.z) * u.row2.xyz;
        g.color = 0;
        g.direction = float3(0, 0, 1);
        return g;
    }
    float3 offset = float3(s.position) - u.eye.xyz;
    float inverseDistance = 1 / length(offset);
    g.direction = offset * inverseDistance;
    if (u.degree > 0) {
        float weights[kRestCoefficients];
        for (uint k = 0; k < kRestCoefficients; ++k)
            weights[k] = k < restCount(u.degree) ? dot(float3(rest.c[k]), g.color) : 0;
        float3 dDirection = shBasisGradient(g.direction, u.degree, weights);
        g.byDirection = (dDirection - g.direction * dot(g.direction, dDirection)) * inverseDistance;
        g.position += g.byDirection;
    }
    return g;
}

struct MotionGradient { float3 velocity; float time, logDuration; };

/// Turns the gradient of a moved splat into that of the splat itself, and of its motion.
static inline MotionGradient motionGradient(thread SplatGradient& g, Splat s, Motion m, Moved moved) {
    if (moved.inverseVariance == 0) return { 0, 0, 0 };
    float byLogOpacity = g.opacityLogit * (1 + exp(moved.splat.opacityLogit)); // Divided by 1 - opacity
    g.opacityLogit = byLogOpacity / (1 + exp(s.opacityLogit));
    float slope = moved.dt * moved.inverseVariance;
    return { g.position * moved.dt, byLogOpacity * slope - dot(g.position, float3(m.velocity)), byLogOpacity * slope * moved.dt };
}
