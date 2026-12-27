// What a camera does to light, after PPISP (Deutsch et al., 2026). See PPISP.swift. Fitted together with the splats, so that they
// need not explain it. In this order: exposure and color, which differ by photo, and vignetting and tone curve, which belong to the lens.

constant uint kSums = 36;
constant uint kGroup = 256;

/// The parameters, ready to use. Gradients come in the same order.
struct ISP {
    float exposure;       // Factor
    float vignette[15];   // Per channel: center x and y, then the factors of r^2, r^4 and r^6
    float color[8];       // Where pure blue, red and green go (red and green share), then the weights of red and green
    float curve[12];      // Per channel: toe, shoulder, gamma, center
    uint width, height;
};

/// Which part of a fisheye photo the image shows, if it does. Vignetting belongs to the whole photo.
struct Part {
    float3x3 turn;
    float2 focal, center, lensFocal, lensCenter, distortion, size;
    uint isFisheye;
};

/// From the middle of the photo, in units of its longer side
static float2 place(constant ISP& u, constant Part& part, uint i) {
    float2 at = float2(i % u.width, i / u.width) + 0.5f;
    if (!part.isFisheye) return (at - 0.5f * float2(u.width, u.height)) / max(u.width, u.height);
    float3 d = part.turn * float3((at - part.center) / part.focal, 1);
    float across = length(d.xy), angle = atan2(across, d.z), r2 = angle * angle;
    at = part.lensCenter + part.lensFocal * d.xy * (angle / max(across, 1e-9f) * (1 + r2 * (part.distortion.x + r2 * part.distortion.y)));
    return clamp((at - 0.5f * part.size) / max(part.size.x, part.size.y), -1.0f, 1.0f);
}

static float falloff(constant ISP& u, uint c, float2 at) {
    constant float* v = u.vignette + c * 5;
    float2 d = at - float2(v[0], v[1]);
    float r = dot(d, d);
    return 1 + r * (v[2] + r * (v[3] + r * v[4]));
}

/// Red and green shares times brightness, and brightness, before it is made to stay the same.
static float3 mixed(constant ISP& u, float3 x) {
    constant float* k = u.color;
    return x.b * float3(k[0], k[1], 1) + k[6] * x.r * float3(k[2], k[3], 1) + k[7] * x.g * float3(k[4], k[5], 1);
}

static float3 recolored(float3 x, float3 m) {
    float3 p = m * ((x.r + x.g + x.b) / (m.z + 1e-5f));
    return float3(p.x, p.y, p.z - p.x - p.y);
}

struct Curve { float toe, shoulder, gamma, center, a; };

static Curve curveOf(constant ISP& u, uint c) {
    constant float* k = u.curve + c * 4;
    return {k[0], k[1], k[2], k[3], k[1] * k[3] / mix(k[0], k[1], k[3])};
}

/// The curve before gamma: a power that rises from black, and one that levels off to white, meeting at `center`.
static float shaped(Curve k, float x) {
    return x <= k.center ? k.a * pow(x / k.center, k.toe) : 1 - (1 - k.a) * pow((1 - x) / (1 - k.center), k.shoulder);
}

kernel void develop(constant ISP& u [[buffer(0)]], device const float4* image [[buffer(1)]], device float4* output [[buffer(2)]],
                    constant Part& part [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    float3 x = max(image[i].xyz, 0.0f) * u.exposure;
    float2 at = place(u, part, i);
    for (uint c = 0; c < 3; ++c) x[c] *= saturate(falloff(u, c, at));
    x = saturate(recolored(x, mixed(u, x)));
    for (uint c = 0; c < 3; ++c) {
        Curve k = curveOf(u, c);
        x[c] = pow(max(shaped(k, x[c]), 0.0f), k.gamma);
    }
    output[i] = float4(x, image[i].w);
}

/// Values that were cut off have no gradient, except towards where they are not.
static bool3 moves(float3 x, float low, float high, float3 g) { return (x >= low || g < 0) && (x <= high || g > 0); }

/// Turns dL/doutput into dL/dimage, and adds up dL/dparameter per group of pixels.
kernel void developGradient(constant ISP& u [[buffer(0)]], device const float4* image [[buffer(1)]],
                            device const float4* outputGradient [[buffer(2)]], device float4* imageGradient [[buffer(3)]],
                            device float* sums [[buffer(4)]], constant Part& part [[buffer(5)]], threadgroup float* partial [[threadgroup(0)]],
                            uint group [[threadgroup_position_in_grid]], uint member [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    float d[kSums] = {};
    uint i = group * kGroup + member;
    if (i < u.width * u.height) {
        // Forward, keeping what each step was given
        float3 raw = image[i].xyz, exposed = max(raw, 0.0f) * u.exposure, f;
        float2 at = place(u, part, i);
        for (uint c = 0; c < 3; ++c) f[c] = falloff(u, c, at);
        float3 dimmed = exposed * saturate(f), m = mixed(u, dimmed), x = recolored(dimmed, m), g = outputGradient[i].xyz;

        for (uint c = 0; c < 3; ++c) {
            Curve k = curveOf(u, c);
            thread float* dk = d + 24 + c * 4;
            float v = saturate(x[c]), y = max(shaped(k, v), 0.0f), slope = 0;
            if (y > 0) {
                float out = pow(y, k.gamma), gy = g[c] * k.gamma * out / y, dy_da, dy_dcenter = 0;
                dk[2] = g[c] * out * log(y);
                if (v <= k.center) {
                    float base = v / k.center, power = pow(base, k.toe);
                    dy_da = power;
                    if (base > 1e-6f) {
                        dk[0] = gy * k.a * power * log(base);
                        slope = k.a * k.toe * power / v;
                        dy_dcenter = -slope * base;
                    }
                } else {
                    float base = (1 - v) / (1 - k.center), power = pow(base, k.shoulder), b = 1 - k.a;
                    dy_da = power;
                    if (base > 1e-6f) {
                        dk[1] = -gy * b * power * log(base);
                        slope = b * k.shoulder * power / (1 - v);
                        dy_dcenter = -slope * base;
                    }
                }
                // `a` keeps both halves equally steep where they meet
                float below = mix(k.toe, k.shoulder, k.center), ga = gy * dy_da;
                dk[0] -= ga * k.a * (1 - k.center) / below;
                dk[1] += ga * (k.center - k.a * k.center) / below;
                dk[3] = gy * dy_dcenter + ga * (k.shoulder - k.a * (k.shoulder - k.toe)) / below;
                slope *= k.gamma * out / y;
            }
            // Near black, a curve can be endlessly steep
            g[c] *= x[c] > 1 || x[c] < 0 ? 1 : min(slope, 8.0f);
        }
        g = select(float3(0), g, moves(x, 0, 1, g));

        // Color
        float light = dimmed.r + dimmed.g + dimmed.b, w = m.z + 1e-5f;
        float3 gp = float3(g.r - g.b, g.g - g.b, g.b), gm = gp * light / w;
        gm.z -= dot(gp, m) * light / (w * w);
        constant float* k = u.color;
        d[16] = gm.x * dimmed.b;
        d[17] = gm.y * dimmed.b;
        d[18] = gm.x * dimmed.r * k[6];
        d[19] = gm.y * dimmed.r * k[6];
        d[20] = gm.x * dimmed.g * k[7];
        d[21] = gm.y * dimmed.g * k[7];
        float byRed = dot(gm, float3(k[2], k[3], 1)), byGreen = dot(gm, float3(k[4], k[5], 1));
        d[22] = byRed * dimmed.r;
        d[23] = byGreen * dimmed.g;
        g = dot(gp, m) / w + float3(byRed * k[6], byGreen * k[7], dot(gm, float3(k[0], k[1], 1)));

        // Vignetting
        float3 gf = select(float3(0), g * exposed, moves(f, 0, 1, g * exposed));
        for (uint c = 0; c < 3; ++c) {
            constant float* v = u.vignette + c * 5;
            float2 from = at - float2(v[0], v[1]);
            float r = dot(from, from), steep = v[2] + r * (2 * v[3] + r * 3 * v[4]);
            thread float* dv = d + 1 + c * 5;
            dv[0] = -2 * gf[c] * steep * from.x;
            dv[1] = -2 * gf[c] * steep * from.y;
            dv[2] = gf[c] * r;
            dv[3] = gf[c] * r * r;
            dv[4] = gf[c] * r * r * r;
        }
        g *= saturate(f);
        d[0] = dot(g, max(raw, 0.0f));
        g *= u.exposure;
        imageGradient[i] = float4(select(float3(0), g, moves(raw, 0, INFINITY, g)), 0);
    }
    for (uint k = 0; k < kSums; ++k) {
        float sum = simd_sum(d[k]);
        if (lane == 0) partial[simd * kSums + k] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (member < kSums) {
        float sum = 0;
        for (uint s = 0; s < kGroup / 32; ++s) sum += partial[s * kSums + member];
        sums[group * kSums + member] = sum;
    }
}
