// Mean over pixels and channels of  l1 * |x - y| + l2 * (x - y)^2 + dssim * (1 - SSIM(x, y)),  where SSIM uses a 3x3
// window at every pixel and zeros outside the image. Only the gradient by x is needed. Where the photo y shows nothing, x counts as equal to it.

struct DepthLossUniforms { float weight, softness; };

/// For a picture of nearness: how far it is off as a share of what it should be, hardly more for outliers. `target` holds the nearness that it
/// should show, and what is there: 0 if that is unknown, 1 for the room, 2 for people.
///
/// People are solid, so background that shines through them is wrong. In the room it counts as right, and becomes part of the image for the
/// backward pass: black surfaces need no splats, and asking for some fills the space around them with dark sheets.
kernel void depthLossGradient(constant DepthLossUniforms& u [[buffer(0)]], device float4* image [[buffer(1)]], device const half2* target [[buffer(2)]],
                              device float4* gradient [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float2 aim = float2(target[i]);
    if (aim.y == 0) { gradient[i] = 0; return; }
    if (aim.y == 1) image[i].x += image[i].w * aim.x;
    float off = image[i].x / aim.x - 1;
    gradient[i] = float4(u.weight / aim.x * off / sqrt(off * off + u.softness * u.softness), 0, 0, 0);
}

struct LossUniforms {
    uint2 size;
    float l1, l2, dssim;
};

/// Derivatives of one window's SSIM by its weighted mean of x, of x^2 and of x * y.
struct WindowGradient { packed_float3 x, xx, xy; };

constant float kEdge = 0.307801329123f, kMiddle = 0.384397341753f;
constant float kC1 = 0.0001f, kC2 = 0.0009f;

static float3 targetColor(uint pixel) { return unpack_unorm4x8_to_float(pixel).xyz; }

static bool shows(uint pixel) { return pixel >> 24; }

/// Weight of the neighbor at a 0...2 offset, and its pixel index, or -1 outside the image.
static int neighbor(uint2 size, uint2 p, uint k, thread float& weight) {
    int2 d = int2(k % 3, k / 3) - 1, q = int2(p) + d;
    weight = (d.x ? kEdge : kMiddle) * (d.y ? kEdge : kMiddle);
    return any(q < 0) || any(q >= int2(size)) ? -1 : q.y * int(size.x) + q.x;
}

kernel void lossWindows(constant LossUniforms& u [[buffer(0)]], device const float4* image [[buffer(1)]],
                        device const uint* targets [[buffer(2)]], device WindowGradient* windows [[buffer(3)]],
                        device atomic_float* totals [[buffer(4)]], uint i [[thread_position_in_grid]],
                        uint group [[threadgroup_position_in_grid]]) {
    uint2 p = uint2(i % u.size.x, i / u.size.x);
    float3 mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (uint k = 0; k < 9; ++k) {
        float w;
        int j = neighbor(u.size, p, k, w);
        if (j < 0) continue;
        float3 y = targetColor(targets[j]), x = shows(targets[j]) ? image[j].xyz : y;
        mx += w * x;
        my += w * y;
        xx += w * x * x;
        yy += w * y * y;
        xy += w * x * y;
    }
    float3 a1 = 2 * mx * my + kC1, a2 = 2 * (xy - mx * my) + kC2;
    float3 b1 = mx * mx + my * my + kC1, b2 = (xx - mx * mx) + (yy - my * my) + kC2;
    float3 inverse = 1 / (b1 * b2), ssim = a1 * a2 * inverse;
    if (shows(targets[i])) {
        float3 d = image[i].xyz - targetColor(targets[i]);
        float sum = simd_sum(dot(u.l1 * abs(d) + u.l2 * d * d + u.dssim * (1 - ssim), 1.0f));
        // Adding to one place only would make all wait for each other.
        if (simd_is_first()) atomic_fetch_add_explicit(&totals[group % 4096], sum / (3.0f * u.size.x * u.size.y), memory_order_relaxed);
    }
    float3 dXX = -ssim / b2, dXY = 2 * a1 * inverse;
    windows[i].xx = dXX;
    windows[i].xy = dXY;
    windows[i].x = 2 * my * a2 * inverse - 2 * mx * ssim / b1 - 2 * mx * dXX - my * dXY;
}

kernel void lossGradient(constant LossUniforms& u [[buffer(0)]], device const float4* image [[buffer(1)]],
                         device const uint* targets [[buffer(2)]], device const WindowGradient* windows [[buffer(3)]],
                         device float4* gradient [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (!shows(targets[i])) { gradient[i] = 0; return; }
    uint2 p = uint2(i % u.size.x, i / u.size.x);
    float3 dX = 0, dXX = 0, dXY = 0;
    for (uint k = 0; k < 9; ++k) {
        float w;
        int j = neighbor(u.size, p, k, w);
        if (j < 0) continue;
        dX += w * float3(windows[j].x);
        dXX += w * float3(windows[j].xx);
        dXY += w * float3(windows[j].xy);
    }
    float3 x = image[i].xyz, y = targetColor(targets[i]);
    float3 g = u.l1 * sign(x - y) + 2 * u.l2 * (x - y) - u.dssim * (dX + 2 * x * dXX + y * dXY);
    gradient[i] = float4(g / (3.0f * u.size.x * u.size.y), 0);
}
