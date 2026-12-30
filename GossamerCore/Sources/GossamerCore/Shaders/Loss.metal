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

// One thread group works on a block of the image. It fetches the block with a border of 2 pixels, for the windows of all pixels up to 1 away need theirs.
constant int kBlock = 16;
constant int kWindows = kBlock + 2, kFetched = kBlock + 4;
constant uint kGroupThreads = kBlock * kBlock;

/// A pixel of both pictures. Where the photo shows nothing, `x` is what the photo has.
struct Fetched { packed_float3 x; uint y; };

/// Weight of the neighbor at a 0...2 offset, which is `d` away
static float neighborWeight(uint k, thread int2& d) {
    d = int2(k % 3, k / 3) - 1;
    return (d.x ? kEdge : kMiddle) * (d.y ? kEdge : kMiddle);
}

static bool isInside(int2 p, uint2 size) { return all(p >= 0) && all(p < int2(size)); }

/// Derivatives and SSIM of the window around the fetched pixel `at`, which is `p` in the image
static WindowGradient windowGradient(threadgroup const Fetched* fetched, int2 at, int2 p, uint2 size, thread float3& ssim) {
    float3 mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
    for (uint k = 0; k < 9; ++k) {
        int2 d;
        float w = neighborWeight(k, d);
        if (!isInside(p + d, size)) continue;
        Fetched there = fetched[(at.y + d.y) * kFetched + at.x + d.x];
        float3 x = there.x, y = targetColor(there.y);
        mx += w * x;
        my += w * y;
        xx += w * x * x;
        yy += w * y * y;
        xy += w * x * y;
    }
    float3 a1 = 2 * mx * my + kC1, a2 = 2 * (xy - mx * my) + kC2;
    float3 b1 = mx * mx + my * my + kC1, b2 = (xx - mx * mx) + (yy - my * my) + kC2;
    float3 inverse = 1 / (b1 * b2);
    ssim = a1 * a2 * inverse;
    float3 dXX = -ssim / b2, dXY = 2 * a1 * inverse;
    return { 2 * my * a2 * inverse - 2 * mx * ssim / b1 - 2 * mx * dXX - my * dXY, dXX, dXY };
}

kernel void lossGradient(constant LossUniforms& u [[buffer(0)]], device const float4* image [[buffer(1)]],
                         device const uint* targets [[buffer(2)]], device float4* gradient [[buffer(3)]],
                         device atomic_float* totals [[buffer(4)]],
                         threadgroup Fetched* fetched [[threadgroup(0)]], threadgroup WindowGradient* windows [[threadgroup(1)]],
                         uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    int2 first = int2(group) * kBlock;
    for (int i = t; i < kFetched * kFetched; i += kGroupThreads) {
        int2 p = first - 2 + int2(i % kFetched, i / kFetched);
        if (!isInside(p, u.size)) continue;
        uint pixel = p.y * u.size.x + p.x, y = targets[pixel];
        fetched[i] = { shows(y) ? image[pixel].xyz : targetColor(y), y };
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0;
    for (int i = t; i < kWindows * kWindows; i += kGroupThreads) {
        int2 at = int2(i % kWindows, i / kWindows) + 1, p = first - 2 + at;
        if (!isInside(p, u.size)) continue;
        float3 ssim;
        windows[i] = windowGradient(fetched, at, p, u.size, ssim);
        Fetched own = fetched[at.y * kFetched + at.x];
        if (all(at >= 2) && all(at < kBlock + 2) && shows(own.y)) {
            float3 d = float3(own.x) - targetColor(own.y);
            sum += dot(u.l1 * abs(d) + u.l2 * d * d + u.dssim * (1 - ssim), 1.0f);
        }
    }
    sum = simd_sum(sum);
    // Adding to one place only would make all wait for each other.
    if (simd_is_first())
        atomic_fetch_add_explicit(&totals[(group.y * groups.x + group.x) % 4096], sum / (3.0f * u.size.x * u.size.y), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int2 own = int2(t % kBlock, t / kBlock), p = first + own;
    if (!isInside(p, u.size)) return;
    uint pixel = p.y * u.size.x + p.x;
    Fetched here = fetched[(own.y + 2) * kFetched + own.x + 2];
    if (!shows(here.y)) { gradient[pixel] = 0; return; }
    float3 dX = 0, dXX = 0, dXY = 0;
    for (uint k = 0; k < 9; ++k) {
        int2 d;
        float w = neighborWeight(k, d);
        if (!isInside(p + d, u.size)) continue;
        WindowGradient window = windows[(own.y + 1 + d.y) * kWindows + own.x + 1 + d.x];
        dX += w * float3(window.x);
        dXX += w * float3(window.xx);
        dXY += w * float3(window.xy);
    }
    float3 x = here.x, y = targetColor(here.y);
    float3 g = u.l1 * sign(x - y) + 2 * u.l2 * (x - y) - u.dssim * (dX + 2 * x * dXX + y * dXY);
    gradient[pixel] = float4(g / (3.0f * u.size.x * u.size.y), 0);
}
