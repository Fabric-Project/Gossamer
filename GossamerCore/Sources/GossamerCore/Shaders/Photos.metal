/// Matches `ResampleUniforms` in ImageProcessor.swift.
struct Resample {
    // Upright position to stored position: stored = column0 * x + column1 * y + offset.
    float2 column0, column1, offset;
    uint2 stored, output;
    // The part of the upright photo to show, unless a lens is corrected.
    float2 cropOrigin, cropSize;
    // Lens correction: the camera to imitate, and the one that took the photo.
    float2 focalOut, centerOut, focalIn, centerIn, distortion;
    uint isBicubic, correctsLens, tableSize, keepsMask;
    // From directions in a side of a panorama or fisheye photo to those in the whole
    float3x3 side;
    // Where a fisheye photo shows something: center and radius
    float4 circle;
    uint rowLength, isBlueFirst; // A row is as long as `stored` if 0.
};

static float cubic(float x) {
    x = abs(x);
    if (x < 1) return ((1.5f * x - 2.5f) * x) * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * -0.5f;
    return 0;
}

static float3 convert(float3 color, device const float4* table, uint n) {
    float3 at = color * float(n - 1);
    uint3 low = min(uint3(at), uint3(n - 2));
    float3 f = at - float3(low);
    float3 sum = 0;
    for (uint i = 0; i < 8; i++) {
        uint3 step = uint3(i & 1, (i >> 1) & 1, i >> 2), p = low + step;
        float3 w = select(1 - f, f, step == 1);
        sum += w.x * w.y * w.z * table[(p.z * n + p.y) * n + p.x].rgb;
    }
    return sum;
}

/// The stored pixels around `center`, for output pixels that are `stretch` of them wide. Alpha is 0 if any is.
static uchar4 sampled(constant Resample& u, device const uchar4* source, device const float4* table, float2 center, float2 stretch) {
    float2 support = stretch * (u.isBicubic ? 2.0f : 1.0f);
    int2 first = clamp(int2(floor(center - support + 0.5f)), int2(0), int2(u.stored) - 1);
    int2 end = clamp(int2(floor(center + support + 0.5f)), first + 1, int2(u.stored));
    int rowLength = u.rowLength > 0 ? int(u.rowLength) : int(u.stored.x);
    float4 sum = 0;
    float total = 0;
    for (int y = first.y; y < end.y; y++) {
        float dy = (float(y) + 0.5f - center.y) / stretch.y, wy = u.isBicubic ? cubic(dy) : max(0.0f, 1 - abs(dy));
        if (wy == 0) continue;
        for (int x = first.x; x < end.x; x++) {
            float dx = (float(x) + 0.5f - center.x) / stretch.x, w = wy * (u.isBicubic ? cubic(dx) : max(0.0f, 1 - abs(dx)));
            sum += w * float4(source[y * rowLength + x]);
            total += w;
        }
    }
    float4 mean = total > 1e-6f ? clamp(sum / total, 0.0f, 255.0f) : 0;
    float3 color = u.isBlueFirst ? mean.bgr : mean.rgb;
    if (u.tableSize > 0) color = clamp(convert(color / 255, table, u.tableSize), 0.0f, 1.0f) * 255;
    return uchar4(uchar3(color + 0.5f), u.keepsMask && mean.a < 254.5f ? 0 : 255);
}

/// Turns a photo upright, crops or corrects its lens, resizes it and converts its colors, reading the stored pixels once.
/// When shrinking, the filter widens to cover every pixel, like Pillow and PyTorch's antialiased resizing.
kernel void resample(constant Resample& u [[buffer(0)]], device const uchar4* source [[buffer(1)]], device uchar4* output [[buffer(2)]],
                     device const float4* table [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    float2 at = float2(id) + 0.5f, upright, scale;
    if (u.correctsLens) {
        float2 ray = (at - u.centerOut) / u.focalOut;
        float r2 = dot(ray, ray);
        upright = u.centerIn + u.focalIn * ray * (1 + r2 * (u.distortion.x + r2 * u.distortion.y));
        scale = u.focalIn / u.focalOut;
    } else {
        scale = u.cropSize / float2(u.output);
        upright = u.cropOrigin + at * scale;
    }
    float2 center = u.column0 * upright.x + u.column1 * upright.y + u.offset;
    float2 stretch = max(abs(u.column0 * scale.x + u.column1 * scale.y), 1.0f);
    output[id.y * u.output.x + id.x] = sampled(u, source, table, center, stretch);
}

/// Looks at part of a fisheye photo as a flat camera would. Beyond where the photo ends, its edge goes on, with an alpha of 0.
kernel void unbend(constant Resample& u [[buffer(0)]], device const uchar4* source [[buffer(1)]], device uchar4* output [[buffer(2)]],
                   device const float4* table [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    float3 d = u.side * float3((float2(id) + 0.5f - u.centerOut) / u.focalOut, 1);
    float across = length(d.xy), angle = min(atan2(across, d.z), 2.6f), r2 = angle * angle;
    float2 at = u.centerIn + u.focalIn * d.xy * (angle / max(across, 1e-9f) * (1 + r2 * (u.distortion.x + r2 * u.distortion.y)));
    float2 inside = u.circle.xy + (at - u.circle.xy) * min(1.0f, u.circle.z / max(distance(at, u.circle.xy), 1e-6f));
    inside = clamp(inside, 0.5f, u.cropSize - 0.5f);
    bool isSeen = distance(inside, at) < 1e-3f && angle < 2.6f && 1 + r2 * (3 * u.distortion.x + r2 * 5 * u.distortion.y) > 0.1f;
    float2 scale = u.focalIn / (u.focalOut * length(d));
    uchar4 color = sampled(u, source, table, u.column0 * inside.x + u.column1 * inside.y + u.offset, max(abs(u.column0 * scale.x + u.column1 * scale.y), 1.0f));
    output[id.y * u.output.x + id.x] = uchar4(color.rgb, isSeen ? 255 : 0);
}

/// Looks at part of a panorama as a flat camera would.
kernel void unroll(constant Resample& u [[buffer(0)]], device const uchar4* source [[buffer(1)]], device uchar4* output [[buffer(2)]],
                   device const float4* table [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    float2 ray = (float2(id) + 0.5f - u.centerOut) / u.focalOut;
    float3 d = u.side * float3(ray, 1);
    float level = length(d.xz), far = length(d), perRadian = float(u.stored.x) / (2 * M_PI_F);
    float2 center = float2(atan2(d.x, d.z), atan2(d.y, level)) * perRadian + float2(u.stored) / 2;
    // Panorama pixels per output pixel. Toward the poles, ever more of them show the same direction.
    float step = perRadian / (max(u.focalOut.x, u.focalOut.y) * far);
    float2 stretch = max(float2(step * min(far / max(level, 1e-6f), 200.0f), step), 1.0f), support = stretch * (u.isBicubic ? 2.0f : 1.0f);
    support.x = min(support.x, float(u.stored.x) / 2);
    int2 first = int2(floor(center - support + 0.5f)), end = max(int2(floor(center + support + 0.5f)), first + 1);
    int w = int(u.stored.x), h = int(u.stored.y);
    int rowLength = u.rowLength > 0 ? int(u.rowLength) : int(u.stored.x);
    float3 sum = 0;
    float total = 0;
    for (int y = max(first.y, 0); y < min(end.y, h); y++) {
        float dy = (float(y) + 0.5f - center.y) / stretch.y, wy = u.isBicubic ? cubic(dy) : max(0.0f, 1 - abs(dy));
        if (wy == 0) continue;
        for (int x = first.x; x < end.x; x++) {
            float dx = (float(x) + 0.5f - center.x) / stretch.x, weight = wy * (u.isBicubic ? cubic(dx) : max(0.0f, 1 - abs(dx)));
            sum += weight * float3(source[y * rowLength + (x % w + w) % w].rgb); // Around the back, the left edge follows the right one
            total += weight;
        }
    }
    float3 color = total > 1e-6f ? clamp(sum / total, 0.0f, 255.0f) : 0;
    if (u.isBlueFirst) color = color.bgr;
    if (u.tableSize > 0) color = clamp(convert(color / 255, table, u.tableSize), 0.0f, 1.0f) * 255;
    output[id.y * u.output.x + id.x] = uchar4(uchar3(color + 0.5f), 255);
}

/// Shows a rendered image, whose pixels are display values already.
kernel void present(device const float4* image [[buffer(0)]], texture2d<float, access::write> target [[texture(0)]],
                    uint2 id [[thread_position_in_grid]]) {
    target.write(float4(saturate(image[id.y * target.get_width() + id.x].rgb), 1), id);
}
