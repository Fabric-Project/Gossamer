/// Matches `ResampleUniforms` in ImageProcessor.swift.
struct Resample {
    // Upright position to stored position: stored = column0 * x + column1 * y + offset.
    float2 column0, column1, offset;
    uint2 stored, output;
    // The part of the upright photo to show, unless a lens is corrected.
    float2 cropOrigin, cropSize;
    // Lens correction: the camera to imitate, and the one that took the photo.
    float2 focalOut, centerOut, focalIn, centerIn, distortion;
    uint isBicubic, correctsLens, tableSize, matchesColor;
    float4 gain;
    uint rowLength, isBlueFirst;
};

static float cubic(float x) {
    x = abs(x);
    if (x < 1) return ((1.5f * x - 2.5f) * x) * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * -0.5f;
    return 0;
}

static float3 toLight(float3 v) { return select(pow((v + 0.055f) / 1.055f, 2.4f), v / 12.92f, v <= 0.04045f); }
static float3 toValue(float3 l) { return select(1.055f * pow(l, 1 / 2.4f) - 0.055f, l * 12.92f, l <= 0.0031308f); }
/// White stays white when a photo is darkened, for it may have been any brightness.
static float3 adjust(float3 light, float3 gain) { return min(light * gain + max(1 - gain, 0.0f) * smoothstep(0.8f, 1.0f, light), 1.0f); }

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
    float2 support = stretch * (u.isBicubic ? 2.0f : 1.0f);
    int2 first = clamp(int2(floor(center - support + 0.5f)), int2(0), int2(u.stored) - 1);
    int2 end = clamp(int2(floor(center + support + 0.5f)), first + 1, int2(u.stored));
    int rowLength = u.rowLength > 0 ? u.rowLength : u.stored.x;
    float3 sum = 0;
    float total = 0;
    for (int y = first.y; y < end.y; y++) {
        float dy = (float(y) + 0.5f - center.y) / stretch.y, wy = u.isBicubic ? cubic(dy) : max(0.0f, 1 - abs(dy));
        if (wy == 0) continue;
        for (int x = first.x; x < end.x; x++) {
            float dx = (float(x) + 0.5f - center.x) / stretch.x, w = wy * (u.isBicubic ? cubic(dx) : max(0.0f, 1 - abs(dx)));
            sum += w * float3(source[y * rowLength + x].rgb);
            total += w;
        }
    }
    float3 color = total > 1e-6f ? clamp(sum / total, 0.0f, 255.0f) : 0;
    if (u.isBlueFirst) color = color.bgr;
    if (u.tableSize > 0) color = clamp(convert(color / 255, table, u.tableSize), 0.0f, 1.0f) * 255;
    if (u.matchesColor) color = toValue(adjust(toLight(color / 255), u.gain.rgb)) * 255;
    output[id.y * u.output.x + id.x] = uchar4(uchar3(color + 0.5f), 255);
}

/// Shows a rendered image, whose pixels are display values already.
kernel void present(device const float4* image [[buffer(0)]], texture2d<float, access::write> target [[texture(0)]],
                    uint2 id [[thread_position_in_grid]]) {
    target.write(float4(saturate(image[id.y * target.get_width() + id.x].rgb), 1), id);
}
