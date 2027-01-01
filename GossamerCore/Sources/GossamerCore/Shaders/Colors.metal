// The factor and offset per color that bring a photo closest to a picture, as `ColorFit` does on the CPU.

constant uint kFitChunk = 256;

/// Sums over some pixels: photo, picture, photo squared, and photo times picture
struct ColorSums { float4 x, y, xx, xy; };

struct ColorFit { float4 factor, offset; };

static float4 photoColor(uint pixel) { return unpack_unorm4x8_to_float(pixel); }

kernel void sumColors(constant uint& count [[buffer(0)]], device const uint* photo [[buffer(1)]], device const float4* picture [[buffer(2)]],
                      device ColorSums* sums [[buffer(3)]], uint chunk [[thread_position_in_grid]]) {
    ColorSums s = { 0, 0, 0, 0 };
    for (uint i = chunk * kFitChunk; i < min(count, (chunk + 1) * kFitChunk); ++i) {
        float4 a = photoColor(photo[i]), b = picture[i];
        s.x += a;
        s.y += b;
        s.xx += a * a;
        s.xy += a * b;
    }
    sums[chunk] = s;
}

/// Runs once.
kernel void fitColors(constant uint& count [[buffer(0)]], device const ColorSums* sums [[buffer(1)]], device ColorFit* fit [[buffer(2)]]) {
    ColorSums s = { 0, 0, 0, 0 };
    for (uint i = 0; i < (count + kFitChunk - 1) / kFitChunk; ++i) {
        s.x += sums[i].x;
        s.y += sums[i].y;
        s.xx += sums[i].xx;
        s.xy += sums[i].xy;
    }
    float4 x = s.x / count, y = s.y / count;
    float4 factor = clamp((s.xy / count - x * y) / max(s.xx / count - x * x, 1e-6f), 0.2f, 5.0f);
    *fit = { factor, y - factor * x };
}

/// Keeps what alpha says.
kernel void applyColors(device const ColorFit& fit [[buffer(0)]], device const uint* photo [[buffer(1)]], device uint* result [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    float4 color = photoColor(photo[i]);
    result[i] = pack_float_to_unorm4x8(float4(saturate(fit.factor.xyz * color.xyz + fit.offset.xyz), color.w));
}
