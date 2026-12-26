// How fine the detail in a photo is around each pixel, and how the splats compare with it.
//
// The map holds the dominant spatial frequency per pixel: 1 / scale, blended over 4 scales by how strongly the photo
// responds at each one, and taken across the strongest gradient direction by way of the structure tensor.
// All intermediate images store one float4 per pixel.

struct ResizeUniforms {
    uint2 inputSize, outputSize;
};

constant uint kMaxRadius = 15;

struct BlurUniforms {
    uint2 size;
    uint radius, vertical;
    float weights[2 * kMaxRadius + 1];
};

static int mirrored(int x, int size) {
    if (size <= 1) return 0;
    while (x < 0 || x >= size) x = x < 0 ? -x : 2 * size - 2 - x;
    return x;
}

/// Bilinear sample at the position of output pixel p, with edge pixels repeated.
static float4 resampled(device const float4* image, uint2 inputSize, uint2 outputSize, uint2 p) {
    float2 s = max(float2(inputSize) / float2(outputSize) * (float2(p) + 0.5f) - 0.5f, 0.0f);
    uint2 a = min(uint2(s), inputSize - 1), b = min(a + 1, inputSize - 1);
    float2 t = clamp(s - float2(a), 0.0f, 1.0f);
    return mix(mix(image[a.y * inputSize.x + a.x], image[a.y * inputSize.x + b.x], t.x),
               mix(image[b.y * inputSize.x + a.x], image[b.y * inputSize.x + b.x], t.x), t.y);
}

kernel void decodePhoto(device const uint* photo [[buffer(0)]], device float4* output [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    output[i] = float4(unpack_unorm4x8_to_float(photo[i]).xyz, 0);
}

kernel void blurImage(constant BlurUniforms& u [[buffer(0)]], device const float4* input [[buffer(1)]],
                      device float4* output [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int2 p = int2(i % u.size.x, i / u.size.x), size = int2(u.size);
    float4 sum = 0;
    for (int k = -int(u.radius); k <= int(u.radius); ++k) {
        int2 q = u.vertical ? int2(p.x, mirrored(p.y + k, size.y)) : int2(mirrored(p.x + k, size.x), p.y);
        sum += u.weights[k + int(u.radius)] * input[q.y * size.x + q.x];
    }
    output[i] = sum;
}

kernel void resizeImage(constant ResizeUniforms& u [[buffer(0)]], device const float4* input [[buffer(1)]],
                        device float4* output [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    output[i] = resampled(input, u.inputSize, u.outputSize, uint2(i % u.outputSize.x, i / u.outputSize.x));
}

/// Products of the Sobel gradients, summed over colors: xx, xy, yy.
kernel void gradientProducts(constant uint2& size [[buffer(0)]], device const float4* image [[buffer(1)]],
                             device float4* output [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int2 p = int2(i % size.x, i / size.x);
    float3 dx = 0, dy = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 q = p + int2(x, y);
            if (any(q < 0) || any(q >= int2(size))) continue;
            float3 v = image[q.y * int(size.x) + q.x].xyz;
            dx += float(x * (y ? 1 : 2)) * v;
            dy += float(y * (x ? 1 : 2)) * v;
        }
    output[i] = float4(dot(dx, dx), dot(dx, dy), dot(dy, dy), 0);
}

kernel void maximumTrace(device const float4* tensors [[buffer(0)]], device atomic_uint& maximum [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    float trace = simd_max(tensors[i].x + tensors[i].z);
    if (simd_is_first()) atomic_fetch_max_explicit(&maximum, as_type<uint>(trace), memory_order_relaxed);
}

/// Distance between two images, where the second may be smaller and is then scaled up.
kernel void imageDistance(constant ResizeUniforms& u [[buffer(0)]], device const float4* a [[buffer(1)]],
                          device const float4* b [[buffer(2)]], device float4* output [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    uint2 p = uint2(i % u.outputSize.x, i / u.outputSize.x);
    float4 other = all(u.inputSize == u.outputSize) ? b[i] : resampled(b, u.inputSize, u.outputSize, p);
    output[i] = float4(length(a[i].xyz - other.xyz), 0, 0, 0);
}

struct LevelUniforms {
    uint2 size, tensorSize, bandSize;
    float inverseScaleSquared;
    uint isFirst;
};

/// Adds one scale's normalized tensor (xyz), weighted by the cube of the photo's response at that scale (w).
kernel void addLevel(constant LevelUniforms& u [[buffer(0)]], device const float4* tensors [[buffer(1)]],
                     device const float4* band [[buffer(2)]], device const float& maximum [[buffer(3)]],
                     device float4* sums [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint2 p = uint2(i % u.size.x, i / u.size.x);
    float3 tensor = resampled(tensors, u.tensorSize, u.size, p).xyz / (maximum + 1e-6f);
    float response = all(u.bandSize == u.size) ? band[i].x : resampled(band, u.bandSize, u.size, p).x;
    float weight = response * response * response;
    float4 term = float4(tensor * (weight * u.inverseScaleSquared / (tensor.x + tensor.z + 1e-6f)), weight);
    sums[i] = u.isFirst ? term : sums[i] + term;
}

kernel void finishMap(device const float4* sums [[buffer(0)]], device float* output [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    float3 t = sums[i].xyz / (sums[i].w + 1e-6f);
    float halfTrace = (t.x + t.z) / 2, determinant = t.x * t.z - t.y * t.y;
    output[i] = sqrt(halfTrace + sqrt(max(halfTrace * halfTrace - determinant, 0.0f)));
}

// MARK: Splat statistics

constant uint kProbeCells = 27;

struct DetailStatistics {
    packed_uint3 split;     // Largest number of pieces wanted along each axis
    uint views, high, low;  // Views that measured the splat, and in how many it was much coarser or finer than the photo
};

struct DetailProbe { uint seen, high; float loss; };
struct DetailProbes { DetailProbe cells[kProbeCells]; };

struct StatisticsUniforms { uint offset, seed; };

/// Bilinear blend of 4 pixels, with zeros outside the image. p has pixel centers at integers.
template <typename F>
static float bilinear(uint2 size, float2 p, F value) {
    float2 base = floor(p), t = p - base;
    float sum = 0;
    for (uint k = 0; k < 4; ++k) {
        int2 d = int2(k & 1, k >> 1), q = int2(base) + d;
        if (any(q < 0) || any(q >= int2(size))) continue;
        sum += (d.x ? t.x : 1 - t.x) * (d.y ? t.y : 1 - t.y) * value(uint(q.y) * size.x + uint(q.x));
    }
    return sum;
}

static uint hash(uint x) { // PCG
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static float3 squaredAxisLengths(constant Uniforms& u, float3 position, float3x3 r, float3 scale) {
    float3x2 a = projectedAxes(viewSplat(u, position), r, scale);
    return float3(length_squared(a[0]), length_squared(a[1]), length_squared(a[2])) + 1e-8f;
}

/// Compares the projected size of each splat with the detail in the photo, once at a random point of the splat, and
/// at 27 probes that tell which parts of it need to be finer.
kernel void updateDetail(constant Uniforms& u [[buffer(0)]], constant StatisticsUniforms& s [[buffer(1)]],
                         device const Splat* splats [[buffer(2)]], device const Projected* projected [[buffer(3)]],
                         device const Sums* sums [[buffer(4)]], device const float* map [[buffer(5)]],
                         device const float4* imageGradient [[buffer(6)]], device DetailStatistics* statistics [[buffer(7)]],
                         device DetailProbes* probes [[buffer(8)]], device const Motion* motion [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    const float kHigh = 0.75f, kLow = 0.1f;
    Projected flat = projected[s.offset + i];
    Splat splat = splats[i];
    splat.position = moveSplat(u, splat, motion[i]).splat.position;
    if (flat.opacity == 0 || !(1 / (1 + exp(-splat.opacityLogit)) > 0.4f)) return;
    Sums sum = sums[s.offset + i];
    float2 gradient = conicMatrix(flat) * float2(sum.ed) * float2(u.size) / 2;
    if (!(sum.hit > 0) || !(length_squared(gradient) > 2e-5f * 2e-5f)) return;

    auto frequency = [&](float2 p) { return bilinear(u.size, p, [&](uint k) { return map[k]; }) + 1e-5f; };
    float3x3 r = rotationColumns(normalize(float4(splat.rotation)));
    float3 position = splat.position, scale = exp(float3(splat.logScale));
    float3 covariance = filteredCovariance(projectedAxes(viewSplat(u, position), r, scale));

    float u1 = 1 - hash(i ^ hash(s.seed)) * 0x1p-32f, u2 = hash(i ^ hash(s.seed + 1)) * 0x1p-32f;
    float radius = sqrt(-2 * log(max(u1, 1e-10f))), angle = 2 * M_PI_F * u2;
    float2 normal = radius * float2(cos(angle), sin(angle));
    float l11 = sqrt(max(covariance.x, 1e-6f)), l21 = covariance.y / l11, l22 = sqrt(max(covariance.z - l21 * l21, 1e-6f));
    float2 center = float2(flat.mean) - 0.5f;
    float detail = frequency(center + float2(l11 * normal.x, l21 * normal.x + l22 * normal.y));

    float3 size = sqrt(squaredAxisLengths(u, position, r, scale)) * detail;
    uint3 pieces = uint3(min(ceil(sqrt(max(size, 1.0f))), 65535.0f));
    statistics[i].split = max(uint3(statistics[i].split), pieces);
    statistics[i].views += 1;
    float largest = max3(size.x, size.y, size.z);
    if (largest > kHigh) statistics[i].high += 1;
    else if (largest <= kLow) statistics[i].low += 1;

    for (uint cell = 0; cell < kProbeCells; ++cell) {
        float3 probe = position + r * ((float3(cell / 9, cell / 3 % 3, cell % 3) - 1) * scale);
        View v = viewSplat(u, probe);
        if (!(v.t.z > kNear)) continue;
        float2 p = u.focal * v.t.xy / v.t.z + u.center - 0.5f;
        if (any(p < 0) || any(p >= float2(u.size))) continue;
        float3 lengths = squaredAxisLengths(u, probe, r, scale);
        device DetailProbe& out = probes[i].cells[cell];
        out.seen += 1;
        if (sqrt(max3(lengths.x, lengths.y, lengths.z)) * frequency(p) > kHigh) out.high += 1;
        out.loss += bilinear(u.size, p, [&](uint k) { return dot(abs(imageGradient[k].xyz), 1); }) * float(u.size.x * u.size.y) / 3;
    }
}
