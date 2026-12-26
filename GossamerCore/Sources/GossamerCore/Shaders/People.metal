// What EfficientTAM sees: the whole picture as a square of red, green and blue floats. Every pixel counts.
kernel void shrinkForMasks(device const uchar4 *picture [[buffer(0)]], device packed_float3 *output [[buffer(1)]], constant uint2 &size [[buffer(2)]],
                           constant uint &side [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    float2 scale = float2(size) / side, low = float2(at) * scale, high = low + scale;
    if (scale.x < 1) { low.x = clamp((low.x + high.x) / 2 - 0.5, 0.0, size.x - 1.0); high.x = low.x + 1; }
    if (scale.y < 1) { low.y = clamp((low.y + high.y) / 2 - 0.5, 0.0, size.y - 1.0); high.y = low.y + 1; }
    uint2 first = uint2(low), last = min(uint2(ceil(high)), size);
    float3 sum = 0;
    float weight = 0;
    for (uint y = first.y; y < last.y; y++) {
        float down = min(high.y, y + 1.0) - max(low.y, float(y));
        for (uint x = first.x; x < last.x; x++) {
            float w = down * (min(high.x, x + 1.0) - max(low.x, float(x)));
            sum += w * float3(picture[y * size.x + x].rgb);
            weight += w;
        }
    }
    output[at.y * side + at.x] = sum / (weight * 255);
}

// 1 where any of the masks, `side` numbers wide and high, is above 0.
kernel void joinMasks(device const float *masks [[buffer(0)]], device uchar *output [[buffer(1)]], constant uint2 &size [[buffer(2)]],
                      constant uint &side [[buffer(3)]], constant uint &count [[buffer(4)]], device atomic_uint &any [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {
    float2 place = clamp((float2(at) + 0.5) / float2(size) * side - 0.5, 0.0, side - 1.0);
    uint2 a = uint2(place), b = min(a + 1, side - 1);
    float2 t = place - float2(a);
    bool isSomebody = false;
    for (uint k = 0; k < count; k++) {
        device const float *m = masks + k * side * side;
        float top = mix(m[a.y * side + a.x], m[a.y * side + b.x], t.x), bottom = mix(m[b.y * side + a.x], m[b.y * side + b.x], t.x);
        isSomebody = isSomebody || mix(top, bottom, t.y) > 0;
    }
    output[at.y * size.x + at.x] = isSomebody;
    if (isSomebody) { atomic_store_explicit(&any, 1, memory_order_relaxed); }
}
