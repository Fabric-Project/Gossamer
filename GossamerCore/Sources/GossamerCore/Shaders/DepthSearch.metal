// Depth on which nearby photos agree

struct SweepLevel {
    uint2 size;
    float scale; // Of full pixels to those of this level
};

struct Sweep {
    /// From a pixel of this photo, times its depth, to a pixel of each neighbor, times its depth there. Full pixels.
    float3x3 turns[4];
    float4 shifts[4];
    uint neighbors;
    uint step;
    float nearest, farthest; // One over the depth
    SweepLevel coarse, fine;
};

constant int hypotheses = 192, finer = 8, side = 4;

static float brightness(device const uchar4 *picture, uint2 size, float2 at) {
    at = clamp(at - 0.5f, float2(0), float2(size) - 1.001f);
    uint2 p = uint2(at);
    float2 f = at - float2(p);
    device const uchar4 *row = picture + p.y * size.x + p.x;
    const float3 weights = float3(0.299f, 0.587f, 0.114f);
    float a = dot(float3(row[0].rgb), weights), b = dot(float3(row[1].rgb), weights);
    float c = dot(float3(row[size.x].rgb), weights), d = dot(float3(row[size.x + 1].rgb), weights);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

/// The patch around a pixel, with mean 0 and length 1. `strength` is how much it varied.
static void readPatch(device const uchar4 *picture, constant SweepLevel &level, float2 at, thread float2 *places, thread float *values, thread float &strength) {
    float mean = 0;
    for (int k = 0; k < side * side; k++) {
        float2 offset = float2(k % side, k / side) * 2 - (side - 1);
        places[k] = at + offset * level.scale;
        values[k] = brightness(picture, level.size, places[k] / level.scale);
        mean += values[k];
    }
    mean /= side * side;
    float sum = 0;
    for (int k = 0; k < side * side; k++) { values[k] -= mean; sum += values[k] * values[k]; }
    strength = sqrt(sum / (side * side));
    for (int k = 0; k < side * side; k++) { values[k] /= max(sqrt(sum), 1e-3f); }
}

/// How alike the patch is to what a neighbor shows if it is that far away, from -1 to 1
static float likeness(device const uchar4 *picture, constant SweepLevel &level, constant float3x3 &turn, float3 shift, float inverse, thread const float2 *places,
                      thread const float *values) {
    float sum = 0, squares = 0, product = 0;
    float2 size = float2(level.size) * level.scale;
    for (int k = 0; k < side * side; k++) {
        float3 p = turn * float3(places[k], 1) + shift * inverse;
        if (p.z <= 1e-3f) { return -1; }
        float2 at = p.xy / p.z;
        if (any(at < 0) || any(at >= size)) { return -1; }
        float value = brightness(picture, level.size, at / level.scale);
        sum += value;
        squares += value * value;
        product += value * values[k];
    }
    float n = side * side;
    return product / max(sqrt(max(squares - sum * sum / n, 0.0f)), 4.0f);
}

/// The mean of the two best, for one or two of the neighbors may look at something in front of it.
static float combined(thread const float *found) {
    float first = -1, second = -1;
    for (int k = 0; k < 4; k++) {
        if (found[k] > first) { second = first; first = found[k]; } else { second = max(second, found[k]); }
    }
    return (first + second) / 2;
}

/// For every `step`th pixel, how far away it is, how alike the neighbors are there, and how much less so at the next best depth. 0 if unclear
kernel void sweepDepth(constant Sweep &u [[buffer(0)]], device float4 *result [[buffer(1)]], device const uchar4 *own [[buffer(2)]], device const uchar4 *ownFine [[buffer(3)]],
                       device const uchar4 *a [[buffer(4)]], device const uchar4 *b [[buffer(5)]], device const uchar4 *c [[buffer(6)]], device const uchar4 *d [[buffer(7)]],
                       device const uchar4 *fineA [[buffer(8)]], device const uchar4 *fineB [[buffer(9)]], device const uchar4 *fineC [[buffer(10)]],
                       device const uchar4 *fineD [[buffer(11)]], constant SweepLevel *levels [[buffer(12)]], uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    device const uchar4 *others[4] = {a, b, c, d}, *fine[4] = {fineA, fineB, fineC, fineD};
    device float4 &output = result[id.y * grid.x + id.x];
    output = 0;
    float2 at = (float2(id) + 0.5f) * u.step;
    float2 places[side * side];
    float values[side * side], strength;
    readPatch(own, u.coarse, at, places, values, strength);
    if (strength < 3) { return; }
    float scores[hypotheses];
    int best = 0;
    float width = (u.nearest - u.farthest) / (hypotheses - 1);
    for (int h = 0; h < hypotheses; h++) {
        float found[4] = {-1, -1, -1, -1};
        for (uint k = 0; k < u.neighbors; k++) {
            found[k] = likeness(others[k], levels[k * 2], u.turns[k], u.shifts[k].xyz, u.farthest + width * h, places, values);
        }
        scores[h] = combined(found);
        if (scores[h] > scores[best]) { best = h; }
    }
    if (scores[best] < 0.7f || best == 0 || best == hypotheses - 1) { return; }
    float next = -1;
    for (int h = 0; h < hypotheses; h++) {
        if (abs(h - best) > 4) { next = max(next, scores[h]); }
    }
    readPatch(ownFine, u.fine, at, places, values, strength);
    float finest = -1, inverse = 0;
    for (int h = -finer; h <= finer; h++) {
        float found[4] = {-1, -1, -1, -1};
        float one = u.farthest + width * (best + 1.5f * h / finer);
        for (uint k = 0; k < u.neighbors; k++) { found[k] = likeness(fine[k], levels[k * 2 + 1], u.turns[k], u.shifts[k].xyz, one, places, values); }
        float score = combined(found);
        if (score > finest) { finest = score; inverse = one; }
    }
    if (inverse > 0) { output = float4(1 / inverse, finest, scores[best] - next, strength); }
}
