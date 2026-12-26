// How sharp each frame of a movie is, and how far the picture moved since the last one

/// Energy of the finest detail, on every other row. Each thread takes 32 pixels, as the sum of a whole frame would not fit.
kernel void sharpness(texture2d<float, access::read> frame [[texture(0)]], device atomic_uint *rows [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    uint w = frame.get_width(), y = 1 + 2 * id.y, sum = 0;
    for (uint x = 1 + 32 * id.x; x < min(33 + 32 * id.x, w - 1); x++) {
        float d = 4 * frame.read(uint2(x, y)).r - frame.read(uint2(x - 1, y)).r - frame.read(uint2(x + 1, y)).r - frame.read(uint2(x, y - 1)).r - frame.read(uint2(x, y + 1)).r;
        int whole = int(rint(d * 255));
        sum += uint(whole * whole);
    }
    atomic_fetch_add_explicit(&rows[id.y], sum, memory_order_relaxed);
}

/// The mean of each `cell` pixels square.
kernel void shrink(texture2d<float, access::read> frame [[texture(0)]], device uchar *small [[buffer(0)]], constant uint &width [[buffer(1)]], constant uint &cell [[buffer(2)]],
                   uint2 id [[thread_position_in_grid]]) {
    uint sum = 0;
    for (uint v = 0; v < cell; v++) { for (uint u = 0; u < cell; u++) { sum += uint(rint(frame.read(id * cell + uint2(u, v)).r * 255)); } }
    small[id.y * width + id.x] = sum / (cell * cell);
}

// These match FrameScorer: the side of a patch, how far it is looked for, and the distance between patches
constant int side = 12, reach = 12, apart = 10;

static uint difference(device const uchar *old, device const uchar *now, int width, int2 at, int2 move) {
    uint sum = 0;
    for (int v = 0; v < side; v++) { for (int u = 0; u < side; u++) {
        sum += abs(int(old[(at.y + v) * width + at.x + u]) - int(now[(at.y + v + move.y) * width + at.x + u + move.x]));
    } }
    return sum;
}

/// How much each patch changed where it was. All ones if it is too plain to follow. `best` holds the difference, and below that the number of the move.
kernel void stay(device const uchar *old [[buffer(0)]], device const uchar *now [[buffer(1)]], constant uint &width [[buffer(2)]],
                 device uint *still [[buffer(3)]], device uint *best [[buffer(4)]], constant uint &across [[buffer(5)]], uint2 id [[thread_position_in_grid]]) {
    int2 at = reach + int2(id) * apart;
    int low = 255, high = 0;
    for (int v = 0; v < side; v++) { for (int u = 0; u < side; u++) {
        int p = old[(at.y + v) * int(width) + at.x + u];
        low = min(low, p);
        high = max(high, p);
    } }
    uint k = id.y * across + id.x, d = high - low > 12 ? difference(old, now, width, at, 0) : 0xffffffff;
    still[k] = d;
    best[k] = d == 0xffffffff ? d : d << 10;
}

/// Tries one move of one patch. Staying put is number 0 and wins ties, so that noise is not movement.
kernel void follow(device const uchar *old [[buffer(0)]], device const uchar *now [[buffer(1)]], constant uint &width [[buffer(2)]],
                   device const uint *still [[buffer(3)]], device atomic_uint *best [[buffer(4)]], constant uint &across [[buffer(5)]], uint3 id [[thread_position_in_grid]]) {
    uint k = id.z, d = still[k];
    if (d <= uint(side * side) || d == 0xffffffff) { return; }
    uint number = 1 + id.y * (2 * reach + 1) + id.x;
    d = difference(old, now, width, reach + int2(k % across, k / across) * apart, int2(id.xy) - reach);
    atomic_fetch_min_explicit(&best[k], d << 10 | number, memory_order_relaxed);
}
