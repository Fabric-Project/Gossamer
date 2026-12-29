// The empty room

struct RoomFrame {
    device const uchar4 *pixels;
    device const uchar *people; // 1 where somebody is
};

/// The middle one of what a camera saw at each pixel, without the frames that show somebody there. For a steady middle, those count as black
/// and white in turns. Where the room is hardly ever seen, everything counts, and `hidden` is 1.
kernel void emptyRoom(device const RoomFrame *frames [[buffer(0)]], constant uint &count [[buffer(1)]], constant uint &needed [[buffer(2)]],
                      device uchar4 *room [[buffer(3)]], device uchar *hidden [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uchar4 values[64];
    uint covered = 0, n = 0;
    for (uint k = 0; k < count; k++) { covered += frames[k].people[id]; }
    bool isHidden = count - covered < needed;
    for (uint k = 0; k < count; k++) {
        if (isHidden || frames[k].people[id] == 0) { values[n++] = frames[k].pixels[id]; }
    }
    uint middle = isHidden ? count / 2 : count / 2 - (covered + 1) / 2;
    // The largest value with at most `middle` values below it, bit by bit
    uint4 result = 0;
    for (uint bit = 128; bit > 0; bit >>= 1) {
        uint4 higher = result | bit, below = 0;
        for (uint k = 0; k < n; k++) { below += uint4(uint4(values[k]) < higher); }
        result = select(result, higher, below <= middle);
    }
    room[id] = uchar4(result);
    hidden[id] = isHidden;
}

// Silhouettes

/// 1 where a picture differs from the empty room, after a blur with weights 1 4 6 4 1 in both directions.
kernel void differsFromRoom(device const uchar4 *picture [[buffer(0)]], device const uchar4 *room [[buffer(1)]], device uchar *mask [[buffer(2)]],
                            constant uint2 &size [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const int weights[5] = {1, 4, 6, 4, 1};
    int3 sum = 0;
    for (int y = 0; y < 5; y++) {
        uint row = clamp(int(at.y) + y - 2, 0, int(size.y) - 1) * size.x;
        for (int x = 0; x < 5; x++) {
            uint k = row + clamp(int(at.x) + x - 2, 0, int(size.x) - 1);
            sum += weights[y] * weights[x] * (int3(picture[k].rgb) - int3(room[k].rgb));
        }
    }
    sum = abs(sum);
    mask[at.y * size.x + at.x] = max3(sum.x, sum.y, sum.z) > 18 * 256;
}

struct Spread { uint2 size; int2 direction; int radius; uint grows; };

/// The largest or smallest value within `radius` along one direction.
kernel void spreadMask(device const uchar *input [[buffer(0)]], device uchar *output [[buffer(1)]], constant Spread &u [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    uchar found = input[at.y * u.size.x + at.x];
    for (int k = -u.radius; k <= u.radius; k++) {
        int2 p = int2(at) + k * u.direction;
        if (any(p < 0) || any(p >= int2(u.size))) { continue; }
        uchar value = input[p.y * u.size.x + p.x];
        found = u.grows ? max(found, value) : min(found, value);
    }
    output[at.y * u.size.x + at.x] = found;
}

// The space that whoever moves takes

struct Carving {
    float4 rotation[3];
    float4 translation, origin, step;
    float2 focal, center;
    uint2 size;
    uint cells, needed;
};

/// Counts for each cell how many cameras see it, and how many of those see somebody there.
kernel void carve(constant Carving &u [[buffer(0)]], device const uchar *mask [[buffer(1)]], device uchar2 *counts [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    float3 p = u.origin.xyz + float3(id.zyx) * u.step.xyz;
    float3 at = float3(dot(u.rotation[0].xyz, p), dot(u.rotation[1].xyz, p), dot(u.rotation[2].xyz, p)) + u.translation.xyz;
    if (at.z <= 0.1f) { return; }
    float2 place = u.focal * at.xy / at.z + u.center;
    if (any(place < 0) || any(place >= float2(u.size))) { return; }
    uint2 pixel = uint2(place);
    counts[(id.z * u.cells + id.y) * u.cells + id.x] += uchar2(1, mask[pixel.y * u.size.x + pixel.x]);
}

/// Whether at least 9 in 10 of the cameras that see a cell see somebody there, and the first and last such cell along each axis.
kernel void carved(constant Carving &u [[buffer(0)]], device const uchar2 *counts [[buffer(2)]], device uchar *solid [[buffer(3)]],
                   device atomic_uint *bounds [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    uint i = (id.z * u.cells + id.y) * u.cells + id.x;
    uint2 seen = uint2(counts[i]);
    bool isSolid = seen.x >= u.needed && 10 * seen.y >= 9 * seen.x;
    solid[i] = isSolid;
    if (!isSolid) { return; }
    uint3 cell = id.zyx;
    for (uint axis = 0; axis < 3; axis++) {
        atomic_fetch_min_explicit(bounds + axis, cell[axis], memory_order_relaxed);
        atomic_fetch_max_explicit(bounds + 3 + axis, cell[axis], memory_order_relaxed);
    }
}

/// Lists the solid cells that have a neighbor which isn't, or none.
kernel void carvedSurface(constant Carving &u [[buffer(0)]], device const uchar *solid [[buffer(3)]], device atomic_uint &count [[buffer(4)]],
                          device uint *list [[buffer(5)]], uint3 id [[thread_position_in_grid]]) {
    uint n = u.cells, i = (id.z * n + id.y) * n + id.x;
    if (!solid[i]) { return; }
    bool isInside = all(id > 0) && all(id < n - 1);
    if (isInside && solid[i - 1] && solid[i + 1] && solid[i - n] && solid[i + n] && solid[i - n * n] && solid[i + n * n]) { return; }
    list[atomic_fetch_add_explicit(&count, 1, memory_order_relaxed)] = i;
}

// Depth of several cameras

struct DepthCamera {
    float4 rotation[3];
    float4 translation;
    float2 focal, center;
    uint2 size;
};

/// Marks pixels of both maps where one camera says that something is where the other looks right through.
kernel void markContradictions(constant DepthCamera &own [[buffer(0)]], constant DepthCamera &other [[buffer(1)]], device const float *depth [[buffer(2)]],
                               device const float *otherDepth [[buffer(3)]], device atomic_uint *bad [[buffer(4)]], device atomic_uint *otherBad [[buffer(5)]],
                               uint2 id [[thread_position_in_grid]]) {
    uint k = id.y * own.size.x + id.x;
    float d = depth[k];
    if (!(d < 1e30f)) { return; }
    float3 ray = float3((float2(id) + 0.5f - own.center) / own.focal, 1) * d - own.translation.xyz;
    float3 p = own.rotation[0].xyz * ray.x + own.rotation[1].xyz * ray.y + own.rotation[2].xyz * ray.z;
    float3 at = float3(dot(other.rotation[0].xyz, p), dot(other.rotation[1].xyz, p), dot(other.rotation[2].xyz, p)) + other.translation.xyz;
    if (at.z <= 0.1f) { return; }
    float2 place = other.focal * at.xy / at.z + other.center;
    if (any(place < 0) || any(place >= float2(other.size))) { return; }
    uint seen = uint(place.y) * other.size.x + uint(place.x);
    if (otherDepth[seen] > at.z * 1.1f) {
        atomic_store_explicit(bad + k, 1, memory_order_relaxed);
        atomic_store_explicit(otherBad + seen, 1, memory_order_relaxed);
    }
}

// What moves, seen by cameras that move too

/// Counts how often another picture, from another moment, shows the same where a pixel's surface was, and how often something else. What it can't see doesn't
/// count. Colors are compared after `gain`, with the most similar one nearby, for cameras and depth are never exact.
kernel void compareMoments(constant DepthCamera &own [[buffer(0)]], constant DepthCamera &other [[buffer(1)]], device const float *depth [[buffer(2)]],
                           device const float *otherDepth [[buffer(3)]], device const uchar4 *picture [[buffer(4)]], device const uchar4 *otherPicture [[buffer(5)]],
                           device ushort2 *votes [[buffer(6)]], constant float4 *gains [[buffer(7)]], uint2 id [[thread_position_in_grid]]) {
    const int reach = 2;
    const float near = 0.08f, unlike = 26.0f;
    uint k = id.y * own.size.x + id.x;
    float d = depth[k];
    if (!(d < 1e30f)) { return; }
    float3 ray = float3((float2(id) + 0.5f - own.center) / own.focal, 1) * d - own.translation.xyz;
    float3 p = own.rotation[0].xyz * ray.x + own.rotation[1].xyz * ray.y + own.rotation[2].xyz * ray.z;
    float3 at = float3(dot(other.rotation[0].xyz, p), dot(other.rotation[1].xyz, p), dot(other.rotation[2].xyz, p)) + other.translation.xyz;
    if (at.z <= 0.1f) { return; }
    float2 place = other.focal * at.xy / at.z + other.center;
    if (any(place < reach + 1) || any(place >= float2(other.size) - reach - 1)) { return; }
    int2 seen = int2(place);
    float farther = otherDepth[seen.y * int(other.size.x) + seen.x] / at.z;
    if (farther < 1 - near) { return; } // Hidden there
    float3 color = float3(picture[k].rgb) * gains[0].rgb;
    bool isSame = farther < 1 + near;
    if (isSame) { // Phones brighten parts of a picture as they see fit. Only what differs from its surroundings tells then.
        float3 change = 0;
        for (int y = -2; y <= 2; y++) {
            for (int x = -2; x <= 2; x++) {
                int2 mine = clamp(int2(id) + 4 * int2(x, y), 0, int2(own.size) - 1), theirs = clamp(seen + 4 * int2(x, y), 0, int2(other.size) - 1);
                change += float3(otherPicture[theirs.y * int(other.size.x) + theirs.x].rgb) * gains[1].rgb - float3(picture[mine.y * int(own.size.x) + mine.x].rgb) * gains[0].rgb;
            }
        }
        color += clamp(change / 25, -40.0f, 40.0f);
    }
    float best = 1e9f;
    for (int y = -reach; y <= reach; y++) {
        for (int x = -reach; x <= reach; x++) {
            float3 off = abs(float3(otherPicture[(seen.y + y) * int(other.size.x) + seen.x + x].rgb) * gains[1].rgb - color);
            best = min(best, max3(off.x, off.y, off.z));
        }
    }
    votes[k] += best > unlike ? ushort2(0, 1) : isSame ? ushort2(1, 0) : ushort2(0);
}

/// 1 where enough other pictures show something else
kernel void judgeMoments(device const ushort2 *votes [[buffer(0)]], device uchar *mask [[buffer(1)]], constant float &share [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    float2 v = float2(votes[id]);
    mask[id] = v.y >= 2 && v.y > share * (v.x + v.y);
}
