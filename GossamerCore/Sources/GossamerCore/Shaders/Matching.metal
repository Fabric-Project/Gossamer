// Finds each feature's most similar feature in another photo, from tables of all similarities.

struct Match {
    uint index;
    float best;   // Cosine of the angle between descriptors
    float second; // and that of the runner-up
};

static void consider(thread Match &match, float similarity, uint index) {
    if (similarity > match.best) {
        match.second = match.best;
        match.best = similarity;
        match.index = index;
    } else if (similarity > match.second) {
        match.second = similarity;
    }
}

/// Reads row `id` of a table that starts at row `firstRow` of all, and has `size.y` columns. Four columns at a time, each with its own best. Lists the rows
/// that may match.
kernel void bestInRow(device const half *similarities [[buffer(0)]],
                      constant uint2 &size [[buffer(1)]],
                      device Match *matches [[buffer(2)]],
                      constant float2 &limits [[buffer(4)]], // Largest angle, and largest share of the runner-up's
                      device uint *list [[buffer(5)]],
                      device atomic_uint &listed [[buffer(6)]],
                      constant uint &firstRow [[buffer(8)]],
                      uint id [[thread_position_in_grid]]) {
    device const half *row = similarities + id * size.y;
    device const packed_half4 *fours = (device const packed_half4 *)row;
    uint count = size.y / 4;
    half4 best = -1, second = -1;
    ushort4 at = 0;
    for (uint j = 0; j < count; j++) {
        half4 similarity = half4(fours[j]);
        bool4 isBetter = similarity > best;
        second = select(max(second, similarity), best, isBetter);
        at = select(at, ushort4(j), isBetter);
        best = select(best, similarity, isBetter);
    }
    Match match = {0, -1, -1};
    for (uint k = 0; k < 4; k++) {
        uint index = at[k] * 4 + k;
        // Of equals, the first counts, as if they had been read in order.
        if (best[k] == match.best && index < match.index) { match.index = index; }
        consider(match, best[k], index);
        match.second = max(match.second, float(second[k]));
    }
    for (uint j = count * 4; j < size.y; j++) { consider(match, row[j], j); }
    matches[firstRow + id] = match;
    float angle = precise::acos(clamp(match.best, -1.0f, 1.0f)), runnerUp = precise::acos(clamp(match.second, -1.0f, 1.0f));
    if (match.best > 0 && angle < limits.x && angle < limits.y * runnerUp) {
        list[atomic_fetch_add_explicit(&listed, 1, memory_order_relaxed)] = firstRow + id;
    }
}

/// Sizes the next step to the list.
kernel void sizeList(device const uint &listed [[buffer(6)]], device packed_uint3 &groups [[buffer(7)]]) {
    groups = uint3(listed, 1, 1);
}

/// For a listed row, whether its best column also likes it best. The column's values are spread all over the table, so
/// computing them again is faster than reading them. Each group of 32 threads shares the work for one row.
kernel void bestInColumn(device const packed_half4 *first [[buffer(0)]], // 32 per feature
                         constant uint2 &size [[buffer(1)]],
                         device const Match *rows [[buffer(2)]],
                         device Match *columns [[buffer(3)]],
                         device const packed_half4 *second [[buffer(4)]],
                         device const uint *list [[buffer(5)]],
                         uint id [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = list[id], column = rows[row].index;
    half4 own[32];
    for (uint k = 0; k < 32; k++) { own[k] = half4(second[column * 32 + k]); }
    Match match = {0, -1, -1};
    for (uint i = lane; i < size.x; i += 32) {
        float similarity = 0; // Exact, as descriptors are multiples of 1/512
        for (uint k = 0; k < 32; k++) { similarity += dot(float4(half4(first[i * 32 + k])), float4(own[k])); }
        consider(match, similarity, i);
    }
    float best = simd_max(match.best);
    uint index = simd_min(match.best == best ? match.index : UINT_MAX);
    float runnerUp = simd_max(match.index == index && match.best == best ? match.second : match.best);
    if (lane == 0) { columns[row] = {index, best, runnerUp}; }
}

// Along lines, for cameras that are about known: where in the other photo a feature must be is then a line.

constant uint strips = 64;

struct Search {
    uint a, b;  // Where the features of both photos start
    uint count; // Features of the second photo
    uint index; // Of the second photo's strips
    float2 low, width; // Where its strips start, and how wide they are: upright ones and level ones
    float band; // Largest distance from the line
    float similarity;
};

/// For each feature, the most similar one near its line, and the runner-up at another place. The second photo is cut into strips, whose
/// features are sorted along them. So the line only passes a short part of each strip.
kernel void alongLines(device const uchar4 *descriptors [[buffer(0)]], // 32 per feature
                       device const float4 *places [[buffer(1)]],      // Of all in upright strips, then of all in level ones; z is which feature
                       device const float4 *lines [[buffer(2)]],
                       device Match *matches [[buffer(3)]],
                       constant Search &search [[buffer(4)]],
                       device const uint *starts [[buffer(5)]],
                       constant uint &all [[buffer(6)]],
                       uint turn [[thread_position_in_grid]]) {
    // From place to place in the first photo, so that threads that run together need about the same features of the second
    uint id = as_type<uint>(places[all + search.a + turn].z);
    float3 line = lines[id].xyz;
    device const uchar4 *first = descriptors + (search.a + id) * 32, *second = descriptors + search.b * 32;
    // Upright strips for lines that are more level than upright
    uint way = abs(line.x) > abs(line.y);
    device const float4 *there = places + way * all + search.b;
    device const uint *start = starts + (search.index * 2 + way) * (strips + 1);
    float across = line[way], along = line[1 - way], width = search.width[way];
    float reach = (search.band + abs(across) * width / 2) / abs(along);

    Match match = {0, -1, -1};
    float2 best = 0;
    // The second round is for the runner-up, which only matters to good matches.
    for (uint round = 0; round < 2; round++) {
        uint strip = 0, i = 0, end = 0;
        float last = 0;
        while (true) {
            // Every thread looks for its next feature before any compares, as comparing takes longest.
            bool isNear = false;
            while (!isNear) {
                if (i >= end) {
                    if (strip == strips) { break; }
                    float middle = -(line.z + across * (search.low[way] + (strip + 0.5f) * width)) / along;
                    i = start[strip];
                    end = start[++strip];
                    for (uint high = end; i < high;) {
                        uint half_ = (i + high) / 2;
                        if (there[half_][1 - way] < middle - reach) { i = half_ + 1; } else { high = half_; }
                    }
                    last = middle + reach;
                    continue;
                }
                float2 at = there[i].xy;
                if (at[1 - way] > last) { i = end; continue; }
                isNear = abs(dot(line.xy, at) + line.z) < search.band && (round == 0 || distance_squared(at, best) > 64);
                if (!isNear) { i++; }
            }
            if (!isNear) { break; }
            uint index = as_type<uint>(there[i].z);
            device const uchar4 *other = second + index * 32;
            float similarity = 0; // Exact, being a sum of whole numbers
            for (uint k = 0; k < 32; k++) { similarity += dot(float4(first[k]), float4(other[k])); }
            similarity /= 262144;
            if (round == 1) { match.second = max(match.second, similarity); }
            else if (similarity > match.best || (similarity == match.best && index < match.index)) {
                match.best = similarity;
                match.index = index;
                best = there[i].xy;
            }
            i++;
        }
        if (match.best <= search.similarity) { break; }
    }
    matches[id] = match;
}
