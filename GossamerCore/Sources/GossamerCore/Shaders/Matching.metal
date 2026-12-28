// Finds the most similar feature in the other photo, for all features of two photos at once.
//
// The way to compare each pair only once, in tiles that keep the best of both directions, is that of plinth-splat's descriptor matcher
// (https://github.com/lanxinger/plinth-splat, Apache License 2.0), changed to compare
// shortened descriptors first, and then exactly in both.

struct Match {
    uint index;
    float best;   // Cosine of the angle between descriptors
    float second; // and that of the runner-up
};

constant uint kTileFeatures = 32; // To a side

static uint tilesFor(uint count) { return (count + kTileFeatures - 1) / kTileFeatures; }

/// The length of shortened descriptors, a multiple of 8
constant uint kShortLength [[function_constant(0)]];

/// How far a descriptor goes in each direction of the basis. See `FeatureDescriptorBuffer` for the order.
kernel void shorten(device const uchar4 *descriptors [[buffer(0)]], // 32 per feature
                    device const float4 *basis [[buffer(1)]],       // 32 per direction
                    constant uint &length [[buffer(2)]],
                    device half *output [[buffer(3)]],
                    uint id [[thread_position_in_grid]]) {
    device half *tile = output + id / kTileFeatures * kTileFeatures * length;
    for (uint i = 0; i < length; i++) {
        float sum = 0;
        for (uint k = 0; k < 32; k++) { sum += dot(float4(descriptors[id * 32 + k]), basis[i * 32 + k]); }
        tile[(i / 8 * kTileFeatures + id % kTileFeatures) * 8 + i % 8] = sum / 512;
    }
}

/// Compares 32 features of the first photo with 32 of the second. For each row and column of this tile, writes the best and the runner-up:
/// their similarity by the shortened descriptors, then in the lowest 5 bits which of the 32 it is, counted from the end so that of equals the first is largest.
///
/// Each thread group is one SIMD group, whose threads each take one row and one column.
kernel void matchTiles(device const half *first [[buffer(0)]], // See `FeatureDescriptorBuffer` for the order
                       device const half *second [[buffer(1)]],
                       constant uint2 &size [[buffer(2)]],
                       device uint2 *partials [[buffer(3)]], // For the rows of all tiles, column of tiles by column, then for the columns, row of tiles by row
                       threadgroup float *products [[threadgroup(0)]], // 32 x 33
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    first += tile.y * kTileFeatures * kShortLength;
    second += tile.x * kTileFeatures * kShortLength;
    simdgroup_float8x8 sums[4][4];
    for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 4; j++) { sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0); } }
    #pragma clang loop unroll_count(4)
    for (uint k = 0; k < kShortLength; k += 8) {
        simdgroup_half8x8 left[4], right[4];
        for (uint i = 0; i < 4; i++) {
            simdgroup_load(left[i], first + k * kTileFeatures + i * 64, 8);
            simdgroup_load(right[i], second + k * kTileFeatures + i * 64, 8, ulong2(0), true);
        }
        for (uint i = 0; i < 4; i++) {
            for (uint j = 0; j < 4; j++) { simdgroup_multiply_accumulate(sums[i][j], left[i], right[j], sums[i][j]); }
        }
    }
    // Rows are 33 apart, so that threads which read a row or a column each don't all meet in the same bank of memory.
    for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 4; j++) { simdgroup_store(sums[i][j], products + i * 8 * 33 + j * 8, 33); } }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint2 best = 0, runnerUp = 0; // Of the row, and of the column
    #pragma clang loop unroll_count(32)
    for (uint i = 0; i < kTileFeatures; i++) {
        float2 similarity = float2(products[lane * 33 + i], products[i * 33 + lane]);
        uint2 entry = (uint2(max(similarity, 0) * 262144) << 5) | (kTileFeatures - 1 - i);
        runnerUp = max(runnerUp, min(best, entry));
        best = max(best, entry);
    }
    uint2 tiles = uint2(tilesFor(size.x), tilesFor(size.y)); // Down and across
    partials[(tile.x * tiles.x + tile.y) * kTileFeatures + lane] = uint2(best.x, runnerUp.x);
    partials[(tiles.x * tiles.y + tile.y * tiles.y + tile.x) * kTileFeatures + lane] = uint2(best.y, runnerUp.y);
}

/// Joins what the tiles found for one feature: of the first photo, or past its last one, of the second. Then compares it exactly with the
/// four that seem most similar.
kernel void joinTiles(device const uchar4 *first [[buffer(0)]], // Whole descriptors
                      device const uchar4 *second [[buffer(1)]],
                      constant uint2 &size [[buffer(2)]],
                      device const uint2 *partials [[buffer(3)]],
                      device Match *matches [[buffer(4)]],
                      uint id [[thread_position_in_grid]]) {
    bool isColumn = id >= size.x;
    uint2 tiles = uint2(tilesFor(size.x), tilesFor(size.y));
    uint feature = isColumn ? tiles.x * tiles.y * kTileFeatures + id - size.x : id;
    uint apart = (isColumn ? tiles.y : tiles.x) * kTileFeatures;
    uint count = isColumn ? tiles.x : tiles.y;
    uint4 similarities = 0, indices = 0; // Most similar first
    for (uint tile = 0; tile < count; tile++) {
        uint2 found = partials[feature + tile * apart];
        for (uint k = 0; k < 2 && found[k] >> 5 > similarities.w; k++) {
            uint similarity = found[k] >> 5, index = tile * kTileFeatures + kTileFeatures - 1 - (found[k] & 31);
            uint4 isAfter = uint4(similarity > similarities);
            uint4 isFirstAfter = isAfter & ~uint4(0, isAfter.xyz);
            similarities = select(select(similarities, uint4(0, similarities.xyz), bool4(isAfter)), uint4(similarity), bool4(isFirstAfter));
            indices = select(select(indices, uint4(0, indices.xyz), bool4(isAfter)), uint4(index), bool4(isFirstAfter));
        }
    }

    device const uchar4 *own = isColumn ? second + (id - size.x) * 32 : first + id * 32;
    device const uchar4 *others = isColumn ? first : second;
    uint best = 0, runnerUp = 0, bestIndex = 0;
    for (uint k = 0; k < 4 && similarities[k] > 0; k++) {
        float sum = 0; // Exact, being a sum of whole numbers
        for (uint i = 0; i < 32; i++) { sum += dot(float4(own[i]), float4(others[indices[k] * 32 + i])); }
        uint similarity = uint(sum);
        if (similarity > best || (similarity == best && indices[k] < bestIndex)) {
            runnerUp = best;
            best = similarity;
            bestIndex = indices[k];
        } else {
            runnerUp = max(runnerUp, similarity);
        }
    }
    matches[id] = {bestIndex, best / 262144.0f, runnerUp / 262144.0f};
}
