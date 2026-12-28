// Finds the most similar feature in the other photo, for all features of two photos at once.
//
// The way to compare each pair only once, in tiles that keep the best of both directions, is that of plinth-splat's descriptor matcher
// (https://github.com/lanxinger/plinth-splat, Apache License 2.0), changed to compare exactly in both.

struct Match {
    uint index;
    float best;   // Cosine of the angle between descriptors
    float second; // and that of the runner-up
};

constant uint kTileFeatures = 32; // To a side

static uint tilesFor(uint count) { return (count + kTileFeatures - 1) / kTileFeatures; }

/// Compares 32 features of the first photo with 32 of the second. For each row and column of this tile, writes the best and the runner-up:
/// their similarity, then in the lowest 5 bits which of the 32 it is, counted from the end so that of equals the first is largest.
///
/// Each thread group is one SIMD group, whose threads each take one row and one column.
kernel void matchTiles(device const half *first [[buffer(0)]], // See `FeatureDescriptorBuffer` for the order
                       device const half *second [[buffer(1)]],
                       constant uint2 &size [[buffer(2)]],
                       device uint2 *partials [[buffer(3)]], // For the rows of all tiles, column of tiles by column, then for the columns, row of tiles by row
                       threadgroup float *products [[threadgroup(0)]], // 32 x 33
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    first += tile.y * kTileFeatures * 128;
    second += tile.x * kTileFeatures * 128;
    simdgroup_float8x8 sums[4][4]; // Exact, as descriptors are multiples of 1/512
    for (uint i = 0; i < 4; i++) { for (uint j = 0; j < 4; j++) { sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0); } }
    #pragma clang loop unroll_count(4)
    for (uint k = 0; k < 128; k += 8) {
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
        uint2 entry = (uint2(similarity * 262144) << 5) | (kTileFeatures - 1 - i);
        runnerUp = max(runnerUp, min(best, entry));
        best = max(best, entry);
    }
    uint2 tiles = uint2(tilesFor(size.x), tilesFor(size.y)); // Down and across
    partials[(tile.x * tiles.x + tile.y) * kTileFeatures + lane] = uint2(best.x, runnerUp.x);
    partials[(tiles.x * tiles.y + tile.y * tiles.y + tile.x) * kTileFeatures + lane] = uint2(best.y, runnerUp.y);
}

/// Joins what the tiles found for one feature: of the first photo, or past its last one, of the second.
kernel void joinTiles(constant uint2 &size [[buffer(2)]],
                      device const uint2 *partials [[buffer(3)]],
                      device Match *matches [[buffer(4)]],
                      uint id [[thread_position_in_grid]]) {
    bool isColumn = id >= size.x;
    uint2 tiles = uint2(tilesFor(size.x), tilesFor(size.y));
    uint feature = isColumn ? tiles.x * tiles.y * kTileFeatures + id - size.x : id;
    uint apart = (isColumn ? tiles.y : tiles.x) * kTileFeatures;
    uint count = isColumn ? tiles.x : tiles.y;
    uint best = 0, second = 0, index = 0;
    for (uint tile = 0; tile < count; tile++) {
        uint2 found = partials[feature + tile * apart];
        uint similarity = found.x >> 5;
        if (similarity > best) { index = tile * kTileFeatures + kTileFeatures - 1 - (found.x & 31); }
        second = max(second, max(found.y >> 5, min(similarity, best)));
        best = max(best, similarity);
    }
    matches[id] = {index, best / 262144.0f, second / 262144.0f};
}
