#include <metal_stdlib>
using namespace metal;

// Prefix sum and radix sort. Every pass finishes before the next starts: Metal does not guarantee that
// threadgroups make progress while others wait on them, so nothing here spins on another threadgroup.

// MARK: How much there is to do, when only the GPU knows

struct WorkStep { int source; uint times, plus, block; };

/// Groups to dispatch, and how many things they handle.
struct Work { packed_uint3 groups; uint count; };

kernel void planWork(device const uint& counted [[buffer(0)]], device Work* table [[buffer(1)]],
                     constant WorkStep* steps [[buffer(2)]], constant uint& count [[buffer(3)]]) {
    for (uint i = 0; i < count; ++i) {
        WorkStep step = steps[i];
        uint things = (step.source < 0 ? counted : table[step.source].groups[0]) * step.times + step.plus;
        table[i].groups = packed_uint3((things + step.block - 1) / step.block, 1, 1);
        table[i].count = things;
    }
}

// MARK: Exclusive prefix sum. 256 threads x 4 values = 1024 values per block.

constant uint kScanSimds = 8;
constant uint kScanPerSimd = 128;
constant uint kScanBlock = kScanSimds * kScanPerSimd;

kernel void scanReduce(device const uint* values [[buffer(0)]], device uint* blockSums [[buffer(1)]],
                       constant uint& count [[buffer(2)]], uint block [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint thread_index [[thread_index_in_threadgroup]], threadgroup uint* totals [[threadgroup(0)]]) {
    uint first = block * kScanBlock + simd * kScanPerSimd + lane * 4, sum = 0;
    for (uint k = 0; k < 4; ++k)
        if (first + k < count) sum += values[first + k];
    sum = simd_sum(sum);
    if (lane == 0) totals[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        uint total = 0;
        for (uint s = 0; s < kScanSimds; ++s) total += totals[s];
        blockSums[block] = total;
    }
}

kernel void scanBlocks(device const uint* values [[buffer(0)]], device uint* sums [[buffer(1)]],
                       constant uint& count [[buffer(2)]], device const uint* blockOffsets [[buffer(3)]],
                       constant uint& hasOffsets [[buffer(4)]], uint block [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       threadgroup uint* totals [[threadgroup(0)]]) {
    uint first = block * kScanBlock + simd * kScanPerSimd + lane * 4;
    uint4 v = 0;
    for (uint k = 0; k < 4; ++k)
        if (first + k < count) v[k] = values[first + k];
    uint own = v.x + v.y + v.z + v.w;
    uint before = simd_prefix_exclusive_sum(own);
    uint total = simd_sum(own);
    if (lane == 0) totals[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hasOffsets) before += blockOffsets[block];
    for (uint s = 0; s < simd; ++s) before += totals[s];
    for (uint k = 0; k < 4; ++k) {
        if (first + k < count) sums[first + k] = before;
        before += v[k];
    }
}

// MARK: Stable radix sort, 8 bits per pass. Each block is 8 SIMD groups x 8 rounds x 32 lanes = 2048 keys, and
// a SIMD group owns 256 consecutive keys, so ranking by (simd, round, lane) keeps the input order.

constant uint kSortSimds = 8;
constant uint kSortRounds = 8;
constant uint kSortPerSimd = 32 * kSortRounds;
constant uint kSortBlock = kSortSimds * kSortPerSimd;
constant uint kDigits = 256;

/// Whether to leave out what has the key `kDropped`.
constant bool kDropping [[function_constant(0)]];
constant bool kDrops = is_function_constant_defined(kDropping) && kDropping;
constant uint kDropped = 0xffffffff;

kernel void sortHistogram(device const uint* keys [[buffer(0)]], device uint* histogram [[buffer(1)]],
                          constant uint& count [[buffer(2)]], constant uint& shift [[buffer(3)]],
                          uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]],
                          uint t [[thread_index_in_threadgroup]], threadgroup atomic_uint* bins [[threadgroup(0)]]) {
    atomic_store_explicit(&bins[t], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < kSortRounds; ++r) {
        uint i = block * kSortBlock + r * kDigits + t;
        if (i < count && !(kDrops && keys[i] == kDropped)) atomic_fetch_add_explicit(&bins[(keys[i] >> shift) & 255], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    histogram[t * blocks + block] = atomic_load_explicit(&bins[t], memory_order_relaxed);
}

kernel void sortScatter(device const uint* keysIn [[buffer(0)]], device uint* keysOut [[buffer(1)]],
                        constant uint& count [[buffer(2)]], constant uint& shift [[buffer(3)]],
                        device const uint* valuesIn [[buffer(4)]], device uint* valuesOut [[buffer(5)]],
                        device const uint* offsets [[buffer(6)]],
                        uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]],
                        uint t [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], threadgroup ushort* counts [[threadgroup(0)]]) {
    for (uint s = 0; s < kSortSimds; ++s) counts[s * kDigits + t] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint first = block * kSortBlock + simd * kSortPerSimd + lane;
    threadgroup ushort* own = counts + simd * kDigits;
    uint keys[kSortRounds];
    ushort ranks[kSortRounds];
    for (uint r = 0; r < kSortRounds; ++r) {
        uint i = first + r * 32;
        bool valid = i < count;
        uint key = valid ? keysIn[i] : 0;
        valid = valid && !(kDrops && key == kDropped);
        uint digit = (key >> shift) & 255;
        uint same = uint(simd_vote::vote_t(simd_ballot(valid)));
        for (uint b = 0; b < 8; ++b) {
            bool bit = (digit >> b) & 1;
            uint votes = uint(simd_vote::vote_t(simd_ballot(bit)));
            same &= bit ? votes : ~votes;
        }
        ushort before = own[digit];
        keys[r] = key;
        ranks[r] = before + popcount(same & ((1u << lane) - 1));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid && (same >> lane) == 1) own[digit] = before + popcount(same);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort running = 0;
    for (uint s = 0; s < kSortSimds; ++s) {
        ushort c = counts[s * kDigits + t];
        counts[s * kDigits + t] = running;
        running += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < kSortRounds; ++r) {
        uint i = first + r * 32;
        if (i >= count) break;
        if (kDrops && keys[r] == kDropped) continue;
        uint digit = (keys[r] >> shift) & 255;
        uint out = offsets[digit * blocks + block] + own[digit] + ranks[r];
        keysOut[out] = keys[r];
        valuesOut[out] = valuesIn[i];
    }
}
