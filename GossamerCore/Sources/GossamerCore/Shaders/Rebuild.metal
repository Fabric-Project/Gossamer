// Moves the data of splats to their new places when some split or go.

struct GatherUniforms {
    uint survivors; // `order` counts through these first, then through the children.
    uint words;     // Per splat
    uint children;  // What they start with: 0 is zeros, 1 what their parent has, 2 their own
};

kernel void gatherSplats(constant GatherUniforms& u [[buffer(0)]], device const uint* order [[buffer(1)]],
                         device const uint* survivors [[buffer(2)]], device const uint* parents [[buffer(3)]],
                         device const uint* from [[buffer(4)]], device uint* to [[buffer(5)]],
                         device const uint* own [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint source = order[i];
    const bool isChild = source >= u.survivors;
    if (isChild && u.children != 1) {
        const uint first = (source - u.survivors) * u.words;
        for (uint word = 0; word < u.words; ++word) to[i * u.words + word] = u.children == 2 ? own[first + word] : 0;
        return;
    }
    const uint origin = isChild ? parents[source - u.survivors] : survivors[source];
    for (uint word = 0; word < u.words; ++word) to[i * u.words + word] = from[origin * u.words + word];
}
