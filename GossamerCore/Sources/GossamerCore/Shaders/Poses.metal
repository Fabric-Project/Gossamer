// How the loss changes if a view's camera moves or turns: as if all splats did the opposite.

/// For each view, two times 4 floats: how the loss changes if the world turns around the view's pivot, and if it moves.
kernel void poseSlopes(constant Uniforms* views [[buffer(0)]], constant float4* pivots [[buffer(1)]],
                       device const Splat* splats [[buffer(2)]], device const Rest* rest [[buffer(3)]],
                       device const Projected* projected [[buffer(4)]], device const Sums* sums [[buffer(5)]],
                       device const Motion* motion [[buffer(6)]], device atomic_float* slopes [[buffer(7)]],
                       constant uint& count [[buffer(8)]], constant uint2& chosen [[buffer(9)]], uint place [[thread_position_in_grid]]) {
    const uint i = place * chosen.x + chosen.y;
    const uint n = views[0].splatCount;
    Splat splat = splats[i];
    for (uint k = 0; k < count; ++k) {
        float3 turn = 0, move = 0;
        Projected flat = projected[k * n + i];
        if (flat.opacity != 0) {
            Splat moved = moveSplat(views[k], splat, motion[i]).splat;
            SplatGradient g = splatGradient(views[k], moved, rest[i], flat, sums[k * n + i]);
            float3 pivot = pivots[k].xyz;
            // Harmonics don't turn with the world. What they show depends on where the camera is, not on how it is turned.
            turn = cross(float3(moved.position) - pivot, g.position - g.byDirection) + cross(views[k].eye.xyz - pivot, g.byDirection);
            float4 q = float4(moved.rotation), d = g.rotation;
            turn += 0.5f * (q.x * d.yzw - d.x * q.yzw + cross(q.yzw, d.yzw));
            move = g.position;
        }
        turn = simd_sum(turn);
        move = simd_sum(move);
        if (!simd_is_first()) continue;
        for (uint c = 0; c < 3; ++c) {
            atomic_fetch_add_explicit(&slopes[8 * k + c], turn[c], memory_order_relaxed);
            atomic_fetch_add_explicit(&slopes[8 * k + 4 + c], move[c], memory_order_relaxed);
        }
    }
}
