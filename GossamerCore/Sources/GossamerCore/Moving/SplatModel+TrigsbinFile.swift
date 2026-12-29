import Foundation
import simd

extension SplatModel
{
    /// Writes Open4DGS's .trigsbin, which plays: still splats in its shared group, the others each with a steady velocity.
    func writeTrigsbin(to url: URL, frames: Int, frameRate: Double) throws
    {
        let paths = paths
        let still = paths.indices.filter { paths[$0].isStill }
        let moving = paths.indices.filter { !paths[$0].isStill }
        var file = TrigsbinFile()
        let shared = shapes(still, &file)
        let dynamic = shapes(moving, &file).merging(motions(moving.map { paths[$0] }, &file)) { $1 }
        let clip: [String: Any] = [
            "id": "clip0", "global": ["coreFrameStart": 0, "coreFrameEndExclusive": frames], "training": ["globalFrameStart": 0],
            "static": [String: Any](), "dynamic": ["count": moving.count, "tensors": dynamic] as [String: Any]
        ]
        try file.write(
            [
                "format": "trigsbin", "timeline": ["frameRate": frameRate, "totalFrames": frames],
                "semantics": ["dynamicMotionModel": "trigs.se3_bezier_v1"],
                "static": ["count": still.count, "tensors": shared] as [String: Any], "clips": [clip]
            ], to: url)
    }

    /// Half floats would move splats by millimeters, so positions keep full precision.
    private func shapes(_ rows: [Int], _ file: inout TrigsbinFile) -> [String: Any]
    {
        let floats = geometry.contents().assumingMemoryBound(to: Float.self)
        let harmonics = rest.contents().assumingMemoryBound(to: Float.self)
        let gather = { (offset: Int, width: Int) in rows.flatMap { i in (0..<width).map { floats[i * Splat.floatCount + offset + $0] } } }
        let turns = rows.flatMap { i -> [Float] in
            let turn = simd_normalize(Splat(at: floats + i * Splat.floatCount).rotation)
            return [turn.x, turn.y, turn.z, turn.w]
        }
        let detail = rows.flatMap { i in (0..<45).map { harmonics[i * 45 + $0] } }
        return [
            "means": file.add(gather(0, 3), [rows.count, 3]),
            "scales": file.addHalves(gather(3, 3), [rows.count, 3]),
            "quats": file.addHalves(turns, [rows.count, 4]),
            "opacities": file.addHalves(gather(10, 1), [rows.count]),
            "sh0": file.addHalves(gather(11, 3), [rows.count, 3]),
            "shN": file.addHalves(detail, [rows.count, 15, 3])
        ]
    }

    private func motions(_ paths: [Motion], _ file: inout TrigsbinFile) -> [String: Any]
    {
        let velocities = paths.flatMap { [$0.velocity.x, $0.velocity.y, $0.velocity.z] }
        var group: [String: Any] = [
            "times": file.add(paths.map(\.time), [paths.count]),
            "log_durations": file.add(paths.map(\.logDuration), [paths.count]),
            "zeta_base_t": file.add(velocities, [paths.count, 3])
        ]
        // The format's splats can also turn, and move along curves.
        for name in ["anchors", "zeta_base_r", "zeta_c0_r", "zeta_c0_t", "zeta_c1_r", "zeta_c1_t", "zeta_c2_r", "zeta_c2_t"]
        {
            group[name] = file.add([Float](repeating: 0, count: paths.count * 3), [paths.count, 3])
        }
        return group
    }
}
