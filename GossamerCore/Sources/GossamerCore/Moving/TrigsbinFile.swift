import Foundation
import simd

extension SplatModel {
    /// Writes Open4DGS's .trigsbin, which plays: still splats in its shared group, the others each with a steady velocity.
    func writeTrigsbin(to url: URL, frames: Int, frameRate: Double) throws {
        let floats = geometry.contents().assumingMemoryBound(to: Float.self), harmonics = rest.contents().assumingMemoryBound(to: Float.self)
        let paths = paths, still = paths.indices.filter { paths[$0].isStill }, moving = paths.indices.filter { !paths[$0].isStill }
        var payload = Data()

        func add<T>(_ name: String, _ values: [T], _ type: String, _ shape: [Int], to group: inout [String: Any]) {
            let start = payload.count
            values.withUnsafeBytes { payload.append(contentsOf: $0) }
            group[name] = ["byteOffset": start, "byteLength": payload.count - start, "dtype": type, "shape": shape]
        }
        func shapes(_ rows: [Int]) -> [String: Any] {
            var group: [String: Any] = [:]
            func gather(_ offset: Int, _ width: Int) -> [Float] { rows.flatMap { i in (0..<width).map { floats[i * Splat.floatCount + offset + $0] } } }
            func halves(_ values: [Float]) -> [Float16] { values.map { Float16($0) } }
            // Half floats would move splats by millimeters, so positions keep full precision.
            add("means", gather(0, 3), "float32", [rows.count, 3], to: &group)
            add("scales", halves(gather(3, 3)), "float16", [rows.count, 3], to: &group)
            add("quats", halves(rows.flatMap { i -> [Float] in
                let q = simd_normalize(Splat(at: floats + i * Splat.floatCount).rotation)
                return [q.x, q.y, q.z, q.w]
            }), "float16", [rows.count, 4], to: &group)
            add("opacities", halves(gather(10, 1)), "float16", [rows.count], to: &group)
            add("sh0", halves(gather(11, 3)), "float16", [rows.count, 3], to: &group)
            add("shN", halves(rows.flatMap { i in (0..<45).map { harmonics[i * 45 + $0] } }), "float16", [rows.count, 15, 3], to: &group)
            return group
        }
        let shared = shapes(still)
        var dynamic = shapes(moving)
        add("times", moving.map { paths[$0].time }, "float32", [moving.count], to: &dynamic)
        add("log_durations", moving.map { paths[$0].logDuration }, "float32", [moving.count], to: &dynamic)
        add("zeta_base_t", moving.flatMap { [paths[$0].velocity.x, paths[$0].velocity.y, paths[$0].velocity.z] }, "float32", [moving.count, 3], to: &dynamic)
        // The format's splats can also turn, and move along curves.
        for name in ["anchors", "zeta_base_r", "zeta_c0_r", "zeta_c0_t", "zeta_c1_r", "zeta_c1_t", "zeta_c2_r", "zeta_c2_t"] {
            add(name, [Float](repeating: 0, count: moving.count * 3), "float32", [moving.count, 3], to: &dynamic)
        }
        let manifest: [String: Any] = [
            "format": "trigsbin", "timeline": ["frameRate": frameRate, "totalFrames": frames],
            "semantics": ["dynamicMotionModel": "trigs.se3_bezier_v1"],
            "static": ["count": still.count, "tensors": shared] as [String: Any],
            "clips": [["id": "clip0", "global": ["coreFrameStart": 0, "coreFrameEndExclusive": frames], "training": ["globalFrameStart": 0],
                       "static": [String: Any](), "dynamic": ["count": moving.count, "tensors": dynamic] as [String: Any]] as [String: Any]],
        ]
        let json = try JSONSerialization.data(withJSONObject: manifest)
        var header = Data("TRIGSBIN".utf8)
        func put<T: BitwiseCopyable>(_ value: T) { withUnsafeBytes(of: value) { header.append(contentsOf: $0) } }
        put(UInt32(1)); put(UInt32(64)) // Version, and where the tensors start
        put(UInt64(64 + payload.count)); put(UInt64(json.count)); put(UInt64(64))
        header.append(Data(count: 64 - header.count))
        try (header + payload + json).write(to: url, options: .atomic)
    }
}

extension Trainer {
    /// Saves a moving scene as a .trigsbin file.
    public func writeTrigsbin(to url: URL, frames: Int, frameRate: Double) throws { try state.model.writeTrigsbin(to: url, frames: frames, frameRate: frameRate) }
}
