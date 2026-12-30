import Dispatch
import Foundation
import simd

/// One splat per point, sized by the distance to its neighbors, plus faint gray splats on the 6 faces of the bounding
/// box, which give training something to build distant background from.
func initialSplats(_ points: [ColmapScene.Point], box: Bool = true) -> [Splat]
{
    let positions = points.map(\.position)
    let distances = meanSquaredNeighborDistances(positions)
    var splats = points.indices.map { i in
        Splat(
            position: positions[i], logScale: SIMD3(repeating: 0.5 * log(max(distances[i], 1e-7))), rotation: [1, 0, 0, 0],
            opacityLogit: log(0.2 / 0.8), dc: (SIMD3<Float>(points[i].color) / 255 - 0.5) / 0.28209479)
    }

    let low = positions.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
    let high = positions.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
    let grid = 16
    let size = high - low
    let logScale = SIMD3(repeating: log(max(size.sum() / 3 / Float(grid), 1e-7)))
    for face in 0..<(box ? 6 : 0)
    {
        let axis = face / 2
        let u = (axis + 1) % 3
        let v = (axis + 2) % 3
        for k in 0..<grid * grid
        {
            var position = low
            if face % 2 == 1
            {
                position[axis] = high[axis]
            }
            // Pin the last row and column to the bound itself instead of a rounded sum.
            position[u] = k % grid == grid - 1 ? high[u] : low[u] + size[u] * Float(k % grid) / Float(grid - 1)
            position[v] = k / grid == grid - 1 ? high[v] : low[v] + size[v] * Float(k / grid) / Float(grid - 1)
            splats.append(Splat(position: position, logScale: logScale, rotation: [1, 0, 0, 0], opacityLogit: log(0.05 / 0.95), dc: .zero))
        }
    }
    return mortonOrder(splats.map(\.position)).map { splats[$0] }
}

/// Mean squared distance of each point to its 3 nearest others.
func meanSquaredNeighborDistances(_ points: [SIMD3<Float>]) -> [Float]
{
    let tree = KDTree(points)
    var result = [Float](repeating: 0, count: points.count)
    let chunk = 4096
    result.withUnsafeMutableBufferPointer { buffer in
        nonisolated(unsafe) let output = buffer
        DispatchQueue.concurrentPerform(iterations: (points.count + chunk - 1) / chunk) { c in
            for i in c * chunk..<min((c + 1) * chunk, points.count)
            {
                var nearest = SIMD3<Float>(repeating: .infinity) // Ascending squared distances
                tree.search(points[i], excluding: Int32(i), 0, points.count, &nearest)
                output[i] =
                    (0..<3).reduce(Float(0)) { $0 + (nearest[$1].isFinite ? nearest[$1] : 0) } / Float(min(3, max(points.count - 1, 1)))
            }
        }
    }
    return result
}
