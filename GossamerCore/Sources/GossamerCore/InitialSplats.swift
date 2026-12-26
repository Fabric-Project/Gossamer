import Dispatch
import Foundation
import simd

/// One splat per point, sized by the distance to its neighbors, plus faint gray splats on the 6 faces of the bounding
/// box, which give training something to build distant background from.
func initialSplats(_ points: [ColmapScene.Point], box: Bool = true) -> [Splat] {
    let positions = points.map(\.position)
    let distances = meanSquaredNeighborDistances(positions)
    var splats = points.indices.map { i in
        Splat(position: positions[i], logScale: SIMD3(repeating: 0.5 * log(max(distances[i], 1e-7))), rotation: [1, 0, 0, 0],
              opacityLogit: log(0.2 / 0.8), dc: (SIMD3<Float>(points[i].color) / 255 - 0.5) / 0.28209479)
    }

    let low = positions.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
    let high = positions.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
    let grid = 16, size = high - low
    let logScale = SIMD3(repeating: log(max(size.sum() / 3 / Float(grid), 1e-7)))
    for face in 0..<(box ? 6 : 0) {
        let axis = face / 2, u = (axis + 1) % 3, v = (axis + 2) % 3
        for k in 0..<grid * grid {
            var position = low
            if face % 2 == 1 { position[axis] = high[axis] }
            // Pin the last row and column to the bound itself instead of a rounded sum.
            position[u] = k % grid == grid - 1 ? high[u] : low[u] + size[u] * Float(k % grid) / Float(grid - 1)
            position[v] = k / grid == grid - 1 ? high[v] : low[v] + size[v] * Float(k / grid) / Float(grid - 1)
            splats.append(Splat(position: position, logScale: logScale, rotation: [1, 0, 0, 0], opacityLogit: log(0.05 / 0.95), dc: .zero))
        }
    }
    return mortonOrder(splats.map(\.position)).map { splats[$0] }
}

/// Indices along a space-filling curve, so that splats close in space are close in memory.
func mortonOrder(_ positions: [SIMD3<Float>]) -> [Int] {
    let low = positions.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
    let high = positions.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
    let scale = Float((1 << 21) - 1) / simd_max(high - low, SIMD3(repeating: 1e-20))
    func spread(_ value: UInt64) -> UInt64 { // Two zero bits after each of the 21 low bits
        var x = value
        x = (x | x << 32) & 0x1f00000000ffff
        x = (x | x << 16) & 0x1f0000ff0000ff
        x = (x | x << 8) & 0x100f00f00f00f00f
        x = (x | x << 4) & 0x10c30c30c30c30c3
        return (x | x << 2) & 0x1249249249249249
    }
    let codes = positions.map { p in
        let q = (p - low) * scale
        return spread(UInt64(q.x)) | spread(UInt64(q.y)) << 1 | spread(UInt64(q.z)) << 2
    }
    // Radix sort, 11 bits at a time.
    var order = Array(codes.indices), other = order
    for shift in stride(from: UInt64(0), to: 63, by: 11) {
        var starts = [Int](repeating: 0, count: 2049)
        for code in codes { starts[Int(code >> shift & 2047) + 1] += 1 }
        if starts.contains(codes.count) { continue } // All digits equal
        for k in 0..<2048 { starts[k + 1] += starts[k] }
        for i in order {
            let digit = Int(codes[i] >> shift & 2047)
            other[starts[digit]] = i
            starts[digit] += 1
        }
        swap(&order, &other)
    }
    return order
}

/// Mean squared distance of each point to its 3 nearest others.
func meanSquaredNeighborDistances(_ points: [SIMD3<Float>]) -> [Float] {
    let tree = KDTree(points)
    var result = [Float](repeating: 0, count: points.count)
    let chunk = 4096
    result.withUnsafeMutableBufferPointer { buffer in
        nonisolated(unsafe) let output = buffer
        DispatchQueue.concurrentPerform(iterations: (points.count + chunk - 1) / chunk) { c in
            for i in c * chunk..<min((c + 1) * chunk, points.count) {
                var nearest = SIMD3<Float>(repeating: .infinity) // Ascending squared distances
                tree.search(points[i], excluding: Int32(i), 0, points.count, &nearest)
                output[i] = (0..<3).reduce(Float(0)) { $0 + (nearest[$1].isFinite ? nearest[$1] : 0) } / Float(min(3, max(points.count - 1, 1)))
            }
        }
    }
    return result
}

/// Balanced tree stored as a permutation: the middle of each range splits it.
private struct KDTree: Sendable {
    private struct Node { var position: SIMD3<Float>; var index: Int32; var axis: Int32 }
    private var nodes: [Node]

    init(_ points: [SIMD3<Float>]) {
        nodes = points.enumerated().map { Node(position: $1, index: Int32($0), axis: 0) }
        nodes.withUnsafeMutableBufferPointer { Self.build($0, 0, $0.count) }
    }

    private static func build(_ nodes: UnsafeMutableBufferPointer<Node>, _ start: Int, _ end: Int) {
        guard end - start > 1 else { return }
        var low = SIMD3<Float>(repeating: .infinity), high = -low
        for i in start..<end { low = simd_min(low, nodes[i].position); high = simd_max(high, nodes[i].position) }
        let size = high - low, axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2
        let middle = (start + end) / 2
        var (first, last) = (start, end - 1)
        while first < last { // Quickselect
            let pivot = nodes[(first + last) / 2].position[axis]
            var (i, j) = (first, last)
            while i <= j {
                while nodes[i].position[axis] < pivot { i += 1 }
                while nodes[j].position[axis] > pivot { j -= 1 }
                if i <= j { nodes.swapAt(i, j); i += 1; j -= 1 }
            }
            if middle <= j { last = j } else if middle >= i { first = i } else { break }
        }
        nodes[middle].axis = Int32(axis)
        build(nodes, start, middle)
        build(nodes, middle + 1, end)
    }

    func search(_ p: SIMD3<Float>, excluding index: Int32, _ start: Int, _ end: Int, _ nearest: inout SIMD3<Float>) {
        guard start < end else { return }
        let middle = (start + end) / 2, node = nodes[middle]
        if node.index != index {
            let d = simd_distance_squared(p, node.position)
            if d < nearest.x { nearest = [d, nearest.x, nearest.y] }
            else if d < nearest.y { nearest = [nearest.x, d, nearest.y] }
            else if d < nearest.z { nearest.z = d }
        }
        let offset = p[Int(node.axis)] - node.position[Int(node.axis)]
        if offset < 0 { search(p, excluding: index, start, middle, &nearest) } else { search(p, excluding: index, middle + 1, end, &nearest) }
        guard offset * offset < nearest.z else { return }
        if offset < 0 { search(p, excluding: index, middle + 1, end, &nearest) } else { search(p, excluding: index, start, middle, &nearest) }
    }
}
