import Dispatch
import Foundation
import simd

/// Balanced tree stored as a permutation: the middle of each range splits it.
struct KDTree: Sendable
{
    private var nodes: [Node]

    init(_ points: [SIMD3<Float>])
    {
        nodes = points.enumerated().map { Node(position: $1, index: Int32($0), axis: 0) }
        nodes.withUnsafeMutableBufferPointer { Self.build($0, 0, $0.count) }
    }

    private static func build(_ nodes: UnsafeMutableBufferPointer<Node>, _ start: Int, _ end: Int)
    {
        guard end - start > 1 else
        {
            return
        }
        let axis = longestAxis(nodes, start, end)
        let middle = (start + end) / 2
        partition(nodes, start, end, around: middle, axis)
        nodes[middle].axis = Int32(axis)
        build(nodes, start, middle)
        build(nodes, middle + 1, end)
    }

    private static func longestAxis(_ nodes: UnsafeMutableBufferPointer<Node>, _ start: Int, _ end: Int) -> Int
    {
        var low = SIMD3<Float>(repeating: .infinity)
        var high = -low
        for i in start..<end
        {
            low = simd_min(low, nodes[i].position)
            high = simd_max(high, nodes[i].position)
        }
        let size = high - low
        return size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2
    }

    /// Puts smaller nodes before `middle` and larger ones after it (Quickselect).
    private static func partition(_ nodes: UnsafeMutableBufferPointer<Node>, _ start: Int, _ end: Int, around middle: Int, _ axis: Int)
    {
        var first = start
        var last = end - 1
        while first < last
        {
            let (low, high) = split(nodes, first, last, axis)
            if middle <= high
            {
                last = high
            }
            else if middle >= low
            {
                first = low
            }
            else
            {
                return
            }
        }
    }

    /// Splits a range by the value in its middle. The first part ends at `high`, the second begins at `low`.
    private static func split(_ nodes: UnsafeMutableBufferPointer<Node>, _ first: Int, _ last: Int, _ axis: Int) -> (low: Int, high: Int)
    {
        let pivot = nodes[(first + last) / 2].position[axis]
        var low = first
        var high = last
        while low <= high
        {
            while nodes[low].position[axis] < pivot
            {
                low += 1
            }
            while nodes[high].position[axis] > pivot
            {
                high -= 1
            }
            if low <= high
            {
                nodes.swapAt(low, high)
                low += 1
                high -= 1
            }
        }
        return (low, high)
    }

    /// Puts the squared distances to the three nearest points into `nearest`, closest first. Leaves out point `index`.
    func search(_ point: SIMD3<Float>, excluding index: Int32, _ start: Int, _ end: Int, _ nearest: inout SIMD3<Float>)
    {
        guard start < end else
        {
            return
        }
        let middle = (start + end) / 2
        let node = nodes[middle]
        if node.index != index
        {
            Self.insert(simd_distance_squared(point, node.position), into: &nearest)
        }
        let offset = point[Int(node.axis)] - node.position[Int(node.axis)]
        let (own, other) = offset < 0 ? (start..<middle, middle + 1..<end) : (middle + 1..<end, start..<middle)
        search(point, excluding: index, own.lowerBound, own.upperBound, &nearest)
        if offset * offset < nearest.z
        {
            search(point, excluding: index, other.lowerBound, other.upperBound, &nearest)
        }
    }

    private static func insert(_ distance: Float, into nearest: inout SIMD3<Float>)
    {
        if distance < nearest.x
        {
            nearest = [distance, nearest.x, nearest.y]
        }
        else if distance < nearest.y
        {
            nearest = [nearest.x, distance, nearest.y]
        }
        else if distance < nearest.z
        {
            nearest.z = distance
        }
    }
}
