import Foundation
import Metal
import MetalPerformanceShaders

/// Matches features that are each other's most similar one, and clearly more similar than the runner-up.
final class FeatureMatcher {
    struct Match: Sendable {
        /// Feature indices in the two photos.
        var a, b: Int
        /// Angle between the descriptors in radians.
        var angle: Float
    }

    private struct Record { var index: UInt32; var best, second: Float }
    private static let pairsAtOnce = 32, largestAngle: Float = 0.8, ratio: Float = 0.85

    /// Tables of similarities hold at most so many rows. Larger ones take more memory, and more time from about 16,000 rows.
    private static let rowsAtOnce = 4096

    private let gpu: GPU
    private let bestInRow, sizeList, bestInColumn: MTLComputePipelineState
    /// 128 16-bit floats per feature, of unit length. They hold the descriptors' bytes exactly.
    private let descriptors: MTLBuffer
    private static let rowBytes = Features.descriptorSize * 2
    private let counts, offsets: [Int]

    init(gpu: GPU, features: [Features]) throws {
        self.gpu = gpu
        bestInRow = try gpu.pipeline("bestInRow", in: "Matching")
        sizeList = try gpu.pipeline("sizeList", in: "Matching")
        bestInColumn = try gpu.pipeline("bestInColumn", in: "Matching")
        counts = features.map(\.count)
        var sum = 0, offsets: [Int] = []
        for count in counts { offsets.append(sum); sum += count }
        self.offsets = offsets
        guard let buffer = gpu.device.makeBuffer(length: max(sum, 1) * Self.rowBytes, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for the features")
        }
        for (feature, offset) in zip(features, offsets) where feature.count > 0 {
            let target = (buffer.contents() + offset * Self.rowBytes).assumingMemoryBound(to: UInt16.self)
            for (i, value) in feature.descriptors.enumerated() { target[i] = Self.halves[Int(value)] }
        }
        descriptors = buffer
    }

    /// Each byte divided by 512, as the bits of a 16-bit float. Swift has no `Float16` on Intel Macs, which Xcode compiles
    /// packages for as well when it builds for any Mac.
    static let halves: [UInt16] = (0..<256).map { byte in
        guard byte > 0 else { return 0 }
        let power = byte.bitWidth - 1 - byte.leadingZeroBitCount
        return UInt16((power - 9 + 15) << 10 | (byte << (10 - power)) & 0x3ff)
    }

    func match(_ pairs: [(Int, Int)], progress: (Double) throws -> Void = { _ in }) throws -> [[Match]] {
        var results: [[Match]] = []
        for start in stride(from: 0, to: pairs.count, by: Self.pairsAtOnce) {
            try progress(Double(start) / Double(pairs.count))
            let batch = Array(pairs[start..<min(start + Self.pairsAtOnce, pairs.count)])
            var total = 0
            let places = batch.map { pair in defer { total += 2 * counts[pair.0] }; return total }
            let output = try gpu.buffer("matches", length: total * MemoryLayout<Record>.stride)
            let table = try gpu.buffer("similarities", length: batch.map { min(counts[$0.0], Self.rowsAtOnce) * counts[$0.1] }.max()! * 2)
            let list = try gpu.buffer("rowList", length: batch.map { counts[$0.0] }.max()! * 4), listed = try gpu.buffer("rowCount", length: 4)
            let groups = try gpu.buffer("rowGroups", length: 12)
            try gpu.run("match") { commands in
                for (pair, place) in zip(batch, places) {
                    let (n, m) = (counts[pair.0], counts[pair.1])
                    guard n > 0, m > 0 else { continue }
                    try commands.clear(listed, length: 4)
                    var size = SIMD2(UInt32(n), UInt32(m))
                    // A little generous, because `angle` decides.
                    var limits = SIMD2(Self.largestAngle, Self.ratio) * 1.001
                    let rows = place * MemoryLayout<Record>.stride, columns = rows + n * MemoryLayout<Record>.stride
                    for firstRow in stride(from: 0, to: n, by: Self.rowsAtOnce) {
                        let rowCount = min(Self.rowsAtOnce, n - firstRow)
                        compare(pair, rows: firstRow..<firstRow + rowCount, into: table, commands)
                        try commands.compute { encoder in
                            var first = UInt32(firstRow)
                            encoder.set(bestInRow, [0: table, 2: output, 5: list, 6: listed], offsets: [2: rows])
                            encoder.setBytes(&size, length: MemoryLayout.stride(ofValue: size), index: 1)
                            encoder.setBytes(&limits, length: MemoryLayout.stride(ofValue: limits), index: 4)
                            encoder.setBytes(&first, length: MemoryLayout.stride(ofValue: first), index: 8)
                            encoder.dispatch(threads: rowCount)
                        }
                    }
                    try commands.compute { encoder in
                        encoder.set(sizeList, [6: listed, 7: groups])
                        encoder.dispatch(threads: 1)
                        encoder.setBytes(&size, length: MemoryLayout.stride(ofValue: size), index: 1)
                        encoder.set(bestInColumn, [0: descriptors, 2: output, 3: output, 4: descriptors, 5: list],
                                    offsets: [0: offsets[pair.0] * Self.rowBytes, 2: rows, 3: columns, 4: offsets[pair.1] * Self.rowBytes])
                        encoder.dispatchThreadgroups(indirectBuffer: groups, indirectBufferOffset: 0, threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }
                }
            }
            nonisolated(unsafe) let records = output.contents().assumingMemoryBound(to: Record.self)
            results += try concurrentMap(batch.count) { [counts] i in
                guard counts[batch[i].0] > 0, counts[batch[i].1] > 0 else { return [] } // Never written, so what is there is old
                let there = records + places[i], back = there + counts[batch[i].0]
                return (0..<counts[batch[i].0]).compactMap { a in
                    guard let angle = Self.angle(there[a]) else { return nil } // If so, `back` was written
                    let b = Int(there[a].index)
                    return Int(back[a].index) == a && Self.angle(back[a]) != nil ? Match(a: a, b: b, angle: angle) : nil
                }
            }
        }
        return results
    }

    /// Fills `table` with the similarities of some features of the first photo, its rows, to all of the second, its columns.
    private func compare(_ pair: (Int, Int), rows: Range<Int>, into table: MTLBuffer, _ commands: MTLCommandBuffer) {
        let columnCount = counts[pair.1]
        let product = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: true, resultRows: rows.count, resultColumns: columnCount,
                                              interiorColumns: Features.descriptorSize, alpha: 1, beta: 0)
        product.leftMatrixOrigin = MTLOrigin(x: rows.lowerBound, y: 0, z: 0)
        let layout = MPSMatrixDescriptor(rows: rows.count, columns: columnCount, rowBytes: columnCount * 2, dataType: .float16)
        product.encode(commandBuffer: commands, leftMatrix: matrix(pair.0), rightMatrix: matrix(pair.1), resultMatrix: MPSMatrix(buffer: table, descriptor: layout))
    }

    private func matrix(_ photo: Int) -> MPSMatrix {
        MPSMatrix(buffer: descriptors, offset: offsets[photo] * Self.rowBytes,
                  descriptor: MPSMatrixDescriptor(rows: counts[photo], columns: Features.descriptorSize, rowBytes: Self.rowBytes, dataType: .float16))
    }

    private static func angle(_ record: Record) -> Float? {
        guard record.best > 0 else { return nil }
        let best = acos(min(record.best, 1)), second = acos(min(max(record.second, -1), 1))
        return best < largestAngle && best < ratio * second ? best : nil
    }
}
