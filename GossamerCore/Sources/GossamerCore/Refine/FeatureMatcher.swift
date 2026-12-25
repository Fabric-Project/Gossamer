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
    private static let pairsAtOnce = 32, largestAngle: Float = 0.7, ratio: Float = 0.8

    private let gpu: GPU
    private let pipeline: MTLComputePipelineState
    /// 128 16-bit floats per feature, of unit length. They hold the descriptors' bytes exactly.
    private let descriptors: MTLBuffer
    private static let rowBytes = Features.descriptorSize * 2
    private let counts, offsets: [Int]

    init(gpu: GPU, features: [Features]) throws {
        self.gpu = gpu
        pipeline = try gpu.pipeline("bestMatches", in: "Matching")
        counts = features.map(\.count)
        var sum = 0, offsets: [Int] = []
        for count in counts { offsets.append(sum); sum += count }
        self.offsets = offsets
        guard let buffer = gpu.device.makeBuffer(length: max(sum, 1) * Self.rowBytes, options: .storageModeShared) else {
            throw GossamerError.gpu("not enough memory for the features")
        }
        for (feature, offset) in zip(features, offsets) where feature.count > 0 {
            let target = (buffer.contents() + offset * Self.rowBytes).assumingMemoryBound(to: Float16.self)
            for (i, value) in feature.descriptors.enumerated() { target[i] = Float16(value) / 512 }
        }
        descriptors = buffer
    }

    func match(_ pairs: [(Int, Int)], progress: (Double) throws -> Void = { _ in }) throws -> [[Match]] {
        var results: [[Match]] = []
        for start in stride(from: 0, to: pairs.count, by: Self.pairsAtOnce) {
            try progress(Double(start) / Double(pairs.count))
            let batch = Array(pairs[start..<min(start + Self.pairsAtOnce, pairs.count)])
            var total = 0
            let places = batch.map { pair in defer { total += counts[pair.0] + counts[pair.1] }; return total }
            let output = try gpu.buffer("matches", length: total * MemoryLayout<Record>.stride)
            let table = try gpu.buffer("similarities", length: batch.map { counts[$0.0] * counts[$0.1] }.max()! * 2)
            try gpu.run("match") { commands in
                for (pair, place) in zip(batch, places) {
                    let (n, m) = (counts[pair.0], counts[pair.1])
                    guard n > 0, m > 0 else { continue }
                    // One product serves both directions: rows are the features of the first photo, columns of the second.
                    let product = MPSMatrixMultiplication(device: gpu.device, transposeLeft: false, transposeRight: true, resultRows: n, resultColumns: m,
                                                          interiorColumns: Features.descriptorSize, alpha: 1, beta: 0)
                    product.encode(commandBuffer: commands, leftMatrix: matrix(pair.0), rightMatrix: matrix(pair.1),
                                   resultMatrix: MPSMatrix(buffer: table, descriptor: MPSMatrixDescriptor(rows: n, columns: m, rowBytes: m * 2, dataType: .float16)))
                    try commands.compute { encoder in
                        for (threads, count, step, stride, at) in [(n, m, 1, m, place), (m, n, m, 1, place + n)] {
                            encoder.set(pipeline, [0: table, 4: output], offsets: [4: at * MemoryLayout<Record>.stride])
                            encoder.setValue(count, index: 1)
                            encoder.setValue(step, index: 2)
                            encoder.setValue(stride, index: 3)
                            encoder.dispatch(threads: threads)
                        }
                    }
                }
            }
            nonisolated(unsafe) let records = output.contents().assumingMemoryBound(to: Record.self)
            results += try concurrentMap(batch.count) { [counts] i in
                guard counts[batch[i].0] > 0, counts[batch[i].1] > 0 else { return [] } // Never written, so what is there is old
                let there = records + places[i], back = there + counts[batch[i].0]
                return (0..<counts[batch[i].0]).compactMap { a in
                    guard let angle = Self.angle(there[a]) else { return nil }
                    let b = Int(there[a].index)
                    return Int(back[b].index) == a && Self.angle(back[b]) != nil ? Match(a: a, b: b, angle: angle) : nil
                }
            }
        }
        return results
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
