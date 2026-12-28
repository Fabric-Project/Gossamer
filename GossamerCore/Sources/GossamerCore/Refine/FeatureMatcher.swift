import Foundation
import Metal
import MetalPerformanceShaders

/// Matches features that are each other's most similar one, and clearly more similar than the runner-up.
final class FeatureMatcher
{
    private static let pairsPerBatch = 32
    /// Metal Performance Shaders gives wrong products if several threads encode its first ones at the same time.
    private static let productLock = NSLock()

    private let gpu: GPU
    private let findBestInRow: MTLComputePipelineState
    private let sizeCandidateList: MTLComputePipelineState
    private let findBestInColumn: MTLComputePipelineState
    private let descriptors: FeatureDescriptorBuffer

    init(gpu: GPU, features: [Features]) throws
    {
        self.gpu = gpu
        findBestInRow = try gpu.pipeline("bestInRow", in: "Matching")
        sizeCandidateList = try gpu.pipeline("sizeList", in: "Matching")
        findBestInColumn = try gpu.pipeline("bestInColumn", in: "Matching")
        descriptors = try FeatureDescriptorBuffer(features, device: gpu.device)
    }

    /// The matches of each pair of photos. `progress` may throw to stop.
    func match(_ photoPairs: [(Int, Int)], progress: (Double) throws -> Void = { _ in }) throws -> [[Match]]
    {
        var matches: [[Match]] = []
        for batchStart in stride(from: 0, to: photoPairs.count, by: Self.pairsPerBatch)
        {
            try progress(Double(batchStart) / Double(photoPairs.count))
            let batchEnd = min(batchStart + Self.pairsPerBatch, photoPairs.count)
            matches += try matchBatch(photoPairs[batchStart..<batchEnd])
        }
        return matches
    }

    private func matchBatch(_ photoPairs: ArraySlice<(Int, Int)>) throws -> [[Match]]
    {
        let pairs = locateRecords(of: photoPairs)
        let buffers = try FeatureMatchingBuffers(gpu: gpu, pairs: pairs)
        try gpu.run("match") { commands in
            for pair in pairs where !pair.isEmpty
            {
                try encodeRows(of: pair, buffers, commands)
                try encodeColumns(of: pair, buffers, commands)
            }
        }
        nonisolated(unsafe) let records = buffers.records.contents().assumingMemoryBound(to: SimilarityRecord.self)
        return try concurrentMap(pairs.count) { Self.mutualMatches(of: pairs[$0], in: records) }
    }

    /// Gives each pair its own place for records, one after another.
    private func locateRecords(of photoPairs: ArraySlice<(Int, Int)>) -> [FeaturePair]
    {
        var recordCount = 0
        return photoPairs.map { first, second in
            let pair = FeaturePair(
                firstPhoto: first, secondPhoto: second, firstCount: descriptors.counts[first],
                secondCount: descriptors.counts[second], firstRecord: recordCount)
            recordCount += pair.recordCount
            return pair
        }
    }

    // MARK: On the GPU

    /// For each feature of the first photo, finds the best one of the second, and lists those that may match.
    private func encodeRows(of pair: FeaturePair, _ buffers: FeatureMatchingBuffers, _ commands: MTLCommandBuffer) throws
    {
        try commands.clear(buffers.candidateCount, length: MemoryLayout<UInt32>.stride)
        for firstRow in stride(from: 0, to: pair.firstCount, by: FeatureMatchingBuffers.rowsPerTable)
        {
            let lastRow = min(firstRow + FeatureMatchingBuffers.rowsPerTable, pair.firstCount)
            encodeSimilarities(of: pair, rows: firstRow..<lastRow, into: buffers.similarities, commands)
            try commands.compute { encodeBestInRow($0, of: pair, rows: firstRow..<lastRow, buffers) }
        }
    }

    /// Fills `table` with the similarities of some features of the first photo, its rows, to all of the second, its columns.
    private func encodeSimilarities(of pair: FeaturePair, rows: Range<Int>, into table: MTLBuffer, _ commands: MTLCommandBuffer)
    {
        Self.productLock.lock()
        defer { Self.productLock.unlock() }
        let product = MPSMatrixMultiplication(
            device: gpu.device, transposeLeft: false, transposeRight: true,
            resultRows: rows.count, resultColumns: pair.secondCount,
            interiorColumns: Features.descriptorSize, alpha: 1, beta: 0)
        product.leftMatrixOrigin = MTLOrigin(x: rows.lowerBound, y: 0, z: 0)

        let tableLayout = MPSMatrixDescriptor(
            rows: rows.count, columns: pair.secondCount,
            rowBytes: FeatureMatchingBuffers.rowLength(pair.secondCount) * FeatureMatchingBuffers.bytesPerSimilarity, dataType: .float16)
        product.encode(
            commandBuffer: commands, leftMatrix: descriptors.matrix(ofPhoto: pair.firstPhoto),
            rightMatrix: descriptors.matrix(ofPhoto: pair.secondPhoto),
            resultMatrix: MPSMatrix(buffer: table, descriptor: tableLayout))
    }

    private func encodeBestInRow(
        _ encoder: MTLComputeCommandEncoder, of pair: FeaturePair, rows: Range<Int>, _ buffers: FeatureMatchingBuffers
    )
    {
        // A little generous, because `SimilarityRecord.matchingAngle` decides.
        let limits = SIMD2(SimilarityRecord.largestAngle, SimilarityRecord.largestAngleRatio) * 1.001

        encoder.set(
            findBestInRow, [0: buffers.similarities, 2: buffers.records, 5: buffers.candidates, 6: buffers.candidateCount],
            offsets: [2: pair.forwardRecordOffset])
        encoder.setConstant(pair.size, index: 1)
        encoder.setValue(FeatureMatchingBuffers.rowLength(pair.secondCount), index: 3)
        encoder.setConstant(limits, index: 4)
        encoder.setValue(rows.lowerBound, index: 8)
        encoder.dispatch(threads: rows.count)
    }

    /// For each match that is still possible, finds the best feature of the first photo for the one of the second.
    private func encodeColumns(of pair: FeaturePair, _ buffers: FeatureMatchingBuffers, _ commands: MTLCommandBuffer) throws
    {
        try commands.compute { encoder in
            encoder.set(sizeCandidateList, [6: buffers.candidateCount, 7: buffers.candidateGroups])
            encoder.dispatch(threads: 1)
            encodeBestInColumn(encoder, of: pair, buffers)
        }
    }

    private func encodeBestInColumn(_ encoder: MTLComputeCommandEncoder, of pair: FeaturePair, _ buffers: FeatureMatchingBuffers)
    {
        encoder.set(
            findBestInColumn,
            [
                0: descriptors.buffer, 2: buffers.records, 3: buffers.records, 4: descriptors.buffer, 5: buffers.candidates,
                6: buffers.candidateCount
            ],
            offsets: [
                0: descriptors.byteOffset(ofPhoto: pair.firstPhoto), 2: pair.forwardRecordOffset,
                3: pair.backwardRecordOffset, 4: descriptors.byteOffset(ofPhoto: pair.secondPhoto)
            ])
        encoder.setConstant(pair.size, index: 1)
        encoder.setThreadgroupMemoryLength(32 * 128 * 2, index: 0)
        encoder.setThreadgroupMemoryLength(8 * 32 * 16 * 4, index: 1)
        encoder.setThreadgroupMemoryLength(8 * 32 * MemoryLayout<SimilarityRecord>.stride, index: 2)
        encoder.dispatchThreadgroups(
            indirectBuffer: buffers.candidateGroups, indirectBufferOffset: 0,
            threadsPerThreadgroup: MTLSize(width: 8 * 32, height: 1, depth: 1))
    }

    // MARK: On the CPU

    private static func mutualMatches(of pair: FeaturePair, in records: UnsafePointer<SimilarityRecord>) -> [Match]
    {
        guard !pair.isEmpty
        else // Never written, so what is there is old
        {
            return []
        }
        let forward = records + pair.firstRecord
        let backward = forward + pair.firstCount
        return (0..<pair.firstCount).compactMap { mutualMatch(ofFeature: $0, forward: forward[$0], backward: backward + $0) }
    }

    /// `backward` was only written if `forward` has a matching angle, so it is read last.
    private static func mutualMatch(ofFeature feature: Int, forward: SimilarityRecord, backward: UnsafePointer<SimilarityRecord>) -> Match?
    {
        guard let angle = forward.matchingAngle,
            Int(backward.pointee.index) == feature,
            backward.pointee.matchingAngle != nil
        else
        {
            return nil
        }
        return Match(a: feature, b: Int(forward.index), angle: angle)
    }
}
