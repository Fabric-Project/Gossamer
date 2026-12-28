import Foundation
import Metal

/// Matches features that are each other's most similar one, and clearly more similar than the runner-up.
///
/// Shortened descriptors find the few that may be most similar, and the whole ones decide.
final class FeatureMatcher
{
    private static let pairsPerBatch = 32
    /// For 32 x 33 similarities
    private static let tileMemory = 32 * 33 * 4

    private let gpu: GPU
    private let matchTiles: MTLComputePipelineState
    private let joinTiles: MTLComputePipelineState
    private let descriptors: FeatureDescriptorBuffer

    init(gpu: GPU, features: [Features]) throws
    {
        self.gpu = gpu
        descriptors = try FeatureDescriptorBuffer(features, gpu: gpu)
        let constants = MTLFunctionConstantValues()
        var shortLength = UInt32(descriptors.shortLength)
        constants.setConstantValue(&shortLength, type: .uint, index: 0)
        matchTiles = try gpu.pipeline("matchTiles", in: "Matching", constants: constants)
        joinTiles = try gpu.pipeline("joinTiles", in: "Matching")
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
        try gpu.run("match") {
            try $0.compute { encoder in
                for pair in pairs where !pair.isEmpty
                {
                    encodeComparison(of: pair, buffers, encoder)
                }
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

    /// Finds what each feature of either photo is most similar to in the other.
    private func encodeComparison(of pair: FeaturePair, _ buffers: FeatureMatchingBuffers, _ encoder: MTLComputeCommandEncoder)
    {
        encoder.set(
            matchTiles, [0: descriptors.short, 1: descriptors.short, 3: buffers.partials],
            offsets: [0: descriptors.shortOffset(ofPhoto: pair.firstPhoto), 1: descriptors.shortOffset(ofPhoto: pair.secondPhoto)])
        encoder.setConstant(pair.size, index: 2)
        encoder.setThreadgroupMemoryLength(Self.tileMemory, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: pair.tilesAcross, height: pair.tilesDown, depth: 1),
            threadsPerThreadgroup: MTLSize(width: FeatureDescriptorBuffer.featuresPerTile, height: 1, depth: 1))

        encoder.set(
            joinTiles, [0: descriptors.exact, 1: descriptors.exact, 3: buffers.partials, 4: buffers.records],
            offsets: [
                0: descriptors.exactOffset(ofPhoto: pair.firstPhoto), 1: descriptors.exactOffset(ofPhoto: pair.secondPhoto),
                4: pair.recordOffset
            ])
        encoder.dispatch(threads: pair.recordCount)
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
        return (0..<pair.firstCount).compactMap { mutualMatch(ofFeature: $0, forward: forward[$0], backward: backward) }
    }

    /// `backward` tells what each feature of the second photo is most similar to in the first.
    private static func mutualMatch(ofFeature feature: Int, forward: SimilarityRecord, backward: UnsafePointer<SimilarityRecord>) -> Match?
    {
        let other = backward[Int(forward.index)]
        guard Int(other.index) == feature, let angle = forward.matchingAngle, other.matchingAngle != nil
        else
        {
            return nil
        }
        return Match(a: feature, b: Int(forward.index), angle: angle)
    }
}
