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
    /// See `matchSparingly`.
    var partners: [Set<Int>]

    init(gpu: GPU, features: [Features]) throws
    {
        self.gpu = gpu
        descriptors = try FeatureDescriptorBuffer(features, gpu: gpu)
        partners = Array(repeating: [], count: features.count)
        let constants = MTLFunctionConstantValues()
        var shortLength = UInt32(descriptors.shortLength)
        constants.setConstantValue(&shortLength, type: .uint, index: 0)
        matchTiles = try gpu.pipeline("matchTiles", in: "Matching", constants: constants)
        joinTiles = try gpu.pipeline("joinTiles", in: "Matching")
    }

    /// How many features each photo has
    var counts: [Int] { descriptors.counts }

    /// The matches of each pair of photos, among the first `limit` features of each. `progress` may throw to stop.
    func match(_ photoPairs: [(Int, Int)], limit: Int = .max, progress: (Double) throws -> Void = { _ in }) throws -> [[Match]]
    {
        var matches: [[Match]] = []
        var running: Batch?
        var last: MTLCommandBuffer?
        // Also after an error, nothing may go on. The last batch ends last.
        defer { last?.waitUntilCompleted() }
        for batchStart in stride(from: 0, to: photoPairs.count, by: Self.pairsPerBatch)
        {
            try progress(Double(batchStart) / Double(photoPairs.count))
            let batchEnd = min(batchStart + Self.pairsPerBatch, photoPairs.count)
            // The GPU goes on with this batch while the CPU looks at what it found in the last.
            let next = try submit(photoPairs[batchStart..<batchEnd], limit: limit, slot: batchStart / Self.pairsPerBatch % 2)
            last = next.commands
            matches += try running.map(finish) ?? []
            running = next
        }
        return try matches + (running.map(finish) ?? [])
    }

    /// What the GPU works on
    private struct Batch
    {
        let commands: MTLCommandBuffer
        let pairs: [FeaturePair]
        let records: MTLBuffer
    }

    /// The last batch of the same `slot` must be finished.
    private func submit(_ photoPairs: ArraySlice<(Int, Int)>, limit: Int, slot: Int) throws -> Batch
    {
        try Interruption.check()
        let pairs = locateRecords(of: photoPairs, limit: limit)
        let buffers = try FeatureMatchingBuffers(gpu: gpu, pairs: pairs, slot: slot)
        let commands = try gpu.makeCommands()
        let some = pairs.filter { !$0.isEmpty }
        try commands.compute(.concurrent) { encoder in
            for start in stride(from: 0, to: some.count, by: buffers.places)
            {
                let group = some[start..<min(start + buffers.places, some.count)]
                for (place, pair) in group.enumerated()
                {
                    encodeTiles(of: pair, buffers, encoder, place: place)
                }
                encoder.memoryBarrier(scope: .buffers)
                for (place, pair) in group.enumerated()
                {
                    encodeJoining(of: pair, buffers, encoder, place: place)
                }
                encoder.memoryBarrier(scope: .buffers)
            }
        }
        commands.commit()
        return Batch(commands: commands, pairs: pairs, records: buffers.records)
    }

    private func finish(_ batch: Batch) throws -> [[Match]]
    {
        try gpu.wait(for: batch.commands, "match")
        let pairs = batch.pairs
        nonisolated(unsafe) let records = batch.records.contents().assumingMemoryBound(to: SimilarityRecord.self)
        return try concurrentMap(pairs.count) { Self.mutualMatches(of: pairs[$0], in: records) }
    }

    /// Gives each pair its own place for records, one after another.
    private func locateRecords(of photoPairs: ArraySlice<(Int, Int)>, limit: Int) -> [FeaturePair]
    {
        var recordCount = 0
        return photoPairs.map { first, second in
            let pair = FeaturePair(
                firstPhoto: first, secondPhoto: second, firstCount: min(descriptors.counts[first], limit),
                secondCount: min(descriptors.counts[second], limit), firstRecord: recordCount)
            recordCount += pair.recordCount
            return pair
        }
    }

    /// Finds what each feature of either photo is most similar to in each tile of the other's.
    private func encodeTiles(of pair: FeaturePair, _ buffers: FeatureMatchingBuffers, _ encoder: MTLComputeCommandEncoder, place: Int)
    {
        encoder.set(
            matchTiles, [0: descriptors.short, 1: descriptors.short, 3: buffers.partials],
            offsets: [
                0: descriptors.shortOffset(ofPhoto: pair.firstPhoto), 1: descriptors.shortOffset(ofPhoto: pair.secondPhoto),
                3: buffers.partialOffset(ofPlace: place)
            ])
        encoder.setConstant(pair.size, index: 2)
        encoder.setThreadgroupMemoryLength(Self.tileMemory, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: pair.tilesAcross, height: pair.tilesDown, depth: 1),
            threadsPerThreadgroup: MTLSize(width: FeatureDescriptorBuffer.featuresPerTile, height: 1, depth: 1))
    }

    /// Finds the most similar one in the whole photo.
    private func encodeJoining(of pair: FeaturePair, _ buffers: FeatureMatchingBuffers, _ encoder: MTLComputeCommandEncoder, place: Int)
    {
        encoder.set(
            joinTiles, [0: descriptors.exact, 1: descriptors.exact, 3: buffers.partials, 4: buffers.records],
            offsets: [
                0: descriptors.exactOffset(ofPhoto: pair.firstPhoto), 1: descriptors.exactOffset(ofPhoto: pair.secondPhoto),
                3: buffers.partialOffset(ofPlace: place), 4: pair.recordOffset
            ])
        encoder.setConstant(pair.size, index: 2)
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
