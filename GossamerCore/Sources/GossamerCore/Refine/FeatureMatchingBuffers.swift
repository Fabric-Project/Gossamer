import Metal

/// What the GPU needs to compare a batch of photo pairs. Pairs take turns with everything but `records`.
struct FeatureMatchingBuffers
{
    /// Larger tables of similarities take more memory, and more time from about 16,000 rows.
    static let rowsPerTable = 4096
    static let bytesPerSimilarity = 2

    /// See `FeaturePair` for where each pair has its own.
    let records: MTLBuffer
    let similarities: MTLBuffer
    /// Features of the first photo that may have a match
    let candidates: MTLBuffer
    let candidateCount: MTLBuffer
    /// The size of a dispatch with one group for 32 candidates
    let candidateGroups: MTLBuffer

    /// Rows of the table begin where the GPU reads best.
    static func rowLength(_ columns: Int) -> Int
    {
        (columns + 63) / 64 * 64
    }

    init(gpu: GPU, pairs: [FeaturePair]) throws
    {
        let recordCount = pairs.map(\.recordCount).reduce(0, +)
        let largestTable = pairs.map { min($0.firstCount, Self.rowsPerTable) * Self.rowLength($0.secondCount) }.max() ?? 0
        let mostCandidates = pairs.map(\.firstCount).max() ?? 0

        records = try gpu.buffer("matches", length: recordCount * MemoryLayout<SimilarityRecord>.stride)
        similarities = try gpu.buffer("similarities", length: largestTable * Self.bytesPerSimilarity)
        candidates = try gpu.buffer("rowList", length: mostCandidates * MemoryLayout<UInt32>.stride)
        candidateCount = try gpu.buffer("rowCount", length: MemoryLayout<UInt32>.stride)
        candidateGroups = try gpu.buffer("rowGroups", length: 3 * MemoryLayout<UInt32>.stride)
    }
}
