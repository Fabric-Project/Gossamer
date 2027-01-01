import Accelerate
import GossamerLAPACK

/// The directions in which the descriptors of a set of photos differ most (principal components). Real descriptors are much alike in most
/// of their 128 dimensions, so that a few directions tell nearly all about how similar two of them are.
struct DescriptorBasis
{
    /// The share of the descriptors' squared length that the directions must hold. They only have to find the few that may be most similar,
    /// which are then compared exactly. For photos this takes about 32.
    private static let wantedShare = 0.94
    /// Directions come in groups of 8, for the GPU compares descriptors in matrices of 8 x 8.
    private static let groupSize = 8
    private static let mostSamples = 16384

    /// How many directions there are
    let count: Int
    /// Each has 128 values, one direction after another.
    let directions: [Float]

    /// Has as many directions as it takes to hold nearly everything, or `wanted`, a multiple of 8.
    init(_ features: [Features], count wanted: Int? = nil)
    {
        let size = Features.descriptorSize
        var vectors = Self.products(of: Self.samples(features))
        var shares = [Double](repeating: 0, count: size)
        guard gossamerEigenvectors(&vectors, &shares, Int32(size)) else
        {
            count = size
            directions = (0..<size * size).map { $0 % (size + 1) == 0 ? 1 : 0 }
            return
        }

        // The most important ones come last.
        let count = wanted ?? Self.directionCount(shares.reversed())
        self.count = count
        directions = (0..<count).flatMap { direction in
            vectors[(size - 1 - direction) * size..<(size - direction) * size].map { Float($0) }
        }
    }

    private static func directionCount(_ shares: [Double]) -> Int
    {
        let wanted = wantedShare * shares.reduce(0, +)
        var sum = 0.0
        for (index, share) in shares.enumerated()
        {
            sum += share
            if sum >= wanted
            {
                return (index / groupSize + 1) * groupSize
            }
        }
        return shares.count
    }

    /// Descriptors from all photos, one after another
    private static func samples(_ features: [Features]) -> [Double]
    {
        let size = Features.descriptorSize
        let total = features.reduce(0) { $0 + $1.count }
        let step = max(total / mostSamples, 1)
        var samples: [Double] = []
        samples.reserveCapacity((total / step + features.count) * size)
        for photo in features
        {
            for feature in stride(from: 0, to: photo.count, by: step)
            {
                samples += photo.descriptors[feature * size..<(feature + 1) * size].lazy.map { Double($0) / 512 }
            }
        }
        return samples
    }

    /// The samples' transpose times the samples
    private static func products(of samples: [Double]) -> [Double]
    {
        let size = Features.descriptorSize
        let count = vDSP_Length(samples.count / size)
        var transposed = [Double](repeating: 0, count: samples.count)
        var products = [Double](repeating: 0, count: size * size)
        guard count > 0 else
        {
            return products
        }
        vDSP_mtransD(samples, 1, &transposed, 1, vDSP_Length(size), count)
        vDSP_mmulD(transposed, 1, samples, 1, &products, 1, vDSP_Length(size), vDSP_Length(size), count)
        return products
    }
}
