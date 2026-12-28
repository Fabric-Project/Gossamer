import Metal
import MetalPerformanceShaders

/// The descriptors of all photos in GPU memory: 128 16-bit floats per feature, of unit length. They hold the descriptors' bytes exactly.
struct FeatureDescriptorBuffer
{
    private static let bytesPerFeature = Features.descriptorSize * 2

    /// Each byte divided by 512, as the bits of a 16-bit float. Swift has no `Float16` on Intel Macs, which Xcode compiles
    /// packages for as well when it builds for any Mac.
    static let halfFloatBits: [UInt16] = (0..<256).map(halfFloatBits(ofByte:))

    let buffer: MTLBuffer
    /// How many features each photo has
    let counts: [Int]
    /// Index of each photo's first feature among all
    private let firstFeatures: [Int]

    init(_ features: [Features], device: MTLDevice) throws
    {
        counts = features.map(\.count)
        var totalCount = 0
        firstFeatures = counts.map { count in
            defer { totalCount += count }
            return totalCount
        }
        guard let buffer = device.makeBuffer(length: max(totalCount, 1) * Self.bytesPerFeature, options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the features")
        }
        self.buffer = buffer

        for photo in features.indices
        {
            write(features[photo].descriptors, ofPhoto: photo)
        }
    }

    func byteOffset(ofPhoto photo: Int) -> Int
    {
        firstFeatures[photo] * Self.bytesPerFeature
    }

    func matrix(ofPhoto photo: Int) -> MPSMatrix
    {
        let layout = MPSMatrixDescriptor(
            rows: counts[photo], columns: Features.descriptorSize,
            rowBytes: Self.bytesPerFeature, dataType: .float16)
        return MPSMatrix(buffer: buffer, offset: byteOffset(ofPhoto: photo), descriptor: layout)
    }

    private func write(_ descriptors: [UInt8], ofPhoto photo: Int)
    {
        let target = (buffer.contents() + byteOffset(ofPhoto: photo)).assumingMemoryBound(to: UInt16.self)
        for (index, byte) in descriptors.enumerated()
        {
            target[index] = Self.halfFloatBits[Int(byte)]
        }
    }

    private static func halfFloatBits(ofByte byte: Int) -> UInt16
    {
        guard byte > 0 else
        {
            return 0
        }
        let highestBit = byte.bitWidth - 1 - byte.leadingZeroBitCount
        let exponent = highestBit - 9 + 15
        let mantissa = (byte << (10 - highestBit)) & 0x3ff
        return UInt16(exponent << 10 | mantissa)
    }
}
