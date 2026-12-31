import Foundation
import Metal

extension FixedCameraRefiner
{
    /// What the descriptors hold in the few directions that tell most, and the length of the rest
    ///
    /// Two descriptors are at most as similar as their short ones, plus the product of the lengths of their rests. So most pairs that can't match are
    /// ruled out by a fraction of the numbers, without missing any that can.
    struct ShortDescriptors
    {
        /// How many directions, a multiple of 8. Any number gives the same matches.
        private static let length = 32

        /// `length` 16-bit floats per feature
        let values: MTLBuffer
        /// One float per feature
        let rests: MTLBuffer

        /// Bytes per feature
        var stride: Int { Self.length * 2 }

        /// For the functions in Matching.metal that read them
        var constants: MTLFunctionConstantValues
        {
            let constants = MTLFunctionConstantValues()
            withUnsafeBytes(of: UInt32(Self.length)) { constants.setConstantValue($0.baseAddress!, type: .uint, index: 0) }
            return constants
        }

        init(of descriptors: MTLBuffer, _ features: [Features], gpu: GPU) throws
        {
            let count = features.reduce(0) { $0 + $1.count }
            guard let values = gpu.device.makeBuffer(length: max(count, 1) * Self.length * 2, options: .storageModeShared),
                let rests = gpu.device.makeBuffer(length: max(count, 1) * 4, options: .storageModeShared)
            else
            {
                throw GossamerError.gpu("not enough memory for the features")
            }
            self.values = values
            self.rests = rests
            let directions = try gpu.upload(DescriptorBasis(features, count: Self.length).directions, as: "lines.directions")
            let pipeline = try gpu.pipeline("shortenAlongLines", in: "Matching", constants: constants)
            try gpu.run("shorten") {
                try $0.compute { encoder in
                    encoder.set(pipeline, [0: descriptors, 1: directions, 2: values, 3: rests])
                    encoder.dispatch(threads: count)
                }
            }
        }
    }
}
