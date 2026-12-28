import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct DescriptorBasisTests
{
    /// Features of real photos must fit into far fewer directions, which tell how similar two of them are.
    @Test func realDescriptorsBecomeShort() throws
    {
        let gpu = try GPU(device: MTLCreateSystemDefaultDevice()!)
        let photo = try ImageProcessor(gpu: gpu).upload(Photo(contentsOf: RefineTests.folder.appending(path: "images/000008.jpg")))
        let features = try FeatureFinder(gpu: gpu).find([photo], limit: 1000)
        let basis = DescriptorBasis(features)
        #expect(basis.count % 8 == 0 && basis.count <= 64, "\(basis.count)")

        let whole = (0..<200).map { feature in
            features[0].descriptors[feature * 128..<(feature + 1) * 128].map { Float($0) / 512 }
        }
        let short = whole.map { descriptor in
            (0..<basis.count).map { Self.dot(descriptor, Array(basis.directions[$0 * 128..<($0 + 1) * 128])) }
        }
        let errors = (1..<200).map { abs(Self.dot(whole[0], whole[$0]) - Self.dot(short[0], short[$0])) }.sorted()
        #expect(errors[errors.count / 2] < 0.02 && errors.last! < 0.1, "\(errors[errors.count / 2]) \(errors.last!)")
    }

    /// Without anything in common, no direction may be left out.
    @Test func differentDescriptorsStayWhole()
    {
        let descriptors = (0..<128 * 128).map { UInt8($0 % 129 == 0 ? 255 : 0) }
        let features = Features(positions: Array(repeating: .zero, count: 128), descriptors: descriptors)
        #expect(DescriptorBasis([features]).count >= 120)
        #expect(DescriptorBasis([Features()]).directions.count % 128 == 0)
    }

    private static func dot(_ a: [Float], _ b: [Float]) -> Float
    {
        zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
    }
}
