import Foundation
import Metal
import Testing

@testable import GossamerCore

@Suite struct SafeTensorsTests
{
    private static let shape = [2, 3]
    private static let values: [Float] = [1, -2, 0.5, 4, 0.25, -8]

    /// A file with one array. It starts where files that go to GPU memory in one piece have theirs.
    private static func file(type: String, bytes: Data, offsets: [Int]) throws -> URL
    {
        var index = #"{"weight":{"dtype":"\#(type)","shape":[2,3],"data_offsets":[\#(offsets[0]),\#(offsets[1])]}}"#
        index += String(repeating: " ", count: 256 - 8 - index.utf8.count)
        var data = withUnsafeBytes(of: UInt64(index.utf8.count).littleEndian) { Data($0) }
        data += Data(index.utf8) + bytes
        let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).safetensors")
        try data.write(to: url)
        return url
    }

    private static func bytes(half: Bool) -> Data
    {
        half
            ? values.map { Float16($0).bitPattern }.withUnsafeBytes { Data($0) }
            : values.withUnsafeBytes { Data($0) }
    }

    /// Reads the array as the network does, from GPU memory if `inOnePiece`
    private static func read(_ url: URL, inOnePiece: Bool) throws -> [Float]
    {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let file = try SafeTensors(contentsOf: url)
        if inOnePiece
        {
            try file.startLoading(device: device)
            try file.waitUntilLoaded()
        }
        let place = try file.place("weight", shape: shape, half: true, device: device)
        let start = (place.buffer.contents() + place.offset).assumingMemoryBound(to: UInt16.self)
        return (0..<values.count).map { Float(Float16(bitPattern: start[$0])) }
    }

    @Test(arguments: [true, false], [true, false]) func readsWhatWasWritten(half: Bool, inOnePiece: Bool) throws
    {
        let bytes = Self.bytes(half: half)
        let url = try Self.file(type: half ? "F16" : "F32", bytes: bytes, offsets: [0, bytes.count])
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try Self.read(url, inOnePiece: inOnePiece) == Self.values)
        #expect(try SafeTensors(contentsOf: url).floats("weight", shape: Self.shape) == Self.values)
    }

    /// The shape says six numbers, but the file has room for five, or for seven.
    @Test(arguments: [true, false], [true, false]) func refusesArraysOfTheWrongLength(half: Bool, inOnePiece: Bool) throws
    {
        let size = half ? 2 : 4
        for count in [5, 7]
        {
            let bytes = Self.bytes(half: half) + Data(count: size)
            let url = try Self.file(type: half ? "F16" : "F32", bytes: bytes, offsets: [0, count * size])
            defer { try? FileManager.default.removeItem(at: url) }
            #expect(throws: GossamerError.self) { try Self.read(url, inOnePiece: inOnePiece) }
            #expect(throws: GossamerError.self) { try SafeTensors(contentsOf: url).floats("weight", shape: Self.shape) }
        }
    }

    @Test(arguments: [[0, 13], [0, Int.max], [-2, 10], [12, 0], [Int.max - 1, Int.max]])
    func refusesArraysOutsideTheFile(offsets: [Int]) throws
    {
        let url = try Self.file(type: "F16", bytes: Self.bytes(half: true), offsets: offsets)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: GossamerError.self) { try SafeTensors(contentsOf: url) }
    }

    @Test func refusesOtherFiles() throws
    {
        for bytes in [Data(), Data([1, 2, 3]), Data(repeating: 255, count: 64), Data(count: 64)]
        {
            let url = FileManager.default.temporaryDirectory.appending(path: "gossamer-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try bytes.write(to: url)
            #expect(throws: (any Error).self) { try SafeTensors(contentsOf: url) }
        }
    }
}
