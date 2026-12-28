import Foundation

/// Reads little-endian files, and fails instead of running past the end.
struct BinaryReader
{
    private let data: Data
    private let path: String
    private var offset = 0

    init(_ url: URL) throws
    {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        path = url.path
    }

    mutating func skip(_ byteCount: Int) throws
    {
        guard byteCount >= 0, byteCount <= data.count - offset else
        {
            throw GossamerError.scene("\(path) is truncated")
        }
        offset += byteCount
    }

    mutating func read<Value: BitwiseCopyable>(_ type: Value.Type) throws -> Value
    {
        let start = offset
        try skip(MemoryLayout<Value>.size)
        return data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: start, as: Value.self) }
    }

    /// Up to the next zero
    mutating func readString() throws -> String
    {
        var bytes: [UInt8] = []
        while case let byte = try read(UInt8.self), byte != 0
        {
            bytes.append(byte)
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}
