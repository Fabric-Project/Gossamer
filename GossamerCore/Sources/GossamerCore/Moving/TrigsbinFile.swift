import Foundation

/// Tensors one after another, then a JSON text that tells where each is
struct TrigsbinFile
{
    private static let headerLength = 64
    private var payload = Data()

    /// Returns what the JSON text says about it.
    mutating func add(_ values: [Float], _ shape: [Int]) -> [String: Any]
    {
        add(values, "float32", shape)
    }

    mutating func addHalves(_ values: [Float], _ shape: [Int]) -> [String: Any]
    {
        add(values.map { Float16($0) }, "float16", shape)
    }

    private mutating func add<Value>(_ values: [Value], _ type: String, _ shape: [Int]) -> [String: Any]
    {
        let start = payload.count
        values.withUnsafeBytes { payload.append(contentsOf: $0) }
        return ["byteOffset": start, "byteLength": payload.count - start, "dtype": type, "shape": shape]
    }

    func write(_ manifest: [String: Any], to url: URL) throws
    {
        let json = try JSONSerialization.data(withJSONObject: manifest)
        let version: UInt32 = 1
        let lengths = [Self.headerLength + payload.count, json.count, Self.headerLength].map { UInt64($0) }
        var header = Data("TRIGSBIN".utf8)
        [version, UInt32(Self.headerLength)].withUnsafeBytes { header.append(contentsOf: $0) }
        lengths.withUnsafeBytes { header.append(contentsOf: $0) }
        header.append(Data(count: Self.headerLength - header.count))
        try (header + payload + json).write(to: url, options: .atomic)
    }
}
