import Accelerate
import Foundation
import Metal

/// Read access to a .safetensors file, which is a JSON index followed by raw little-endian arrays.
///
/// Files whose arrays are all 16-bit, as `pack` writes them, go from disk to GPU memory in one piece.
final class SafeTensors {
    private struct Entry { var type: String; var shape: [Int]; var range: Range<Int> }

    private let data: Data
    private let entries: [String: Entry]
    private let url: URL
    private var loading: MTLIOCommandBuffer?
    private var loaded: MTLBuffer?
    private static let alignment = 256

    init(contentsOf url: URL) throws {
        self.url = url
        data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count > 8 else { throw GossamerError.model("\(url.path) is not a safetensors file") }
        let length = data.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        guard length < UInt64(data.count - 8),
              let index = try? JSONSerialization.jsonObject(with: data[8..<8 + Int(length)]) as? [String: Any]
        else { throw GossamerError.model("\(url.path) is not a safetensors file") }
        let start = 8 + Int(length)
        var entries: [String: Entry] = [:]
        for (name, value) in index where name != "__metadata__" {
            guard let value = value as? [String: Any], let type = value["dtype"] as? String, let shape = value["shape"] as? [Int],
                  let offsets = value["data_offsets"] as? [Int], offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1],
                  start + offsets[1] <= data.count
            else { throw GossamerError.model("\(url.path): \(name) is damaged or the file is incomplete") }
            entries[name] = Entry(type: type, shape: shape, range: start + offsets[0]..<start + offsets[1])
        }
        self.entries = entries
    }

    var names: [String] { entries.keys.sorted() }

    func floats(_ name: String, shape: [Int]) throws -> [Float] {
        try withFloats(name, shape: shape) { Array($0) }
    }

    /// Reads a file of 16-bit arrays into GPU memory in the background. Does nothing for others.
    func startLoading(device: MTLDevice) throws {
        guard loading == nil, entries.values.allSatisfy({ $0.type == "F16" && $0.range.lowerBound % Self.alignment == 0 }) else { return }
        let options = MTLIOCommandQueueDescriptor()
        options.priority = .high
        guard let buffer = device.makeBuffer(length: data.count, options: .storageModeShared) else { throw GossamerError.gpu("not enough memory for the model") }
        let queue = try device.makeIOCommandQueue(descriptor: options), file = try device.makeIOFileHandle(url: url), commands = queue.makeCommandBuffer()
        let piece = 64 << 20
        for start in stride(from: 0, to: data.count, by: piece) {
            commands.load(buffer, offset: start, size: min(piece, data.count - start), sourceHandle: file, sourceHandleOffset: start)
        }
        commands.commit()
        (loading, loaded) = (commands, buffer)
    }

    func waitUntilLoaded() throws {
        guard let loading else { return }
        loading.waitUntilCompleted()
        guard loading.status == .complete else { throw GossamerError.model("cannot read the model: \(loading.error?.localizedDescription ?? "unknown error")") }
    }

    /// Where an array is in GPU memory, as 16 or 32-bit numbers. `waitUntilLoaded` must have returned.
    func place(_ name: String, shape: [Int], half: Bool, device: MTLDevice) throws -> (buffer: MTLBuffer, offset: Int) {
        if half, let loaded, let entry = entries[name], entry.shape == shape { return (loaded, entry.range.lowerBound) }
        return try withFloats(name, shape: shape) { values in
            guard let buffer = device.makeBuffer(length: values.count * (half ? 2 : 4), options: .storageModeShared) else {
                throw GossamerError.gpu("not enough memory for \(name)")
            }
            if half { try Self.shorten(values, to: buffer.contents()) } else { buffer.contents().copyMemory(from: values.baseAddress!, byteCount: values.count * 4) }
            return (buffer, 0)
        }
    }

    /// Copies the arrays that `keep` accepts to a new file, as 16-bit numbers that start at multiples of 256 bytes.
    static func pack(_ source: URL, to target: URL, keep: (String) -> Bool) throws {
        let file = try SafeTensors(contentsOf: source), names = file.names.filter(keep)
        guard !names.isEmpty else { throw GossamerError.model("\(source.lastPathComponent) is not VGGT-1B") }
        var index: [String: Any] = [:], end = 0
        for name in names {
            let shape = file.entries[name]!.shape, length = shape.reduce(1, *) * 2
            index[name] = ["dtype": "F16", "shape": shape, "data_offsets": [end, end + length]]
            end = (end + length + alignment - 1) / alignment * alignment
        }
        var header = try JSONSerialization.data(withJSONObject: index, options: .sortedKeys)
        header.append(contentsOf: [UInt8](repeating: 32, count: alignment - (header.count + 8) % alignment)) // Spaces are allowed
        FileManager.default.createFile(atPath: target.path, contents: nil)
        let output = try FileHandle(forWritingTo: target)
        try output.write(contentsOf: withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header)
        for name in names {
            try autoreleasepool {
                let shape = file.entries[name]!.shape, count = shape.reduce(1, *)
                var bytes = Data(count: (count * 2 + alignment - 1) / alignment * alignment)
                try bytes.withUnsafeMutableBytes { target in try file.withFloats(name, shape: shape) { try shorten($0, to: target.baseAddress!) } }
                try output.write(contentsOf: bytes)
            }
        }
        try output.close()
    }

    private static func shorten(_ values: UnsafeBufferPointer<Float>, to target: UnsafeMutableRawPointer) throws {
        var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: values.baseAddress!), height: 1, width: vImagePixelCount(values.count), rowBytes: values.count * 4)
        var to = vImage_Buffer(data: target, height: 1, width: vImagePixelCount(values.count), rowBytes: values.count * 2)
        guard vImageConvert_PlanarFtoPlanar16F(&from, &to, 0) == kvImageNoError else { throw GossamerError.model("cannot shorten the weights") }
    }

    private func withFloats<T>(_ name: String, shape: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> T) throws -> T {
        guard let entry = entries[name] else { throw GossamerError.model("the weights have no \(name)") }
        let count = shape.reduce(1, *)
        let isHalf = entry.type == "F16"
        guard isHalf || entry.type == "F32", entry.shape == shape, entry.range.count == count * (isHalf ? 2 : 4) else {
            throw GossamerError.model("\(name) is \(entry.type) \(entry.shape), expected numbers of shape \(shape)")
        }
        return try data.withUnsafeBytes { bytes in
            let start = bytes.baseAddress! + entry.range.lowerBound
            if isHalf {
                let wide = [Float](unsafeUninitializedCapacity: count) { target, used in
                    var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: start), height: 1, width: vImagePixelCount(count), rowBytes: count * 2)
                    var to = vImage_Buffer(data: target.baseAddress!, height: 1, width: vImagePixelCount(count), rowBytes: count * 4)
                    let error = vImageConvert_Planar16FtoPlanarF(&from, &to, 0)
                    precondition(error == kvImageNoError)
                    used = count
                }
                return try wide.withUnsafeBufferPointer(body)
            }
            if Int(bitPattern: start) % 4 == 0 {
                return try body(UnsafeBufferPointer(start: start.assumingMemoryBound(to: Float.self), count: count))
            }
            let copy = [Float](unsafeUninitializedCapacity: count) { memcpy($0.baseAddress!, start, count * 4); $1 = count }
            return try copy.withUnsafeBufferPointer(body)
        }
    }
}
