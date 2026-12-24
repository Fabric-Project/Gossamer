import Foundation
import Metal

/// Device, pipelines and reusable scratch buffers shared by the compute passes.
final class GPU {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private var libraries: [String: MTLLibrary] = [:]
    private var scratch: [String: MTLBuffer] = [:]
    private(set) var timings: [(stage: String, seconds: Double)] = []

    init(device: MTLDevice) throws {
        guard device.supportsFamily(.apple7) else {
            throw KataError.unsupportedDevice("\(device.name) must be Apple silicon (Apple7 or newer)")
        }
        guard let queue = device.makeCommandQueue() else { throw KataError.gpu("no command queue") }
        self.device = device
        self.queue = queue
    }

    func pipeline(_ name: String, in file: String, constants: MTLFunctionConstantValues? = nil) throws -> MTLComputePipelineState {
        let library = try libraries[file] ?? makeLibrary(file)
        libraries[file] = library
        let function = try library.makeFunction(name: name, constantValues: constants ?? MTLFunctionConstantValues())
        let pipeline = try device.makeComputePipelineState(function: function)
        guard pipeline.threadExecutionWidth == 32 else {
            throw KataError.unsupportedDevice("\(name) needs 32-wide SIMD groups, got \(pipeline.threadExecutionWidth)")
        }
        return pipeline
    }

    private func makeLibrary(_ file: String) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: file, withExtension: "metal", subdirectory: "Shaders") else {
            throw KataError.gpu("missing shader \(file).metal")
        }
        return try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
    }

    /// A shared-memory buffer of at least `length` bytes. A name's contents last until it is requested larger.
    func buffer(_ name: String, length: Int) throws -> MTLBuffer {
        if let existing = scratch[name], existing.length >= length { return existing }
        guard let new = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw KataError.gpu("cannot allocate \(length) bytes for \(name)")
        }
        new.label = name
        scratch[name] = new
        return new
    }

    func upload<T>(_ values: [T], as name: String) throws -> MTLBuffer {
        let length = values.count * MemoryLayout<T>.stride
        let target = try buffer(name, length: length)
        values.withUnsafeBytes { if length > 0 { target.contents().copyMemory(from: $0.baseAddress!, byteCount: length) } }
        return target
    }

    func resetTimings() { timings = [] }

    /// Encodes one stage, waits for it, and records its GPU time.
    func run(_ stage: String, _ encode: (MTLCommandBuffer) throws -> Void) throws {
        guard let commands = queue.makeCommandBuffer() else { throw KataError.gpu("no command buffer") }
        commands.label = stage
        try encode(commands)
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error { throw KataError.gpu("\(stage): \(error.localizedDescription)") }
        timings.append((stage, commands.gpuEndTime - commands.gpuStartTime))
    }
}

extension MTLBuffer {
    func array<T>(of type: T.Type, count: Int) -> [T] {
        Array(UnsafeBufferPointer(start: contents().bindMemory(to: T.self, capacity: count), count: count))
    }
}

extension MTLCommandBuffer {
    /// Dispatches in the closure run one after another.
    func compute(_ body: (MTLComputeCommandEncoder) throws -> Void) throws {
        guard let encoder = makeComputeCommandEncoder() else { throw KataError.gpu("no compute encoder") }
        defer { encoder.endEncoding() }
        try body(encoder)
    }

    func clear(_ buffer: MTLBuffer, length: Int) throws {
        guard length > 0 else { return }
        guard let encoder = makeBlitCommandEncoder() else { throw KataError.gpu("no blit encoder") }
        encoder.fill(buffer: buffer, range: 0..<length, value: 0)
        encoder.endEncoding()
    }
}

extension MTLComputeCommandEncoder {
    func set(_ pipeline: MTLComputePipelineState, _ buffers: [Int: MTLBuffer]) {
        setComputePipelineState(pipeline)
        for (index, buffer) in buffers { setBuffer(buffer, offset: 0, index: index) }
    }

    func setValue(_ value: Int, index: Int) {
        var value = UInt32(value)
        setBytes(&value, length: 4, index: index)
    }

    func dispatch(groups: Int, threads: Int) {
        guard groups > 0 else { return }
        dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func dispatch(threads: Int) {
        guard threads > 0 else { return }
        dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}
