import Foundation
import Metal

/// Device, pipelines and reusable scratch buffers shared by the compute passes.
final class GPU {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private var libraries: [String: MTLLibrary] = [:]
    private var scratch: [String: MTLBuffer] = [:]
    private(set) var timings: [(stage: String, seconds: Double)] = []
    /// While true, stages collect in one command buffer until `commit`, instead of each running on its own.
    var isDeferred = false
    private var open: MTLCommandBuffer?
    private var submitted: [MTLCommandBuffer] = []

    init(device: MTLDevice) throws {
        guard device.supportsFamily(.apple7) else {
            throw GossamerError.unsupportedDevice("\(device.name) must be Apple silicon (Apple7 or newer)")
        }
        guard let queue = device.makeCommandQueue() else { throw GossamerError.gpu("no command queue") }
        self.device = device
        self.queue = queue
    }

    func pipeline(_ name: String, in file: String, constants: MTLFunctionConstantValues? = nil) throws -> MTLComputePipelineState {
        let library = try libraries[file] ?? makeLibrary(file)
        libraries[file] = library
        let function = try library.makeFunction(name: name, constantValues: constants ?? MTLFunctionConstantValues())
        let pipeline = try device.makeComputePipelineState(function: function)
        guard pipeline.threadExecutionWidth == 32 else {
            throw GossamerError.unsupportedDevice("\(name) needs 32-wide SIMD groups, got \(pipeline.threadExecutionWidth)")
        }
        return pipeline
    }

    private func makeLibrary(_ file: String) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: file, withExtension: "metal", subdirectory: "Shaders") else {
            throw GossamerError.gpu("missing shader \(file).metal")
        }
        var source = try String(contentsOf: url, encoding: .utf8)
        if file != "Primitives" {
            let common = url.deletingLastPathComponent().appending(path: "Common.metal")
            source = try String(contentsOf: common, encoding: .utf8) + "\n#line 1\n" + source
        }
        return try device.makeLibrary(source: source, options: nil)
    }

    /// A shared-memory buffer of at least `length` bytes. A name's contents last until it is requested larger.
    func buffer(_ name: String, length: Int) throws -> MTLBuffer {
        if let existing = scratch[name], existing.length >= length { return existing }
        // Training grows some buffers a little at a time, so leave room when replacing one.
        let room = scratch[name] == nil ? length : length + length / 2
        guard let new = device.makeBuffer(length: max(room, 16), options: .storageModeShared) else {
            throw GossamerError.gpu("cannot allocate \(length) bytes for \(name)")
        }
        new.label = name
        scratch[name] = new
        return new
    }

    /// Gives back all reusable buffers. The GPU must be done with them.
    func forget() { scratch = [:] }

    func upload<T>(_ values: [T], as name: String) throws -> MTLBuffer {
        let length = values.count * MemoryLayout<T>.stride
        let target = try buffer(name, length: length)
        // Swift 6.2 miscompiles `copyMemory` here when optimizing: callers then see an error that nobody threw.
        let destination = UnsafeMutableRawBufferPointer(start: target.contents(), count: target.length)
        _ = values.withUnsafeBytes { $0.copyBytes(to: destination) }
        return target
    }

    func resetTimings() { timings = [] }

    /// Encodes one stage. Unless deferred, also waits for it and records its GPU time.
    func run(_ stage: String, _ encode: (MTLCommandBuffer) throws -> Void) throws {
        try Interruption.check()
        if isDeferred {
            let commands = try open ?? makeCommands()
            open = commands
            return try encode(commands)
        }
        let commands = try makeCommands()
        commands.label = stage
        try encode(commands)
        commands.commit()
        try wait(for: commands, stage)
        timings.append((stage, commands.gpuEndTime - commands.gpuStartTime))
    }

    /// Submits deferred stages. After `wait: true`, the CPU can read everything encoded so far.
    func commit(wait: Bool) throws {
        if let open {
            open.commit()
            submitted.append(open)
            self.open = nil
        }
        guard wait else { return }
        defer { submitted = [] }
        for commands in submitted { try self.wait(for: commands, "deferred stages") }
    }

    func makeCommands() throws -> MTLCommandBuffer {
        guard let commands = queue.makeCommandBuffer() else { throw GossamerError.gpu("no command buffer") }
        return commands
    }

    func wait(for commands: MTLCommandBuffer, _ stage: String) throws {
        commands.waitUntilCompleted()
        if let error = commands.error { throw GossamerError.gpu("\(stage): \(error.localizedDescription)") }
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
        guard let encoder = makeComputeCommandEncoder() else { throw GossamerError.gpu("no compute encoder") }
        defer { encoder.endEncoding() }
        try body(encoder)
    }

    func copy(_ source: MTLBuffer, to target: MTLBuffer, at offset: Int = 0, length: Int) throws {
        guard let encoder = makeBlitCommandEncoder() else { throw GossamerError.gpu("no blit encoder") }
        encoder.copy(from: source, sourceOffset: 0, to: target, destinationOffset: offset, size: length)
        encoder.endEncoding()
    }

    func clear(_ buffer: MTLBuffer, offset: Int = 0, length: Int) throws {
        guard length > 0 else { return }
        guard let encoder = makeBlitCommandEncoder() else { throw GossamerError.gpu("no blit encoder") }
        encoder.fill(buffer: buffer, range: offset..<offset + length, value: 0)
        encoder.endEncoding()
    }
}

extension MTLComputeCommandEncoder {
    func set(_ pipeline: MTLComputePipelineState, _ buffers: [Int: MTLBuffer], offsets: [Int: Int] = [:]) {
        setComputePipelineState(pipeline)
        for (index, buffer) in buffers { setBuffer(buffer, offset: offsets[index] ?? 0, index: index) }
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
