import Foundation
import Metal

/// Device, pipelines and reusable scratch buffers shared by the compute passes.
final class GPU
{
    let device: MTLDevice
    /// While true, stages collect in one command buffer until `commit`, instead of each running on its own.
    var isDeferred = false
    private(set) var timings: [(stage: String, seconds: Double)] = []

    private let queue: MTLCommandQueue
    private var libraries: [String: MTLLibrary] = [:]
    private var scratchBuffers: [String: MTLBuffer] = [:]
    private var deferredCommands: MTLCommandBuffer?
    private var submittedCommands: [MTLCommandBuffer] = []

    private static let simdWidth = 32
    private static let smallestBufferLength = 16

    /// Whether kernels may count on groups of `simdWidth` threads
    private let checksWidth: Bool

    /// Splats need the newer GPUs. `isSimple` work, such as making pictures smaller, runs on those of older iPhones too.
    init(device: MTLDevice, isSimple: Bool = false) throws
    {
        guard isSimple || device.supportsFamily(.apple7) else
        {
            throw GossamerError.unsupportedDevice("\(device.name) must be Apple silicon (Apple7 or newer)")
        }
        checksWidth = !isSimple
        guard let queue = device.makeCommandQueue() else
        {
            throw GossamerError.gpu("no command queue")
        }
        self.device = device
        self.queue = queue
    }

    // MARK: Pipelines

    func pipeline(_ name: String, in file: String, constants: MTLFunctionConstantValues? = nil) throws -> MTLComputePipelineState
    {
        let function = try library(file).makeFunction(name: name, constantValues: constants ?? MTLFunctionConstantValues())
        let pipeline = try device.makeComputePipelineState(function: function)
        guard !checksWidth || pipeline.threadExecutionWidth == Self.simdWidth else
        {
            throw GossamerError.unsupportedDevice("\(name) needs \(Self.simdWidth)-wide SIMD groups, got \(pipeline.threadExecutionWidth)")
        }
        return pipeline
    }

    private func library(_ file: String) throws -> MTLLibrary
    {
        if let library = libraries[file]
        {
            return library
        }
        let library = try device.makeLibrary(source: shaderSource(file), options: nil)
        libraries[file] = library
        return library
    }

    private func shaderSource(_ file: String) throws -> String
    {
        guard let url = Bundle.module.url(forResource: file, withExtension: "metal", subdirectory: "Shaders") else
        {
            throw GossamerError.gpu("missing shader \(file).metal")
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        guard file != "Primitives" else
        {
            return source
        }
        let commonURL = url.deletingLastPathComponent().appending(path: "Common.metal")
        return try String(contentsOf: commonURL, encoding: .utf8) + "\n#line 1\n" + source
    }

    // MARK: Buffers

    /// A shared-memory buffer of at least `length` bytes. A name's contents last until it is requested larger.
    func buffer(_ name: String, length: Int) throws -> MTLBuffer
    {
        let existingBuffer = scratchBuffers[name]
        if let existingBuffer, existingBuffer.length >= length
        {
            return existingBuffer
        }

        // Training grows some buffers a little at a time, so leave room when replacing one.
        let roomyLength = existingBuffer == nil ? length : length + length / 2
        guard let newBuffer = device.makeBuffer(length: max(roomyLength, Self.smallestBufferLength), options: .storageModeShared) else
        {
            throw GossamerError.gpu("cannot allocate \(length) bytes for \(name)")
        }
        newBuffer.label = name
        scratchBuffers[name] = newBuffer
        return newBuffer
    }

    /// Gives back all reusable buffers. The GPU must be done with them.
    func forget()
    {
        scratchBuffers = [:]
    }

    func upload<Element>(_ values: [Element], as name: String) throws -> MTLBuffer
    {
        let target = try buffer(name, length: values.count * MemoryLayout<Element>.stride)
        // Swift 6.2 miscompiles `copyMemory` here when optimizing: callers then see an error that nobody threw.
        let destination = UnsafeMutableRawBufferPointer(start: target.contents(), count: target.length)
        _ = values.withUnsafeBytes { $0.copyBytes(to: destination) }
        return target
    }

    // MARK: Running

    func resetTimings()
    {
        timings = []
    }

    /// Encodes one stage. Unless deferred, also waits for it and records its GPU time.
    func run(_ stage: String, _ encode: (MTLCommandBuffer) throws -> Void) throws
    {
        try Interruption.check()
        if isDeferred
        {
            try encodeDeferred(encode)
        }
        else
        {
            try runNow(stage, encode)
        }
    }

    private func encodeDeferred(_ encode: (MTLCommandBuffer) throws -> Void) throws
    {
        let commands = try deferredCommands ?? makeCommands()
        deferredCommands = commands
        try encode(commands)
    }

    private func runNow(_ stage: String, _ encode: (MTLCommandBuffer) throws -> Void) throws
    {
        let commands = try makeCommands()
        commands.label = stage
        try encode(commands)
        commands.commit()
        try wait(for: commands, stage)
        timings.append((stage, commands.gpuEndTime - commands.gpuStartTime))
    }

    /// Submits deferred stages. After `wait: true`, the CPU can read everything encoded so far.
    func commit(wait: Bool) throws
    {
        submitDeferredCommands()
        if wait
        {
            try waitForSubmittedCommands()
        }
    }

    private func submitDeferredCommands()
    {
        guard let commands = deferredCommands else
        {
            return
        }
        commands.commit()
        submittedCommands.append(commands)
        deferredCommands = nil
    }

    private func waitForSubmittedCommands() throws
    {
        defer { submittedCommands = [] }
        for commands in submittedCommands
        {
            try wait(for: commands, "deferred stages")
        }
    }

    func makeCommands() throws -> MTLCommandBuffer
    {
        guard let commands = queue.makeCommandBuffer() else
        {
            throw GossamerError.gpu("no command buffer")
        }
        return commands
    }

    func wait(for commands: MTLCommandBuffer, _ stage: String) throws
    {
        commands.waitUntilCompleted()
        if let error = commands.error
        {
            throw GossamerError.gpu("\(stage): \(error.localizedDescription)")
        }
    }
}
