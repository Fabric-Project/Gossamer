import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// A compiled graph that reads and writes ranges of Metal buffers.
final class Program
{
    typealias Weight = (_ name: String, _ shape: [Int], _ type: MPSDataType) throws -> (buffer: MTLBuffer, offset: Int)

    private let executable: MPSGraphExecutable
    private let inputs: [Builder.Input]
    private let outputs: [(name: String, tensor: MPSGraphTensor)]
    private let weight: Weight

    init(_ builder: Builder, outputs named: [String: MPSGraphTensor], device: MTLDevice, weight: @escaping Weight)
    {
        self.weight = weight
        outputs = named.map { ($0.key, $0.value) }
        var feeds: [MPSGraphTensor: MPSGraphShapedType] = [:]
        for input in builder.inputs
        {
            feeds[input.tensor] = MPSGraphShapedType(shape: input.shape.ns, dataType: input.tensor.dataType)
        }
        // Only the GPU. By default, iPhones may also use the Neural Engine, where 32-bit numbers don't stay 32-bit: all that came out was NaN.
        let options = MPSGraphCompilationDescriptor()
        options.optimizationLevel = .level0
        executable = builder.graph.compile(
            with: MPSGraphDevice(mtlDevice: device), feeds: feeds, targetTensors: outputs.map(\.tensor),
            targetOperations: nil, compilationDescriptor: options)
        // The executable has its own order of inputs.
        inputs = (executable.feedTensors ?? []).map { feed in builder.inputs.first { $0.tensor === feed }! }
    }

    func encode(
        _ commands: MPSCommandBuffer, inputs values: [String: (MTLBuffer, Int)], weights name: (String) -> String,
        outputs targets: [String: (MTLBuffer, Int)]
    ) throws
    {
        let feeds = try inputs.map { input in
            let (buffer, offset) = input.isWeight ? try weight(name(input.name), input.shape, input.tensor.dataType) : values[input.name]!
            return Self.data(buffer, offset, input.shape.ns, input.tensor.dataType)
        }
        // Outputs come back in the order of the target tensors.
        let results = (executable.targetTensors ?? []).map { target in
            let output = outputs.first { $0.tensor === target }!
            let (buffer, offset) = targets[output.name]!
            return Self.data(buffer, offset, target.shape!, target.dataType)
        }
        executable.encode(to: commands, inputs: feeds, results: results, executionDescriptor: nil)
    }

    private static func data(_ buffer: MTLBuffer, _ offset: Int, _ shape: [NSNumber], _ type: MPSDataType) -> MPSGraphTensorData
    {
        guard #available(iOS 18, *) else
        {
            preconditionFailure("SplatJob doesn't start on older systems")
        }
        let descriptor = MPSNDArrayDescriptor(dataType: type, shape: shape)
        descriptor.preferPackedRows = true
        return MPSGraphTensorData(MPSNDArray(buffer: buffer, offset: offset, descriptor: descriptor))
    }
}
