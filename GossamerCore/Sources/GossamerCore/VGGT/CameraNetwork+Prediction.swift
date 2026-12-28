import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import simd

extension CameraNetwork
{
    public struct Prediction: Sendable
    {
        /// Focal lengths are for the image the network saw.
        public var camera: Camera
    }
}
