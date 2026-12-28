import Foundation
import Metal
import simd

extension CameraRefiner
{
    public struct Result: Sendable
    {
        /// Which of the given photos `views` are, and the distortion of their lenses. The views' cameras are free of it.
        public var photos: [Int]
        public var distortions: [Distortion]
        /// Per view, the lens of the fisheye photo it is part of, if it is.
        public var fisheyes: [Fisheye?]
        /// Per view, what to multiply its light by so that all photos agree on colors.
        public var gains: [SIMD3<Float>]
        /// Per view, how many points hold it in place.
        public var support: [Int]
        /// The photos whose camera was found, in the given order.
        public var views: [ColmapScene.View]
        public var points: [ColmapScene.Point]
        /// Median distance in pixels between a detail and where its point projects.
        public var medianError: Float
        /// Photos whose camera was not found.
        public var leftOut: [LeftOut]
    }
}
