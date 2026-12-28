import Metal
import simd

extension PreviewScene
{
    public struct Shot: Sendable
    {
        /// Index of the photo.
        public var photo: Int
        public var camera: Camera
    }
}
