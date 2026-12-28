import CoreGraphics
import simd

extension Fisheye
{
    struct Circle: Equatable
    {
        var middle: SIMD2<Float>
        var radius: Float

        init(middle: SIMD2<Float>, radius: Float)
        {
            self.middle = middle
            self.radius = radius
        }

        /// Finds the bright circle on black that some fisheye lenses leave. In units of the photo's width. Nil if there is none.
        init?(in image: CGImage)
        {
            guard let circle = CircleFinder(image)?.circle() else
            {
                return nil
            }
            self = circle
        }
    }
}
