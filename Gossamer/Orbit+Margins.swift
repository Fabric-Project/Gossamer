import GossamerCore

extension Orbit
{
    /// For an image that goes on under other things: what lies inside the margins looks as if it were the whole image.
    func camera(width: Int, height: Int, margins: Margins) -> Camera
    {
        let inside = (width: width - Int(margins.left + margins.right), height: height - Int(margins.top + margins.bottom))
        guard inside.width >= 16, inside.height >= 16 else
        {
            return camera(width: width, height: height)
        }
        let part = camera(width: inside.width, height: inside.height)
        var whole = camera(width: width, height: height)
        whole.focal = part.focal
        whole.center = part.center + SIMD2(Float(margins.left), Float(margins.top))
        return whole
    }
}
