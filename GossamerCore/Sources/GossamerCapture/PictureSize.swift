/// How many pixels a camera's pictures have
public struct PictureSize: Codable, Sendable, Hashable
{
    public var width, height: Int
    public var pixels: Int { width * height }

    public init(_ width: Int, _ height: Int)
    {
        self.width = width
        self.height = height
    }

    func distance(to other: PictureSize) -> Int
    {
        abs(width - other.width) + abs(height - other.height)
    }

    /// Phones differ, so what one was asked for may be missing on another.
    func nearest(in offered: [PictureSize]) -> PictureSize?
    {
        offered.min { distance(to: $0) < distance(to: $1) }
    }
}
