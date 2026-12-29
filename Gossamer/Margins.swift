import CoreGraphics

/// How much of the 3D view lies under other things, on each side
struct Margins: Equatable, Sendable
{
    var left = 0.0, top = 0.0, right = 0.0, bottom = 0.0

    init()
    {
    }

    /// Around `part` inside `whole`, both from the top left.
    init(around part: CGRect, in whole: CGRect)
    {
        left = max(part.minX - whole.minX, 0)
        top = max(part.minY - whole.minY, 0)
        right = max(whole.maxX - part.maxX, 0)
        bottom = max(whole.maxY - part.maxY, 0)
    }

    func scaled(by scale: Double) -> Margins
    {
        var scaled = self
        scaled.left *= scale
        scaled.top *= scale
        scaled.right *= scale
        scaled.bottom *= scale
        return scaled
    }
}
