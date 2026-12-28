import Metal

public struct LossWeights: Equatable, Sendable
{
    public var l1, l2, dssim: Float
    public init(l1: Float, l2: Float, dssim: Float)
    {
        self.l1 = l1
        self.l2 = l2
        self.dssim = dssim
    }
}
