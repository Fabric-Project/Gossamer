import GossamerCore

extension SplatKind
{
    var title: String
    {
        switch self
        {
        case .still: "Still Splat"
        case .moving: "Moving Splat"
        }
    }

    var short: String { self == .still ? "3DGS" : "4DGS" }
    var symbol: String { self == .still ? "cube" : "figure.walk.motion" }

    var explanation: String
    {
        switch self
        {
        case .still: "One place or thing that stands still. Look at it from anywhere."
        case .moving: "A moment that plays, filmed by several cameras at once."
        }
    }
}
