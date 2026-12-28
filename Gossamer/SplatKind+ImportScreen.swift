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
        case .still: "Capture a snapshot of an object or an environment, and view it in 3D."
        case .moving: "Capture a dynamic scene in 3D filmed using several cameras at once."
        }
    }
}
