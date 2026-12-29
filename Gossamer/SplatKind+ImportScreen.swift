import GossamerCore

extension SplatKind
{
    var title: String
    {
        switch self
        {
        case .still: "3D Gaussian"
        case .moving: "4D Gaussian"
        }
    }

    var subtitle: String { self == .still ? "Still" : "Moving" }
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
