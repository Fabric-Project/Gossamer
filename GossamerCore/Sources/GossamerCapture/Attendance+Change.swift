import Foundation

extension Attendance
{
    /// With the phone's name
    public enum Change: Equatable, Sendable
    {
        case joined(String)
        case left(String)
    }
}
