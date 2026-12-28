import Foundation

/// Notices when phones join or leave.
public struct Attendance
{
    private var names: [String: String] = [:]

    public init() {}

    /// A phone has joined once it knows the main phone's clock, for only then can it record along.
    public mutating func update(_ phones: [String: RigStatus]) -> [Change]
    {
        let left = names.filter { phones[$0.key] == nil }
        let joined = phones.filter { names[$0.key] == nil && $0.value.clockError != nil }
        left.keys.forEach { names[$0] = nil }
        joined.forEach { names[$0.key] = $0.value.name }
        return left.values.sorted().map(Change.left) + joined.values.map(\.name).sorted().map(Change.joined)
    }
}
