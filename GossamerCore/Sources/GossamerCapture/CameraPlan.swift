import GossamerCore

/// Which cameras to run at the same time.
struct CameraPlan: Equatable {
    /// `lidar` is the wide camera with depth, so those two never run together.
    enum Kind: CaseIterable { case lidar, wide, telephoto, ultraWide }

    var first: Kind
    var second: Kind?

    static func name(_ kind: Kind) -> CaptureInfo.LensName { kind == .telephoto ? .telephoto : kind == .ultraWide ? .ultraWide : .wide }

    /// The best that a phone allows: depth matters most, then a second camera, then that it is the wanted one. Nil without any camera.
    static func choose(second wanted: RigSettings.Second, available: Set<Kind>, together: [Set<Kind>]) -> CameraPlan? {
        guard let first = available.contains(.lidar) ? Kind.lidar : available.contains(.wide) ? .wide : available.first else { return nil }
        let order: [Kind] = switch wanted {
        case .telephoto: [.telephoto, .ultraWide]
        case .ultraWide: [.ultraWide, .telephoto]
        case .none: []
        }
        let second = order.first { kind in available.contains(kind) && together.contains { $0.isSuperset(of: [first, kind]) } }
        return CameraPlan(first: first, second: second)
    }
}
