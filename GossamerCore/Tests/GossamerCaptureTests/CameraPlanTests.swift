import Testing

@testable import GossamerCapture

@Suite struct CameraPlanTests
{
    private func plan(_ wanted: RigSettings.Second, _ available: Set<CameraPlan.Kind>, _ together: [Set<CameraPlan.Kind>]) -> CameraPlan?
    {
        CameraPlan.choose(second: wanted, available: available, together: together)
    }

    @Test func depthComesFirstThenTheWantedCamera()
    {
        let all = Set(CameraPlan.Kind.allCases)
        let pairs: [Set<CameraPlan.Kind>] = [[.lidar, .telephoto], [.lidar, .ultraWide], [.wide, .telephoto, .ultraWide]]
        #expect(plan(.telephoto, all, pairs) == CameraPlan(first: .lidar, second: .telephoto))
        #expect(plan(.ultraWide, all, pairs) == CameraPlan(first: .lidar, second: .ultraWide))
        #expect(plan(.none, all, pairs) == CameraPlan(first: .lidar, second: nil))
    }

    @Test func fallsBackToWhatThePhoneAllows()
    {
        #expect(
            plan(.telephoto, [.lidar, .wide, .telephoto, .ultraWide], [[.lidar, .ultraWide], [.wide, .telephoto]])
                == CameraPlan(first: .lidar, second: .ultraWide))
        #expect(
            plan(.telephoto, [.lidar, .wide, .telephoto], [[.wide, .telephoto]]) == CameraPlan(first: .lidar, second: nil),
            "depth matters more than a second camera")
        #expect(
            plan(.telephoto, [.wide, .ultraWide], [[.wide, .ultraWide]]) == CameraPlan(first: .wide, second: .ultraWide),
            "a phone without LiDAR")
        #expect(plan(.telephoto, [.wide], []) == CameraPlan(first: .wide, second: nil))
        #expect(plan(.telephoto, [], []) == nil)
    }
}
