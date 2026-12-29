import Foundation
import Testing

@testable import GossamerCapture

@Suite struct SizePlanTests
{
    private let full = PictureSize(4032, 3024), uhd = PictureSize(3840, 2160), usual = PictureSize(1920, 1440)
    private let hd = PictureSize(1920, 1080), small = PictureSize(1280, 720)

    @Test func triesTheWantedSizesFirst()
    {
        let offered = [[full, uhd, usual, hd], [uhd, usual, hd]]
        #expect(SizePlan.tries(wanted: [full, usual], offered: offered).first == [full, usual])
        #expect(SizePlan.tries(wanted: [nil, nil], offered: offered).first == [usual, usual], "Automatic never picks more")
    }

    @Test func theLargestGivesWayAndTheSecondBeforeTheMain()
    {
        let offered = [[uhd, usual, small], [uhd, usual, small]]
        #expect(
            SizePlan.tries(wanted: [uhd, uhd], offered: offered) == [
                [uhd, uhd], [uhd, usual], [usual, usual], [usual, small], [small, small]
            ])
        #expect(SizePlan.tries(wanted: [usual, uhd], offered: offered)[1] == [usual, usual])
    }

    @Test func otherPhonesTakeTheNearestThatTheyHave()
    {
        #expect(SizePlan.tries(wanted: [full], offered: [[uhd, usual]]).first == [uhd])
        #expect(SizePlan.tries(wanted: [full], offered: [[hd, small]]).first == [hd])
        #expect(SizePlan.tries(wanted: [full], offered: [[]]).isEmpty)
    }

    @Test func readsSettingsFromBeforeThereWereSizes() throws
    {
        let old = Data(#"{"second":"none","frameRate":24,"shutter":60}"#.utf8)
        let settings = try JSONDecoder().decode(RigSettings.self, from: old)
        #expect(settings.size == nil && settings.secondSize == nil && settings.frameRate == 24)
    }
}
