import Testing

@testable import GossamerCore

/// How long training may take, by how many photos there are
struct StepLimitTests
{
    @Test func onlyManyPhotosMayTrainForLong()
    {
        #expect([30, 99, 100, 292, 5000].map(TrainingOptions.mostSteps(photos:)) == [1000, 1386, 5000, 14_600, 50_000])
    }
}
