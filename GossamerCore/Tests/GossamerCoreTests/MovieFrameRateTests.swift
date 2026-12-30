#if os(macOS)
    import Testing

    @testable import GossamerCore

    @Suite struct MovieFrameRateTests
    {
        /// Every moment has to be seen by all cameras, so the slowest one decides.
        @Test(arguments: [([60, 60, 60, 60], 60), ([30, 30, 60, 60], 30), ([60, 60, 60, 24], 24), ([120, 120, 120], 120)] as [([Double], Double)])
        func theSlowestMovieDecides(_ rates: [Double], _ expected: Double)
        {
            #expect(MovieJob.frameRate(rates, limit: nil) == expected)
        }

        @Test func aLimitLeavesOutWholeFrames()
        {
            #expect(MovieJob.frameRate([60, 60, 120], limit: 30) == 30)
            #expect(MovieJob.frameRate([24, 60], limit: 30) == 24)
        }

        /// Twice the frames of the same seconds are each looked at as often as before.
        @Test func stepsGrowWithTheFrameRate()
        {
            #expect([24, 30, 60, 120].map(MovieSettings.mostSteps) == [10_000, 10_000, 20_000, 40_000])
            let slow = TrainingOptions.steps(photos: 900, perPhoto: 25, most: MovieSettings.mostSteps(at: 30))
            let fast = TrainingOptions.steps(photos: 1800, perPhoto: 25, most: MovieSettings.mostSteps(at: 60))
            #expect(TrainingOptions.looks(steps: slow, photos: 900) == TrainingOptions.looks(steps: fast, photos: 1800))
        }
    }
#endif
