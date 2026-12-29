import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct EstimateTests
{
    @Test func longerTrainingTakesLonger()
    {
        var training = TrainingOptions()
        training.steps = 3000
        let normal = Estimate(photos: [], longestSide: 1000)
        let long = Estimate(photos: [], longestSide: 1000, training: training)
        #expect(long.planned[2] == 3 * normal.planned[2] && long.planned[..<2] == normal.planned[..<2])
    }

    @Test func learnsFromTheTimeSpent()
    {
        var estimate = Estimate(photos: [], longestSide: 1000)
        let start = Date()
        let total = estimate.total
        #expect(abs(estimate.progress(.findingCameras, 0, now: start).remaining - total) < 0.01)
        // Twice as slow as planned
        let planned = estimate.planned[0]
        _ = estimate.progress(.findingCameras, 1, now: start + 2 * planned)
        let next = estimate.progress(.placingPhotos, 0, now: start + 2 * planned)
        #expect(next.remaining > (total - planned) * 1.2 && next.remaining < (total - planned) * 2.1)
        #expect(estimate.progress(.training, 0.5, now: start + 20).remaining >= 0)
    }

    @Test func followsTheClockOfTheJob()
    {
        let start = Date()
        let remaining = [0.0, 1000].map { late in
            Interruption.$clock.withValue({ start }) {
                var estimate = Estimate(photos: [], longestSide: 1000)
                _ = estimate.progress(.training, 0)
                return Interruption.$clock.withValue({ start + late }) { estimate.progress(.training, 0.5).remaining }
            }
        }
        #expect(remaining[1] > remaining[0] + 100)
    }
}
