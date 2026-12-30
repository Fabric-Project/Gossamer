import Testing

@testable import GossamerCore

@Suite struct ScheduleTests
{
    let schedule = Schedule()

    @Test func resolutionBatchAndHarmonicsFollowInstantGS()
    {
        #expect([1, 399, 400, 599, 600, 999].map(schedule.downscale) == [4, 4, 2, 2, 1, 1])
        #expect([1, 799, 800, 999].map(schedule.batch) == [4, 4, 2, 2])
        #expect([1, 149, 150, 349, 350, 549, 550, 999].map(schedule.degree) == [0, 0, 1, 1, 2, 2, 3, 3])
    }

    @Test func harmonicsStopAtTheHighestDegree()
    {
        #expect((0...3).map { Schedule(maxDegree: $0).degree(999) } == [0, 1, 2, 3])
        #expect([1, 150, 350, 550].map(Schedule(maxDegree: 1).degree) == [0, 1, 1, 1])
    }

    @Test func densityEventsFollowInstantGS()
    {
        let events = (1..<1000).compactMap { i in schedule.event(i).map { (i, $0) } }
        #expect(events.filter { $0.1 == .structure }.map(\.0) == [200, 400, 600])
        #expect(events.filter { $0.1 == .longAxisSplit }.map(\.0) == [80, 120, 160, 240, 280, 320, 360, 440, 480, 520, 560, 640, 680])
        #expect(events.filter { $0.1 == .opacityDecay }.map(\.0) == [250, 450, 650])
        #expect(events.filter { $0.1 == .prune }.map(\.0) == [500, 750])
    }

    /// Twice as long, everything comes twice as late, and each event still comes once.
    @Test func stretchKeepsProportions()
    {
        let long = Schedule(iterations: 2000)
        #expect(long.iterations == 2000 && long.averagingStart == 1500)
        #expect((1..<1000).allSatisfy { long.event(2 * $0) == schedule.event($0) && long.event(2 * $0 - 1) == nil })
        #expect(
            (1..<1000).allSatisfy {
                long.downscale(2 * $0) == schedule.downscale($0) && long.degree(2 * $0) == schedule.degree($0)
                    && long.batch(2 * $0) == schedule.batch($0)
            })
        #expect(long.rates(1000, radius: 1).position == schedule.rates(500, radius: 1).position)
    }

    @Test(arguments: [1000, 1300, 3700, 10_000, 20_000]) func everyEventComesOnceAtAnyLength(_ count: Int)
    {
        let long = Schedule(iterations: count)
        #expect((1..<count).compactMap(long.event) == (1..<1000).compactMap(schedule.event))
        #expect((1..<count).first { long.event($0) == .prune && $0 > count * 6 / 10 } == long.averagingStart)
        let seen = Double((1..<count).map(long.batch).reduce(0, +))
        #expect(abs(seen / Double(count) - Schedule.photosPerIteration) < 0.01)
    }

    @Test func stepsGoByThePhotos()
    {
        #expect([0, 20, 251, 1000, 5000].map { TrainingOptions.steps(photos: $0) } == [1000, 1000, 1000, 4000, 10_000])
        #expect(TrainingOptions.steps(photos: 219, perPhoto: 14) == 3100)
        #expect([0, 0.25, 0.5, 0.75, 1].map(TrainingOptions.splatShare) == [0.25, 0.5, 1, 2, 4])
    }

    @Test func ratesAndPenalties()
    {
        let first = schedule.rates(0, radius: 2)
        let last = schedule.rates(1000, radius: 2)
        #expect(abs(first.position - 3.2e-4) < 1e-9 && abs(last.position - 1e-5) < 1e-9)
        #expect(abs(first.scale - 0.04) < 1e-7 && abs(last.scale - 0.01) < 1e-7)
        #expect(abs(schedule.rates(500, radius: 1).rotation - 0.0028284) < 1e-6)
        #expect([200, 201, 202, 299, 300, 301].map { schedule.penalties($0).entropy } == [0, 0.03, 0, 0.03, 0, 0])
        #expect(schedule.penalties(700).scale == 1e-7 && schedule.penalties(701).scale == 0)
    }

    /// Memory for what is over is given back.
    @Test(arguments: [500, 1000, 1700, 3000])
    func knowsWhenDetailAndCountsAreSettled(iterations: Int)
    {
        let schedule = Schedule(iterations: iterations)
        let last = { (event: Schedule.Event) in (1..<iterations).last { schedule.event($0) == event }! }
        let structure = last(.structure)
        #expect(schedule.needsDetail(after: structure - 1) && !schedule.needsDetail(after: structure))
        #expect((structure + 1..<iterations).allSatisfy { !schedule.collectsDetailStatistics($0) })
        let end = max(last(.prune), last(.longAxisSplit))
        #expect(schedule.changesCount(after: end - 1) && !schedule.changesCount(after: end))
    }
}
