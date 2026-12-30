import Foundation
import Metal
import Testing
import simd

@testable import GossamerCore

@Suite struct DensifyTests
{
    let device = MTLCreateSystemDefaultDevice()!

    /// Splats on a line, told apart by their dc color. Moments and harmonics hold recognizable values.
    func state(_ splats: [Splat], moves: Bool = false, reusesMemory: Bool = true) throws -> TrainingState
    {
        let named = splats.enumerated().map { i, s in
            var s = s
            s.dc.x = Float(i)
            return s
        }
        let state = try TrainingState(
            device: device, geometry: named.flatMap(\.floats), rest: (0..<splats.count * 45).map { Float($0 / 45) },
            motion: moves ? splats.map { _ in .still } : nil, step: 0,
            reusesMemory: reusesMemory)
        let moments = state.moments.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<splats.count * 14
        {
            moments[i] = Float(i / 14 + 1)
        }
        for i in splats.indices
        {
            state.densityRecords[i].everVisible = 1
        }
        return state
    }

    func splat(_ x: Float, scale: SIMD3<Float> = [0.1, 0.1, 0.1], opacity: Float = 0.5) -> Splat
    {
        Splat(
            position: [x, 0, 0], logScale: [log(scale.x), log(scale.y), log(scale.z)], rotation: [1, 0, 0, 0],
            opacityLogit: log(opacity / (1 - opacity)), dc: .zero)
    }

    func splats(_ state: TrainingState) -> [Splat]
    {
        let floats = state.model.geometry.array(of: Float.self, count: state.model.count * 14)
        return (0..<state.model.count).map { Splat(floats: Array(floats[$0 * 14..<($0 + 1) * 14])) }
    }

    func sigmoid(_ x: Float) -> Float
    {
        1 / (1 + exp(-x))
    }

    @Test func longAxisSplitReplacesSplatsWithLargeGradients() throws
    {
        let state = try state([splat(0), splat(10, scale: [0.1, 0.4, 0.2]), splat(20, opacity: 0.004), splat(30)])
        // Mean absolute gradients over 2 views, and the part left after cancellation between pixels.
        for (i, (absolute, consistency)) in [(Float(9e-4), Float(1)), (9.5e-4, 1), (0, 0), (1e-4, 0)].enumerated()
        {
            state.densityRecords[i].gradientSum = 2 * absolute * consistency
            state.densityRecords[i].absoluteGradientSum = 2 * absolute
            state.densityRecords[i].views = 2
        }
        try Densifier.splitLongAxes(state, step: 80)
        let result = splats(state)
        // 0 stays (0.8 * 9e-4 < 7.5e-4), 1 splits (0.8 * 9.5e-4 > 7.5e-4), 2 is too transparent, 3 splits (25.8 * 1e-4).
        #expect(result.map(\.dc.x).sorted() == [0, 1, 1, 3, 3])
        let children = result.filter { $0.dc.x == 1 }.sorted { $0.position.y < $1.position.y }
        #expect(abs(children[0].position.y + 0.4) < 1e-6 && abs(children[1].position.y - 0.4) < 1e-6)
        #expect(simd_distance(simd.exp(children[0].logScale), SIMD3<Float>(0.1 * 0.89303, 0.4 * 0.55, 0.2 * 0.89303)) < 1e-4)
        #expect(abs(sigmoid(children[0].opacityLogit) - 0.4) < 1e-5)
        let rest = state.model.rest.array(of: Float.self, count: 5 * 45)
        let moments = state.moments.array(of: Float.self, count: 5 * 14)
        for i in 0..<5
        {
            let name = result[i].dc.x
            let record = state.densityRecords[i]
            #expect(rest[i * 45 + 44] == name)
            #expect(moments[i * 14] == (name == 0 ? 1 : 0))
            #expect(record.momentStart == (name == 0 ? 0 : 80) && record.everVisible == (name == 0 ? 1 : 0))
            #expect(record.views == 0 && record.absoluteGradientSum == 0)
        }
    }

    @Test func structureEventClonesSplitsAndPrunes() throws
    {
        let state = try state([
            splat(0, scale: [0.0005, 0.0005, 0.0005]), // small, needs detail: cloned
            splat(10, scale: [0.4, 0.1, 0.1]), // large, needs detail: split 4 x 1 x 1
            splat(20), // much finer than the photos: pruned
            splat(30), splat(40), // fine as they are
            splat(50, opacity: 0.9), // opacity gets capped
            splat(60) // never seen: pruned
        ])
        state.densityRecords[6].everVisible = 0
        for i in 0..<6
        {
            state.densityRecords[i].views = 1
            state.detailRecords[i].views = 10
        }
        for i in 0..<2
        {
            state.densityRecords[i].gradientSum = 1e-4
            state.detailRecords[i].high = 9
        }
        state.detailRecords[1].split = [4, 1, 1]
        state.detailRecords[2].low = 9
        let probes = state.probes.contents().assumingMemoryBound(to: DetailProbe.self)
        // Children 0...3 along x read cells x = 0, 0, 2, 2 with y = z = 1. Only the x = 2 cell still lacks detail.
        for (x, high) in [(0, UInt32(2)), (2, 9)]
        {
            probes[27 + 9 * x + 3 + 1] = DetailProbe(seen: 10, high: high, loss: 1)
        }
        try Densifier.restructure(state, step: 200, radius: 1, removing: 0)

        let result = splats(state)
        #expect(result.map(\.dc.x).sorted() == [0, 0, 1, 1, 3, 4, 5])
        let children = result.filter { $0.dc.x == 1 }.sorted { $0.position.x < $1.position.x }
        // Child centers are sqrt(12) * scale / 4 apart, symmetric about the parent.
        let spacing = Float(12).squareRoot() * 0.4 / 4
        #expect(abs(children[0].position.x - (10 + 0.5 * spacing)) < 1e-5 && abs(children[1].position.x - (10 + 1.5 * spacing)) < 1e-5)
        #expect(simd_distance(simd.exp(children[0].logScale), SIMD3<Float>(0.1, 0.1, 0.1)) < 1e-5)
        #expect(abs(sigmoid(result.first { $0.dc.x == 5 }!.opacityLogit) - 0.8) < 1e-5)
        #expect(state.moments.array(of: Float.self, count: 7 * 14).allSatisfy { $0 == 0 })
        #expect(state.momentsZeroedStep == 200)
        #expect((0..<7).allSatisfy { state.detailRecords[$0].views == 0 && state.densityRecords[$0].everVisible == 0 })
    }

    /// Splats whose opacity the loss hardly depends on are removed first.
    @Test func structureEventRemovesTheLeastImportantSplats() throws
    {
        let state = try state((0..<8).map { splat(Float($0) * 10) })
        let squares = state.squares.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<8
        {
            squares[i * 12 + 10] = Float([5, 1, 7, 2, 8, 3, 6, 4][i]) * 1e-10
        }
        try Densifier.restructure(state, step: 200, radius: 1, removing: 0.25)
        #expect(splats(state).map(\.dc.x).sorted() == [0, 2, 4, 5, 6, 7])
    }

    /// Of six splats, 3, 4 and 5 have the gradients to split.
    @Test(arguments: [
        (0, Int.max, [3, 4, 5]), (0, 8, [4, 5]), (0, 6, []), (11, .max, [1, 2, 3, 4, 5]), (100, .max, [1, 2, 3, 4, 5]),
        (11, 10, [2, 3, 4, 5])
    ])
    func aTargetDecidesHowManySplit(atLeast: Int, atMost: Int, split: [Int]) throws
    {
        let state = try state((0..<6).map { splat(Float($0) * 10) })
        for i in 0..<6
        {
            state.densityRecords[i].gradientSum = Float(i) * 4e-4
            state.densityRecords[i].absoluteGradientSum = Float(i) * 4e-4
            state.densityRecords[i].views = 1
        }
        try Densifier.splitLongAxes(state, step: 80, atLeast: atLeast, atMost: atMost)
        #expect(splats(state).map { Int($0.dc.x) }.sorted() == (0..<6).flatMap { split.contains($0) ? [$0, $0] : [$0] })
    }

    /// All want a clone, but those with the largest gradients get theirs first.
    @Test func structureEventStaysWithinTheTarget() throws
    {
        let state = try state((0..<6).map { splat(Float($0) * 10, scale: [0.0005, 0.0005, 0.0005]) })
        for i in 0..<6
        {
            state.densityRecords[i].gradientSum = Float(i + 1) * 1e-3
            state.densityRecords[i].absoluteGradientSum = Float(i + 1) * 1e-3
            state.densityRecords[i].views = 1
            state.detailRecords[i].views = 10
        }
        try Densifier.restructure(state, step: 200, radius: 1, removing: 0, atMost: 8)
        #expect(splats(state).map { Int($0.dc.x) }.sorted() == [0, 1, 2, 3, 4, 4, 5, 5])
    }

    /// Neighbors in space must stay neighbors in memory without sorting.
    @Test func newSplatsStandWhereTheirParentsWere() throws
    {
        let state = try state((0..<6).map { splat(Float($0)) })
        let children = [1, 1, 4].map { TrainingState.Child(parent: $0, splat: splat(Float($0) + 0.5)) }
        try state.rebuild(survivors: [0, 2, 4, 5], children: children, step: 9)
        #expect(splats(state).map(\.position.x) == [0, 1.5, 1.5, 2, 4, 4.5, 5])
        #expect((0..<7).map { state.densityRecords[$0].momentStart } == [0, 9, 9, 0, 0, 9, 0])
    }

    @Test func opacityDecayAndPrune() throws
    {
        let state = try state([splat(0, opacity: 0.5), splat(10, opacity: 0.04), splat(20, opacity: 0.052)])
        try Densifier.prune(state)
        #expect(splats(state).map(\.dc.x).sorted() == [0, 2])
        #expect(state.moments.array(of: Float.self, count: 28).allSatisfy { $0 > 0 }, "pruning keeps moments")
        Densifier.decayOpacity(state, step: 250)
        #expect(abs(sigmoid(splats(state).first { $0.dc.x == 0 }!.opacityLogit) - 0.45) < 1e-5)
        #expect(state.moments.array(of: Float.self, count: 28).allSatisfy { $0 == 0 } && state.momentsZeroedStep == 250)
    }

    /// Old memory is reused, so whatever was in it must not show.
    @Test func reusingMemoryChangesNothing() throws
    {
        let results = try [true, false].map { reuses -> [[Float]] in
            let state = try state((0..<200).map { splat(Float($0), scale: [0.0005, 0.0005, 0.0005]) }, reusesMemory: reuses)
            for step in [200, 240, 280]
            {
                for i in 0..<state.model.count
                {
                    state.densityRecords[i].everVisible = 1
                    state.densityRecords[i].views = 1
                    state.densityRecords[i].absoluteGradientSum = Float(i % 3) * 4e-4
                    state.densityRecords[i].gradientSum = Float(i % 3) * 4e-4
                    state.detailRecords[i].views = 10
                }
                if step == 240
                {
                    try Densifier.restructure(state, step: step, radius: 1, removing: 0.25)
                }
                else
                {
                    try Densifier.splitLongAxes(state, step: step)
                }
            }
            #expect((state.spares.bytes > 0) == reuses)
            let count = state.model.count
            return [
                state.model.geometry.array(of: Float.self, count: count * 14), state.model.rest.array(of: Float.self, count: count * 45),
                state.moments.array(of: Float.self, count: count * 14), state.squares.array(of: Float.self, count: count * 12),
                state.restMoments.array(of: Float.self, count: count * 45),
                (0..<count).map { Float(state.detailRecords[$0].views) }
            ]
        }
        #expect(results[0] == results[1])
    }

    /// Later splits and prunes work without it.
    @Test func detailIsForgottenOnceNoLongerMeasured() throws
    {
        let state = try state([splat(0), splat(10, opacity: 0.04), splat(20)])
        try state.forgetDetail()
        #expect(state.detail.length + state.probes.length < 64)
        try Densifier.prune(state)
        #expect(splats(state).map(\.dc.x).sorted() == [0, 2])
        #expect(state.detail.length + state.probes.length < 64)
    }

    /// All arrays of a state, as bytes
    private func contents(_ state: TrainingState) -> [[UInt8]]
    {
        let sizes = [
            (state.model.geometry, Splat.floatCount * 4), (state.model.rest, SplatModel.restCount * 4), (state.model.motion, Motion.floatCount * 4),
            (state.moments, TrainingState.momentCount * 4), (state.squares, TrainingState.squareCount * 4),
            (state.restMoments, SplatModel.restCount * 4), (state.restSquares, TrainingState.restSquareCount * 4),
            (state.motionMoments, state.model.moves ? Motion.floatCount * 4 : 0),
            (state.motionSquares, state.model.moves ? Motion.floatCount * 4 : 0),
            (state.statistics, MemoryLayout<DensityStatistics>.stride), (state.detail, MemoryLayout<DetailStatistics>.stride),
            (state.probes, MemoryLayout<DetailProbe>.stride * Detail.cellCount)
        ]
        return sizes.map { $0.array(of: UInt8.self, count: state.model.count * $1) }
    }

    /// Every word of every array is different, so a wrong move shows.
    private func fill(_ state: TrainingState)
    {
        for (k, buffer) in [
            state.model.rest, state.model.motion, state.moments, state.squares, state.restMoments, state.restSquares, state.motionMoments,
            state.motionSquares, state.statistics, state.detail, state.probes
        ].enumerated()
        {
            let words = buffer.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<buffer.length / 4
            {
                words[i] = UInt32(k << 24 + i)
            }
        }
    }

    @Test(arguments: [
        (survivors: 0..<300, parents: 300..<500), (survivors: 0..<0, parents: 0..<500), (survivors: 0..<500, parents: 0..<0),
        (survivors: 0..<0, parents: 0..<0)
    ])
    func gatheringOnTheGPUChangesNothing(survivors: Range<Int32>, parents: Range<Int32>) throws
    {
        for (history, moves) in [(TrainingState.History.kept, false), (.restarted, false), (.kept, true), (.restarted, true)]
        {
            let results = try [true, false].map { usesGPU -> [[UInt8]] in
                let state = try state((0..<500).map { splat(Float($0 * 37 % 101)) }, moves: moves)
                // As in training, all moves are encoded before the first one runs.
                let gpu = try GPU(device: device)
                gpu.isDeferred = true
                state.gatherer = usesGPU ? try SplatGatherer(gpu: gpu) : nil
                fill(state)
                let children = parents.flatMap { parent in
                    [1, 2].map { TrainingState.Child(parent: parent, splat: splat(Float(parent) + 0.25 * $0)) }
                }
                try state.rebuild(survivors: Array(survivors), children: children, step: 9, history: history)
                #expect(state.model.count == survivors.count + children.count)
                // Once more, now with old memory
                try state.rebuild(survivors: Array(0..<Int32(state.model.count / 2)), children: [], step: 10, history: history)
                return contents(state)
            }
            #expect(results[0] == results[1])
        }
    }
}
