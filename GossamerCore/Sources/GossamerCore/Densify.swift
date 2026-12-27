import Foundation
import simd

/// The events that change the number of splats, on the CPU. The GPU must be idle.
enum Densifier {
    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }
    private static func logit(_ x: Float) -> Float { log(x / (1 - x)) }

    /// Decides for every splat on all cores, keeping the results in order.
    private static func collect(_ count: Int, _ body: @Sendable (Int, inout [Int32], inout [TrainingState.Child]) -> Void) -> ([Int32], [TrainingState.Child]) {
        let size = 8192
        let parts = try! concurrentMap((count + size - 1) / size) { chunk in
            var survivors: [Int32] = [], children: [TrainingState.Child] = []
            for i in chunk * size..<min((chunk + 1) * size, count) { body(i, &survivors, &children) }
            return (survivors, children)
        }
        return (parts.flatMap(\.0), parts.flatMap(\.1))
    }

    /// Splits splats with large 2D gradients in two. Gradients that cancel out between pixels count more, because the
    /// splat is then asked to be in several places at once. Those with the largest gradients go first if fewer or more have to
    /// split to end up with `atLeast` to `atMost` splats.
    static func splitLongAxes(_ state: TrainingState, step: Int, atLeast: Int = 0, atMost: Int = .max) throws {
        nonisolated(unsafe) let splats = state.splats, records = state.densityRecords
        let n = state.model.count
        @Sendable func need(_ i: Int) -> Float {
            let record = records[i], views = Float(max(record.views, 1)), gradient = record.gradientSum / views, absolute = record.absoluteGradientSum / views
            let consistency = min(max((gradient + 1e-8) / (absolute + 1e-8), 0), 1)
            return absolute * (0.8 + 25 * pow(1 - consistency, 15))
        }
        var usual: Float = 7.5e-4
        if atLeast > 0 || atMost < .max {
            let needs = try concurrentMap((n + 8191) / 8192) { chunk in
                (chunk * 8192..<min((chunk + 1) * 8192, n)).compactMap { (i: Int) -> Float? in 0.8 * sigmoid(splats[i * Splat.floatCount + 10]) >= 0.005 ? need(i) : nil }
            }.flatMap { $0 }
            let enough = needs.count { $0 >= usual }, wanted = min(max(enough, atLeast - needs.count), max(atMost - needs.count, 0))
            if wanted != enough {
                let ranked = needs.filter { $0 > 0 }.sorted(by: >)
                usual = wanted == 0 || ranked.isEmpty ? .infinity : ranked[min(wanted, ranked.count) - 1]
            }
        }
        let threshold = usual
        let (survivors, children) = collect(n) { i, survivors, children in
            let splat = Splat(at: splats + i * Splat.floatCount), opacity = sigmoid(splat.opacityLogit)
            guard need(i) >= threshold else {
                if opacity >= 0.005 { survivors.append(Int32(i)) }
                return
            }
            guard 0.8 * opacity >= 0.005 else { return }
            var axis = 0
            for k in 1..<3 where splat.logScale[k] > splat.logScale[axis] { axis = k }
            let offset = exp(splat.logScale[axis]) * splat.axes[axis]
            var child = splat
            child.logScale += 0.5 * log(1 - 0.45 * 0.45)
            child.logScale[axis] = splat.logScale[axis] + log(0.55)
            child.opacityLogit = logit(0.8 * opacity)
            for side in [Float(1), -1] {
                child.position = splat.position + side * offset
                children.append(.init(parent: Int32(i), splat: child))
            }
        }
        try state.rebuild(survivors: survivors, children: children, step: step)
        for i in 0..<state.model.count {
            state.densityRecords[i].gradientSum = 0
            state.densityRecords[i].absoluteGradientSum = 0
            state.densityRecords[i].views = 0
        }
    }

    /// Splits or clones splats that are coarser than the detail they cover, prunes those that are much finer, never
    /// seen, or hardly matter, then restarts the optimizer. `fraction` of all splats is removed for mattering least, or more
    /// if there are more than `atMost`. Those with the largest gradients split first if not all can.
    static func restructure(_ state: TrainingState, step: Int, radius: Float, removing fraction: Double, atMost: Int = .max) throws {
        struct Decision {
            var prune = false, clone = false, split = false
            var score: Float = .infinity // Loss increase expected from removing the splat, if it may be removed
        }
        let n = state.model.count, zeroedStep = state.momentsZeroedStep
        nonisolated(unsafe) let splats = state.splats, records = state.densityRecords, details = state.detailRecords, probes = state.probeRecords
        nonisolated(unsafe) let squares = state.squares.contents().assumingMemoryBound(to: Float.self)
        let size = 8192
        var decisions = try concurrentMap((n + size - 1) / size) { chunk in
            (chunk * size..<min((chunk + 1) * size, n)).map { i in
                let record = records[i], detail = details[i], splat = Splat(at: splats + i * Splat.floatCount)
                let views = Float(max(record.views, 1)), gradient = record.gradientSum / views, absolute = record.absoluteGradientSum / views
                let measured = Float(detail.views), high = Float(detail.high) / max(measured, 1), low = Float(detail.low) / max(measured, 1)
                let lacksDetail = high > 0.8 && gradient >= 1e-5
                let isSmall = exp(splat.logScale.max()) <= 0.001 * radius
                var decision = Decision()
                decision.clone = measured > 0 && isSmall && (lacksDetail || gradient >= 2e-4)
                decision.split = measured > 0 && !isSmall && (lacksDetail || absolute >= 2e-4)
                decision.prune = (measured > 0 && low > 0.8) || record.everVisible == 0
                let opacity = sigmoid(splat.opacityLogit), square = squares[i * TrainingState.squareCount + 10]
                if !decision.prune, !lacksDetail, !decision.clone, !decision.split, opacity >= 0.05, square > 0 {
                    let age = Double(max(step - max(Int(record.momentStart), zeroedStep), 1))
                    decision.score = square / Float(1 - pow(Optimizer.beta2, age)) / max((1 - opacity) * (1 - opacity), 1e-6)
                }
                return decision
            }
        }.flatMap { $0 }

        var candidates = decisions.indices.filter { decisions[$0].score < .infinity }
        let excess = max(n - atMost, 0), share = Int(fraction * Double(n)), removed = min(max(share, excess), candidates.count - 1)
        if removed > 0 {
            candidates.sort { decisions[$0].score < decisions[$1].score }
            for i in candidates[..<removed] { decisions[i].prune = true }
        }

        let final = decisions
        let grown = collect(n) { (i: Int, survivors: inout [Int32], children: inout [TrainingState.Child]) in
            var splat = Splat(at: splats + i * Splat.floatCount)
            guard sigmoid(splat.opacityLogit) >= 0.05 else { return }
            splat.opacityLogit = logit(min(sigmoid(splat.opacityLogit), 0.8))
            splats[i * Splat.floatCount + 10] = splat.opacityLogit
            if final[i].clone { children.append(.init(parent: Int32(i), splat: splat)) }
            let before = children.count
            if final[i].split { appendPieces(of: splat, parent: i, split: details[i].split, probes: probes + i * Detail.cellCount, to: &children) }
            if children.count == before && !final[i].prune { survivors.append(Int32(i)) }
        }
        var (survivors, children) = grown
        if survivors.count + children.count > atMost {
            limit(&survivors, &children, to: atMost) { (i: Int) -> Float in records[i].absoluteGradientSum / Float(max(records[i].views, 1)) }
        }
        try state.rebuild(survivors: survivors, children: children, step: step)
        state.zeroMoments(step: step)
        state.zeroStatistics()
        for i in 0..<state.model.count { state.densityRecords[i].momentStart = Int32(step) }
    }

    /// Undoes the splits and clones that are needed least, so that no more than `most` splats are left, if that is enough.
    private static func limit(_ survivors: inout [Int32], _ children: inout [TrainingState.Child], to most: Int, need: (Int) -> Float) {
        let stays = Set(survivors)
        var pieces: [Int32: Int] = [:]
        for child in children { pieces[child.parent, default: 0] += 1 }
        let replaced = pieces.keys.count { !stays.contains($0) }
        var room = most - survivors.count - replaced, undone = Set<Int32>()
        let ranked: [(parent: Int32, need: Float)] = pieces.keys.sorted().map { (parent: Int32) in (parent, need(Int(parent))) }.sorted { $0.need > $1.need }
        for (parent, _) in ranked {
            let count = pieces[parent]!
            let added = stays.contains(parent) ? count : count - 1
            if added <= max(room, 0) { room -= added } else { undone.insert(parent) }
        }
        children.removeAll { undone.contains($0.parent) }
        survivors = (survivors + undone.subtracting(stays)).sorted()
    }

    /// Cuts a splat into a grid, keeping only the pieces near probes that still lacked detail.
    private static func appendPieces(of splat: Splat, parent: Int, split: SIMD3<UInt32>, probes: UnsafeMutablePointer<DetailProbe>,
                                     to children: inout [TrainingState.Child]) {
        var meanLoss: Float = 0, seenCells: Float = 0
        for cell in 0..<Detail.cellCount where probes[cell].seen > 0 {
            meanLoss += probes[cell].loss / Float(probes[cell].seen)
            seenCells += 1
        }
        meanLoss /= max(seenCells, 1)
        func keeps(_ cell: Int) -> Bool {
            let probe = probes[cell], seen = Float(probe.seen)
            guard seen > 0, Float(probe.high) / seen > 0.6 else { return false }
            return meanLoss > 1e-12 ? probe.loss / seen / meanLoss >= 0.7 : true
        }
        let count = SIMD3<Int>(truncatingIfNeeded: split.replacing(with: 1, where: split .== 0))
        /// The first half of the pieces belong to the probe on the low side, the last half to the high side.
        func side(_ i: Int, of count: Int) -> Int { i < count / 2 ? 0 : i < count / 2 + count % 2 ? 1 : 2 }
        let axes = splat.axes, counts = SIMD3<Float>(count)
        let spacing = Float(12).squareRoot() * simd.exp(splat.logScale) / counts, first = (counts - 1) / 2
        var child = splat
        child.logScale = splat.logScale - simd.log(counts)
        for x in 0..<3 { for y in 0..<3 { for z in 0..<3 where keeps(9 * x + 3 * y + z) {
            for i in 0..<count.x where side(i, of: count.x) == x {
                for j in 0..<count.y where side(j, of: count.y) == y {
                    for k in 0..<count.z where side(k, of: count.z) == z {
                        let index = SIMD3(Float(i), Float(j), Float(k))
                        child.position = splat.position + axes * ((index - first) * spacing)
                        children.append(.init(parent: Int32(parent), splat: child))
                    }
                }
            }
        } } }
    }

    static func decayOpacity(_ state: TrainingState, step: Int) {
        nonisolated(unsafe) let splats = state.splats
        concurrentChunks(state.model.count) { for i in $0 { splats[i * 14 + 10] = logit(0.9 * sigmoid(splats[i * 14 + 10])) } }
        state.zeroMoments(step: step)
    }

    static func prune(_ state: TrainingState) throws {
        nonisolated(unsafe) let splats = state.splats
        let (survivors, _) = collect(state.model.count) { i, survivors, _ in
            if sigmoid(splats[i * Splat.floatCount + 10]) >= 0.05 { survivors.append(Int32(i)) }
        }
        try state.rebuild(survivors: survivors, children: [], step: 0)
    }
}
