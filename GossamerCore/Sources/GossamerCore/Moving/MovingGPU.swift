import Metal
import simd

/// What happens to every pixel and cell between the movies and training.
final class MovingGPU
{
    let gpu: GPU
    private let emptyRoom, differs, spread, carve, carved, surface, contradictions, compare, judge: MTLComputePipelineState

    init(gpu: GPU) throws
    {
        self.gpu = gpu
        func pipeline(_ name: String) throws -> MTLComputePipelineState
        {
            try gpu.pipeline(name, in: "Moving")
        }
        emptyRoom = try pipeline("emptyRoom")
        differs = try pipeline("differsFromRoom")
        spread = try pipeline("spreadMask")
        carve = try pipeline("carve")
        carved = try pipeline("carved")
        surface = try pipeline("carvedSurface")
        contradictions = try pipeline("markContradictions")
        compare = try pipeline("compareMoments")
        judge = try pipeline("judgeMoments")
    }

    /// How many of the pictures from other moments must show something else. An arm that moves only near the end is where it was in most of them.
    private static let leastShare: Float = 0.2

    private func makeBuffer(_ length: Int) throws -> MTLBuffer
    {
        guard let buffer = gpu.device.makeBuffer(length: max(length, 16), options: .storageModeShared) else
        {
            throw GossamerError.gpu("not enough memory for the movies")
        }
        return buffer
    }

    private static func dispatch(_ encoder: MTLComputeCommandEncoder, _ width: Int, _ height: Int)
    {
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
    }

    /// Per pixel, the middle one of `frames`, RGBA, without those where `people` is 1. `hidden` is 1 where hardly any frame is left; there it is the middle of all.
    func room(_ frames: [MTLBuffer], people: [MTLBuffer?]) throws -> (pixels: MTLBuffer, hidden: Shared<UInt8>)
    {
        let count = frames.map(\.length).min()! / 4
        let room = try makeBuffer(count * 4)
        let hidden = try makeBuffer(count)
        let nobody = try makeBuffer(count)
        guard frames.count <= 64 else
        {
            throw GossamerError.gpu("too many frames for an empty room")
        }
        try gpu.run("empty room") { commands in
            try commands.clear(nobody, length: count)
            try commands.compute { encoder in
                let used = frames + people.compactMap { $0 } + [nobody]
                encoder.useResources(used, usage: .read)
                encoder.set(
                    emptyRoom,
                    [
                        0: try gpu.upload(zip(frames, people).flatMap { [$0.gpuAddress, ($1 ?? nobody).gpuAddress] }, as: "room.frames"),
                        3: room, 4: hidden
                    ])
                encoder.setValue(frames.count, index: 1)
                encoder.setValue(max(2, frames.count / 10), index: 2)
                encoder.dispatch(threads: count)
            }
        }
        return (room, Shared(hidden, count: count))
    }

    /// See `VisualHull.Silhouette`. `people` as `People` finds them. Without them, it's where a picture differs from the empty room, without specks and holes.
    /// `cleans` takes those out of `people` too.
    func silhouettes(_ pictures: [(picture: PixelImage, room: PixelImage?, people: MTLBuffer?)], findsPeople: Bool, cleans: Bool = false) throws -> [VisualHull
        .Silhouette]
    {
        let largest = pictures.map { $0.picture.width * $0.picture.height }.max() ?? 0
        let spare = try gpu.buffer("silhouettes.spare", length: largest)
        let working = try gpu.buffer("silhouettes.working", length: largest)
        var result: [VisualHull.Silhouette] = []
        try gpu.run("silhouettes") { commands in
            for (picture, room, people) in pictures
            {
                let w = picture.width
                let h = picture.height
                precondition(findsPeople || room.map { $0.width == w && $0.height == h } == true)
                let mask = try makeBuffer(w * h)
                let core = try makeBuffer(w * h)
                if findsPeople, people == nil
                {
                    for one in [mask, core]
                    {
                        try commands.clear(one, length: w * h)
                    }
                }
                else
                {
                    try commands.compute { encoder in
                        /// The largest or smallest value within a square of `size` pixels
                        func encode(_ from: MTLBuffer, _ to: MTLBuffer, _ size: Int, grows: Bool)
                        {
                            for (input, output, direction) in [(from, spare, SIMD2<Int32>(1, 0)), (spare, to, SIMD2<Int32>(0, 1))]
                            {
                                var u = Spread(
                                    size: SIMD2(UInt32(w), UInt32(h)), direction: direction, radius: Int32(size / 2), grows: grows ? 1 : 0)
                                encoder.set(spread, [0: input, 1: output])
                                encoder.setBytes(&u, length: MemoryLayout<Spread>.stride, index: 2)
                                Self.dispatch(encoder, w, h)
                            }
                        }
                        if !findsPeople
                        {
                            var size = SIMD2(UInt32(w), UInt32(h))
                            encoder.set(differs, [0: picture.pixels, 1: room!.pixels, 2: working])
                            encoder.setBytes(&size, length: 8, index: 3)
                            Self.dispatch(encoder, w, h)
                        }
                        if !findsPeople || cleans
                        {
                            let speck = cleans ? 7 : 3
                            for (k, (size, grows)) in [(speck, false), (speck, true), (15, true), (15, false)].enumerated()
                            {
                                encode(k == 0 && findsPeople ? people! : working, working, size, grows: grows)
                            }
                        }
                        let found = findsPeople && !cleans ? people! : working
                        encode(found, core, 5, grows: false)
                        encode(found, mask, 5, grows: true)
                    }
                }
                result.append(
                    VisualHull.Silhouette(
                        width: w, height: h, mask: Shared(mask, count: w * h), core: Shared(core, count: w * h),
                        colors: Shared(picture.pixels, count: w * h)))
            }
        }
        return result
    }

    /// The cells on the surface of the space that `needed` cameras or more, and 9 in 10 of those that see it, see somebody in front of. Empty if there is none.
    /// Looks at all from `low` to `high` first, then closely at what is found there. Cells are numbered with the last axis fastest.
    func surface(_ cameras: [Camera], _ masks: [Shared<UInt8>], low: SIMD3<Float>, high: SIMD3<Float>, cells n: Int, needed: Int) throws
        -> (cells: [Int], origin: SIMD3<Float>, step: SIMD3<Float>)?
    {
        let all = n * n * n
        let size = MTLSize(width: n, height: n, depth: n)
        let group = MTLSize(width: 32, height: 4, depth: 4)
        let counts = try gpu.buffer("hull.counts", length: all * 2)
        let solid = try gpu.buffer("hull.solid", length: all)
        let bounds = try gpu.buffer("hull.bounds", length: 32)
        let list = try gpu.buffer("hull.list", length: all * 4)
        let listed = try gpu.buffer("hull.listed", length: 4)
        func inside(_ origin: SIMD3<Float>, _ step: SIMD3<Float>, lists: Bool) throws -> (first: SIMD3<Float>, last: SIMD3<Float>)?
        {
            let start: [UInt32] = [.max, .max, .max, 0, 0, 0]
            bounds.contents().copyMemory(from: start, byteCount: 24)
            listed.contents().storeBytes(of: 0, as: UInt32.self)
            try gpu.run("carve") { commands in
                try commands.clear(counts, length: all * 2)
                try commands.compute { encoder in
                    for (c, mask) in zip(cameras, masks)
                    {
                        let own = DepthCamera(c)
                        var u = Carving(
                            rotation: own.rotation, translation: own.translation, origin: SIMD4(origin, 0), step: SIMD4(step, 0),
                            focal: own.focal, center: own.center,
                            size: own.size, cells: UInt32(n), needed: UInt32(needed))
                        encoder.setBytes(&u, length: MemoryLayout<Carving>.stride, index: 0)
                        encoder.set(carve, [1: mask.buffer, 2: counts])
                        encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    }
                    encoder.set(carved, [2: counts, 3: solid, 4: bounds])
                    encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    if lists
                    {
                        encoder.set(surface, [3: solid, 4: listed, 5: list])
                        encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    }
                }
            }
            let found = bounds.array(of: UInt32.self, count: 6)
            return found[0] == .max
                ? nil : (SIMD3(Float(found[0]), Float(found[1]), Float(found[2])), SIMD3(Float(found[3]), Float(found[4]), Float(found[5])))
        }
        let coarse = (high - low) / Float(n - 1)
        guard let (first, last) = try inside(low, coarse, lists: false) else
        {
            return nil
        }
        let origin = low + (first - 2) * coarse
        let step = (last - first + 4) * coarse / Float(n - 1)
        guard try inside(origin, step, lists: true) != nil else
        {
            return nil
        }
        // The GPU finds them in any order.
        return (list.array(of: UInt32.self, count: Int(listed.contents().load(as: UInt32.self))).map(Int.init).sorted(), origin, step)
    }

    /// Forgets depth where cameras contradict each other: one says that something is where another looks right through. Which of them is wrong is
    /// unknown, so neither counts there. Returns the share of pixels that each map lost. Maps in one group are of one moment.
    func dropContradictions(_ groups: inout [[DepthMap]]) throws -> [[Float]]
    {
        let all = groups.flatMap { $0 }
        var starts = [0]
        for map in all
        {
            starts.append(starts.last! + map.values.count * 4)
        }
        // Kept apart, for a kernel reads what lies behind a buffer's start.
        let depths = try gpu.buffer("maps.depth", length: starts.last!)
        let bad = try gpu.buffer("maps.bad", length: starts.last!)
        for (map, start) in zip(all, starts)
        {
            map.values.withUnsafeBytes { (depths.contents() + start).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        try gpu.run("contradictions") { commands in
            try commands.clear(bad, length: starts.last!)
            try commands.compute { encoder in
                var from = 0
                for group in groups
                {
                    for a in group.indices
                    {
                        for b in group.indices where a != b
                        {
                            var own = DepthCamera(group[a].camera)
                            var other = DepthCamera(group[b].camera)
                            encoder.set(
                                contradictions, [2: depths, 3: depths, 4: bad, 5: bad],
                                offsets: [2: starts[from + a], 3: starts[from + b], 4: starts[from + a], 5: starts[from + b]])
                            encoder.setBytes(&own, length: MemoryLayout<DepthCamera>.stride, index: 0)
                            encoder.setBytes(&other, length: MemoryLayout<DepthCamera>.stride, index: 1)
                            Self.dispatch(encoder, group[a].camera.width, group[a].camera.height)
                        }
                    }
                    from += group.count
                }
            }
        }
        nonisolated(unsafe) let marks = bad.contents()
        let offsets = starts
        let results = try concurrentMap(all.count) { i -> (values: [Float], lost: Float) in
            var values = all[i].values
            var lost = 0
            let own = (marks + offsets[i]).assumingMemoryBound(to: UInt32.self)
            for k in values.indices where own[k] != 0
            {
                values[k] = .infinity
                lost += 1
            }
            return (values, Float(lost) / Float(values.count))
        }
        var next = 0
        return groups.indices.map { g in
            groups[g].indices.map { i in
                defer { next += 1 }
                groups[g][i].values = results[next].values
                return results[next].lost
            }
        }
    }

    /// For each view, 1 where something moves: where pictures from other moments show something else in the same place, no matter who or what it is. No camera
    /// needs to stand still. Without specks and holes.
    func moves(_ views: [MomentView]) throws -> [MTLBuffer]
    {
        let depths = try views.map { view in
            let buffer = try makeBuffer(view.map.values.count * 4)
            view.map.values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            return buffer
        }
        return try views.indices.map { i in
            let own = views[i]
            let count = own.picture.width * own.picture.height
            let votes = try gpu.buffer("moments.votes", length: count * 4)
            let mask = try makeBuffer(count)
            let others = Self.partners(of: i, among: views)
            try gpu.run("moments") { commands in
                try commands.clear(votes, length: count * 4)
                try commands.compute { encoder in
                    for j in others
                    {
                        let other = views[j]
                        var cameras = (DepthCamera(own.map.camera), DepthCamera(other.map.camera))
                        var gains = (SIMD4(own.gain, 1), SIMD4(other.gain, 1))
                        encoder.set(
                            compare, [2: depths[i], 3: depths[j], 4: own.picture.pixels, 5: other.picture.pixels, 6: votes])
                        encoder.setBytes(&cameras.0, length: MemoryLayout<DepthCamera>.stride, index: 0)
                        encoder.setBytes(&cameras.1, length: MemoryLayout<DepthCamera>.stride, index: 1)
                        encoder.setBytes(&gains, length: 32, index: 7)
                        Self.dispatch(encoder, own.picture.width, own.picture.height)
                    }
                    encoder.set(judge, [0: votes, 1: mask])
                    encoder.setConstant(Self.leastShare, index: 2)
                    encoder.dispatch(threads: count)
                }
            }
            return mask
        }
    }

    /// Up to 32 views of the same camera from other moments, spread evenly. Other cameras have colors of their own, and see other reflections.
    private static func partners(of view: Int, among views: [MomentView]) -> [Int]
    {
        let others = views.indices.filter { $0 != view && views[$0].camera == views[view].camera }
        let count = min(others.count, 32)
        return (0..<count).map { others[$0 * others.count / count] }
    }
}
