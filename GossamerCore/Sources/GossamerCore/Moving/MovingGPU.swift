import Metal
import simd

/// Numbers in GPU memory, as a collection.
struct Shared<Element>: RandomAccessCollection, @unchecked Sendable { // Never written once somebody has it.
    let buffer: MTLBuffer
    let count: Int
    private let pointer: UnsafePointer<Element>

    init(_ buffer: MTLBuffer, count: Int) {
        precondition(count * MemoryLayout<Element>.stride <= buffer.length)
        (self.buffer, self.count, pointer) = (buffer, count, UnsafePointer(buffer.contents().assumingMemoryBound(to: Element.self)))
    }

    var startIndex: Int { 0 }
    var endIndex: Int { count }
    subscript(i: Int) -> Element { precondition(i >= 0 && i < count); return pointer[i] }
}

/// What happens to every pixel and cell between the movies and training.
final class MovingGPU {
    // These match Moving.metal.
    private struct Spread { var size: SIMD2<UInt32>, direction: SIMD2<Int32>, radius: Int32, grows: UInt32 }
    private struct Carving { var rotation: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), translation, origin, step: SIMD4<Float>, focal, center: SIMD2<Float>, size: SIMD2<UInt32>, cells, needed: UInt32 }
    private struct DepthCamera {
        var rotation: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>), translation: SIMD4<Float>, focal, center: SIMD2<Float>, size: SIMD2<UInt32>

        init(_ c: Camera) {
            (rotation, translation) = ((SIMD4(c.rotation.0, 0), SIMD4(c.rotation.1, 0), SIMD4(c.rotation.2, 0)), SIMD4(c.translation, 0))
            (focal, center, size) = (c.focal, c.center, SIMD2(UInt32(c.width), UInt32(c.height)))
        }
    }

    let gpu: GPU
    private let emptyRoom, differs, spread, carve, carved, surface, contradictions: MTLComputePipelineState

    init(gpu: GPU) throws {
        self.gpu = gpu
        func pipeline(_ name: String) throws -> MTLComputePipelineState { try gpu.pipeline(name, in: "Moving") }
        (emptyRoom, differs, spread) = (try pipeline("emptyRoom"), try pipeline("differsFromRoom"), try pipeline("spreadMask"))
        (carve, carved, surface, contradictions) = (try pipeline("carve"), try pipeline("carved"), try pipeline("carvedSurface"), try pipeline("markContradictions"))
    }

    private func makeBuffer(_ length: Int) throws -> MTLBuffer {
        guard let buffer = gpu.device.makeBuffer(length: max(length, 16), options: .storageModeShared) else { throw GossamerError.gpu("not enough memory for the movies") }
        return buffer
    }

    private static func dispatch(_ encoder: MTLComputeCommandEncoder, _ width: Int, _ height: Int) {
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
    }

    /// Per pixel, the middle one of `frames`, RGBA, without those where `people` is 1. `hidden` is 1 where hardly any frame is left; there it is the middle of all.
    func room(_ frames: [MTLBuffer], people: [MTLBuffer?]) throws -> (pixels: MTLBuffer, hidden: Shared<UInt8>) {
        let count = frames.map(\.length).min()! / 4, room = try makeBuffer(count * 4), hidden = try makeBuffer(count), nobody = try makeBuffer(count)
        guard frames.count <= 64 else { throw GossamerError.gpu("too many frames for an empty room") }
        try gpu.run("empty room") { commands in
            try commands.clear(nobody, length: count)
            try commands.compute { encoder in
                let used = frames + people.compactMap { $0 } + [nobody]
                encoder.useResources(used, usage: .read)
                encoder.set(emptyRoom, [0: try gpu.upload(zip(frames, people).flatMap { [$0.gpuAddress, ($1 ?? nobody).gpuAddress] }, as: "room.frames"), 3: room, 4: hidden])
                encoder.setValue(frames.count, index: 1)
                encoder.setValue(max(2, frames.count / 10), index: 2)
                encoder.dispatch(threads: count)
            }
        }
        return (room, Shared(hidden, count: count))
    }

    /// See `VisualHull.Silhouette`. `people` as `People` finds them. Without them, it's where a picture differs from the empty room, without specks and holes.
    func silhouettes(_ pictures: [(picture: PixelImage, room: PixelImage, people: MTLBuffer?)], findsPeople: Bool) throws -> [VisualHull.Silhouette] {
        let largest = pictures.map { $0.picture.width * $0.picture.height }.max() ?? 0
        let spare = try gpu.buffer("silhouettes.spare", length: largest), working = try gpu.buffer("silhouettes.working", length: largest)
        var result: [VisualHull.Silhouette] = []
        try gpu.run("silhouettes") { commands in
            for (picture, room, people) in pictures {
                let (w, h) = (picture.width, picture.height)
                precondition(room.width == w && room.height == h)
                let mask = try makeBuffer(w * h), core = try makeBuffer(w * h)
                if findsPeople, people == nil {
                    for one in [mask, core] { try commands.clear(one, length: w * h) }
                } else {
                    try commands.compute { encoder in
                        /// The largest or smallest value within a square of `size` pixels
                        func encode(_ from: MTLBuffer, _ to: MTLBuffer, _ size: Int, grows: Bool) {
                            for (input, output, direction) in [(from, spare, SIMD2<Int32>(1, 0)), (spare, to, SIMD2<Int32>(0, 1))] {
                                var u = Spread(size: SIMD2(UInt32(w), UInt32(h)), direction: direction, radius: Int32(size / 2), grows: grows ? 1 : 0)
                                encoder.set(spread, [0: input, 1: output])
                                encoder.setBytes(&u, length: MemoryLayout<Spread>.stride, index: 2)
                                Self.dispatch(encoder, w, h)
                            }
                        }
                        if !findsPeople {
                            var size = SIMD2(UInt32(w), UInt32(h))
                            encoder.set(differs, [0: picture.pixels, 1: room.pixels, 2: working])
                            encoder.setBytes(&size, length: 8, index: 3)
                            Self.dispatch(encoder, w, h)
                            for (size, grows) in [(3, false), (3, true), (15, true), (15, false)] { encode(working, working, size, grows: grows) }
                        }
                        let found = findsPeople ? people! : working
                        encode(found, core, 5, grows: false)
                        encode(found, mask, 5, grows: true)
                    }
                }
                result.append(VisualHull.Silhouette(width: w, height: h, mask: Shared(mask, count: w * h), core: Shared(core, count: w * h), colors: Shared(picture.pixels, count: w * h)))
            }
        }
        return result
    }

    /// The cells on the surface of the space that `needed` cameras or more, and 9 in 10 of those that see it, see somebody in front of. Empty if there is none.
    /// Looks at all from `low` to `high` first, then closely at what is found there. Cells are numbered with the last axis fastest.
    func surface(_ cameras: [Camera], _ masks: [Shared<UInt8>], low: SIMD3<Float>, high: SIMD3<Float>, cells n: Int, needed: Int) throws -> (cells: [Int], origin: SIMD3<Float>, step: SIMD3<Float>)? {
        let all = n * n * n, size = MTLSize(width: n, height: n, depth: n), group = MTLSize(width: 32, height: 4, depth: 4)
        let counts = try gpu.buffer("hull.counts", length: all * 2), solid = try gpu.buffer("hull.solid", length: all), bounds = try gpu.buffer("hull.bounds", length: 32)
        let list = try gpu.buffer("hull.list", length: all * 4), listed = try gpu.buffer("hull.listed", length: 4)
        func inside(_ origin: SIMD3<Float>, _ step: SIMD3<Float>, lists: Bool) throws -> (first: SIMD3<Float>, last: SIMD3<Float>)? {
            let start: [UInt32] = [.max, .max, .max, 0, 0, 0]
            bounds.contents().copyMemory(from: start, byteCount: 24)
            listed.contents().storeBytes(of: 0, as: UInt32.self)
            try gpu.run("carve") { commands in
                try commands.clear(counts, length: all * 2)
                try commands.compute { encoder in
                    for (c, mask) in zip(cameras, masks) {
                        let own = DepthCamera(c)
                        var u = Carving(rotation: own.rotation, translation: own.translation, origin: SIMD4(origin, 0), step: SIMD4(step, 0), focal: own.focal, center: own.center,
                                        size: own.size, cells: UInt32(n), needed: UInt32(needed))
                        encoder.setBytes(&u, length: MemoryLayout<Carving>.stride, index: 0)
                        encoder.set(carve, [1: mask.buffer, 2: counts])
                        encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    }
                    encoder.set(carved, [2: counts, 3: solid, 4: bounds])
                    encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    if lists {
                        encoder.set(surface, [3: solid, 4: listed, 5: list])
                        encoder.dispatchThreads(size, threadsPerThreadgroup: group)
                    }
                }
            }
            let found = bounds.array(of: UInt32.self, count: 6)
            return found[0] == .max ? nil : (SIMD3(Float(found[0]), Float(found[1]), Float(found[2])), SIMD3(Float(found[3]), Float(found[4]), Float(found[5])))
        }
        let coarse = (high - low) / Float(n - 1)
        guard let (first, last) = try inside(low, coarse, lists: false) else { return nil }
        let origin = low + (first - 2) * coarse, step = (last - first + 4) * coarse / Float(n - 1)
        guard try inside(origin, step, lists: true) != nil else { return nil }
        // The GPU finds them in any order.
        return (list.array(of: UInt32.self, count: Int(listed.contents().load(as: UInt32.self))).map(Int.init).sorted(), origin, step)
    }

    /// Forgets depth where cameras contradict each other: one says that something is where another looks right through. Which of them is wrong is
    /// unknown, so neither counts there. Returns the share of pixels that each map lost. Maps in one group are of one moment.
    func dropContradictions(_ groups: inout [[DepthMap]]) throws -> [[Float]] {
        let all = groups.flatMap { $0 }
        var starts = [0]
        for map in all { starts.append(starts.last! + map.values.count * 4) }
        // Kept apart, for a kernel reads what lies behind a buffer's start.
        let depths = try gpu.buffer("maps.depth", length: starts.last!), bad = try gpu.buffer("maps.bad", length: starts.last!)
        for (map, start) in zip(all, starts) { map.values.withUnsafeBytes { (depths.contents() + start).copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
        try gpu.run("contradictions") { commands in
            try commands.clear(bad, length: starts.last!)
            try commands.compute { encoder in
                var from = 0
                for group in groups {
                    for a in group.indices { for b in group.indices where a != b {
                        var own = DepthCamera(group[a].camera), other = DepthCamera(group[b].camera)
                        encoder.set(contradictions, [2: depths, 3: depths, 4: bad, 5: bad], offsets: [2: starts[from + a], 3: starts[from + b], 4: starts[from + a], 5: starts[from + b]])
                        encoder.setBytes(&own, length: MemoryLayout<DepthCamera>.stride, index: 0)
                        encoder.setBytes(&other, length: MemoryLayout<DepthCamera>.stride, index: 1)
                        Self.dispatch(encoder, group[a].camera.width, group[a].camera.height)
                    } }
                    from += group.count
                }
            }
        }
        nonisolated(unsafe) let marks = bad.contents()
        let offsets = starts, results = try concurrentMap(all.count) { i -> (values: [Float], lost: Float) in
            var values = all[i].values, lost = 0
            let own = (marks + offsets[i]).assumingMemoryBound(to: UInt32.self)
            for k in values.indices where own[k] != 0 { values[k] = .infinity; lost += 1 }
            return (values, Float(lost) / Float(values.count))
        }
        var next = 0
        return groups.indices.map { g in groups[g].indices.map { i in
            defer { next += 1 }
            groups[g][i].values = results[next].values
            return results[next].lost
        } }
    }
}
