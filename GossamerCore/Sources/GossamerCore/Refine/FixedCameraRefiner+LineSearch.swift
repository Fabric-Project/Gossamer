import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// What `LineMatcher` prepares for the GPU, and reads from it
    ///
    /// Every photo is cut into upright strips with its details from top to bottom, and into level ones with them from left to right. So what is near a line
    /// lies together in each strip.
    struct LineSearch: @unchecked Sendable
    { // Threads write to different parts of its buffers.
        /// Match those in Matching.metal.
        private static let strips = 64, cells = 64
        /// Of each photo in each direction
        private static let startCount = strips * cells + 1

        let jobs: [Job], moments: [Int]
        /// Where each moment is in `moments`
        let rows: [Int: Int]
        /// Where cameras see features, per moment that is looked at and camera
        let rays: [[SIMD3<Double>]]
        /// Where the results of each job start
        let places: [Int]
        let there, starts, lines, output: MTLBuffer
        /// See `ShortDescriptors`.
        private let rests: MTLBuffer
        private let lenses: [Lens], pixels: [[[SIMD2<Double>]]], offsets: [[Int]]
        private var cameras: Int { lenses.count }

        init(_ lenses: [Lens], _ jobs: [Job], moments: [Int], pixels: [[[SIMD2<Double>]]], offsets: [[Int]], rests: MTLBuffer, gpu: GPU)
            throws
        {
            self.rests = rests
            self.lenses = lenses
            self.jobs = jobs
            self.moments = moments
            self.pixels = pixels
            self.offsets = offsets
            rows = Dictionary(uniqueKeysWithValues: moments.enumerated().map { ($1, $0) })
            let cameras = lenses.count
            rays = try concurrentMap(moments.count * cameras) { lenses[$0 % cameras].rays(pixels[moments[$0 / cameras]][$0 % cameras]) }
            var total = 0
            places = jobs.map { job in
                defer { total += pixels[job.moment][job.a].count }
                return total
            }
            there = try gpu.buffer("lines.there", length: offsets.last!.last! * 2 * 16)
            starts = try gpu.buffer("lines.starts", length: moments.count * cameras * 2 * Self.startCount * 4)
            lines = try gpu.buffer("lines.lines", length: total * 16)
            output = try gpu.buffer("lines.found", length: total * MemoryLayout<Found>.stride)
        }

        /// Among those of all moments that are looked at
        func place(_ moment: Int, _ camera: Int) -> Int
        {
            rows[moment]! * cameras + camera
        }

        private func offset(_ n: Int) -> Int
        {
            offsets[moments[n / cameras]][n % cameras]
        }

        /// Where every cell of every strip starts among the sorted details
        private func firsts(_ n: Int, _ way: Int) -> UnsafeMutablePointer<UInt32>
        {
            starts.contents().assumingMemoryBound(to: UInt32.self) + (n * 2 + way) * Self.startCount
        }

        // MARK: Before

        func cutIntoStrips(_ n: Int) -> Area
        {
            let places = rays[n].map { SIMD2<Float>(SIMD2($0.x, $0.y) * lenses[n % cameras].focal) } // In pixels without distortion
            guard let one = places.first else
            {
                return Area(low: .zero, width: .one)
            }
            let low = places.reduce(one, simd_min)
            let width = simd_max((places.reduce(one, simd_max) - low) / Float(Self.strips) * 1.0001, SIMD2(repeating: 1e-3))
            let area = Area(low: low, width: width)
            for way in 0..<2
            {
                cut(n, places, area, way)
            }
            return area
        }

        private func cut(_ n: Int, _ places: [SIMD2<Float>], _ area: Area, _ way: Int)
        {
            let cells = places.map { place in
                let at = (place - area.low) / area.width
                return min(Int(at[way]), Self.strips - 1) * Self.cells + min(Int(at[1 - way]), Self.cells - 1)
            }
            let order = places.indices.sorted { (cells[$0], places[$0][1 - way], $0) < (cells[$1], places[$1][1 - way], $1) }
            let to = there.contents().assumingMemoryBound(to: SIMD4<Float>.self) + (way * offsets.last!.last! + offset(n))
            let rests = rests.contents().assumingMemoryBound(to: Float.self) + offset(n)
            let first = firsts(n, way)
            var next = 0
            for (i, k) in order.enumerated()
            {
                while next <= cells[k]
                {
                    first[next] = UInt32(i)
                    next += 1
                }
                to[i] = SIMD4(places[k].x, places[k].y, Float(bitPattern: UInt32(k)), rests[k])
            }
            while next < Self.startCount
            {
                first[next] = UInt32(order.count)
                next += 1
            }
        }

        func drawLines(_ n: Int)
        {
            let job = jobs[n]
            let b = lenses[job.b]
            let e = lenses[job.a].essential(to: b)
            let drawn = lines.contents().assumingMemoryBound(to: SIMD4<Float>.self) + places[n]
            for (k, r) in rays[place(job.moment, job.a)].enumerated()
            {
                let l = e * r
                let side = SIMD2(l.x, l.y) / b.focal
                let length = simd_length(side)
                drawn[k] = SIMD4<Float>(SIMD4(side.x / length, side.y / length, l.z / length, 0))
            }
        }

        // MARK: After

        func matches(_ n: Int) -> [Match]
        {
            let job = jobs[n]
            let own = rays[place(job.moment, job.a)]
            let other = rays[place(job.moment, job.b)]
            let at = pixels[job.moment]
            let records = output.contents().assumingMemoryBound(to: Found.self) + places[n]
            let forward = UnsafeBufferPointer(start: records, count: own.count)
            let back = Self.back(forward, count: other.count)
            var used = Set<SIMD4<Int32>>()
            return forward.indices.compactMap { k in
                let found = forward[k]
                let b = Int(found.index)
                guard Self.isClear(found), back[b] == k, lenses[job.a].isInFront(lenses[job.b], own[k], other[b]) else
                {
                    return nil
                }
                let place = SIMD4<Int32>(SIMD4(lowHalf: at[job.a][k], highHalf: at[job.b][b]) / 3)
                return used.insert(place).inserted ? Match(moment: job.moment, a: k, b: b) : nil
            }
        }

        /// For each feature of the other camera, which one is most similar to it
        private static func back(_ forward: UnsafeBufferPointer<Found>, count: Int) -> [Int]
        {
            var back = [(a: Int, best: Float)](repeating: (-1, -1), count: count)
            for (k, f) in forward.enumerated() where f.best > back[Int(f.index)].best
            {
                back[Int(f.index)] = (k, f.best)
            }
            return back.map(\.a)
        }

        private static func isClear(_ found: Found) -> Bool
        {
            found.best > LineMatcher.similarity && (2 - 2 * found.best).squareRoot() < LineMatcher.ratio * (2 - 2 * found.second).squareRoot()
        }

        /// A copy of a photo's upright ones
        func strips(_ n: Int, _ area: Area) -> Strips
        {
            let starts = firsts(n, 0)
            let placed = there.contents().assumingMemoryBound(to: SIMD4<Float>.self) + offset(n)
            return Strips(
                low: area.low.x, width: area.width.x, first: (0...Self.strips).map { starts[$0 * Self.cells] },
                features: Array(UnsafeBufferPointer(start: placed, count: rays[n].count)))
        }
    }
}
