import Foundation
import GossamerTracking
import Metal
import simd

extension FixedCameraRefiner
{
    /// Matches details that are each other's most similar one among those near their line
    struct LineMatcher
    {
        /// Least cosine between descriptors
        static let similarity: Float = 0.75
        /// The largest share of the distance to the runner-up
        static let ratio: Float = 0.7

        private let gpu: GPU, alongLines, sortShort: MTLComputePipelineState, descriptors: MTLBuffer, short: ShortDescriptors
        /// Where the features of each moment and camera start among all, and then how many there are
        private let offsets: [[Int]]
        private let pixels: [[[SIMD2<Double>]]] // Per moment and camera

        init(_ features: [[Features]], _ pixels: [[[SIMD2<Double>]]], gpu: GPU) throws
        {
            self.gpu = gpu
            self.pixels = pixels
            var total = 0
            offsets =
                features.map {
                    $0.map { one in
                        defer { total += one.count }
                        return total
                    }
                } + [[total]]
            guard let buffer = gpu.device.makeBuffer(length: max(total, 1) * Features.descriptorSize, options: .storageModeShared) else
            {
                throw GossamerError.gpu("not enough memory for the features")
            }
            for (one, start) in zip(features.joined(), offsets.joined())
            {
                one.descriptors.withUnsafeBytes {
                    if $0.count > 0
                    {
                        (buffer.contents() + start * Features.descriptorSize).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                    }
                }
            }
            descriptors = buffer
            short = try ShortDescriptors(of: buffer, Array(features.joined()), gpu: gpu)
            sortShort = try gpu.pipeline("sortShort", in: "Matching", constants: short.constants)
            alongLines = try gpu.pipeline("alongLines", in: "Matching", constants: short.constants)
        }

        /// Per pair of cameras
        func match(_ lenses: [Lens], _ pairs: [(Int, Int)], moments: [Int], band: Double) throws -> (matches: [[Match]], seen: Seen)
        {
            let jobs = moments.flatMap { t in pairs.map { Job(moment: t, a: $0.0, b: $0.1) } }.filter {
                !pixels[$0.moment][$0.a].isEmpty && !pixels[$0.moment][$0.b].isEmpty
            }
            guard !jobs.isEmpty else
            {
                return (pairs.map { _ in [] }, Seen(rows: [:], cameras: lenses.count, rays: [], strips: []))
            }
            let search = try LineSearch(lenses, jobs, moments: moments, pixels: pixels, offsets: offsets, rests: short.rests, gpu: gpu)
            let areas = try concurrentMap(moments.count * lenses.count) { search.cutIntoStrips($0) }
            _ = try concurrentMap(jobs.count) { search.drawLines($0) }
            try compare(search, areas, band)
            let lists = try concurrentMap(jobs.count) { search.matches($0) }
            let matches = pairs.map { pair in zip(jobs, lists).flatMap { ($0.a, $0.b) == pair ? $1 : [] } }
            // The strips on their own, as the next search writes over these.
            let strips = areas.enumerated().map { search.strips($0, $1) }
            return (matches, Seen(rows: search.rows, cameras: lenses.count, rays: search.rays, strips: strips))
        }

        /// Puts the short descriptors of a photo in the order of its strips, in both directions.
        private func sort(_ encoder: MTLComputeCommandEncoder, start: Int, count: Int, of total: Int)
        {
            guard count > 0 else
            {
                return
            }
            encoder.setBufferOffset(start * short.stride, index: 0)
            for first in [start, total + start]
            {
                encoder.setBufferOffset(first * 16, index: 1)
                encoder.setBufferOffset(first * short.stride, index: 2)
                encoder.dispatchThreads(
                    MTLSize(width: short.stride / 8, height: count, depth: 1), threadsPerThreadgroup: MTLSize(width: 4, height: 8, depth: 1))
            }
        }

        /// The GPU compares each detail with all that lie near its line.
        private func compare(_ search: LineSearch, _ areas: [Area], _ band: Double) throws
        {
            let total = offsets.last!.last!
            let sorted = try gpu.buffer("lines.short", length: total * 2 * short.stride)
            try gpu.run("match along lines") { commands in
                try commands.compute { encoder in
                    encoder.set(sortShort, [0: short.values, 1: search.there, 2: sorted])
                    for (moment, camera) in search.moments.flatMap({ moment in offsets[moment].indices.map { (moment, $0) } })
                    {
                        sort(encoder, start: offsets[moment][camera], count: pixels[moment][camera].count, of: total)
                    }
                    encoder.memoryBarrier(scope: .buffers)
                    encoder.set(alongLines, [0: descriptors, 1: search.there, 2: search.lines, 3: search.output, 5: search.starts, 7: sorted])
                    encoder.setValue(total, index: 6)
                    for (job, place) in zip(search.jobs, search.places)
                    {
                        let index = search.place(job.moment, job.b)
                        var numbers = Search(
                            a: UInt32(offsets[job.moment][job.a]), b: UInt32(offsets[job.moment][job.b]),
                            count: UInt32(pixels[job.moment][job.b].count), index: UInt32(index), low: areas[index].low,
                            width: areas[index].width, band: Float(band), similarity: Self.similarity, ratio: Self.ratio)
                        encoder.setBytes(&numbers, length: MemoryLayout<Search>.stride, index: 4)
                        encoder.setBufferOffset(place * 16, index: 2)
                        encoder.setBufferOffset(place * MemoryLayout<Found>.stride, index: 3)
                        encoder.dispatch(threads: pixels[job.moment][job.a].count)
                    }
                }
            }
        }
    }
}
