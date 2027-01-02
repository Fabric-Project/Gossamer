#if os(macOS) // Moving splats are only made on Macs.
    import Accelerate
    import simd

    /// Finds out when recordings of the same sounds start. Compares only the phases of all frequencies (GCC-PHAT), so that rooms and microphones matter little.
    struct SoundAligner: @unchecked Sendable
    { // Its transform never changes.
        /// Samples per second that are enough
        static let usualRate = 8000.0
        /// Pairs less clear than this are likely wrong.
        private static let leastClarity: Float = 1.5
        /// Seconds by which answers may differ and still mean the same
        private static let nearby = 0.05

        /// What one microphone heard. Recordings of one group don't move against each other.
        struct Recording
        {
            let sound: [Float], group: Int
            /// Seconds further into this recording than into the group's first one, at the same moment
            let offset: Double
        }

        private typealias Found = (lag: Double, clarity: Float)

        private let rate: Double, size: Int
        private let transform: vDSP.FFT<DSPSplitComplex>

        /// Seconds into each recording at which the last one starts, or nil if they don't sound alike
        static func align(_ sounds: [[Float]], rate: Double = usualRate) -> [Double]?
        {
            let starts = align(sounds.enumerated().map { Recording(sound: $1, group: $0, offset: 0) }, groups: sounds.count, rate: rate).compactMap { $0 }
            guard sounds.count > 1, starts.count == sounds.count else
            {
                return nil
            }
            return starts.map { $0 - starts.min()! }
        }

        /// The same for groups, by their first recordings, each of which has its place from 0 up. Nil for those that don't sound like the most of the others
        static func align(_ recordings: [Recording], groups: Int, rate: Double = usualRate) -> [Double?]
        {
            let clear = recordings.filter { $0.sound.count > Int(rate / 2) }
            guard let longest = clear.map(\.sound.count).max(), let aligner = SoundAligner(longest: longest, rate: rate) else
            {
                return [0] + [Double?](repeating: nil, count: groups - 1)
            }
            return aligner.align(clear, groups)
        }

        private init?(longest: Int, rate: Double)
        {
            let power = Int(ceil(log2(Double(2 * longest))))
            guard let fft = vDSP.FFT(log2n: vDSP_Length(power), radix: .radix2, ofType: DSPSplitComplex.self) else
            {
                return nil
            }
            self.rate = rate
            size = 1 << power
            transform = fft
        }

        private func align(_ recordings: [Recording], _ groups: Int) -> [Double?]
        {
            let pairs = recordings.indices.flatMap { i in
                (i + 1..<recordings.count).filter { recordings[i].group != recordings[$0].group }.map { (i, $0) }
            }
            let spectra = try! concurrentMap(recordings.count) { spectrum(recordings[$0].sound) }
            // Lag is how much later the same sound comes in the first.
            let heard = try! concurrentMap(pairs.count) { lag(spectra[pairs[$0].0], spectra[pairs[$0].1]) }
            var found: [SIMD2<Int>: [Found]] = [:]
            for ((i, j), one) in zip(pairs, heard) where one.clarity > Self.leastClarity
            {
                let (a, b) = (recordings[i], recordings[j])
                let lag = one.lag - a.offset + b.offset
                found[[min(a.group, b.group), max(a.group, b.group)], default: []].append((a.group < b.group ? lag : -lag, one.clarity))
            }
            let agreed = found.mapValues(Self.agreed).sorted { ($0.key.x, $0.key.y) < ($1.key.x, $1.key.y) }
            return average(join(agreed, groups), agreed)
        }

        /// What most pairs of recordings say about two groups, for some phones lose sound, and what follows comes too early
        private static func agreed(_ found: [Found]) -> Found
        {
            let sets = found.map { one in found.filter { abs($0.lag - one.lag) < nearby } }
            let best = sets.max { ($0.count, $0.map(\.clarity).max()!) < ($1.count, $1.map(\.clarity).max()!) }!
            return (best.map(\.lag).reduce(0, +) / Double(best.count), best.map(\.clarity).max()!)
        }

        private func spectrum(_ sound: [Float]) -> [SIMD2<Float>]
        {
            var even = [Float](repeating: 0, count: size / 2)
            var odd = even
            for (k, value) in sound.enumerated()
            {
                if k & 1 == 0
                {
                    even[k / 2] = value
                }
                else
                {
                    odd[k / 2] = value
                }
            }
            Self.split(&even, &odd) { transform.forward(input: $0, output: &$0) }
            return zip(even, odd).map { SIMD2($0, $1) }
        }

        private func lag(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>]) -> (lag: Double, clarity: Float)
        {
            let likeness = likeness(a, b)
            var best = 0
            for i in 1..<size where likeness[i] > likeness[best]
            {
                best = i
            }
            // Echoes follow closely, so they don't count as another answer.
            let near = Int(rate * 0.1)
            var second: Float = 1e-12
            for i in 0..<size
            {
                let distance = abs(i - best)
                if min(distance, size - distance) > near
                {
                    second = max(second, likeness[i])
                }
            }
            return (Double(best > size / 2 ? best - size : best) / rate, likeness[best] / second)
        }

        /// How well two recordings match, for every lag
        private func likeness(_ a: [SIMD2<Float>], _ b: [SIMD2<Float>]) -> [Float]
        {
            var x = [Float](repeating: 0, count: size / 2)
            var y = x
            for k in 1..<size / 2
            {
                let c = SIMD2(a[k].x * b[k].x + a[k].y * b[k].y, a[k].y * b[k].x - a[k].x * b[k].y)
                let length = simd_length(c)
                if length > 0
                {
                    x[k] = c.x / length
                    y[k] = c.y / length
                }
            }
            Self.split(&x, &y) { transform.inverse(input: $0, output: &$0) }
            return (0..<size).map { $0 & 1 == 0 ? x[$0 / 2] : y[$0 / 2] }
        }

        /// The clearest pairs join first. Nil for groups apart from the largest set
        private func join(_ found: [(key: SIMD2<Int>, value: Found)], _ count: Int) -> [Double?]
        {
            var group = Array(0..<count)
            var start = [Double](repeating: 0, count: count)
            for (pair, one) in found.sorted(by: { $0.value.clarity > $1.value.clarity }) where group[pair.x] != group[pair.y]
            {
                let shift = start[pair.x] - one.lag - start[pair.y]
                let old = group[pair.y]
                for k in 0..<count where group[k] == old
                {
                    group[k] = group[pair.x]
                    start[k] += shift
                }
            }
            let sizes = group.map { own in group.count { $0 == own } }
            let largest = group[sizes.firstIndex(of: sizes.max()!)!]
            return (0..<count).map { group[$0] == largest ? start[$0] : nil }
        }

        /// All clear pairs have a say.
        private func average(_ rough: [Double?], _ found: [(key: SIMD2<Int>, value: Found)]) -> [Double?]
        {
            var start = rough
            for _ in 0..<5
            {
                start = start.indices.map { i in
                    guard let own = start[i] else
                    {
                        return nil
                    }
                    let says = found.compactMap { pair, one -> Double? in
                        pair.x == i ? start[pair.y].map { $0 + one.lag } : pair.y == i ? start[pair.x].map { $0 - one.lag } : nil
                    }.filter { abs($0 - own) < Self.nearby }
                    return (says.reduce(0, +) + own) / Double(says.count + 1)
                }
            }
            return start
        }

        private static func split(_ x: inout [Float], _ y: inout [Float], _ body: (inout DSPSplitComplex) -> Void)
        {
            x.withUnsafeMutableBufferPointer { x in
                y.withUnsafeMutableBufferPointer { y in
                    var both = DSPSplitComplex(realp: x.baseAddress!, imagp: y.baseAddress!)
                    body(&both)
                }
            }
        }
    }
#endif
