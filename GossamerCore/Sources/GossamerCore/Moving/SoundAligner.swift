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

        private let rate: Double, size: Int
        private let transform: vDSP.FFT<DSPSplitComplex>
        private let count: Int, pairs: [(Int, Int)]

        /// Seconds into each recording at which the last one starts, or nil if they don't sound alike
        static func align(_ sounds: [[Float]], rate: Double = usualRate) -> [Double]?
        {
            guard sounds.count > 1, sounds.allSatisfy({ $0.count > Int(rate / 2) }) else
            {
                return nil
            }
            return SoundAligner(count: sounds.count, longest: sounds.map(\.count).max()!, rate: rate)?.align(sounds)
        }

        private init?(count: Int, longest: Int, rate: Double)
        {
            let power = Int(ceil(log2(Double(2 * longest))))
            guard let fft = vDSP.FFT(log2n: vDSP_Length(power), radix: .radix2, ofType: DSPSplitComplex.self) else
            {
                return nil
            }
            self.rate = rate
            self.count = count
            size = 1 << power
            transform = fft
            pairs = (0..<count).flatMap { i in (i + 1..<count).map { (i, $0) } }
        }

        private func align(_ sounds: [[Float]]) -> [Double]?
        {
            let spectra = try! concurrentMap(count) { spectrum(sounds[$0]) }
            // Lag is how much later the same sound comes in the first.
            let found = try! concurrentMap(pairs.count) { lag(spectra[pairs[$0].0], spectra[pairs[$0].1]) }
            guard let rough = join(found) else
            {
                return nil
            }
            let starts = average(rough, found)
            let least = starts.min()!
            return starts.map { $0 - least }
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

        /// The clearest pairs join first. Nil if that leaves some recordings apart.
        private func join(_ found: [(lag: Double, clarity: Float)]) -> [Double]?
        {
            var group = Array(0..<count)
            var start = [Double](repeating: 0, count: count)
            for p in pairs.indices.sorted(by: { found[$0].clarity > found[$1].clarity }) where found[p].clarity > Self.leastClarity
            {
                let (i, j) = pairs[p]
                guard group[i] != group[j] else
                {
                    continue
                }
                let shift = start[i] - found[p].lag - start[j]
                let old = group[j]
                for k in 0..<count where group[k] == old
                {
                    group[k] = group[i]
                    start[k] += shift
                }
            }
            return Set(group).count == 1 ? start : nil
        }

        /// All clear pairs have a say.
        private func average(_ rough: [Double], _ found: [(lag: Double, clarity: Float)]) -> [Double]
        {
            let clear = pairs.indices.filter { found[$0].clarity > Self.leastClarity }
            var start = rough
            for _ in 0..<5
            {
                start = (0..<count).map { i in
                    let says = clear.compactMap { p -> Double? in
                        let (a, b) = pairs[p]
                        return a == i ? start[b] + found[p].lag : b == i ? start[a] - found[p].lag : nil
                    }.filter { abs($0 - start[i]) < 0.05 }
                    return (says.reduce(0, +) + start[i]) / Double(says.count + 1)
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
