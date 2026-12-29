import Foundation
import Metal
import simd

/// What cameras do to light, learned together with the splats: PPISP (Deutsch et al., 2026), whose parameters, limits and
/// weights this follows. A photo has its own exposure and colors, for a camera may adjust them between photos. Photos of one lens share
/// its vignetting, which darkens the edges, and a tone curve. The splats then show the scene as if none of that had happened.
final class PPISP
{
    static let photoCount = 9, lensCount = 27, sumCount = 36
    private static let groupSize = 256

    // MARK: Parameters

    /// How much each offset moves its color, per color a symmetric 2 x 2 matrix. Makes all 8 about equally strong.
    static let strengths: [(Double, Double, Double)] = [
        (0.0480542, -0.0043631, 0.0481283), (0.0580570, -0.0179872, 0.0431061),
        (0.0433336, -0.0180537, 0.0580500), (0.0128369, -0.0034654, 0.0128158)
    ]

    /// Where the shares of red and green in pure blue, red, green and in gray move to
    static func offsets(_ p: [Double]) -> [Double]
    {
        (0..<4).flatMap { k -> [Double] in
            let (a, b, c) = strengths[k]
            let x = p[2 * k]
            let y = p[2 * k + 1]
            return [a * x + b * y, b * x + c * y]
        }
    }

    /// PPISP's homography, which takes those four colors to where they move, written as where blue, red and green go and how much
    /// red and green weigh compared with blue.
    static func color(_ p: [Double]) -> [Double]
    {
        typealias Color = SIMD3<Double>
        let o = offsets(p)
        let third = 1.0 / 3
        let blue = Color(o[0], o[1], 1)
        let red = Color(1 + o[2], o[3], 1)
        let green = Color(o[4], 1 + o[5], 1)
        let gray = Color(third + o[6], third + o[7], 1)
        func volume(_ a: SIMD3<Double>, _ b: SIMD3<Double>, _ c: SIMD3<Double>) -> Double
        {
            simd_dot(a, simd_cross(b, c))
        }
        let byBlue = volume(gray, red, green)
        return [blue.x, blue.y, red.x, red.y, green.x, green.y, volume(blue, gray, green) / byBlue, volume(blue, red, gray) / byBlue]
    }

    private static func softplus(_ v: Double) -> Double
    {
        log1p(exp(v))
    }
    private static func sigmoid(_ v: Double) -> Double
    {
        1 / (1 + exp(-v))
    }
    static func curve(_ lens: [Double], _ c: Int) -> [Double]
    {
        let k = 15 + c * 4
        return [0.3 + softplus(lens[k]), 0.3 + softplus(lens[k + 1]), 0.1 + softplus(lens[k + 2]), sigmoid(lens[k + 3])]
    }

    /// Changes nothing.
    static let plainPhoto = [Double](repeating: 0, count: photoCount)
    static let plainLens =
        [Double](repeating: 0, count: 15) + (0..<3).flatMap { _ in [log(expm1(0.7)), log(expm1(0.7)), log(expm1(0.9)), 0] }

    /// 9 per photo, then 27 per lens
    private(set) var parameters: [Double]
    private var moments, squares: [Double]
    private var stepCount = 0
    let photos, lenses: Int
    /// The lens that took the most photos
    let usualLens: Int
    private var pending: [(photo: Int, lens: Int, sums: MTLBuffer, groups: Int)] = []

    private let gpu: GPU
    private let develop, developGradient: MTLComputePipelineState

    /// The settings of a photo whose light must be multiplied by `gain` to match the others. Training sees each photo only a few times, too few
    /// to find large differences from nothing.
    static func photo(matching gain: SIMD3<Float>) -> [Double]
    {
        let made = (0..<3).map { pow(Double(gain[$0]), -1 / 2.2) }
        let sum = made.reduce(0, +) // About what a change of light does to sRGB values
        let red = made[0] / sum - 1.0 / 3
        let green = made[1] / sum - 1.0 / 3
        let (a, b, c) = strengths[3]
        let size = a * c - b * b
        return [log2(sum / 3), 0, 0, 0, 0, 0, 0, (c * red - b * green) / size, (a * green - b * red) / size]
    }

    /// `lenses` tells for each photo which lens took it, counted from 0. `start` holds 9 values per photo.
    init(gpu: GPU, lenses: [Int], start: [Double]? = nil) throws
    {
        self.gpu = gpu
        develop = try gpu.pipeline("develop", in: "PPISP")
        developGradient = try gpu.pipeline("developGradient", in: "PPISP")
        photos = lenses.count
        self.lenses = (lenses.max() ?? 0) + 1
        usualLens = Dictionary(grouping: lenses) { $0 }.max { ($0.value.count, $1.key) < ($1.value.count, $0.key) }?.key ?? 0
        parameters = (start ?? [Double](repeating: 0, count: photos * Self.photoCount)) + (0..<self.lenses).flatMap { _ in Self.plainLens }
        moments = [Double](repeating: 0, count: parameters.count)
        squares = moments
    }

    init(gpu: GPU, learned: Learned) throws
    {
        self.gpu = gpu
        develop = try gpu.pipeline("develop", in: "PPISP")
        developGradient = try gpu.pipeline("developGradient", in: "PPISP")
        photos = learned.photos
        lenses = learned.lenses
        usualLens = learned.usualLens
        parameters = learned.parameters
        moments = [Double](repeating: 0, count: parameters.count)
        squares = moments
    }

    var learned: Learned { Learned(photos: photos, lenses: lenses, usualLens: usualLens, parameters: parameters) }

    func photo(_ i: Int) -> ArraySlice<Double>
    {
        parameters[i * Self.photoCount..<(i + 1) * Self.photoCount]
    }
    func lens(_ i: Int) -> ArraySlice<Double>
    {
        parameters[photos * Self.photoCount + i * Self.lensCount..<photos * Self.photoCount + (i + 1) * Self.lensCount]
    }
    func settings(photo i: Int, lens l: Int) -> Settings
    {
        Settings(photo: photo(i), lens: lens(l))
    }
    /// How the usual lens shows light in the average photo, without its vignetting. For views that no photo was taken from.
    var look: Settings
    {
        let mean = (0..<Self.photoCount).map { k in (0..<photos).reduce(0) { $0 + parameters[$1 * Self.photoCount + k] } / Double(photos) }
        return Settings(photo: mean[...], lens: lens(usualLens), vignettes: false)
    }

    /// What a lens leaves of the light in the middle of `side` x `side` fields of an image, RGB.
    static func falloff(_ lens: [Double], width: Int, height: Int, side: Int) -> [Float]
    {
        let longest = Double(max(width, height))
        let n = Double(side)
        return (0..<side * side).flatMap { i -> [Float] in
            let x = ((Double(i % side) + 0.5) / n - 0.5) * Double(width) / longest
            let y = ((Double(i / side) + 0.5) / n - 0.5) * Double(height) / longest
            return (0..<3).map { c -> Float in
                let v = Array(lens[c * 5..<c * 5 + 5])
                let dx = x - v[0]
                let dy = y - v[1]
                let r = dx * dx + dy * dy
                let left = 1 + r * (v[2] + r * (v[3] + r * v[4]))
                return Float(min(max(left, 0), 1))
            }
        }
    }

    // MARK: On the GPU

    private func bind(_ encoder: MTLComputeCommandEncoder, _ settings: Settings, _ width: Int, _ height: Int, _ part: Part)
    {
        var part = part
        encoder.setBytes(&part, length: MemoryLayout<Part>.stride, index: 5)
        let bytes = settings.values.map(\.bitPattern) + [UInt32(width), UInt32(height)]
        encoder.setBytes(bytes, length: bytes.count * 4, index: 0)
    }

    /// What the camera makes of `image`.
    func encodeDevelop(_ image: MTLBuffer, _ settings: Settings, width: Int, height: Int, part: Part = Part()) throws -> MTLBuffer
    {
        let output = try gpu.buffer("developed", length: width * height * 16)
        try gpu.run("ppisp") {
            try $0.compute { encoder in
                encoder.set(develop, [1: image, 2: output])
                bind(encoder, settings, width, height, part)
                encoder.dispatch(threads: width * height)
            }
        }
        return output
    }

    /// Turns `gradient` from that of what `encodeDevelop` returned into that of `image`, and keeps that of the parameters for `update`.
    func encodeGradient(_ image: MTLBuffer, _ gradient: MTLBuffer, photo: Int, lens: Int, width: Int, height: Int, part: Part = Part())
        throws
    {
        let groups = (width * height + Self.groupSize - 1) / Self.groupSize
        let sums = try gpu.buffer("developSums.\(pending.count)", length: groups * Self.sumCount * 4)
        try gpu.run("ppisp gradient") {
            try $0.compute { encoder in
                encoder.set(developGradient, [1: image, 2: gradient, 3: gradient, 4: sums])
                bind(encoder, settings(photo: photo, lens: lens), width, height, part)
                encoder.setThreadgroupMemoryLength((Self.groupSize / 32 * Self.sumCount * 4 + 15) & ~15, index: 0)
                encoder.dispatch(groups: groups, threads: Self.groupSize)
            }
        }
        pending.append((photo, lens, sums, groups))
    }

    // MARK: Learning

    /// Takes a step with the gradients since the last one, if there are any. The GPU must be done with them.
    func update(rate: Double)
    {
        guard !pending.isEmpty else
        {
            return
        }
        var gradient = parameterGradient()
        regularize(&gradient)
        stepCount += 1
        let first = 1 - pow(0.9, Double(stepCount))
        let second = 1 - pow(0.999, Double(stepCount))
        for i in parameters.indices
        {
            moments[i] += 0.1 * (gradient[i] - moments[i])
            squares[i] += 0.001 * (gradient[i] * gradient[i] - squares[i])
            parameters[i] -= rate * moments[i] / first / (sqrt(squares[i] / second) + 1e-15)
        }
    }

    /// Mean over the photos since the last step, without `regularize`
    func parameterGradient() -> [Double]
    {
        var gradient = [Double](repeating: 0, count: parameters.count)
        for p in pending
        {
            typealias Row = (SIMD16<Float>, SIMD16<Float>, SIMD4<Float>)
            var row: Row = (.zero, .zero, .zero)
            let values = p.sums.contents()
            for at in stride(from: 0, to: p.groups * Self.sumCount * 4, by: Self.sumCount * 4)
            {
                row.0 += values.loadUnaligned(fromByteOffset: at, as: SIMD16<Float>.self)
                row.1 += values.loadUnaligned(fromByteOffset: at + 64, as: SIMD16<Float>.self)
                row.2 += values.loadUnaligned(fromByteOffset: at + 128, as: SIMD4<Float>.self)
            }
            let sums = (0..<16).map { Double(row.0[$0]) } + (0..<16).map { Double(row.1[$0]) } + (0..<4).map { Double(row.2[$0]) }
            let own = Self.chain(sums, photo: Array(photo(p.photo)), lens: Array(lens(p.lens)))
            for k in 0..<Self.photoCount
            {
                gradient[p.photo * Self.photoCount + k] += own.photo[k] / Double(pending.count)
            }
            for k in 0..<Self.lensCount
            {
                gradient[photos * Self.photoCount + p.lens * Self.lensCount + k] += own.lens[k] / Double(pending.count)
            }
        }
        pending = []
        return gradient
    }

    /// From what the shader uses to the parameters
    static func chain(_ sums: [Double], photo: [Double], lens: [Double]) -> (photo: [Double], lens: [Double])
    {
        var byPhoto = [sums[0] * exp2(photo[0]) * log(2)]
        for k in 1..<photoCount
        {
            let step = 1e-4
            var more = Array(photo[1...])
            var less = Array(photo[1...])
            more[k - 1] += step
            less[k - 1] -= step
            byPhoto.append(
                zip(color(more), color(less)).enumerated().reduce(0) {
                    $0 + sums[16 + $1.offset] * ($1.element.0 - $1.element.1) / (2 * step)
                })
        }
        var byLens = Array(sums[1..<16])
        for c in 0..<3
        {
            let k = 15 + c * 4
            let s = 24 + c * 4
            let center = sigmoid(lens[k + 3])
            byLens += [
                sums[s] * sigmoid(lens[k]), sums[s + 1] * sigmoid(lens[k + 1]), sums[s + 2] * sigmoid(lens[k + 2]),
                sums[s + 3] * center * (1 - center)
            ]
        }
        return (byPhoto, byLens)
    }

    /// Settles what the photos can't: their mean brightness and color stays, vignetting is centered and only darkens, and
    /// the channels are treated alike unless there is a reason not to.
    private func regularize(_ gradient: inout [Double])
    {
        holdMeans(&gradient)
        for lens in 0..<lenses
        {
            let start = photos * Self.photoCount + lens * Self.lensCount
            alignChannels(&gradient, start, count: 5)
            alignChannels(&gradient, start + 15, count: 4)
            limitVignetting(&gradient, start)
        }
    }

    /// Of a smooth |v|
    private static func slope(_ v: Double, _ width: Double) -> Double
    {
        abs(v) < width ? v / width : v < 0 ? -1 : 1
    }

    private func holdMeans(_ gradient: inout [Double])
    {
        let count = Double(photos)
        var mean = [Double](repeating: 0, count: Self.photoCount)
        for i in 0..<photos
        {
            for k in 0..<Self.photoCount
            {
                mean[k] += parameters[i * Self.photoCount + k] / count
            }
        }
        let exposure = Self.slope(mean[0], 0.1) / count
        let byOffset = Self.offsets(Array(mean.dropFirst())).map { Self.slope($0, 0.005) / count / 8 }
        let color = Self.offsets(byOffset) // The matrices are symmetric
        for i in 0..<photos
        {
            gradient[i * Self.photoCount] += exposure
            for k in 0..<8
            {
                gradient[i * Self.photoCount + 1 + k] += color[k]
            }
        }
    }

    /// Pulls `count` values each of red, green and blue toward their mean.
    private func alignChannels(_ gradient: inout [Double], _ first: Int, count: Int)
    {
        for k in 0..<count
        {
            let values = (0..<3).map { parameters[first + $0 * count + k] }
            let mean = values.reduce(0, +) / 3
            for channel in 0..<3
            {
                gradient[first + channel * count + k] += 0.1 * 2 / 3 * (values[channel] - mean) / (Double(lenses) * Double(count))
            }
        }
    }

    /// Centers vignetting, and lets it only darken.
    private func limitVignetting(_ gradient: inout [Double], _ start: Int)
    {
        let count = Double(lenses)
        for first in stride(from: start, to: start + 15, by: 5)
        {
            for k in first..<first + 2
            {
                gradient[k] += 0.02 * 2 * parameters[k] / (3 * count)
            }
            for k in first + 2..<first + 5 where parameters[k] > 0
            {
                gradient[k] += 0.01 / (9 * count)
            }
        }
    }
}
