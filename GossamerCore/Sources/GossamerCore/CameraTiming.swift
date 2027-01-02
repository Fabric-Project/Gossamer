import Foundation

/// Learns how far each camera's clock is off from the others, along with the splats. Sound takes 3 ms per meter to reach a microphone, and
/// cameras without a common clock take their pictures up to half a frame apart.
///
/// The idea is from Open4DGS by Arvin Tehrani, Rory Mitchell, Ryat Yezbick and Nonny de la Peña (https://open4dgs.asunemlabs.com). This is our own
/// implementation.
struct CameraTiming
{
    private static let beta1 = 0.9, beta2 = 0.999

    /// Seconds to add to the times of each clock's pictures. Clocks that no photo goes by stay at 0. The mean of the others is 0, for if all were late by as much, nobody could tell.
    private(set) var delays: [Double]
    /// No clock is believed to be off by more seconds than this.
    private let limit: Double
    private var moments: [Double], squares: [Double], steps: [Int]

    init(clocks: Int, limit: Double)
    {
        self.limit = limit
        delays = Array(repeating: 0, count: clocks)
        moments = delays
        squares = delays
        steps = Array(repeating: 0, count: clocks)
    }

    /// One Adam step of the clocks that took part. `slopes` say how the loss changes with the time of each picture.
    mutating func update(_ slopes: [(clock: Int, slope: Double)], rate: Double)
    {
        guard rate > 0 else
        {
            return
        }
        for (clock, own) in Dictionary(grouping: slopes, by: \.clock)
        {
            move(clock, slope: own.reduce(0) { $0 + $1.slope }, rate: rate)
        }
        center()
    }

    private mutating func move(_ clock: Int, slope: Double, rate: Double)
    {
        guard slope.isFinite else
        {
            return
        }
        steps[clock] += 1
        moments[clock] = Self.beta1 * moments[clock] + (1 - Self.beta1) * slope
        squares[clock] = Self.beta2 * squares[clock] + (1 - Self.beta2) * slope * slope
        let moment = moments[clock] / (1 - pow(Self.beta1, Double(steps[clock])))
        let square = squares[clock] / (1 - pow(Self.beta2, Double(steps[clock])))
        delays[clock] -= rate * moment / (square.squareRoot() + 1e-12)
    }

    private mutating func center()
    {
        let used = steps.indices.filter { steps[$0] > 0 }
        func shifted(_ clock: Int, by shift: Double) -> Double
        {
            min(max(delays[clock] - shift, -limit), limit)
        }
        var (low, high) = ((used.map { delays[$0] }.min() ?? 0) - limit, (used.map { delays[$0] }.max() ?? 0) + limit)
        for _ in 0..<50
        {
            let middle = (low + high) / 2
            (low, high) = used.reduce(0) { $0 + shifted($1, by: middle) } > 0 ? (middle, high) : (low, middle)
        }
        for clock in used
        {
            delays[clock] = shifted(clock, by: (low + high) / 2)
        }
    }
}
