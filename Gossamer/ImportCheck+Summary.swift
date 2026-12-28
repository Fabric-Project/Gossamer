import Foundation
import GossamerCore

extension ImportCheck
{
    /// Such as "120 photos and 1 movie"
    var title: String
    {
        guard !isEmpty else
        {
            return "Nothing Gossamer can read"
        }
        return [Self.count(photos.count, "photo"), Self.count(movies.count, "movie")].compactMap { $0 }.formatted(.list(type: .and))
    }

    /// Size, length and frame rate of the movies, or the size of the first photo
    var summary: String
    {
        guard let first = movies.first else
        {
            return samples.first.map { "\($0.width) × \($0.height)" } ?? "Drop photos or movies."
        }
        let sizes = Set(movies.map { "\($0.width) × \($0.height)" })
        let rates = Set(movies.map { Int($0.frameRate.rounded()) })
        let lengths = movies.map(\.length)
        let shortest = Self.time(lengths.min()!)
        let longest = Self.time(lengths.max()!)
        return [
            sizes.count == 1 ? "\(first.width) × \(first.height)" : "Different sizes",
            rates.count == 1 ? "\(rates.first!) frames per second" : "Different frame rates",
            shortest == longest ? shortest : "\(shortest) to \(longest)"
        ].joined(separator: " · ")
    }

    private static func count(_ n: Int, _ noun: String) -> String?
    {
        n == 0 ? nil : "\(n.formatted()) \(noun)\(n == 1 ? "" : "s")"
    }

    private static func time(_ seconds: Double) -> String
    {
        seconds < 60 ? String(format: "%.1f s", seconds) : Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond))
    }
}
