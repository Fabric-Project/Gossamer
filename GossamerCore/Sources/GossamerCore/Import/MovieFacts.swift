import AVFoundation
import simd

/// What a movie's header and a few of its frames say. Reads no sound, so it's quick.
public struct MovieFacts: Sendable
{
    public let url: URL
    /// Upright size in pixels
    public let width, height: Int
    /// In seconds, and frames per second
    public let length, frameRate: Double
    public let hasSound, hasTimecode: Bool
    /// If Gossamer Capture made it
    public let capture: CaptureFile?
    /// Whether the camera moved while it filmed. Nil if nothing tells.
    public let hasMoved: Bool?

    /// In radians. Stands and hands on them shake a little.
    private static let leastTurn: Float = 0.1

    /// Nil if it can't be read
    public init?(_ url: URL)
    {
        nonisolated(unsafe) var video: (size: CGSize, length: Double, rate: Double)?
        nonisolated(unsafe) var kinds: Set<AVMediaType> = []
        try? Movie.wait {
            let tracks = try await AVURLAsset(url: url).load(.tracks)
            kinds = Set(tracks.map(\.mediaType))
            guard let track = tracks.first(where: { $0.mediaType == .video }) else
            {
                return
            }
            let (size, turn, range, rate) = try await track.load(.naturalSize, .preferredTransform, .timeRange, .nominalFrameRate)
            video = (size.applying(turn), range.duration.seconds, Double(rate))
        }
        guard let video, video.length > 0 else
        {
            return nil
        }
        self.url = url
        width = Int(abs(video.size.width).rounded())
        height = Int(abs(video.size.height).rounded())
        length = video.length
        frameRate = video.rate
        hasSound = kinds.contains(.audio)
        hasTimecode = kinds.contains(.timecode)
        capture = CaptureFile.known(url)
        hasMoved = Self.hasMoved(url, capture, length: video.length)
    }

    /// Phones know if they turned far. Pictures also show if a camera turned a little or slid, no matter who made it.
    static func hasMoved(_ url: URL, _ capture: CaptureFile?, length: Double) -> Bool?
    {
        let hasTurned = capture.flatMap(hasTurned)
        if hasTurned == true
        {
            return true
        }
        let stood = (try? StandCheck.pictures(url, track: nil, length: length)).flatMap(StandCheck.stood)
        return stood.map { !$0 } ?? hasTurned
    }

    private static func hasTurned(_ file: CaptureFile) -> Bool?
    {
        guard file.hasMotion, let motion = try? file.motion(), let first = motion.first else
        {
            return nil
        }
        return motion.contains { 2 * acos(min(abs(simd_dot($0.attitude, first.attitude)), 1)) > leastTurn }
    }
}
