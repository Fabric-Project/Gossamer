import AVFoundation

/// When each frame of a movie begins. Shutters of cameras aren't in step, and none films exactly as many frames per second as another.
struct MovieFrames: Sendable
{
    /// In seconds of the movie, one after the other
    let starts: [Double]
    /// Seconds between two frames
    let interval: Double

    /// From `starts`, or as many as fit into `length` if they aren't known
    init(starts: [Double]?, length: Double, frameRate: Double)
    {
        interval = 1 / frameRate
        self.starts = starts ?? (0..<max(Int((length * frameRate).rounded()), 1)).map { Double($0) / frameRate }
    }

    /// Reads only when frames are, not what they show.
    init(_ url: URL, track: CMPersistentTrackID?, length: Double, frameRate: Double)
    {
        nonisolated(unsafe) var found: [Double]?
        try? Movie.wait { found = try await Self.starts(AVURLAsset(url: url), track) }
        self.init(starts: found, length: length, frameRate: frameRate)
    }

    private static func starts(_ asset: AVURLAsset, _ id: CMPersistentTrackID?) async throws -> [Double]?
    {
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let track = tracks.first(where: { id == nil || $0.trackID == id }), let shift = try await shift(track),
            let cursor = track.makeSampleCursorAtFirstSampleInDecodeOrder()
        else
        {
            return nil
        }
        var starts: [Double] = []
        repeat
        {
            starts.append(cursor.presentationTimeStamp.seconds + shift)
        }
        while cursor.stepInDecodeOrder(byCount: 1) == 1
        starts.sort()
        // What is on when the movie begins may have begun before.
        let hidden = starts.lastIndex { $0 <= 0 } ?? 0
        starts.removeFirst(hidden)
        starts[0] = max(starts[0], 0)
        return starts
    }

    /// When the frame that shows at a time begins, for what makes images of only one video repeats the time it was asked for. Nil if that isn't known.
    static func start(at time: CMTime, _ track: AVAssetTrack) async throws -> Double?
    {
        guard let shift = try await shift(track) else
        {
            return nil
        }
        let stored = time - CMTime(seconds: shift, preferredTimescale: 600_000)
        return track.makeSampleCursor(presentationTimeStamp: stored).map { max($0.presentationTimeStamp.seconds + shift, 0) }
    }

    /// From the times that are stored to those of the movie, which leaves out what was filmed before its start. Nil if it was cut.
    private static func shift(_ track: AVAssetTrack) async throws -> Double?
    {
        let parts = try await track.load(.segments).filter { !$0.isEmpty }
        guard parts.count == 1, let map = parts.first?.timeMapping, map.source.duration == map.target.duration else
        {
            return nil
        }
        return (map.target.start - map.source.start).seconds
    }

    /// When the frame begins that does so closest to a moment
    func start(closestTo seconds: Double) -> Double
    {
        starts[index(closestTo: seconds)]
    }

    /// The middle of that frame, so that rounding can't pick its neighbor
    func middle(closestTo seconds: Double) -> Double
    {
        let i = index(closestTo: seconds)
        let end = i + 1 < starts.count ? starts[i + 1] : starts[i] + interval
        return (starts[i] + end) / 2
    }

    private func index(closestTo seconds: Double) -> Int
    {
        let next = firstIndex(after: seconds)
        let isLater = next == 0 || next < starts.count && starts[next] - seconds < seconds - starts[next - 1]
        return isLater ? next : next - 1
    }

    private func firstIndex(after seconds: Double) -> Int
    {
        var range = 0..<starts.count
        while !range.isEmpty
        {
            let middle = (range.lowerBound + range.upperBound) / 2
            range = starts[middle] > seconds ? range.lowerBound..<middle : middle + 1..<range.upperBound
        }
        return range.lowerBound
    }
}
