import AVFoundation

/// What a movie of Gossamer Capture says about itself
struct CaptureTracks
{
    private(set) var info: CaptureInfo
    private(set) var videos: [CMPersistentTrackID] = []
    private(set) var depth: CMPersistentTrackID?
    /// How to turn stored pixels upright
    private(set) var transform = CGAffineTransform.identity
    private(set) var hasMotion = false

    /// Nil for any other movie.
    init?(_ asset: AVAsset) async throws
    {
        guard let info = try await Self.info(asset) else
        {
            return nil
        }
        self.info = info
        for track in try await asset.loadTracks(withMediaType: .video)
        {
            try await add(track)
        }
        hasMotion = try await Self.hasMotion(asset)
        // A camera that never delivered leaves no track. It can't be the first one: without that, nothing is saved.
        guard !videos.isEmpty, videos.count <= info.lenses.count else
        {
            return nil
        }
        self.info.lenses.removeLast(info.lenses.count - videos.count)
    }

    private static func info(_ asset: AVAsset) async throws -> CaptureInfo?
    {
        let items = AVMetadataItem.metadataItems(
            from: try await asset.loadMetadata(for: .quickTimeMetadata), filteredByIdentifier: AVMetadataIdentifier(CaptureKeys.info))
        guard let text = try await items.first?.load(.stringValue) else
        {
            return nil
        }
        return try JSONDecoder().decode(CaptureInfo.self, from: Data(text.utf8))
    }

    private mutating func add(_ track: AVAssetTrack) async throws
    {
        guard let format = try await track.load(.formatDescriptions).first else
        {
            return
        }
        guard CMFormatDescriptionGetMediaSubType(format) != kCVPixelFormatType_DepthFloat16 else
        {
            depth = track.trackID
            return
        }
        if videos.isEmpty
        {
            transform = try await track.load(.preferredTransform)
        }
        videos.append(track.trackID)
    }

    private static func hasMotion(_ asset: AVAsset) async throws -> Bool
    {
        for track in try await asset.loadTracks(withMediaType: .metadata)
        {
            if try await track.load(.formatDescriptions).contains(where: { $0.identifiers.contains(CaptureKeys.motion) })
            {
                return true
            }
        }
        return false
    }
}
