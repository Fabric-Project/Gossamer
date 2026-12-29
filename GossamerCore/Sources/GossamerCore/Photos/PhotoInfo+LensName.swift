import Foundation

extension PhotoInfo
{
    /// The phone's lens that took it, if Gossamer Capture filmed it
    public var lensName: CaptureInfo.LensName?
    {
        guard let capture else
        {
            return nil
        }
        let number = track.flatMap { capture.videos.firstIndex(of: $0) } ?? 0
        return capture.info.lenses.indices.contains(number) ? capture.info.lenses[number].name : nil
    }

    /// The movie's name, and the lens if it isn't the first
    public var movieName: String
    {
        url.lastPathComponent + (track == nil ? "" : lensName.map { " (\($0.title))" } ?? "")
    }
}
