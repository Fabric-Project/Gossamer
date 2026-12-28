import GossamerCore

extension ImportDraft
{
    /// Whether cameras that came along belong to these photos or movies
    enum Cameras: Sendable
    {
        /// There are none, or the photos aren't known yet.
        case unknown
        case fit(CameraFit)
        case failed(String)

        var fit: CameraFit? { if case .fit(let fit) = self { fit } else { nil } }
    }
}
