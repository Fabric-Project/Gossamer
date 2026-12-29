import GossamerCapture

extension CaptureModel
{
    /// The session and its take, as the camera screen shows them. Nil for a phone on its own
    var summary: SessionSummary?
    {
        switch part
        {
        case .alone: nil
        case .leading:
            (currentTake ?? nextTake).map {
                SessionSummary(name: $0.session, take: $0.number, hint: phones.isEmpty ? "Waiting for others to join" : nil)
            }
        case .following:
            joined.map {
                SessionSummary(
                    name: $0.session.name, take: currentTake?.number,
                    hint: phones.isEmpty ? "Looking for \($0.name)…" : "\($0.name) starts the recording")
            }
        }
    }
}
