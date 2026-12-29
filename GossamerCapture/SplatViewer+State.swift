@available(iOS 18, *) extension SplatViewer
{
    enum State: Equatable
    {
        case opening
        case shown(splats: Int)
        case failed(String)
    }
}
