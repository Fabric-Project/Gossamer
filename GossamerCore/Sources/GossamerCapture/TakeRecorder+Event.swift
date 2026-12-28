#if os(iOS)
    import Foundation

    extension TakeRecorder
    {
        public enum Event: Sendable
        {
            case armed, recording
            case saved(URL, dropped: Int)
            case failed(String)
        }
    }
#endif
