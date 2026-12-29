#if os(iOS)
    import Foundation

    extension CameraRig
    {
        public enum Failure: LocalizedError
        {
            case noCamera, notAllowed, tooMuch
            public var errorDescription: String?
            {
                switch self
                {
                case .noCamera: "This device has no camera that Gossamer Capture can use."
                case .notAllowed: "Gossamer Capture may not use the camera. Allow it in Settings."
                case .tooMuch: "This iPhone can't run these cameras at the same time."
                }
            }
        }
    }
#endif
