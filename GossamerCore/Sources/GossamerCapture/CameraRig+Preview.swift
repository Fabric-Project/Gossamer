#if os(iOS)
    import AVFoundation

    extension CameraRig
    {
        /// Connects the first camera's preview the ordinary way if it stays black. Recording works without a preview, so nothing else would tell.
        @MainActor func checkPreview() async
        {
            let preview = previews[0]
            if await isShowing(preview)
            {
                return
            }
            CaptureLog.note("no preview: \(Self.describe(preview))")
            preview.session = nil
            preview.session = session
            preview.connection.map(turnUpright)
            let isFixed = await isShowing(preview)
            CaptureLog.note("preview connected again, \(isFixed ? "shows" : "still black"): \(Self.describe(preview))")
        }

        /// Waits up to a second, for only sessions with several cameras promise a picture right after their start.
        @MainActor private func isShowing(_ preview: AVCaptureVideoPreviewLayer) async -> Bool
        {
            for _ in 0..<10
            {
                if preview.isPreviewing
                {
                    return true
                }
                try? await Task.sleep(nanoseconds: 100_000_000)
            }
            return preview.isPreviewing
        }

        @MainActor private static func describe(_ preview: AVCaptureVideoPreviewLayer) -> String
        {
            let connection = preview.connection.map { "connection enabled \($0.isEnabled), active \($0.isActive)" } ?? "no connection"
            return "\(connection), size \(preview.bounds.size), on screen \(preview.superlayer != nil)"
        }
    }
#endif
