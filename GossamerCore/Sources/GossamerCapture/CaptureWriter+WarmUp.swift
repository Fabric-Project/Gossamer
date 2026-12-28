import AVFoundation
import GossamerCore

extension CaptureWriter
{
    /// Writes a tiny movie and throws it away. The first one makes the system load its encoder, which may take seconds, and stops everything meanwhile if a
    /// debugger is attached. Better before a take than in it.
    public static func warmUp(width: Int = 1920, height: Int = 1440) async
    {
        let url = FileManager.default.temporaryDirectory.appending(path: "warm-up-\(UUID().uuidString).mov")
        let start = hostNanoseconds()
        defer { try? FileManager.default.removeItem(at: url) }
        guard let writer = try? CaptureWriter(tiny(url, width, height, start)),
            let picture = blank(width, height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
            let depth = blank(320, 240, kCVPixelFormatType_DepthFloat16)
        else
        {
            return
        }
        for k in 0..<3
        {
            writer.add(picture, depth, at: start + Int64(k) * 33_333_333)
        }
        writer.end(at: start + 100_000_000)
        await withCheckedContinuation { next in writer.finish { _ in next.resume() } }
    }

    private static func tiny(_ url: URL, _ width: Int, _ height: Int, _ start: Int64) -> Setup
    {
        let lenses = [CaptureInfo.LensName.wide, .telephoto].map { CaptureInfo.Lens(name: $0, width: width, height: height) }
        let info = CaptureInfo(
            take: UUID(), phone: UUID(), phoneName: "", model: "", isMain: true, start: start, clockError: 0, date: Date(), lenses: lenses)
        return Setup(
            url: url, info: info, frameRate: 30, depth: CMVideoDimensions(width: 320, height: 240), hasSound: false,
            clock: CMClockGetHostTimeClock(), start: start)
    }

    private func add(_ picture: CVPixelBuffer, _ depth: CVPixelBuffer, at host: Int64)
    {
        let time = CMTime(value: host, timescale: 1_000_000_000)
        guard let sample = Self.sample(picture, at: time) else
        {
            return
        }
        for lens in 0..<2
        {
            addVideo(sample, lens: lens)
        }
        addDepth(depth, at: time)
        addLens(LensSample(time: 0, lens: 0), at: time)
        addClock(shared: host, error: 0, at: host)
    }

    private static func sample(_ picture: CVPixelBuffer, at time: CMTime) -> CMSampleBuffer?
    {
        var format: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: picture, formatDescriptionOut: &format)
        guard let format else
        {
            return nil
        }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(
            allocator: nil, imageBuffer: picture, formatDescription: format, sampleTiming: &timing, sampleBufferOut: &sample)
        return sample
    }

    private static func blank(_ width: Int, _ height: Int, _ format: OSType) -> CVPixelBuffer?
    {
        var pixels: CVPixelBuffer?
        CVPixelBufferCreate(
            nil, width, height, format, [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &pixels)
        return pixels
    }
}
