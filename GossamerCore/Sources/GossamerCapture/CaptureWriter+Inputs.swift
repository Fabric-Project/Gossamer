import AVFoundation
import GossamerCore

extension CaptureWriter
{
    static var soundSettings: [String: Any]
    {
        [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false
        ]
    }

    static func add(_ input: AVAssetWriterInput, to writer: AVAssetWriter, from start: CMTime) throws -> Track
    {
        input.expectsMediaDataInRealTime = true
        guard writer.canAdd(input) else
        {
            throw Failure.cannotWrite(input.mediaType.rawValue)
        }
        writer.add(input)
        return Track(input, start)
    }

    static func video(_ setup: Setup, lens i: Int, _ writer: AVAssetWriter) throws -> AVAssetWriterInput
    {
        let lens = setup.info.lenses[i]
        let settings = compression(lens.width, lens.height, setup.frameRate)
        guard writer.canApply(outputSettings: settings, forMediaType: .video) else
        {
            throw Failure.cannotWrite("\(lens.width) x \(lens.height) video")
        }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.transform = upright(setup.quarterTurns, lens.width, lens.height)
        input.mediaTimeScale = timescale
        input.marksOutputTrackAsEnabled = i == 0
        return input
    }

    static func depth(_ setup: Setup, _ size: CMVideoDimensions) -> AVAssetWriterInput
    {
        var format: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreate(
            allocator: nil, codecType: kCVPixelFormatType_DepthFloat16, width: size.width, height: size.height, extensions: nil,
            formatDescriptionOut: &format)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: format)
        input.transform = upright(setup.quarterTurns, Int(size.width), Int(size.height))
        input.mediaTimeScale = timescale
        input.marksOutputTrackAsEnabled = false
        return input
    }

    static func timecode() throws -> CMTimeCodeFormatDescription
    {
        var code: CMTimeCodeFormatDescription?
        CMTimeCodeFormatDescriptionCreate(
            allocator: nil, timeCodeFormatType: kCMTimeCodeFormatType_TimeCode32,
            frameDuration: CMTime(value: 1, timescale: CaptureKeys.timecodeRate),
            frameQuanta: UInt32(CaptureKeys.timecodeRate), flags: kCMTimeCodeFlag_24HourMax, extensions: nil, formatDescriptionOut: &code)
        guard let code else
        {
            throw Failure.cannotWrite("timecode")
        }
        return code
    }

    /// A track of data that only Gossamer reads
    static func metadata(track key: String) -> AVAssetWriterInput
    {
        var format: CMMetadataFormatDescription?
        CMMetadataFormatDescriptionCreateWithMetadataSpecifications(
            allocator: nil, metadataType: kCMMetadataFormatType_Boxed,
            metadataSpecifications: [
                [
                    kCMMetadataFormatDescriptionMetadataSpecificationKey_Identifier: key,
                    kCMMetadataFormatDescriptionMetadataSpecificationKey_DataType: kCMMetadataBaseDataType_RawData
                ]
            ] as CFArray, formatDescriptionOut: &format)
        return AVAssetWriterInput(mediaType: .metadata, outputSettings: nil, sourceFormatHint: format)
    }
}
