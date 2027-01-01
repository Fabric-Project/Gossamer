import AVFoundation

extension CaptureWriter
{
    /// Gaps shorter than this are how clocks differ. If one is longer, so much old sound at once could make the writer fail.
    private static let gaps = 0.001...1.0

    /// Fills a gap in the sound, for the writer would close it and everything after it would come too early. Nil if there is none.
    static func silence(from: CMTime, to: CMTime, like sample: CMSampleBuffer) -> CMSampleBuffer?
    {
        guard gaps.contains((to - from).seconds), let format = CMSampleBufferGetFormatDescription(sample),
            let about = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee, about.mFormatID == kAudioFormatLinearPCM
        else
        {
            return nil
        }
        let count = Int(((to - from).seconds * about.mSampleRate).rounded())
        guard let block = zeros(count * Int(about.mBytesPerFrame)) else
        {
            return nil
        }
        var made: CMSampleBuffer?
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            allocator: nil, dataBuffer: block, formatDescription: format, sampleCount: count, presentationTimeStamp: from,
            packetDescriptions: nil, sampleBufferOut: &made)
        return made
    }

    private static func zeros(_ size: Int) -> CMBlockBuffer?
    {
        var block: CMBlockBuffer?
        CMBlockBufferCreateWithMemoryBlock(
            allocator: nil, memoryBlock: nil, blockLength: size, blockAllocator: nil, customBlockSource: nil, offsetToData: 0,
            dataLength: size, flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block)
        guard let block, CMBlockBufferFillDataBytes(with: 0, blockBuffer: block, offsetIntoDestination: 0, dataLength: size) == noErr else
        {
            return nil
        }
        return block
    }
}
