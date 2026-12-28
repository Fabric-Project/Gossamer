import AVFoundation
import GossamerCore

extension CaptureWriter
{
    final class Track
    {
        let input: AVAssetWriterInput
        /// Nothing before this belongs to the movie, or could go in anymore.
        var next: CMTime
        /// Everything until the end arrived
        var isDone = false
        init(_ input: AVAssetWriterInput, _ start: CMTime)
        {
            self.input = input
            next = start
        }
    }
}
