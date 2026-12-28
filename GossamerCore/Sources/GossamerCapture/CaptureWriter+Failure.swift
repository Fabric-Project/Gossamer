import AVFoundation
import GossamerCore

extension CaptureWriter
{
    public enum Failure: Error { case cannotWrite(String) }
}
