import Foundation
import simd

extension Trainer
{
    /// Saves a moving scene as a .trigsbin file.
    public func writeTrigsbin(to url: URL, frames: Int, frameRate: Double) throws
    {
        try exported().writeTrigsbin(to: url, frames: frames, frameRate: frameRate)
    }
}
