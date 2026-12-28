import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension SplatEngine
{
    enum Event: Sendable
    {
        case progress(Progress)
        /// These photos have a camera so far.
        case locating(Set<Int>)
        /// The photos in `held` have a camera too, but are kept out of training.
        case placed(Reconstruction, held: Set<Int>)
        /// `share` is how much of the training is done.
        case training(splats: Int, loss: Double, share: Double)
        /// There is a moving splat to play.
        case playing
        /// `match` is how close the splat comes to its photos, in dB, and `heldMatch` to those that were kept out of training.
        case finished(splats: Int, match: Double, heldMatch: Double?, loss: Double)
        case failed(String)
        case stopped
        /// The splat of a project is there
        case opened(SavedSplat)
    }
}
