import GossamerCore
import SwiftUI

extension Reconstruction
{
    /// What became of each of the `count` photos, of which those in `held` were kept out of training.
    func statuses(of count: Int, held: Set<Int>) -> [PhotoStatus]
    {
        var statuses = [PhotoStatus](repeating: .waiting, count: count)
        for shot in shots
        {
            statuses[shot.photo] = held.contains(shot.photo) ? .heldOut : doubt(shot).map { .doubtful($0) } ?? .used
        }
        for photo in leftOut
        {
            statuses[photo.photo] = .leftOut(photo.reason)
        }
        return statuses
    }
}
