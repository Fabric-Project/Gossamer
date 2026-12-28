import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

/// What became of a photo.
enum PhotoStatus: Equatable
{
    /// Not known yet.
    case waiting
    case used
    /// Has a camera, but was kept out of training, to compare the splat with it.
    case heldOut
    /// Used, but it may harm the splat.
    case doubtful(Reconstruction.Doubt)
    case leftOut(LeftOut.Reason)

    var needsAttention: Bool
    {
        switch self
        {
        case .waiting, .used, .heldOut: false
        case .doubtful, .leftOut: true
        }
    }
}
