import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

extension LensKind
{
    var title: String { self == .panorama ? "360°" : rawValue.capitalized }
    var note: String
    {
        switch self
        {
        case .automatic: "Gossamer finds out from the file and the picture."
        case .normal: "Straight lines look straight, or nearly."
        case .fisheye: "Action cameras, and lenses that see 120° or more."
        case .panorama: "Stitched pictures of all directions, twice as wide as high."
        }
    }
}
