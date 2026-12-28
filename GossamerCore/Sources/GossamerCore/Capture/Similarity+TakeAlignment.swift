import CoreMedia
import Foundation
import GossamerTracking
import Metal
import Synchronization
import simd

extension Similarity
{
    static let identity = Similarity(scale: 1, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), translation: .zero)
    /// First `other`, then this
    func after(_ other: Similarity) -> Similarity
    {
        Similarity(scale: scale * other.scale, rotation: rotation * other.rotation, translation: applied(to: other.translation))
    }
    var inverse: Similarity
    {
        Similarity(scale: 1 / scale, rotation: rotation.inverse, translation: -rotation.inverse.act(translation) / scale)
    }
}
