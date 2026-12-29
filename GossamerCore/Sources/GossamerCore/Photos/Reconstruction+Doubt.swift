import Foundation
import Metal
import simd

extension Reconstruction
{
    /// Why a photo that was used may still harm the splat.
    public enum Doubt: Sendable, Equatable
    {
        /// Few points hold it in place, so it may be slightly off.
        case fewPoints
        /// Far brighter or darker than the others. Evening that out costs detail.
        case exposure
        /// Its camera came from a file, but the photo shows something else than that camera would.
        case misplaced
    }
}
