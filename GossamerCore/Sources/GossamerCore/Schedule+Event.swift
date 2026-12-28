import Foundation

extension Schedule
{
    enum Event: Equatable, Sendable
    {
        /// Splits, clones and prunes splats by how well they fit the detail in the photos.
        case structure
        /// Splits splats with large gradients in two along their longest axis.
        case longAxisSplit
        case opacityDecay
        case prune
    }
}
