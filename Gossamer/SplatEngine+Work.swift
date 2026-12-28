import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension SplatEngine
{
    /// With cameras, if they are known already
    enum Work: Sendable
    {
        case photos([PhotoInfo], SplatSettings, Reconstruction?)
        #if os(macOS) // Moving splats are only made on Macs.
            case movies(MovieSet, MovieSettings, Reconstruction?)
        #endif
    }
}
