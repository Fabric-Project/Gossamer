import Foundation
import GossamerCore
import Metal
import QuartzCore
import Synchronization

@available(iOS 18, *) extension SplatEngine
{
    enum Work: Sendable
    {
        case photos([PhotoInfo], SplatSettings)
        #if os(macOS) // Moving splats are only made on Macs.
            case movies(MovieSet, MovieSettings)
        #endif
    }
}
