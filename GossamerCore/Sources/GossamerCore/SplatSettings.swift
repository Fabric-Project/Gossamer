import Foundation
import Metal
import simd

/// What the user can choose.
public struct SplatSettings: Sendable
{
    /// Longest side in pixels of the photos to train on, nil for full size. Larger is sharper, slower and takes more memory.
    /// Finding cameras does not depend on it.
    public var longestSide: Int? = 1600
    /// How many details are compared to find the cameras.
    public var matches = MatchCount.fast
    /// How often photos that could not be tied to the rest are placed again.
    public var retries = 1
    public var training = {
        var o = TrainingOptions()
        o.learnsCameras = true
        return o
    }()
    /// How many photos the network looks at to guess the first cameras, or nil for what suits it
    public var core: Int?
    /// Longest side of the photos in which details are compared
    public var matchingSize = 1600
    /// Movies of Gossamer Capture bring LiDAR's depth along. It adds points to start from, and keeps splats where it saw a surface.
    public var usesLidar = true
    /// How much it counts if splats are nearer or farther than LiDAR says, see `TrainingOptions.depth`
    public var lidarWeight: Float = 0.5
    /// Without LiDAR, looks for points where matching found none, by the depth at which nearby photos show the same. See `DepthSearch`.
    public var searchesDepth = true
    /// The same movies tell how the phone was turned, which helps to find the cameras.
    public var usesMotion = true
    /// Whether to start from where the phone found itself to be, which skips the network
    public var usesPoses = true
    /// Keeps some photos out of training, to see how well the splat shows views it never learned from
    public var holdsOut = false
    public init() {}

    /// For an iPhone, where an app gets about 3 GB of memory
    public static var phone: SplatSettings
    {
        var settings = SplatSettings()
        settings.longestSide = 960
        settings.core = 32
        settings.matchingSize = 1200
        settings.training.mostSplats = 500_000
        return settings
    }
}
