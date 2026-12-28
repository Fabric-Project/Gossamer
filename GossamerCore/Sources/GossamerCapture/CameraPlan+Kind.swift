import GossamerCore

extension CameraPlan
{
    /// `lidar` is the wide camera with depth, so those two never run together.
    enum Kind: CaseIterable { case lidar, wide, telephoto, ultraWide }
}
