/// Where known points put a group of photos.
struct LocatedGroup
{
    /// Of its first photo
    var camera: Camera
    /// How many of its details agree
    var details: Int
    /// Whether that is somewhere else than it was
    var moved: Bool
}
