/// A picture that may be in memory or in a file
struct StoredPicture: Sendable
{
    var pixels: TargetPixels
    var width, height: Int
}
