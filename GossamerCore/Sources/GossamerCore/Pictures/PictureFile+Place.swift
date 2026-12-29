extension PictureFile
{
    /// Where a picture is, in bytes
    struct Place: Hashable, Sendable
    {
        var offset, length: Int
    }
}
