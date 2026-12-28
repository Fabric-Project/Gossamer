extension SavedCameras
{
    /// What is known about a placed photo besides its camera. Has the name that COLMAP's files use.
    struct Picture: Codable, Sendable
    {
        var name: String
        var support: Int
        var gain: [Float]
    }
}
