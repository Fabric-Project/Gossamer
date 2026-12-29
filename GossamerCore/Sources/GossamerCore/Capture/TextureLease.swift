import CoreVideo

/// Keeps a frame's texture until the GPU is done with it. It must go back while its cache is certain to exist: if two threads let go of both at once, Core
/// Video crashes.
final class TextureLease: @unchecked Sendable
{ // Only the GPU's completion handler ends it.
    private var texture: CVMetalTexture?

    init(_ texture: CVMetalTexture)
    {
        self.texture = texture
    }

    func end()
    {
        texture = nil
    }
}
