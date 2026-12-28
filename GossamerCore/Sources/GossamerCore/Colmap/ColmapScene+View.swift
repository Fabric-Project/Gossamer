import Foundation

extension ColmapScene
{
    public struct View: Sendable
    {
        public var url: URL
        public var camera: Camera

        public init(url: URL, camera: Camera)
        {
            self.url = url
            self.camera = camera
        }
    }
}

extension ColmapScene
{
}
