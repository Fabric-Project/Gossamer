import AVFoundation
import CoreVideo
import Metal

extension FrameScorer
{
    struct Batch { var commands: MTLCommandBuffer, first, count: Int, frames: [CVPixelBuffer], textures: [CVMetalTexture] }
}
