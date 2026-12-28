import Foundation
import Metal
import MetalPerformanceShadersGraph

extension PPISPController
{
    struct Example
    {
        /// RGB of what the splats show, and of the photo
        var image, photo: [Float]
        /// In stops, compared with the other photos, if the files tell
        var exposure: Float
    }
}
