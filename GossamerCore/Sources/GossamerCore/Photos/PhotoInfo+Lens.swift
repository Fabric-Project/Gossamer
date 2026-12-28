import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

extension PhotoInfo
{
    /// Photos with equal settings were taken with the same lens, zoom and crop, so one description of the lens fits them all.
    struct Lens: Hashable, Sendable
    {
        var width, height: Int
        /// Camera and lens, if the file names them
        var model: String
        /// The movie, for those from one
        var movie = ""
        var track: CMPersistentTrackID?
        var focalLength, focalLength35: Double
        /// Whether flat pictures were cut from it. Width and height are always those of the whole photo.
        var isCut = false
    }
}
