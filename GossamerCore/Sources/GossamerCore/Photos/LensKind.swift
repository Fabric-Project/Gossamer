import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import os

/// What took the photos. Without a choice, Gossamer finds out itself.
public enum LensKind: String, CaseIterable, Sendable
{
    case automatic, normal, fisheye
    case panorama = "360"
}
