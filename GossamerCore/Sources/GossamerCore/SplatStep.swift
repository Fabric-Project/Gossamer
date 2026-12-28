import Foundation
import Metal
import simd

public enum SplatStep: Int, CaseIterable, Sendable { case findingCameras, placingPhotos, training }
