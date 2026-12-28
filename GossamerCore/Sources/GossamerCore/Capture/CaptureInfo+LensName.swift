import CoreMedia
import Foundation
import simd

extension CaptureInfo
{
    public enum LensName: String, Codable, Sendable, CaseIterable { case wide, telephoto, ultraWide }
}
