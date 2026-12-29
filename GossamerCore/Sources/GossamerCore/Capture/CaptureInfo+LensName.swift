import CoreMedia
import Foundation
import simd

extension CaptureInfo
{
    public enum LensName: String, Codable, Sendable, CaseIterable
    {
        case wide, telephoto, ultraWide

        /// As people call it
        public var title: String
        {
            switch self
            {
            case .wide: "Wide"
            case .telephoto: "Telephoto"
            case .ultraWide: "Ultra Wide"
            }
        }
    }
}
