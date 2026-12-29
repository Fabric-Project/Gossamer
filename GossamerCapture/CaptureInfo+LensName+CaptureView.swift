import AVFoundation
import GossamerCapture
import GossamerCore
import SwiftUI
import simd

extension CaptureInfo.LensName
{
    var title: String
    {
        switch self
        {
        case .wide: "Wide"
        case .telephoto: "Telephoto"
        case .ultraWide: "Ultra wide"
        }
    }
}
