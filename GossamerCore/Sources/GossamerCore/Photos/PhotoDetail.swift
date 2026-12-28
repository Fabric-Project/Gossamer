import AVFoundation
import Foundation
import ImageIO

/// Something a file says about a photo or movie, to show.
public struct PhotoDetail: Sendable, Identifiable
{
    public var name, value: String
    public var id: String { name }
}
