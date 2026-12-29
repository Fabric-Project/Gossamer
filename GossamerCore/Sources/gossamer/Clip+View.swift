import Foundation
import GossamerCore
import Metal

extension Clip
{
    struct View: Decodable { var name: String, heldOut: Bool, focal: [Float], rotation: [[Float]], translation: [Float] }
}
