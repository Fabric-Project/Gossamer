import GossamerCore
import SwiftUI

/// One picture in a list of photos: the photo, or next to it what LiDAR measured, if it did
struct PhotoTile: Hashable
{
    var photo: Int, isDepth = false

    static func all(_ shown: [Int], of photos: [PhotoInfo]) -> [PhotoTile]
    {
        shown.flatMap { i in
            photos.indices.contains(i) && photos[i].hasDepth
                ? [PhotoTile(photo: i), PhotoTile(photo: i, isDepth: true)] : [PhotoTile(photo: i)]
        }
    }
}
