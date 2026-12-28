import AppKit
import GossamerCore
import SwiftUI
import UniformTypeIdentifiers

extension Session
{
    enum Phase
    {
        case choosing, working, finished
        case failed(String)
    }
}
