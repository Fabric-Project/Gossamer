import Foundation
import os

/// What went on, for finding out why something didn't. In Console it is under the subsystem graphics.fabric.gossamer. Debug builds also print it.
enum CaptureLog
{
    private static let log = Logger(subsystem: "graphics.fabric.gossamer", category: "capture")

    static func note(_ text: String)
    {
        log.notice("\(text, privacy: .public)")
        #if DEBUG
            print("[capture] \(text)")
        #endif
    }

    /// AVFoundation says "The operation could not be completed" to most things. The number inside tells more.
    static func describe(_ error: any Error) -> String
    {
        var parts = [error.localizedDescription]
        var next: NSError? = error as NSError
        while let one = next
        {
            parts.append("\(one.domain) \(one.code)")
            next = one.userInfo[NSUnderlyingErrorKey] as? NSError
        }
        return parts.joined(separator: ", ")
    }
}
