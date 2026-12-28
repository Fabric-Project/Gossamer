import Foundation
import Metal
import simd

extension GossamerError: LocalizedError
{
    public var errorDescription: String?
    {
        switch self
        {
        case .unsupportedDevice: "Gossamer needs a Mac with Apple silicon."
        case .gpu(let reason) where reason.contains("memory"): "This Mac ran out of memory. Try a smaller training size or fewer photos."
        case .gpu(let reason): "The graphics processor reported a problem: \(reason)"
        case .scene(let reason): reason.prefix(1).uppercased() + reason.dropFirst() + (reason.hasSuffix(".") ? "" : ".")
        case .model: "This copy of Gossamer is incomplete. Please install it again."
        }
    }
}
