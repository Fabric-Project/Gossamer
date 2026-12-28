import Foundation

extension Trainer
{
    /// Saves the splats as a .ply file.
    public func write(to url: URL) throws
    {
        let degree = min(max(options.degree, 0), 3)
        try state.model.writePLY(to: url, look: cameras?.look, degree: degree)
    }
}
