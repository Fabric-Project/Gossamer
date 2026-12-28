import Foundation

extension SplatModel
{
    /// See `SplatFileWriter`.
    func writePLY(to url: URL, look: PPISP.Settings? = nil, degree: Int = 3) throws
    {
        try SplatFileWriter(model: self, look: look, degree: degree).write(to: url)
    }
}
