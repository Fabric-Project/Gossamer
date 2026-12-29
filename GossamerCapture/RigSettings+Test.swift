#if DEBUG
    import Foundation
    import GossamerCapture

    extension RigSettings
    {
        /// To test on a phone from a Mac: `GOSSAMER_CAMERAS="3840x2160 3840x2160 30"` or, for one camera, `"4032x3024 none 30"`.
        /// Several, with commas between them, follow each other every 6 s.
        static let tests = (ProcessInfo.processInfo.environment["GOSSAMER_CAMERAS"] ?? "").split(separator: ",").compactMap {
            test(String($0))
        }

        private static func test(_ text: String) -> RigSettings?
        {
            let words = text.split(separator: " ").map(String.init)
            guard words.count == 3 else
            {
                return nil
            }
            var settings = RigSettings()
            settings.size = size(words[0])
            settings.secondSize = size(words[1])
            settings.second = words[1] == "none" ? .none : .ultraWide
            settings.frameRate = Int(words[2]) ?? settings.frameRate
            return settings
        }

        private static func size(_ text: String) -> PictureSize?
        {
            let sides = text.split(separator: "x").compactMap { Int($0) }
            return sides.count == 2 ? PictureSize(sides[0], sides[1]) : nil
        }
    }
#endif
