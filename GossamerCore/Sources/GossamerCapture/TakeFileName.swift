import Foundation
import GossamerCore

/// How the movie of one phone is called: "Test-Scene-vPhone-Take-1" in a session, or by date and phone.
struct TakeFileName
{
    let info: CaptureInfo
    /// Whether another phone in the session has the same name, so that only its number tells them apart
    var sharesName = false

    var text: String
    {
        guard let session = info.session, let number = info.takeNumber else
        {
            return dated
        }
        let phone = sharesName ? "\(info.phoneName) \(tag)" : info.phoneName
        return "\(Self.sessionWords(session))-\(Self.words(phone, orElse: "iPhone"))-Take-\(number)"
    }

    /// A place in `folder` where nothing is yet, for a take must never replace another.
    func freePlace(in folder: URL) -> URL
    {
        let first = folder.appending(path: text + ".mov")
        let more = (2...).lazy.map { folder.appending(path: "\(text)-\($0).mov") }
        return Self.isFree(first) ? first : more.first(where: Self.isFree)!
    }

    /// "test scene" as "Test-Scene"
    static func sessionWords(_ session: String) -> String
    {
        words(session, orElse: "Session").split(separator: "-").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: "-")
    }

    private var tag: Substring { info.phone.uuidString.prefix(4) }

    /// Phones of one take sort together, and never have the same name.
    private var dated: String
    {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "yyyy-MM-dd HH-mm-ss"
        let name = info.phoneName.filter { $0.isLetter || $0.isNumber || $0 == " " || $0 == "-" }
        return "\(format.string(from: info.date)) \(name) \(tag)"
    }

    private static func words(_ text: String, orElse other: String) -> String
    {
        let words = text.filter { !"'’".contains($0) }.split { !$0.isLetter && !$0.isNumber }
        return words.isEmpty ? other : words.joined(separator: "-")
    }

    private static func isFree(_ url: URL) -> Bool
    {
        !FileManager.default.fileExists(atPath: url.path)
    }
}
