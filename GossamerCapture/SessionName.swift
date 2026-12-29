import Foundation

/// How the next session is called unless someone types something else: like the last one of today, or else today's date.
enum SessionName
{
    private static let nameKey = "session", dayKey = "sessionDay"

    static var suggestion: String
    {
        let store = UserDefaults.standard
        guard let day = store.object(forKey: dayKey) as? Date, Calendar.current.isDateInToday(day), let name = store.string(forKey: nameKey)
        else
        {
            return today
        }
        return name
    }

    static func remember(_ name: String)
    {
        UserDefaults.standard.set(name, forKey: nameKey)
        UserDefaults.standard.set(Date(), forKey: dayKey)
    }

    /// `text` without spaces around it, or today's date if nothing is left
    static func from(_ text: String) -> String
    {
        let name = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? today : name
    }

    /// Such as "Dec 28"
    private static var today: String { Date().formatted(.dateTime.day().month(.abbreviated)) }
}
