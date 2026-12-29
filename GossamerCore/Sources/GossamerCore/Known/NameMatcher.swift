import Foundation

/// Finds out which photo is meant by which name in a file from another tool.
enum NameMatcher
{
    /// The name's place for each file, by the file's place. Never uses one twice. `isGuess` if only a part of the names agrees, as with
    /// another take of the same cameras: take12_cam07 and take13_cam07.
    static func match(_ files: [String], to names: [String]) -> (places: [Int: Int], isGuess: Bool)
    {
        let depth = names.map { $0.split(separator: "/").count }.max() ?? 1
        let ways: [(String) -> String] = [{ path(of: $0, depth) }, { path(of: $0, 1) }, { stem(of: $0) }]
        // The strictest way wins if it finds as many.
        let found = ways.map { way in pairs(files.map(way), names.map(way)) }.reduce([:]) { $1.count > $0.count ? $1 : $0 }
        if !found.isEmpty
        {
            return (found, false)
        }
        let guessed = pairs(telling(files), telling(names))
        // Parts of names agree by chance, so all have to.
        return guessed.count == min(files.count, names.count) ? (guessed, true) : ([:], false)
    }

    /// Of files that go by the same name in several folders, such as images and images_2, those in the folder that knows most of `names`
    static func withoutCopies(_ files: [URL], of names: [String]) -> [URL]
    {
        let wanted = Set(names.map { path(of: $0, 1) })
        let groups = Dictionary(grouping: files) { $0.deletingLastPathComponent().path }
        let ranked = groups.sorted {
            let counts = ($0.value.count { wanted.contains(path(of: $0.path, 1)) }, $1.value.count { wanted.contains(path(of: $0.path, 1)) })
            return counts.0 == counts.1 ? $0.key.localizedStandardCompare($1.key) == .orderedAscending : counts.0 > counts.1
        }
        // With folders in the names, the same file name may well mean different photos.
        guard ranked.count > 1, names.allSatisfy({ !$0.contains("/") }) else
        {
            return files
        }
        var seen = Set<String>()
        let kept = Set(ranked.flatMap { $0.value.filter { seen.insert(stem(of: $0.path)).inserted } })
        return files.filter(kept.contains)
    }

    private static func pairs(_ files: [String], _ names: [String]) -> [Int: Int]
    {
        let places = Dictionary(grouping: names.indices) { names[$0] }
        let own = Dictionary(grouping: files.indices) { files[$0] }
        return own.reduce(into: [:]) { pairs, entry in
            if !entry.key.isEmpty, entry.value.count == 1, let place = places[entry.key], place.count == 1
            {
                pairs[entry.value[0]] = place[0]
            }
        }
    }

    private static func path(of name: String, _ depth: Int) -> String
    {
        name.split(separator: "/").suffix(depth).joined(separator: "/").lowercased()
    }

    private static func stem(of name: String) -> String
    {
        ((name as NSString).lastPathComponent as NSString).deletingPathExtension.lowercased()
    }

    /// What tells each name from the others: the words that not all of them have
    private static func telling(_ names: [String]) -> [String]
    {
        let words = names.map { name in
            Array(path(of: (name as NSString).deletingPathExtension, 2).split { !$0.isLetter && !$0.isNumber })
        }
        let common = words.dropFirst().reduce(Set(words.first ?? [])) { $0.intersection($1) }
        return words.map { $0.filter { !common.contains($0) }.joined(separator: " ") }
    }
}
