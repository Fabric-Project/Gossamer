import Foundation
import GossamerCore
import Testing

@testable import GossamerCapture

@Suite struct SessionTests
{
    private func info(phone: String, session: String? = nil, number: Int? = nil) -> CaptureInfo
    {
        var info = CaptureInfo(
            take: UUID(), phone: UUID(uuidString: "BD7F0000-0000-0000-0000-000000000000")!, phoneName: phone, model: "iPhone15,2",
            isMain: true, start: 0, clockError: 0, date: Date(timeIntervalSince1970: 0), lenses: [])
        info.session = session
        info.takeNumber = number
        return info
    }

    private func temporaryStore() throws -> (UserDefaults, String)
    {
        let name = "SessionTests-\(UUID().uuidString)"
        return (try #require(UserDefaults(suiteName: name)), name)
    }

    @Test(arguments: [
        ("test scene", "vPhone", "Test-Scene-vPhone-Take-3"),
        ("Dec 28", "claudePhone", "Dec-28-claudePhone-Take-3"),
        ("28. Dez.", "Anna’s iPhone", "28-Dez-Annas-iPhone-Take-3"),
        ("a/b: ../c", "x\\y", "A-B-C-x-y-Take-3"),
        ("🎬", "📱", "Session-iPhone-Take-3")
    ])
    func moviesOfASessionAreNamedAfterIt(session: String, phone: String, expected: String)
    {
        #expect(TakeFileName(info: info(phone: phone, session: session, number: 3)).text == expected)
    }

    @Test func phonesWithTheSameNameKeepApart()
    {
        let name = TakeFileName(info: info(phone: "iPhone X", session: "test", number: 1), sharesName: true)
        #expect(name.text == "Test-iPhone-X-BD7F-Take-1")
    }

    @Test func withoutASessionTheDateNamesTheMovie()
    {
        let name = TakeFileName(info: info(phone: "vPhone")).text
        #expect(name.hasSuffix(" vPhone BD7F"))
        #expect(name.count == "1970-01-01 00-00-00 vPhone BD7F".count)
    }

    @Test func noTakeReplacesAnother() throws
    {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let name = TakeFileName(info: info(phone: "vPhone", session: "test", number: 1))
        for expected in ["Test-vPhone-Take-1.mov", "Test-vPhone-Take-1-2.mov", "Test-vPhone-Take-1-3.mov"]
        {
            let place = name.freePlace(in: folder)
            #expect(place.lastPathComponent == expected)
            try Data().write(to: place)
        }
    }

    @Test func takesCountOnWhoeverLeads() throws
    {
        let (store, name) = try temporaryStore()
        defer { store.removePersistentDomain(forName: name) }
        #expect(TakeCounter(store: store).next(in: "test scene").number == 1)
        TakeCounter(store: store).heard(Take.Label(session: "test scene", number: 4))
        TakeCounter(store: store).heard(Take.Label(session: "test scene", number: 2))
        #expect(TakeCounter(store: store).next(in: "Test Scene") == Take.Label(session: "Test Scene", number: 5))
        #expect(TakeCounter(store: store).next(in: "another").number == 1)
    }

    @Test func aPhoneHasJoinedOnceItIsInStep()
    {
        var attendance = Attendance()
        var status = RigStatus(name: "claudePhone")
        #expect(attendance.update(["a": status]).isEmpty)
        status.clockError = 300_000
        #expect(attendance.update(["a": status]) == [.joined("claudePhone")])
        #expect(attendance.update(["a": status]).isEmpty)
        #expect(attendance.update([:]) == [.left("claudePhone")])
        #expect(attendance.update(["a": status]) == [.joined("claudePhone")])
    }

    @Test func shortNamesKeepWholeCharacters()
    {
        #expect("vPhone".shortened(toBytes: 40) == "vPhone")
        #expect("aé👩‍👩‍👧".shortened(toBytes: 10) == "aé")
    }
}
