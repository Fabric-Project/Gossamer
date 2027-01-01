import Foundation
import Network

struct MacAdvertisement: Equatable, Sendable
{
    let name: String
    let instance: UUID?
    let pairingID: UUID?
    let streaming: Bool

    init?(_ result: NWBrowser.Result)
    {
        guard case .service(let name, _, _, _) = result.endpoint else { return nil }
        self.name = name
        if case .bonjour(let record) = result.metadata
        {
            streaming = record["trailer"] == "sha256"
            instance = record["instance"].flatMap(UUID.init(uuidString:))
            pairingID = record["pair"].flatMap(UUID.init(uuidString:))
            if record["pair"] != nil && (instance == nil || pairingID == nil) { return nil }
        }
        else
        {
            streaming = false
            instance = nil
            pairingID = nil
        }
    }
}
