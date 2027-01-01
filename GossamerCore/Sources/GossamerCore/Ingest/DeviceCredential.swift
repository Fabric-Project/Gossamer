import Foundation
import Security

/// Local to this installation. Neither a backup nor iCloud should clone a rig identity.
public enum DeviceCredential: String
{
    case leadIdentity, rememberedMac, receiverIdentity

    private var query: [String: Any]
    {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "graphics.fabric.gossamer.capture",
            kSecAttrAccount as String: rawValue,
            kSecUseDataProtectionKeychain as String: true
        ]
    }

    public func read() throws -> Data?
    {
        var request = query
        request[kSecReturnData as String] = true
        var result: CFTypeRef?
        let status = SecItemCopyMatching(request as CFDictionary, &result)
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess, let data = result as? Data else { throw ShootError("Couldn’t read the Keychain.") }
        return data
    }

    public func save(_ data: Data) throws
    {
        var item = query
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        item[kSecValueData as String] = data
        var status = SecItemAdd(item as CFDictionary, nil)
        if status == errSecDuplicateItem
        {
            status = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        }
        guard status == errSecSuccess else { throw ShootError("Couldn’t save to the Keychain.") }
    }

    public func forget() throws
    {
        let status = SecItemDelete(query as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else { throw ShootError("Couldn’t remove the Keychain entry.") }
    }
}
