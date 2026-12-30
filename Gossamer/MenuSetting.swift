import SwiftUI

/// A setting with a pop-up menu, either right after its name or, if `isSpread`, at the other end of the line. `text` is about the value that is chosen, and may be empty.
struct MenuSetting<Value: Hashable>: View
{
    let title: String
    @Binding var value: Value
    let all: [Value]
    let text: String
    let about: String
    let isSpread: Bool
    /// Only the menu, for what the setting is about can still be asked
    let isDisabled: Bool
    let name: (Value) -> String

    init(
        _ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, isSpread: Bool = false, isDisabled: Bool = false,
        name: @escaping (Value) -> String
    )
    {
        self.title = title
        _value = value
        self.all = all
        self.text = text
        self.about = about
        self.isSpread = isSpread
        self.isDisabled = isDisabled
        self.name = name
    }

    var body: some View
    {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                if isSpread
                {
                    Text(title)
                    info
                    Spacer()
                    menu
                }
                else
                {
                    Text(title + ":")
                    menu
                    info
                }
            }
            if !text.isEmpty
            {
                Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var info: some View { InfoButton(title: title, text: about) }

    private var menu: some View
    {
        Picker(title, selection: $value) { ForEach(all, id: \.self) { Text(name($0)).tag($0) } }
            .pickerStyle(.menu).labelsHidden().fixedSize().disabled(isDisabled)
    }
}
