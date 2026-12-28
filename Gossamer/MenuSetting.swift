import SwiftUI

/// A setting on one line: its name on the left, a pop-up menu on the right. `text` is about the value that is chosen, and may be empty.
struct MenuSetting<Value: Hashable>: View
{
    let title: String
    @Binding var value: Value
    let all: [Value]
    let text: String
    let about: String
    let name: (Value) -> String

    init(
        _ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String
    )
    {
        self.title = title
        _value = value
        self.all = all
        self.text = text
        self.about = about
        self.name = name
    }

    var body: some View
    {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Text(title)
                    InfoButton(title: title, text: about)
                }
                if !text.isEmpty
                {
                    Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer()
            Picker(title, selection: $value) { ForEach(all, id: \.self) { Text(name($0)).tag($0) } }
                .pickerStyle(.menu).labelsHidden().fixedSize()
        }
    }
}
