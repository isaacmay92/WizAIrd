import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// A private copy of the chosen file, so it stays readable while the app works.
struct PickedFile: Transferable, Identifiable, Hashable {
    let url: URL
    var id: URL { url }
    var isVideo: Bool { UTType(filenameExtension: url.pathExtension)?.conforms(to: .audiovisualContent) ?? false }

    init(copying original: URL) throws {
        let folder = URL.temporaryDirectory.appending(path: "Picked-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        url = folder.appending(path: original.lastPathComponent)
        try FileManager.default.copyItem(at: original, to: url)
    }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { try PickedFile(copying: $0.file) }
        FileRepresentation(importedContentType: .image) { try PickedFile(copying: $0.file) }
    }

    /// Clears copies left from earlier sessions.
    static func removeOld() {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: .temporaryDirectory, includingPropertiesForKeys: nil)) ?? []
        files.forEach { try? FileManager.default.removeItem(at: $0) }
    }
}

struct StartView: View {
    @State private var selection: PhotosPickerItem?
    @State private var showFiles = false
    @State private var opening = false
    @State private var picked: PickedFile?
    @State private var message: String?

    var body: some View {
        NavigationStack {
            VStack(spacing: 14) {
                Spacer()
                Image(systemName: "wand.and.sparkles")
                    .font(.system(size: 64)).foregroundStyle(.tint)
                Text("WizAIrd").font(.largeTitle.bold())
                Text("Upscale and restore photos and videos with Stable Diffusion, entirely on this iPhone.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
                Spacer()
                if opening { ProgressView("Opening…") }
                if let message { Text(message).font(.footnote).foregroundStyle(.red) }
                PhotosPicker(selection: $selection, matching: .any(of: [.images, .videos]),
                             preferredItemEncoding: .current) {
                    Label("Choose from Photos", systemImage: "photo.on.rectangle").frame(maxWidth: .infinity)
                }
                .buttonStyle(.glassProminent)
                Button { showFiles = true } label: {
                    Label("Choose from Files", systemImage: "folder").frame(maxWidth: .infinity)
                }
                .buttonStyle(.glass)
            }
            .controlSize(.large)
            .disabled(opening)
            .padding(24)
            .navigationDestination(item: $picked) { file in
                if file.isVideo { VideoScreen(url: file.url) } else { PhotoScreen(url: file.url) }
            }
        }
        .task { PickedFile.removeOld() }
        .onChange(of: selection) { _, item in
            guard let item else { return }
            message = nil
            opening = true
            Task {
                do {
                    guard let file = try await item.loadTransferable(type: PickedFile.self) else {
                        throw UpscaleError.unreadable
                    }
                    picked = file
                } catch {
                    message = "That item couldn't be opened."
                }
                opening = false
                selection = nil
            }
        }
        .fileImporter(isPresented: $showFiles, allowedContentTypes: [.image, .mpeg4Movie, .quickTimeMovie]) { result in
            message = nil
            guard case .success(let url) = result else { return }
            opening = true
            Task {
                do {
                    picked = try await Task.detached {
                        let allowed = url.startAccessingSecurityScopedResource()
                        defer { if allowed { url.stopAccessingSecurityScopedResource() } }
                        return try PickedFile(copying: url)
                    }.value
                } catch {
                    message = "That file couldn't be opened."
                }
                opening = false
            }
        }
    }
}
