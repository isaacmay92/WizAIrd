import Foundation
import Photos
import SwiftUI

enum Saving {
    struct Denied: LocalizedError {
        var errorDescription: String? { "Allow WizAIrd to add photos in Settings, then try again." }
    }

    static func toPhotos(_ file: URL, video: Bool) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { throw Denied() }
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetCreationRequest.forAsset().addResource(with: video ? .video : .photo, fileURL: file, options: nil)
        }
    }
}

func spoken(_ seconds: Double) -> String {
    if seconds < 60 { return "\(max(Int(seconds), 1)) s" }
    let minutes = Int((seconds / 60).rounded())
    if minutes < 60 { return "\(minutes) min" }
    if minutes < 48 * 60 { return "\(minutes / 60) h \(minutes % 60) min" }
    return "\(minutes / 1440) days"
}

struct WorkingView: View {
    let progress: UpscaleProgress
    let onStop: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            ProgressView(value: min(max(progress.fraction, 0), 1))
            Text(progress.text + (progress.secondsLeft.map { "\nAbout \(spoken($0)) left" } ?? ""))
                .font(.callout.monospacedDigit()).multilineTextAlignment(.center)
            Text("Keep WizAIrd open and the phone plugged in. It will get warm.")
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Button("Stop", role: .destructive, action: onStop).buttonStyle(.glass)
        }
    }
}
