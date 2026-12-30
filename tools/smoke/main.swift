// Runs the app's real diffusion engine on a Mac during the build, on one small picture.
import CoreGraphics
import CoreML
import Foundation
import UniformTypeIdentifiers

let arguments = CommandLine.arguments
ModelStore.folder = URL(fileURLWithPath: arguments[1])
ModelStore.forcedUnits = .cpuOnly
let source = URL(fileURLWithPath: arguments[2])
do {
    let image = try Upscaler.open(source)
    let plan = DiffusionPlan(source: CGSize(width: image.width, height: image.height), scale: 4)
    print("Plan: \(plan.width) x \(plan.height), \(plan.steps) passes, \(Int(plan.seconds)) s on the phone")
    var last = ""
    let result = try PhotoPipeline.diffuse(image, plan: plan, strength: 0.35, limit: 25 * 60) {
        if $0.text != last {
            last = $0.text
            print("\(Int($0.fraction * 100))% \(last)")
            fflush(stdout)
        }
    }
    try Upscaler.write(result, to: URL(fileURLWithPath: arguments[3]), type: .png, metadataFrom: source)
    print("Finished \(result.width) x \(result.height)")
} catch {
    print("Self-test failed: \(error)")
    exit(1)
}
