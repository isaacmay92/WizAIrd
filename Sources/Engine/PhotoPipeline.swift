import CoreGraphics
import CoreML
import Foundation

/// Picks the largest size and most passes that finish inside the time limit on this phone.
struct DiffusionPlan {
    static let limit = 28.0 * 60        // leaves a margin below 30 minutes
    static let maxPixels = 12_600_000.0
    static let bestSteps = 16
    static let fewestSteps = 8

    let width: Int
    let height: Int
    let steps: Int
    let seconds: Double

    /// Learned from each finished picture. The starting value is a cautious guess for an A15.
    static var secondsPerTile: Double {
        get {
            let saved = UserDefaults.standard.double(forKey: "secondsPerTile")
            return saved > 0 ? saved : 1.2
        }
        set { UserDefaults.standard.set(newValue, forKey: "secondsPerTile") }
    }

    static func estimate(width: Int, height: Int, steps: Int) -> Double {
        // Loading, enlarging, then reading and writing each tile.
        90 + Double(DiffusionRefiner.tileCount(width: width, height: height)) * (Double(steps) * secondsPerTile + 3)
    }

    init(source: CGSize, scale: Int) {
        let pixels = max(source.width * source.height, 1)
        var factor = min(Double(scale), (Self.maxPixels / pixels).squareRoot())
        while true {
            let width = max(Int((source.width * factor).rounded()), 1)
            let height = max(Int((source.height * factor).rounded()), 1)
            let steps = stride(from: Self.bestSteps, through: Self.fewestSteps, by: -1).first {
                Self.estimate(width: width, height: height, steps: $0) <= Self.limit
            }
            if steps != nil || max(width, height) <= 512 {
                self.width = width
                self.height = height
                self.steps = steps ?? Self.fewestSteps
                seconds = Self.estimate(width: width, height: height, steps: self.steps)
                return
            }
            factor *= 0.95
        }
    }
}

enum PhotoPipeline {
    /// Enlarges with Real-ESRGAN, then redraws detail with Stable Diffusion. Call off the main thread.
    static func diffuse(
        _ image: CGImage, plan: DiffusionPlan, strength: Double, seed: UInt64 = 1, limit: Double? = 29 * 60,
        progress: (UpscaleProgress) -> Void
    ) throws -> CGImage {
        let deadline = limit.map { Date().addingTimeInterval($0) }
        progress(.init(fraction: 0, text: "Enlarging…"))
        let base = try autoreleasepool { () throws -> CGImage in
            let ratio = Double(plan.width) / Double(image.width)
            var larger = image
            if ratio > 1.05 {
                let model = try Upscaler.loadModel(.best)
                larger = try Upscaler.upscale(image, scale: ratio > 2 ? 4 : 2, model: model) {
                    progress(.init(fraction: $0 * 0.05, text: "Enlarging…"))
                }
            }
            return try resize(larger, width: plan.width, height: plan.height)
        }
        try Task.checkCancellation()
        let refined = try DiffusionRefiner.refine(
            base, settings: .init(strength: strength, steps: plan.steps, seed: seed, deadline: deadline),
            measured: { DiffusionPlan.secondsPerTile = $0 },
            progress: { progress(.init(fraction: 0.05 + $0.fraction * 0.95, text: $0.text, secondsLeft: $0.secondsLeft)) })
        return try Upscaler.restoringAlpha(refined, from: image, space: refined.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!)
    }

    /// Sharp but adds nothing that isn't suggested by the original.
    static func faithful(
        _ image: CGImage, scale: Int, progress: (UpscaleProgress) -> Void
    ) throws -> CGImage {
        progress(.init(fraction: 0, text: "Loading model…"))
        let model = try Upscaler.loadModel(.faithful)
        let began = Date()
        return try Upscaler.upscale(image, scale: scale, model: model) { value in
            let left = value > 0.02 ? Date().timeIntervalSince(began) * (1 - value) / value : nil
            progress(.init(fraction: value, text: "Upscaling…", secondsLeft: left))
        }
    }

    static func resize(_ image: CGImage, width: Int, height: Int) throws -> CGImage {
        if image.width == width && image.height == height { return image }
        let space = image.colorSpace.flatMap { $0.model == .rgb && $0.supportsOutput ? $0 : nil }
            ?? CGColorSpace(name: CGColorSpace.sRGB)!
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw UpscaleError.memory }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        guard let result = context.makeImage() else { throw UpscaleError.memory }
        return result
    }
}
