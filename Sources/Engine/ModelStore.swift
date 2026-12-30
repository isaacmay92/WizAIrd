import CoreML
import Foundation

enum ModelStore {
    /// Set only by the build's self-test, which runs outside the app.
    static var folder: URL?
    static var forcedUnits: MLComputeUnits?

    static func url(_ name: String, _ ext: String) throws -> URL {
        if let folder { return folder.appendingPathComponent("\(name).\(ext)") }
        guard let url = Bundle.main.url(forResource: name, withExtension: ext) else {
            throw UpscaleError.missingModel
        }
        return url
    }

    static func load(_ name: String, units: MLComputeUnits) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = forcedUnits ?? units
        return try MLModel(contentsOf: url(name, "mlmodelc"), configuration: configuration)
    }
}
