//
//  ParityTests.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//
//  The port against Meta's own code. Needs the weights and the output of
//  Tools/reference.py:
//
//      FISSION_WEIGHTS=<folder of stems-fission-*> FISSION_REFERENCE=<folder> swift test -c release -Xswiftc -enable-testing --filter ParityTests
//

import Foundation
import MLX
import Testing
@testable import StemFission

private let environment = ProcessInfo.processInfo.environment
private let weights = environment["FISSION_WEIGHTS"].map { URL(fileURLWithPath: $0) }
private let reference = environment["FISSION_REFERENCE"].map { URL(fileURLWithPath: $0) }

private func has(_ file: String) -> Bool {
    weights != nil && reference.map { FileManager.default.fileExists(atPath: $0.appendingPathComponent(file).path) } == true
}

private func floats(_ file: String) throws -> [Float] {
    try Data(contentsOf: #require(reference).appendingPathComponent(file)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

private func halves(_ x: [Float]) -> [[Float]] { [Array(x[..<(x.count / 2)]), Array(x[(x.count / 2)...])] }

/// How far `x` is from `truth`, in decibels below it.
private func decibels(_ x: [Float], from truth: [Float]) -> Double {
    let signal = truth.reduce(0.0) { $0 + Double($1) * Double($1) }
    let error = zip(x, truth).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
    return 10 * log10(signal / max(error, 1e-30))
}

@Suite(.serialized) struct ParityTests {

    /// One 8-second chunk and one pass: every stem the networks make.
    @Test(arguments: FissionModel.allCases) func chunkMatchesMeta(model: FissionModel) async throws {
        guard has("\(model)-chunk.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(model.folderName)
        let separator = try FissionSeparator(model, folder: folder, options: FissionOptions(stems: ["vocals"], quality: .medium))
        let chunk = halves(try floats("chunk.f32")), truth = try floats("\(model)-chunk.f32")
        GPU.resetPeakMemory()
        let started = Date()
        let stems = try await separator.chunk(chunk)
        let took = Date().timeIntervalSince(started)
        #expect(stems.count * 2 * chunk[0].count == truth.count)
        for (index, name) in FissionSeparator.needed(model, for: ["vocals"]).flatMap(\.stems).enumerated() {
            let size = 2 * chunk[0].count, stem = stems[index].flatMap { $0 }
            let difference = decibels(stem, from: Array(truth[index * size..<(index + 1) * size]))
            print("\(model) \(name): \(String(format: "%.1f", difference)) dB")
            #expect(difference > 45)
        }
        print("\(model): \(String(format: "%.2f", took)) s, peak \(String(format: "%.1f", Double(Memory.peakMemory) / 1e9)) GB")
    }

    /// Three passes, each starting from the last one's answer.
    @Test func refinementMatchesMeta() async throws {
        guard has("large-refined.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(FissionModel.large.folderName)
        let separator = try FissionSeparator(.large, folder: folder, options: FissionOptions(stems: ["vocals"], quality: .high))
        #expect(separator.passes == 3 && separator.overlap == 2)
        let vocals = try await separator.chunk(halves(try floats("chunk.f32")))[0].flatMap { $0 }
        let difference = decibels(vocals, from: try floats("large-refined.f32"))
        print("large vocals, three passes: \(String(format: "%.1f", difference)) dB")
        #expect(difference > 45)
    }

    /// A whole clip at another rate: resampling, chunking and fades.
    @Test(arguments: [FissionModel.small, .dereverb]) func songMatchesMeta(model: FissionModel) async throws {
        guard has("\(model)-song-vocals.f32") else { return }
        let folder = try #require(weights).appendingPathComponent(model.folderName)
        let song = halves(try floats("song.f32"))
        let options = FissionOptions(stems: ["vocals"], quality: .medium)
        let made = try await FissionSeparator(model, folder: folder, options: options).separate(song, sampleRate: 48_000)
        #expect(made.stems.map(\.name) == ["vocals"])
        let vocals = try #require(made["vocals"])
        #expect(vocals.map(\.count) == song.map(\.count))
        let difference = decibels(vocals.flatMap { $0 }, from: try floats("\(model)-song-vocals.f32"))
        print("\(model), whole clip at 48 kHz: \(String(format: "%.1f", difference)) dB")
        #expect(difference > 45)
    }
}
