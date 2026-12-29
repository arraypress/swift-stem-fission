//
//  PartsTests.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//
//  The parts that need no weights.
//

import Foundation
import MLX
import Testing
@testable import StemFission

@Suite(.serialized) struct PartsTests {

    static func noise(_ count: Int, seed: UInt64 = 1) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(Int32(truncatingIfNeeded: state >> 32)) / Float(Int32.max) * 0.5
        }
    }

    @Test func spectrumComesBackAsItWent() {
        let samples = 20_000, x = Self.noise(2 * samples), transform = SpectrumTransform()
        let spectrum = transform(MLXArray(x, [2, samples]))
        #expect(spectrum.shape == [2, samples / 441 + 1, 1025])
        let back = transform.inverse(spectrum, samples: samples).asArray(Float.self)
        #expect(zip(x, back).allSatisfy { abs($0 - $1) < 1e-5 })
    }

    @Test func mirroringLeavesOutTheEdgeItself() {
        #expect(ChunkPlan.mirrored([1, 2, 3, 4], by: 2) == [3, 2, 1, 2, 3, 4, 3, 2])
        #expect(SpectrumTransform.mirrored(MLXArray([1, 2, 3, 4] as [Float], [1, 4]), by: 2).asArray(Float.self) == [3, 2, 1, 2, 3, 4, 3, 2])
    }

    @Test(arguments: [1, 2, 3, 4, 16], [true, false]) func everyMomentIsCovered(overlap: Int, extends: Bool) {
        for samples in [1, 1000, ChunkPlan.length, ChunkPlan.length + 1, 3_000_001] {
            let plan = ChunkPlan(samples: samples, overlap: overlap, extendsEdges: extends)
            let end = samples + 2 * plan.padding
            var weight = [Float](repeating: 0, count: end)
            for start in plan.starts {
                let stop = min(start + ChunkPlan.length, end)
                let window = ChunkPlan.window(stop - start, isFirst: start == 0, isLast: stop == end, fades: overlap > 1)
                for i in window.indices { weight[start + i] += window[i] }
            }
            #expect(weight[plan.padding..<plan.padding + samples].allSatisfy { $0 > 0 }, "\(samples)")
        }
    }

    @Test func windowsFadeOnlyInsideTheSong() {
        let middle = ChunkPlan.window(ChunkPlan.length, isFirst: false, isLast: false)
        #expect(middle.first == 0 && middle.last == 0 && middle[ChunkPlan.length / 2] == 1)
        #expect(ChunkPlan.window(ChunkPlan.length, isFirst: true, isLast: true).allSatisfy { $0 == 1 })
    }

    @Test func resamplingKeepsATone() {
        func tone(_ rate: Int) -> [Float] { (0..<rate).map { Float(sin(2 * Double.pi * 440 * Double($0) / Double(rate))) } }
        let out = Resampler.forSongs(from: 48_000, to: 44_100)(MLXArray(tone(48_000), [1, 48_000])).asArray(Float.self)
        #expect(out.count == 44_100)
        #expect(zip(out, tone(44_100)).dropFirst(500).dropLast(500).allSatisfy { abs($0 - $1) < 1e-3 })
    }

    @Test func melScaleGoesThereAndBack() {
        for hertz in [0.0, 440, 999, 1000, 5000, 12_000] { #expect(abs(MelFilters.hertz(MelFilters.mel(hertz)) - hertz) < 1e-6) }
        #expect(abs(MelFilters.mel(1000) - 15) < 1e-12)
    }

    @Test func onlyTheNetworksNeededRun() {
        func files(_ model: FissionModel, _ stems: [String]) -> [String] { FissionSeparator.needed(model, for: stems).map(\.file) }
        #expect(files(.large, ["vocals"]) == ["vocals"])
        #expect(files(.large, ["bass", "vocals"]) == ["vocals", "bass"])
        #expect(files(.large, ["other"]) == ["vocals", "drums", "bass"])
        #expect(files(.small, ["bass"]) == ["separator"])
        #expect(files(.dereverb, ["reverb"]) == ["vocals"])
    }

    @Test func badRequestsAreRefused() {
        let nowhere = URL(fileURLWithPath: "/nonexistent")
        #expect(throws: FissionError.unknownStem("piano", known: FissionModel.large.stems)) {
            try FissionSeparator(.large, folder: nowhere, options: FissionOptions(stems: ["piano"]))
        }
        for options in [FissionOptions(stems: []), FissionOptions(passes: 0), FissionOptions(passes: 13), FissionOptions(overlap: 0), FissionOptions(overlap: 17)] {
            #expect { try FissionSeparator(.large, folder: nowhere, options: options) } throws: {
                if case FissionError.badOption = $0 { true } else { false }
            }
        }
        #expect(throws: FissionError.fileMissing("/nonexistent/encoder.safetensors")) { try FissionSeparator(.small, folder: nowhere) }
    }
}
