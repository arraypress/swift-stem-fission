//
//  NetworkShapes.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//

/// The size of the network that listens.
struct EncoderShape: Sendable {
    let width: Int
    let depth: Int
    var heads = 16
    /// Hears the louder channel rather than the mean of both.
    let hearsLoudestChannel: Bool
}

/// The size of a network that separates.
struct SeparatorShape: Sendable {
    let stems: Int
    let width: Int
    let heads: Int
    /// How many tokens stand for the frequencies of one frame.
    let bands: Int
    let spectralWidth: Int
    let spectralHeads: Int
    /// Passes with an embedding of their own; 0 for a network that answers once.
    let refinementPasses: Int
    /// How much each layer thins out time.
    let strides: [Int]
    let hasConvolution: Bool
    let hasValueGain: Bool
    let hasBandBias: Bool
}
