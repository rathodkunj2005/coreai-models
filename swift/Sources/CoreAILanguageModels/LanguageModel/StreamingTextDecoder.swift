// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Turns generated token IDs into text deltas for a FoundationModels channel.
///
/// Decoding the whole reply at every step costs O(N²), so each step decodes only a short window:
/// the newest tokens that decode on their own to complete text, plus the new token. In the steady
/// state that is the previous token, which SentencePiece needs to restore the next token's leading
/// space. When the previous token ends a character that byte-level BPE split across several
/// tokens, it does not decode on its own, so the window reaches back to where the character starts.
/// A one-token window there would start every later decode with U+FFFD, and the stream would
/// never emit again. While the decode ends in U+FFFD, the window drops the tokens whose text is
/// streamed, so a run of U+FFFD does not make every step decode the whole run again.
struct StreamingTextDecoder {
    /// An incomplete UTF-8 sequence is at most 3 bytes. It decodes to at most 3 U+FFFD (one per
    /// byte with some tokenizers), and every token decodes to at least one byte, so it spans at
    /// most the newest 3 tokens.
    private static let maxIncompleteBytes = 3

    private let tokenizer: any Tokenizer
    private var window: [Int] = []
    private var windowText = ""

    init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// The text that `token` adds, or `nil` when it adds none yet. While the decode ends in U+FFFD,
    /// which an incomplete UTF-8 sequence that a later token completes decodes to, its last 3
    /// scalars are held back.
    mutating func append(_ token: Int32) -> String? {
        window.append(Int(token))
        let text = tokenizer.decode(tokens: window)
        // Check the end of the whole decode, not only the new text: some tokenizers emit one U+FFFD
        // per decode of an incomplete sequence rather than one per byte, so two partial tokens in a
        // row can decode to the same text and leave no new text to check. A U+FFFD before the end
        // is final (a generated U+FFFD, a stray continuation byte), and the next token streams it.
        guard !Self.isIncomplete(text) else { return appendPending(text) }

        let delta = Self.delta(from: windowText, to: text)

        // Keep the shortest suffix of the window that decodes to complete text. The whole window
        // just did, so the search always ends.
        for start in window.indices.reversed() {
            let suffix = Array(window[start...])
            let suffixText = start == window.startIndex ? text : tokenizer.decode(tokens: suffix)
            if !Self.isIncomplete(suffixText) {
                window = suffix
                windowText = suffixText
                break
            }
        }
        return delta
    }

    /// The delta for a decode that ends in U+FFFD. Only its last 3 scalars can be an incomplete
    /// sequence, so the rest of a run of U+FFFD (generated U+FFFD, invalid bytes) is final. Holding
    /// the whole run back would stream nothing until `flush()`.
    private mutating func appendPending(_ text: String) -> String? {
        let scalars = text.unicodeScalars
        let run = scalars.reversed().prefix(while: { $0 == "\u{FFFD}" }).count
        let finalScalars = scalars.dropLast(min(run, Self.maxIncompleteBytes))
        let finalText = String(String.UnicodeScalarView(finalScalars))
        let delta = Self.delta(from: windowText, to: finalText)
        if !delta.isEmpty {
            windowText = finalText
        }
        dropStreamedTokens(text)
        return delta.isEmpty ? nil : delta
    }

    /// Drops the oldest tokens once their text is streamed, keeping the last of them as the context
    /// the next token decodes against. A cut stands only where the kept tokens decode, after the
    /// context, to the rest of `text`: a cut inside a character fails that, and the loop tries an
    /// earlier one. The newest tokens can still hold an incomplete sequence and always stay.
    private mutating func dropStreamedTokens(_ text: String) {
        let streamed = windowText.unicodeScalars.count
        guard text.unicodeScalars.starts(with: windowText.unicodeScalars) else { return }
        for cut in stride(from: window.count - Self.maxIncompleteBytes, to: 1, by: -1) {
            let settledText = tokenizer.decode(tokens: Array(window[..<cut]))
            let settledCount = settledText.unicodeScalars.count
            guard settledCount <= streamed else { continue }
            let kept = Array(window[(cut - 1)...])
            let keptText = tokenizer.decode(tokens: kept)
            let contextCount = Self.commonPrefixCount(keptText, tokenizer.decode(tokens: [kept[0]]))
            let matches =
                text.unicodeScalars.starts(with: settledText.unicodeScalars)
                && text.unicodeScalars.dropFirst(settledCount)
                    .elementsEqual(keptText.unicodeScalars.dropFirst(contextCount))
            if matches {
                window = kept
                let keptStreamed = keptText.unicodeScalars.prefix(contextCount + streamed - settledCount)
                windowText = String(String.UnicodeScalarView(keptStreamed))
                return
            }
        }
    }

    /// The text held back since the last delta, as the full decode renders it. Call once after the
    /// last token: a reply that ends in U+FFFD (generated, or a sequence cut off by the token limit)
    /// is otherwise never streamed.
    mutating func flush() -> String {
        let delta = Self.delta(from: windowText, to: tokenizer.decode(tokens: window))
        window = []
        windowText = ""
        return delta
    }

    /// Compares Unicode scalars, not Characters: a token can join the previous Character (the \n of
    /// a \r\n, a combining mark, a ZWJ sequence), and a Character diff then drops it.
    private static func delta(from old: String, to new: String) -> String {
        String(String.UnicodeScalarView(new.unicodeScalars.dropFirst(commonPrefixCount(new, old))))
    }

    private static func commonPrefixCount(_ a: String, _ b: String) -> Int {
        zip(a.unicodeScalars, b.unicodeScalars).prefix(while: { $0 == $1 }).count
    }

    private static func isIncomplete(_ text: String) -> Bool {
        text.unicodeScalars.last == "\u{FFFD}"
    }
}
