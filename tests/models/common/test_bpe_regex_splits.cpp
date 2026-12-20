// Unit test for BpeSegmentation::RegexSplits pre-tokenization boundaries:
// Stage 1 (\p{N}{1,3}), Stage 2 (CJK runs), and Stage 3 (\s+(?!\S), optional prefix + letters,
// ascii punct + ascii letters, punct + newlines).

#include "models/common/frontend/bpe_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace infernix::models::common::frontend;

// Minimal synthetic ByteLevel BPE tokenizer whose vocab has all 256 byte tokens plus targeted
// multi-byte merges that ONLY fire when pre-tokenization places those bytes in the same word.
std::string make_synthetic_tokenizer_json() {
    // ByteLevel unicode alphabet (GPT-2 mapping).
    std::string vocab = "{";
    int next_id       = 0;
    auto byte_to_unicode = [](int b) -> std::string {
        int cp = b;
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            cp = b;
        } else {
            int n = 0;
            for (int i = 0; i < b; ++i) {
                if (!((i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) ||
                      (i >= 0xAE && i <= 0xFF))) {
                    ++n;
                }
            }
            cp = 256 + n;
        }
        std::string out;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return out;
    };
    auto json_escape = [](const std::string& s) {
        std::string out;
        for (unsigned char c : s) {
            if (c == '"') { out += "\\\""; }
            else if (c == '\\') { out += "\\\\"; }
            else { out.push_back(static_cast<char>(c)); }
        }
        return out;
    };
    for (int b = 0; b < 256; ++b) {
        if (b > 0) { vocab += ","; }
        vocab += "\"" + json_escape(byte_to_unicode(b)) + "\":" + std::to_string(next_id++);
    }
    const std::string g = byte_to_unicode(' '); // Ġ
    auto add_tok = [&](const std::string& s) {
        vocab += ",\"" + json_escape(s) + "\":" + std::to_string(next_id++);
    };
    // Merges that distinguish pre-tokenizer boundaries:
    add_tok(g + g);         // 256: "  "
    add_tok(g + g + g);     // 257: "   "
    add_tok(g + g + g + g); // 258: "    "
    add_tok(g + "a");       // 259: " a"
    add_tok(g + "!");       // 260: " !"
    add_tok("12");          // 261: "12"
    add_tok("123");         // 262: "123"
    add_tok(g + "1");       // 263: " 1" (must NOT merge across Stage 1 digit boundary!)
    add_tok(".a");          // 264: ".a" (Alt 1: ascii punct + ascii letters)
    vocab += "}";

    std::string merges = "[";
    merges += "\"" + g + " " + g + "\",";
    merges += "\"" + g + g + " " + g + "\",";
    merges += "\"" + g + g + " " + g + g + "\",";
    merges += "\"" + g + " a\",";
    merges += "\"" + g + " !\",";
    merges += "\"1 2\",";
    merges += "\"12 3\",";
    merges += "\"" + g + " 1\",";
    merges += "\". a\"";
    merges += "]";

    const std::string pre =
        "{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}{1,3}\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"[\\\\u4e00-\\\\u9fa5]+\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"Split\",\"pattern\":{\"Regex\":\".\"},\"behavior\":\"Isolated\",\"invert\":false},"
        "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}"
        "]}";

    return std::string("{\"version\":\"1.0\",\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":[]},") +
           "\"pre_tokenizer\":" + pre + "," +
           "\"added_tokens\":[]," +
           "\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab + ",\"merges\":" + merges + "}}";
}

int check_ids(const BpeTokenizer& tok, std::string_view text, const std::vector<int>& expected,
              const char* label) {
    const auto got = tok.encode(text);
    if (got != expected) {
        std::fprintf(stderr, "FAIL %s (%.*s): got [", label, static_cast<int>(text.size()),
                     text.data());
        for (std::size_t i = 0; i < got.size(); ++i) {
            std::fprintf(stderr, "%s%d", i ? "," : "", got[i]);
        }
        std::fprintf(stderr, "] expected [");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            std::fprintf(stderr, "%s%d", i ? "," : "", expected[i]);
        }
        std::fprintf(stderr, "]\n");
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const std::string tok_json = make_synthetic_tokenizer_json();
    const BpeDialect dialect{
        .label                           = "TestRegexSplits",
        .split_regex                     = "",
        .segmentation                    = BpeSegmentation::RegexSplits,
        .normalize_nfc                   = false,
        .allow_null_normalizer           = false,
        .allow_empty_sequence_normalizer = true,
        .ignore_merges                   = false,
        .letter_with_mark                = true,
        .max_digit_run                   = 3,
        .require_added_tokens_decoder    = false,
        .allow_added_tokens_vocab_overlap = true,
        .allow_normalized_added_tokens   = true,
    };
    const BpeTokenizer tok({.tokenizer_json         = tok_json,
                            .tokenizer_config_json  = "{}",
                            .generation_config_json = "{\"eos_token_id\":0}"},
                           dialect);

    int failures = 0;
    // 4 spaces before letter 'a': \s+(?!\S) -> "   " (257) + " a" (259)
    failures += check_ids(tok, "    a", {257, 259}, "indent_before_letter");
    // 4 spaces before digit '1': Stage 1 splits before digits -> "    " (258) + "123" (262)
    failures += check_ids(tok, "    123", {258, 262}, "indent_before_digit");
    // 1 space before digit '1': Stage 1 isolates digit -> " " (32) + "1" (49), never " 1" (263)
    failures += check_ids(tok, " 1", {' ', '1'}, "space_before_digit_isolated");
    // 2 spaces before '!': \s+(?!\S) -> " " (32) + " !" (260)
    failures += check_ids(tok, "  !", {' ', 260}, "two_spaces_before_punct");
    // 4 digits: max_digit_run = 3 -> "123" (262) + "4" (52)
    failures += check_ids(tok, "1234", {262, '4'}, "four_digits_max3");
    // Ascii punct + ascii letter: Alt 1 -> ".a" (264)
    failures += check_ids(tok, ".a", {264}, "ascii_punct_plus_letter");
    // Trailing 4 spaces (end of string): matches all 4 -> "    " (258)
    failures += check_ids(tok, "    ", {258}, "trailing_spaces");
    // Spaces + newline + 2 spaces + 'a': "  \n" split from " " + " a"
    failures += check_ids(tok, "  \n  a", {256, '\n', ' ', 259}, "spaces_newline_spaces_letter");

    return failures == 0 ? 0 : 1;
}
