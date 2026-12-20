#include "models/common/frontend/bpe_tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernix::models::common::frontend {
namespace {

using Json    = nlohmann::json;
namespace uni = infernix::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

void validate_pipeline(const Json& root, const Json& model, BpeDialect& dialect) {
    const auto require = [&](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the " + std::string(dialect.label) +
                                        " tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    if (dialect.segmentation == BpeSegmentation::RegexSplits) {
        require(dialect.max_digit_run > 0, "max_digit_run");
        if (root.contains("normalizer") && !root["normalizer"].is_null()) {
            const auto& norm = root["normalizer"];
            require(type(norm, "Sequence") && norm.contains("normalizers") &&
                        norm["normalizers"].is_array() && norm["normalizers"].empty(),
                    "normalizer");
        }
        dialect.normalize_nfc = false;
        if (root.contains("pre_tokenizer")) {
            const auto& pre = root["pre_tokenizer"];
            require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                        pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 4,
                    "pre_tokenizer");
            for (int i = 0; i < 3; ++i) {
                const auto& split = pre["pretokenizers"][static_cast<std::size_t>(i)];
                require(type(split, "Split") && split.contains("pattern") &&
                            split["pattern"].is_object() && split["pattern"].contains("Regex") &&
                            split["pattern"]["Regex"].is_string() &&
                            split.value("behavior", std::string{}) == "Isolated" &&
                            split.value("invert", Json(false)) == false,
                        "pre_tokenizer.Split");
            }
            const auto& bytes = pre["pretokenizers"][3];
            require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                        bytes.value("use_regex", Json(true)) == false,
                    "pre_tokenizer.ByteLevel");
        }
    } else if (dialect.normalize_nfc) {
        if (root.contains("normalizer")) {
            if (dialect.allow_null_normalizer && root["normalizer"].is_null()) {
                dialect.normalize_nfc = false;
            } else if (dialect.allow_empty_sequence_normalizer &&
                       type(root["normalizer"], "Sequence") &&
                       root["normalizer"].contains("normalizers") &&
                       root["normalizer"]["normalizers"].is_array() &&
                       root["normalizer"]["normalizers"].empty()) {
                dialect.normalize_nfc = false;
            } else {
                require(type(root["normalizer"], "NFC"), "normalizer");
            }
        }
    } else {
        if (root.contains("normalizer") && !root["normalizer"].is_null()) {
            require(false, "normalizer");
        }
    }
    if (dialect.segmentation != BpeSegmentation::RegexSplits && root.contains("pre_tokenizer")) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
                "pre_tokenizer");
        const auto& split = pre["pretokenizers"][0];
        const auto& bytes = pre["pretokenizers"][1];
        require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split["pattern"].value("Regex", std::string{}) == dialect.split_regex &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
    if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        require(type(root["post_processor"], "ByteLevel"), "post_processor");
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    require(model.value("ignore_merges", Json(false)) == dialect.ignore_merges,
            "model.ignore_merges");
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label,
                                    bool allow_normalized) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip ||
        (token.normalized && !allow_normalized)) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                  bool allow_vocab_overlap, bool allow_normalized) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label, allow_normalized);
        const auto index = static_cast<std::size_t>(token.id);
        const bool overlaps_vocab = occupied_vocab_ids.contains(token.id);
        if (overlaps_vocab) {
            if (!allow_vocab_overlap) {
                throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                            std::string(label));
            }
            if (index >= id_to_token.size() || id_to_token[index] != token.content) {
                throw std::invalid_argument("field added_tokens overlaps a vocabulary id with a "
                                            "different token in " + std::string(label));
            }
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if ((occupied_vocab_tokens.contains(token.content) && !overlaps_vocab) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!overlaps_vocab) {
            id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        }
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens, bool allow_normalized) {
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label, allow_normalized);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_word_letter(std::int32_t codepoint, bool with_mark) noexcept {
    return uni::is_letter(codepoint) || (with_mark && uni::is_mark(codepoint));
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_punctuation_run_char(std::int32_t codepoint, bool exclude_mark) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           (!exclude_mark || !uni::is_mark(codepoint)) && !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

uni::CodepointSpan codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

bool is_cjk_block(std::int32_t cp) noexcept {
    return (cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x309f) ||
           (cp >= 0x30a0 && cp <= 0x30ff);
}

bool is_ascii_punct_codepoint(std::int32_t cp) noexcept {
    if (cp < 0x21 || cp > 0x7e) { return false; }
    constexpr std::string_view punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    return punct.find(static_cast<char>(cp)) != std::string_view::npos;
}

std::size_t split_word_end_regex(std::string_view text, std::size_t begin,
                                 std::size_t max_digit_run) {
    const auto first = codepoint_at(text, begin);
    // Stage 1: digit groups of at most max_digit_run codepoints.
    if (uni::is_number(first.value)) {
        std::size_t end = begin, count = 0;
        while (end < text.size() && count < max_digit_run) {
            const auto cp = codepoint_at(text, end);
            if (!uni::is_number(cp.value)) { break; }
            end += cp.length;
            ++count;
        }
        return end;
    }
    // Stage 2: a CJK run.
    if (is_cjk_block(first.value)) {
        std::size_t end = begin;
        while (end < text.size()) {
            const auto cp = codepoint_at(text, end);
            if (!is_cjk_block(cp.value)) { break; }
            end += cp.length;
        }
        return end;
    }
    const auto is_stage3_boundary = [](std::int32_t c) {
        return uni::is_number(c) || is_cjk_block(c);
    };
    const std::size_t after_first = begin + first.length;
    const std::int32_t cp         = first.value;
    const bool has_next           = after_first < text.size() &&
                                    !is_stage3_boundary(codepoint_at(text, after_first).value);
    const std::int32_t next       = has_next ? codepoint_at(text, after_first).value : 0;
    // Alt 1: ascii punctuation + ascii letters.
    if (is_ascii_punct_codepoint(cp) && has_next &&
        ((next >= 'A' && next <= 'Z') || (next >= 'a' && next <= 'z'))) {
        std::size_t end = after_first;
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!((c.value >= 'A' && c.value <= 'Z') || (c.value >= 'a' && c.value <= 'z'))) {
                break;
            }
            end += c.length;
        }
        return end;
    }
    // Alt 2: optional non-newline non-letter non-punct non-symbol character, then L/M+.
    const auto optional_prefix = [](std::int32_t c) {
        return c != '\r' && c != '\n' && !uni::is_letter(c) && !is_punctuation_run_char(c, true);
    };
    const auto is_lm_run = [](std::int32_t c) {
        return is_word_letter(c, true) && !is_cjk_block(c);
    };
    if (is_lm_run(cp)) {
        std::size_t end = begin;
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!is_lm_run(c.value)) { break; }
            end += c.length;
        }
        return end;
    }
    if (optional_prefix(cp) && has_next && is_lm_run(next)) {
        std::size_t end = after_first;
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!is_lm_run(c.value)) { break; }
            end += c.length;
        }
        return end;
    }
    // Alt 3: optional space + punctuation/symbol run + newline*.
    if ((cp == ' ' && has_next && is_punctuation_run_char(next, true)) ||
        is_punctuation_run_char(cp, true)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!is_punctuation_run_char(c.value, true)) { break; }
            end += c.length;
        }
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!is_newline(c.value)) { break; }
            end += c.length;
        }
        return end;
    }
    // Alts 4-6: \s*[\r\n]+ | \s+(?!\S) | \s+ (bounded by the Stage 3 segment).
    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t prev_end         = begin;
        std::size_t last_newline_end = std::string_view::npos;
        while (end < text.size()) {
            const auto c = codepoint_at(text, end);
            if (!uni::is_whitespace(c.value)) { break; }
            prev_end = end;
            end += c.length;
            if (is_newline(c.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        // \s+(?!\S): if followed by non-whitespace inside this Stage 3 segment, leave the last
        // whitespace codepoint for the next token when at least two whitespace codepoints matched.
        if (end < text.size() && !is_stage3_boundary(codepoint_at(text, end).value) &&
            prev_end > begin) {
            return prev_end;
        }
        return end;
    }
    return after_first;
}

std::size_t split_word_end(std::string_view text, std::size_t begin, const BpeDialect& dialect) {
    if (dialect.segmentation == BpeSegmentation::RegexSplits) {
        return split_word_end_regex(text, begin, dialect.max_digit_run);
    }
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (cp == '\'') {
        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (std::string_view suffix : suffixes) {
            if (ascii_ci_matches(text, after_first, suffix)) { return after_first + suffix.size(); }
        }
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? codepoint_at(text, after_first).value : 0;
    const bool with_mark    = dialect.letter_with_mark;
    if (is_word_letter(cp, with_mark) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_word_letter(next, with_mark))) {
        std::size_t end = is_word_letter(cp, with_mark) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_word_letter(value.value, with_mark)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) {
        if (dialect.max_digit_run <= 1) { return after_first; }
        std::size_t end      = begin;
        std::size_t consumed = 0;
        while (consumed < dialect.max_digit_run && end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
            ++consumed;
        }
        return end;
    }

    if ((cp == ' ' && has_next && is_punctuation_run_char(next, with_mark)) ||
        is_punctuation_run_char(cp, with_mark)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_punctuation_run_char(value.value, with_mark)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized,
                               const BpeDialect& dialect, const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids,
                               const std::array<std::string, 256>& byte_encoder,
                               const std::unordered_map<std::string, int>& vocab_token_to_id,
                               std::size_t max_tokens, BpeScratch& scratch,
                               std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends   = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }

    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = split_word_end(normalized, begin, dialect);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (dialect.ignore_merges && !word.empty()) {
            std::string encoded_word;
            encoded_word.reserve(word.size());
            for (const char character : word) {
                encoded_word += byte_encoder[static_cast<unsigned char>(character)];
            }
            const auto whole = vocab_token_to_id.find(encoded_word);
            if (whole != vocab_token_to_id.end()) {
                ids.push_back(whole->second);
                if (token_ends != nullptr) { token_ends->push_back(end); }
                if (word_ends != nullptr) {
                    word_ends->push_back(
                        BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
                }
                if (ids.size() == max_tokens) { return false; }
                begin = end;
                continue;
            }
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes.push_back(
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1});
        }

        auto& queue = scratch.candidates;
        queue.clear();
        const auto push_candidate = [&](int left, bool heap_ready) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push_back(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
            if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index), false);
        }
        std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
            const BpeCandidate candidate = queue.back();
            queue.pop_back();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous, true);
            push_candidate(candidate.left, true);
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
            if (ids.size() == max_tokens) { return false; }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpeDialect& dialect, const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids,
                          const std::array<std::string, 256>& byte_encoder,
                          const std::unordered_map<std::string, int>& vocab_token_to_id,
                          std::size_t max_tokens, BpeScratch& scratch) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    const std::string normalized = dialect.normalize_nfc ? uni::normalize_nfc(text) : std::string(text);
    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (!append_normalized_bpe_ids(encoded.input_ids, normalized, dialect, merge_rules,
                                   byte_token_ids, byte_encoder, vocab_token_to_id, max_tokens,
                                   scratch, has_internal_boundary ? &token_ends : nullptr,
                                   has_internal_boundary ? &word_ends : nullptr)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            const std::string_view piece = text.substr(raw_begin, raw_end - raw_begin);
            if (dialect.normalize_nfc) {
                independently_normalized += uni::normalize_nfc(piece);
            } else {
                independently_normalized.append(piece);
            }
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        const std::string_view tail = text.substr(raw_begin);
        if (dialect.normalize_nfc) {
            independently_normalized += uni::normalize_nfc(tail);
        } else {
            independently_normalized.append(tail);
        }
    }

    if (independently_normalized != normalized) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] = TokenBoundaryResult{
                    .exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return true;
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

BpeTokenizer::BpeTokenizer(TokenizerResources resources, BpeDialect dialect) : dialect_(dialect) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    validate_pipeline(root, model, dialect_);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    vocab_token_to_id_           = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, vocab_token_to_id_,
                                      dialect_.allow_added_tokens_vocab_overlap,
                                      dialect_.allow_normalized_added_tokens);
    if (dialect_.require_added_tokens_decoder ||
        (tokenizer_config.contains("added_tokens_decoder") &&
         !tokenizer_config.at("added_tokens_decoder").is_null())) {
        merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                                   vocab_metadata.occupied_ids, vocab_token_to_id_, added_tokens_,
                                   dialect_.allow_normalized_added_tokens);
    }
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (valid_token_ids_[index] && !added_token_ids[index]) {
            decoded_token_bytes_[index] =
                decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
        }
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, tokenizer_label, vocab_token_to_id_);
    byte_token_ids_         = load_byte_token_ids(vocab_token_to_id_);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

std::vector<int> BpeTokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText BpeTokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size()) {
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        }
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    BpeScratch scratch;
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 dialect_, bpe_merge_rules_, byte_token_ids_, byte_encoder,
                                 vocab_token_to_id_, options.max_tokens, scratch);
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

std::string BpeTokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView BpeTokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view BpeTokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool BpeTokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool BpeTokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool BpeTokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

} // namespace infernix::models::common::frontend
