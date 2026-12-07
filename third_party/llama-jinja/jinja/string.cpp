#include "string.h"
#include "unicode.h"
#include "text/unicode.h"
#include <algorithm>
#include <stdexcept>

namespace jinja {

void string::tag(std::uint32_t origin, bool exact) {
    std::erase_if(parts, [](const auto& part) { return part.collapsed_source_end.has_value(); });
    std::size_t offset = 0;
    for (auto& part : parts) {
        part.origin        = origin;
        part.source_offset = exact ? std::optional(offset) : std::nullopt;
        offset += part.val.size();
    }
}

std::string string::str() const {
    if (parts.size() == 1 && !parts[0].collapsed_source_end) return parts[0].val;
    std::string result;
    result.reserve(byte_size());
    for (const auto& part : parts) result += part.val;
    return result;
}

bool string::empty() const noexcept {
    for (const auto& part : parts) {
        if (!part.val.empty()) return false;
    }
    return true;
}

std::optional<std::string_view> string::single_view() const noexcept {
    if (parts.empty()) return std::string_view{};
    if (parts.size() == 1 && !parts[0].collapsed_source_end) return std::string_view(parts[0].val);
    return std::nullopt;
}

bool string::equals_view(std::string_view other) const noexcept {
    if (const auto view = single_view()) return *view == other;
    std::size_t pos = 0;
    for (const auto& part : parts) {
        if (part.val.empty()) continue;
        if (other.size() - pos < part.val.size()) return false;
        if (other.compare(pos, part.val.size(), part.val) != 0) return false;
        pos += part.val.size();
    }
    return pos == other.size();
}

bool string::equals(const string& other) const noexcept {
    if (const auto rhs = other.single_view()) return equals_view(*rhs);
    if (const auto lhs = single_view()) return other.equals_view(*lhs);
    if (byte_size() != other.byte_size()) return false;
    std::size_t i = 0, off_i = 0, j = 0, off_j = 0;
    while (true) {
        while (i < parts.size() && off_i == parts[i].val.size()) { ++i; off_i = 0; }
        while (j < other.parts.size() && off_j == other.parts[j].val.size()) { ++j; off_j = 0; }
        if (i == parts.size() && j == other.parts.size()) return true;
        if (i == parts.size() || j == other.parts.size()) return false;
        const std::size_t n = std::min(parts[i].val.size() - off_i, other.parts[j].val.size() - off_j);
        if (parts[i].val.compare(off_i, n, other.parts[j].val, off_j, n) != 0) return false;
        off_i += n;
        off_j += n;
    }
}

std::size_t string::byte_size() const {
    std::size_t result = 0;
    for (const auto& part : parts) result += part.val.size();
    return result;
}

std::size_t string::length() const { return unicode::length(str()); }

void string::hash_update(hasher& hash) const noexcept {
    for (const auto& part : parts) hash.update(part.val.data(), part.val.size());
}

bool string::is_uppercase() const { return unicode::is_upper(str()); }

bool string::is_lowercase() const { return unicode::is_lower(str()); }

void string::append_boundary(std::uint32_t origin, std::size_t begin, std::size_t end) {
    if (!parts.empty()) {
        auto& last = parts.back();
        if (last.collapsed_source_end && last.origin == origin &&
            begin <= *last.collapsed_source_end && *last.source_offset <= end) {
            last.source_offset        = std::min(*last.source_offset, begin);
            last.collapsed_source_end = std::max(*last.collapsed_source_end, end);
            return;
        }
    }
    parts.push_back({origin, {}, begin, false, end});
}

string& string::append(const string& other) {
    if (this == &other) return append(string(other));
    for (const auto& part : other.parts) {
        if (part.collapsed_source_end) {
            append_boundary(part.origin, *part.source_offset, *part.collapsed_source_end);
            continue;
        }
        if (part.val.empty() && !part.origin) continue;
        if (!parts.empty()) {
            auto& last = parts.back();
            if (!last.collapsed_source_end && last.literal == part.literal &&
                ((!last.origin && !part.origin) ||
                 (last.origin == part.origin && last.source_offset && part.source_offset &&
                  *last.source_offset + last.val.size() == *part.source_offset))) {
                last.val += part.val;
                continue;
            }
        }
        parts.push_back(part);
    }
    return *this;
}

string& string::append(string&& other) {
    if (this == &other) return append(string(other));
    if (parts.empty()) {
        parts = std::move(other.parts);
        return *this;
    }
    for (auto& part : other.parts) {
        if (part.collapsed_source_end) {
            append_boundary(part.origin, *part.source_offset, *part.collapsed_source_end);
            continue;
        }
        if (part.val.empty() && !part.origin) continue;
        if (!parts.empty()) {
            auto& last = parts.back();
            if (!last.collapsed_source_end && last.literal == part.literal &&
                ((!last.origin && !part.origin) ||
                 (last.origin == part.origin && last.source_offset && part.source_offset &&
                  *last.source_offset + last.val.size() == *part.source_offset))) {
                last.val += part.val;
                continue;
            }
        }
        parts.push_back(std::move(part));
    }
    return *this;
}

string& string::append_plain(std::string_view text) {
    if (text.empty()) return *this;
    if (!parts.empty()) {
        auto& last = parts.back();
        if (!last.collapsed_source_end && !last.literal && !last.origin) {
            last.val.append(text.data(), text.size());
            return *this;
        }
    }
    parts.push_back({0, std::string(text), 0, false});
    return *this;
}

string string::cut_bytes(std::size_t begin, std::size_t end) const {
    return cut_bytes(begin, end, false);
}

string string::cut_bytes(std::size_t begin, std::size_t end, bool collapse_removed) const {
    const auto size = byte_size();
    if (begin > end || end > size) throw std::out_of_range("Jinja byte slice exceeds string");
    if (begin == 0 && end == size) return *this;
    string result;
    std::size_t offset = 0;
    for (const auto& part : parts) {
        const auto next = offset + part.val.size();
        if (part.collapsed_source_end) {
            // Trimming moves removed boundaries to the retained edge; slicing only keeps
            // boundaries that already lie within the selected output range.
            if (collapse_removed || (begin <= offset && offset <= end)) {
                result.append_boundary(part.origin, *part.source_offset,
                                       *part.collapsed_source_end);
            }
            continue;
        }
        if (collapse_removed && part.origin && part.source_offset && offset < begin) {
            result.append_boundary(part.origin, *part.source_offset,
                                   *part.source_offset + std::min(next, begin) - offset);
        }
        if (begin < next && end > offset) {
            const auto local_begin = std::max(begin, offset) - offset;
            const auto local_end   = std::min(end, next) - offset;
            string_part output{part.origin, part.val.substr(local_begin, local_end - local_begin),
                               std::nullopt, part.literal};
            if (part.source_offset)
                output.source_offset = *part.source_offset + local_begin;
            else if (local_begin != 0 || local_end != part.val.size())
                output.origin = 0;
            result.parts.push_back(std::move(output));
        }
        if (collapse_removed && part.origin && part.source_offset && next > end) {
            result.append_boundary(part.origin,
                                   *part.source_offset + std::max(offset, end) - offset,
                                   *part.source_offset + part.val.size());
        }
        offset = next;
    }
    return result;
}

std::optional<string> string::char_at(std::int64_t index) const {
    const auto view         = single_view();
    const std::string owned = view ? std::string() : str();
    const std::string_view text = view ? *view : std::string_view(owned);
    const std::size_t n         = text.size();
    if (n == 0) return std::nullopt;
    if (index >= 0) {
        std::size_t pos   = 0;
        std::int64_t seen = 0;
        while (pos < n) {
            const unsigned char c = static_cast<unsigned char>(text[pos]);
            std::size_t len       = 1;
            if ((c & 0x80U) == 0)
                len = 1;
            else if ((c & 0xE0U) == 0xC0U)
                len = 2;
            else if ((c & 0xF0U) == 0xE0U)
                len = 3;
            else if ((c & 0xF8U) == 0xF0U)
                len = 4;
            if (pos + len > n) len = n - pos;
            if (seen == index) return cut_bytes(pos, pos + len);
            pos += len;
            ++seen;
        }
        return std::nullopt;
    }
    // Negative index: walk backward from the end of the UTF-8 string.
    std::size_t end   = n;
    std::int64_t back = 0;
    while (end > 0) {
        std::size_t begin = end - 1;
        while (begin > 0 && (static_cast<unsigned char>(text[begin]) & 0xC0U) == 0x80U) { --begin; }
        --back;
        if (back == index) return cut_bytes(begin, end);
        end = begin;
    }
    return std::nullopt;
}

string string::slice(std::optional<std::int64_t> start, std::optional<std::int64_t> stop,
                     std::int64_t step) const {
    const auto text   = str();
    const auto chars  = unicode::characters(text);
    const auto bounds = unicode::slice_indices(chars.size(), start, stop, step);
    if (step == 1) {
        const auto begin = bounds.start == static_cast<std::int64_t>(chars.size())
                               ? text.size()
                               : chars[bounds.start].begin;
        const auto end   = bounds.stop <= bounds.start ? begin
                           : bounds.stop == static_cast<std::int64_t>(chars.size())
                               ? text.size()
                               : chars[bounds.stop].begin;
        return cut_bytes(begin, end);
    }
    string result;
    for (auto i = bounds.start; step > 0 ? i < bounds.stop : i > bounds.stop;) {
        result.append(cut_bytes(chars[i].begin, chars[i].end));
        if (step > 0 ? step >= bounds.stop - i : step <= bounds.stop - i) break;
        i += step;
    }
    return result;
}

std::vector<string> string::split(const std::optional<std::string>& separator, int64_t maxsplit,
                                  bool reverse) const {
    const auto text = str();
    if (separator && separator->empty()) throw std::invalid_argument("empty separator");
    std::vector<string> result;
    size_t begin = 0, end = text.size();
    const auto chars = separator ? std::vector<unicode::Character>{} : unicode::characters(text);
    size_t first = 0, last = chars.size();
    while (true) {
        if (!separator) {
            if (reverse) {
                while (last > first && unicode::whitespace(chars[last - 1].value)) --last;
                end = last ? chars[last - 1].end : 0;
            } else {
                while (first < last && unicode::whitespace(chars[first].value)) ++first;
                begin = first < last ? chars[first].begin : text.size();
            }
            if (first == last) break;
        }
        if (maxsplit == 0) {
            result.push_back(cut_bytes(begin, end));
            break;
        }
        if (separator) {
            size_t pos = std::string::npos;
            if (end - begin >= separator->size()) {
                pos = reverse ? text.rfind(*separator, end - separator->size())
                              : text.find(*separator, begin);
            }
            if (pos == std::string::npos || pos < begin || pos + separator->size() > end) {
                result.push_back(cut_bytes(begin, end));
                break;
            }
            if (reverse) {
                result.push_back(cut_bytes(pos + separator->size(), end));
                end = pos;
            } else {
                result.push_back(cut_bytes(begin, pos));
                begin = pos + separator->size();
            }
        } else if (reverse) {
            size_t word = last;
            while (word > first && !unicode::whitespace(chars[word - 1].value)) --word;
            result.push_back(cut_bytes(chars[word].begin, end));
            last = word;
        } else {
            size_t word = first;
            while (word < last && !unicode::whitespace(chars[word].value)) ++word;
            result.push_back(cut_bytes(begin, chars[word - 1].end));
            first = word;
        }
        if (maxsplit > 0) --maxsplit;
    }
    if (reverse) std::reverse(result.begin(), result.end());
    return result;
}

string string::map_case(unicode::Case mode) const {
    std::vector<std::size_t> ends;
    ends.reserve(parts.size());
    std::size_t offset = 0;
    for (const auto& part : parts) ends.push_back(offset += part.val.size());
    const auto mapped = unicode::map_case(str(), mode, ends);
    string result;
    result.parts.reserve(parts.size());
    offset = 0;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        auto part = parts[i];
        auto text = mapped.substr(offset, ends[i] - offset);
        if (text != part.val) part.source_offset = std::nullopt;
        part.val = std::move(text);
        result.parts.push_back(std::move(part));
        offset = ends[i];
    }
    return result;
}

string string::uppercase() const { return map_case(unicode::Case::Upper); }

string string::lowercase() const { return map_case(unicode::Case::Lower); }

string string::capitalize() const { return map_case(unicode::Case::Capitalize); }

string string::titlecase() const { return map_case(unicode::Case::Title); }

string string::strip(bool left, bool right, std::optional<const std::string_view> selected) const {
    const auto view = single_view();
    const std::string owned = view ? std::string() : str();
    const std::string_view text = view ? *view : std::string_view(owned);
    const auto matching =
        selected ? unicode::characters(*selected) : std::vector<unicode::Character>{};
    const auto match = [&](auto cp) {
        return selected ? std::any_of(matching.begin(), matching.end(),
                                      [&](auto ch) { return ch.value == cp; })
                        : unicode::whitespace(cp);
    };
    const auto bytes =
        infernix::text::unicode_internal::trim_utf8(text, left, right, match, "Jinja string");
    return cut_bytes(bytes.begin, bytes.end, true);
}

} // namespace jinja
