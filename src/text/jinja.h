#pragma once

#include "text/byte_span.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::text {

struct TemplateInputRegion {
    std::string pointer;
    std::uint32_t tag = 0;
};

struct TemplateOutputRegion {
    std::uint32_t tag = 0;
    std::size_t begin = 0;
    std::size_t end   = 0;
    // Absent for an entire transformed region, such as tojson output.
    std::optional<std::size_t> source_offset;
};

struct TemplateBoundaryMapping {
    std::uint32_t tag = 0;
    // Inclusive source-boundary range collapsed by trimming to one output byte position.
    std::size_t source_begin = 0;
    std::size_t source_end   = 0;
    std::size_t offset       = 0;
};

struct TemplateRenderOptions {
    std::time_t timestamp = std::time(nullptr);
    std::function<void()> checkpoint;
    std::span<const TemplateInputRegion> regions;
    // Only engine-supplied token variables opt out of ordinary input-string handling.
    std::span<const std::string> control_variables;
};

struct TemplateOutput {
    std::string text;
    // Ordinary content, independent of optional source-coordinate collection.
    std::vector<ByteSpan> literal_spans;
    std::vector<TemplateOutputRegion> regions;
    std::vector<TemplateBoundaryMapping> boundary_mappings;
    // Present when the compiled template proves that add_generation_prompt only guards a trailing
    // block with no alternate branch, recording the exact byte offset where that block starts.
    std::optional<std::size_t> generation_prompt_begin;
};

// Pre-converted render inputs so follow-up probes can reuse already converted nested values
// without deep-copying large JSON trees.
class PreparedTemplateContext {
public:
    PreparedTemplateContext() = default;
    [[nodiscard]] PreparedTemplateContext
    with_override(std::string key, const nlohmann::ordered_json& value, bool literal = true) const;
    [[nodiscard]] PreparedTemplateContext
    with_array_prefix(std::string_view key, std::size_t count) const;
    [[nodiscard]] PreparedTemplateContext
    with_array_appended(std::string_view key, const nlohmann::ordered_json& element,
                        bool literal = true) const;

private:
    friend class JinjaTemplate;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit PreparedTemplateContext(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
};

// The parsed source is immutable. Every render owns its evaluation context.
class JinjaTemplate {
public:
    explicit JinjaTemplate(std::string source, std::string source_name);
    [[nodiscard]] PreparedTemplateContext
    prepare_context(const nlohmann::ordered_json& context,
                    const TemplateRenderOptions& options = {}) const;
    TemplateOutput render(const nlohmann::ordered_json& context,
                          const TemplateRenderOptions& options = {}) const;
    TemplateOutput render(const PreparedTemplateContext& context,
                          const TemplateRenderOptions& options = {}) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace infernix::text
