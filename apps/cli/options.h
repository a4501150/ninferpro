#pragma once

#include "infernix/types.h"
#include "product/config/engine_config.h"
#include "product/logging/logging.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix::cli {

struct Options : product::EngineConfig {
    bool help_requested = false;

    std::filesystem::path grammar_path;
    std::filesystem::path json_schema_path;
    std::optional<std::string> regex;
    std::vector<std::string> choices;
    bool json_object = false;
    std::string prompt;
    std::filesystem::path messages_path;

    std::uint32_t max_new = 128;

    bool raw_output      = false;
    bool print_token_ids = false;
    std::optional<bool> log_colours; // --log-colours on|off (unset = on when stderr is a terminal)
    std::optional<std::uint32_t> thinking_budget;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // --config FILE and the options it gave (provenance for the startup log).
    std::optional<std::string> config_path;
    std::vector<std::string> config_arguments;
};

// argv[1] is the model path and the rest are options. `--config FILE` reads further options, and the
// model path when the command line has none, from a TOML file (product/config/config_file.h);
// options on the command line override the file.
// All required core engine parameters must be supplied explicitly (or as `"auto"` where supported);
// missing required parameters fail fast.
[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace infernix::cli
