#pragma once

#include "infernix/types.h"
#include "product/config/engine_config.h"
#include "product/logging/logging.h"
#include "serve/request.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

// Protocol default when the client omits max_tokens. Engine independently
// clamps the request to its effective context capacity.
inline constexpr int kDefaultMaxTokens                    = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;
inline constexpr std::uint32_t kDefaultRequestLogKeep     = 4;
inline constexpr std::uint32_t kMaximumRequestLogKeep     = 1000;
inline constexpr std::uint32_t kMaximumPendingRequests    = 1024;
// Seconds an idle connection stays open past the Keep-Alive timeout the server advertises, so a
// client that retires its pooled connection at the advertised deadline always closes first.
inline constexpr std::uint32_t kKeepAliveBufferSec = 10;

// Size-based rotation of the request JSONL log.
struct RequestLogRotation {
    std::uint64_t max_bytes = 0;                      // 0 => one file that grows without bound
    std::uint32_t keep      = kDefaultRequestLogKeep; // rotated files kept: PATH.1 .. PATH.keep
};

struct ServeOptions : product::EngineConfig {
    bool help_requested = false;
    std::string host    = "127.0.0.1";
    int port            = 8080;
    std::string api_key;                          // empty => no auth
    std::optional<std::string> model_id_override; // unset => artifact metadata.name
    // --served-model-name NAME (repeatable, comma-separated): further names clients may send and
    // /v1/models lists beside the public id; the public id itself accepts requests unchanged.
    std::vector<std::string> served_model_names;
    std::string request_log_jsonl; // empty => structured request logging disabled
    RequestLogRotation request_log_rotation;
    // --route-trace FILE: writes the model's internal per-round route trace (route_trace.h).
    std::filesystem::path route_trace; // empty => no trace written
    std::uint32_t max_concurrency = 1;
    // At most kMaximumPendingRequests: the HTTP pool starts a worker for each admitted or pending request.
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    // HTTP keep-alive: how long a finished response's connection stays open for the next
    // request (the HTTP server's own pool, not TCP keepalive), advertised as
    // `Keep-Alive: timeout=`; the close follows it by kKeepAliveBufferSec.
    std::uint32_t keep_alive_timeout_sec = 360;
    // Ceiling on simultaneous open HTTP connections.
    std::uint32_t max_http_clients = 64;
    PolicyValue<std::uint32_t> prefill_chunk_beside_decode =
        PolicyValue<std::uint32_t>::unset();
    std::filesystem::path context_cost_presets;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    bool ngram_native_sessions             = false;
    ContextCacheOptions context_cache;
    bool allow_prefix_reuse = true;
    std::optional<bool> preserve_thinking;
    // Recover complete Qwen calls with malformed wrapper/suffix output (opt-in; strict by default).
    bool tolerant_tool_calls = false;
    // --claude-code-prompt as-sent|local: Anthropic Messages from Claude Code keep its System prompt,
    // or have its Claude-specific parts replaced by a short local-agent preamble.
    ClaudeCodePrompt claude_code_prompt = ClaudeCodePrompt::AsSent;
    std::optional<std::uint32_t> default_thinking_budget;
    // End-of-thinking message fed to the model when it hits the thinking budget; empty
    // preserves the model's built-in control suffix.
    std::string thinking_budget_message;
    // --end-in-thinking refuse|allow: whether a turn may end while its thinking is open.
    bool end_turn_in_thinking = false;
    int default_max_tokens    = kDefaultMaxTokens;
    bool enable_cors          = false; // send permissive CORS headers for browser UIs
    bool log_colours          = false; // --log-colours on|off: colour the console stats lines
    // --log-stats-panel on|off: pin the session statistics beneath the console log (terminal only).
    bool log_stats_panel = true;
    // --usage-chunk-choice: emit the streaming usage chunk with a zero-delta choice.
    bool usage_chunk_choice = false;
    std::string log_file; // --log-file PATH: duplicate log records to a plain file beside the console
    // --debug CATEGORIES: the DebugCategory bits whose Engine trace lines are logged.
    std::uint32_t debug_categories = 0;

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
    // --config FILE and the options it gave, secret-bearing values redacted (provenance only).
    std::optional<std::string> config_path;
    std::vector<std::string> config_arguments;
};

// argv[1] is the artifact path and the rest are options. `--config FILE` reads further options, and
// the artifact path when the command line has none, from a TOML file keyed by their long names
// without the dashes (product/config/config_file.h); options on the command line override the file.
// All required core engine and server parameters must be supplied explicitly (or as `"auto"` where
// supported); missing required parameters fail fast.
ServeOptions parse_serve_options(int argc, char** argv);
// "off", "stop" or "conclude".
const char* reasoning_loop_name(infernix::ReasoningLoopAction action) noexcept;
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name);
// The --served-model-name values, de-duplicated and with the public id removed: the names the
// server accepts beside it.
std::vector<std::string> resolve_served_model_names(const ServeOptions& options,
                                                    std::string_view public_model_id);
std::string serve_usage_text(const char* argv0);
// Whether a --host value accepts connections from this machine only (127.0.0.0/8, ::1, localhost).
bool is_loopback_host(std::string_view host) noexcept;

} // namespace infernix::serve
