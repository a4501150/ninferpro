#include "serve/http_server.h"


#include "product/logging/logging.h"
#include "serve/anthropic_messages.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/request_log.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::serve {
namespace {

void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_openai_error(res, error);
}

bool is_anthropic_path(std::string_view path) {
    return canonical_api_path(path).starts_with("/v1/messages");
}

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

// A WebSocket upgrade: `websocket` among the Upgrade field's protocols, matched case-insensitively
// (RFC 9110 7.8).
bool requests_websocket(const httplib::Request& request) {
    std::string upgrade = request.get_header_value("Upgrade");
    std::transform(upgrade.begin(), upgrade.end(), upgrade.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
                   });
    return upgrade.find("websocket") != std::string::npos;
}

std::string ascii_lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    return out;
}

bool is_loopback_addr(std::string_view addr) noexcept {
    return addr == "127.0.0.1" || addr == "::1" || addr == "::ffff:127.0.0.1";
}

bool is_loopback_origin(std::string_view origin) {
    const std::string lower = ascii_lower(origin);
    std::string_view rest   = lower;
    if (rest.starts_with("http://")) {
        rest.remove_prefix(7);
    } else if (rest.starts_with("https://")) {
        rest.remove_prefix(8);
    } else {
        return false;
    }
    if (rest.starts_with("127.0.0.1")) {
        rest.remove_prefix(9);
    } else if (rest.starts_with("localhost")) {
        rest.remove_prefix(9);
    } else if (rest.starts_with("[::1]")) {
        rest.remove_prefix(5);
    } else {
        return false;
    }
    if (rest.empty()) { return true; }
    if (rest.front() != ':' || rest.size() == 1) { return false; }
    rest.remove_prefix(1);
    return std::all_of(rest.begin(), rest.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
}

void ensure_http_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_anthropic_path(request.path) && !response.has_header("request-id")) {
        response.set_header("request-id", new_anthropic_request_id());
    } else if (is_openai_path(request.path) && !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
}

ThroughputReport make_throughput_report(const infernix::RuntimeStats& previous,
                                        const infernix::RuntimeStats& current,
                                        double interval_seconds) {
    return ThroughputReport{
        .interval_seconds = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .previous          = previous,
        .current           = current,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.current.running_requests != 0 ||
           report.current.waiting_requests != 0 || report.current.paused_requests != 0 ||
           report.current.replaying_requests != 0 || report.current.materializing_requests != 0 ||
           report.current.terminal_pending_requests != 0 ||
           report.current.preemptions != report.previous.preemptions ||
           report.current.snapshot_restores != report.previous.snapshot_restores ||
           report.current.replay_restores != report.previous.replay_restores ||
           report.current.replayed_tokens != report.previous.replayed_tokens ||
           report.current.root_selections != report.previous.root_selections ||
           report.current.prefix_selections != report.previous.prefix_selections ||
           report.current.state_forks != report.previous.state_forks ||
           report.current.materialization_state_forks !=
               report.previous.materialization_state_forks ||
           report.current.state_restores != report.previous.state_restores ||
           report.current.partial_tail_cow_pages != report.previous.partial_tail_cow_pages ||
           report.current.device_state_occupied_slots !=
               report.previous.device_state_occupied_slots ||
           report.current.device_main_kv_occupied_pages !=
               report.previous.device_main_kv_occupied_pages ||
           report.current.device_backend_kv_occupied_pages !=
               report.previous.device_backend_kv_occupied_pages ||
           report.current.host_work.engine_boundary_ns !=
               report.previous.host_work.engine_boundary_ns ||
           report.current.host_work.program_submit_ns !=
               report.previous.host_work.program_submit_ns ||
           report.current.host_work.program_post_ns != report.previous.host_work.program_post_ns ||
           report.current.host_work.engine_commit_output_ns !=
               report.previous.host_work.engine_commit_output_ns ||
           report.current.host_work.engine_maintenance_ns !=
               report.previous.host_work.engine_maintenance_ns ||
           report.current.host_work.device_wait_ns != report.previous.host_work.device_wait_ns;
}

const char* endpoint_name(std::string_view request_path) noexcept {
    const std::string_view path = canonical_api_path(request_path);
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    if (path == "/v1/decide" || path == "/v1/systemone") { return "decide"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

} // namespace

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_error_body(error), "application/json");
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    response.set_content(make_anthropic_error_body(error, request_id), "application/json");
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_http_request_id(request, response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && is_anthropic_path(request.path)) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else {
        write_openai_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

void handle_responses_upgrade(const httplib::Request& request, httplib::Response& response) {
    if (!requests_websocket(request)) {
        response.status = 404;
        return;
    }
    ApiError error;
    error.status  = 426;
    error.type    = "invalid_request_error";
    error.code    = "websocket_not_supported";
    error.message = "the Responses WebSocket mode is not supported: send POST /v1/responses over HTTP";
    write_openai_error(response, error);
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return authorization.substr(position, end - position) == api_key;
}

std::string api_route_pattern(std::string_view endpoint) {
    return "(?:/v1)?/v1" + std::string(endpoint);
}

std::string_view canonical_api_path(std::string_view path) noexcept {
    constexpr std::string_view kVersion = "/v1";
    if (path.starts_with("/v1/v1/")) { path.remove_prefix(kVersion.size()); }
    return path;
}

httplib::TaskQueue* new_http_worker_pool(const ServeOptions& options) {
    const std::size_t queued_requests =
        static_cast<std::size_t>(options.max_concurrency) + options.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    // cpp-httplib runs each accepted connection's keep-alive loop as one pool task, so an
    // open connection — idle or not — occupies its worker for the whole idle window. Stock
    // sizes the pool max_n == base, capping both workers and, with them, simultaneous
    // connections; the keep-alive window makes that cap worth stating openly rather than
    // leaving hardwired: base workers keep request admission permanently reachable, and
    // connections up to --max-http-clients hold a worker each, with the rest queueing
    // (max_pending_requests deep) before the accept loop starts refusing them.
    const std::size_t worker_ceiling =
        std::max(worker_count, static_cast<std::size_t>(options.max_http_clients));
    return new httplib::ThreadPool(worker_count, worker_ceiling, queued_requests);
}

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
                       std::shared_ptr<product::TerminalPanel> panel)
    : options_(std::move(options)), openai_responses_store_(options_.response_store_max_records,
                                                            options_.response_store_max_bytes),
      operational_log_(logger), request_jsonl_(options_.request_log_jsonl, options_.artifact_path,
                                               std::move(logger), options_.request_log_rotation) {
    if (options_.log_stats_panel && panel != nullptr && panel->enabled()) {
        console_stats_ = std::make_unique<ConsoleStatsPanel>(
            std::move(panel), options_.speculative.ngram_draft_tokens != 0);
    }
    server_.new_task_queue = [this] { return new_http_worker_pool(options_); };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
}

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure); }
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    owner_->record_response_failure(context_.id, failure);
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    request_jsonl_.write_request_start(context);
    operational_log_.request_start(context);
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    metrics_.rejected();
    request_jsonl_.write_request_rejected(context);
    operational_log_.request_rejected(context);
    if (console_stats_) {
        console_stats_->request_rejected(
            make_request_failure(RequestFailurePhase::Prepare, context.error));
    }
}

infernix::GenerationFirstTokenObserver HttpServer::first_token_observer() {
    return [this](const infernix::GenerationFirstTokenObservation& observation) {
        metrics_.first_token(observation);
    };
}

infernix::GenerationSchedulingObserver HttpServer::scheduling_observer(std::uint64_t request_id,
                                                                     std::string http_request_id) {
    if (!request_jsonl_.enabled()) { return {}; }
    return [this, request_id, http_request_id = std::move(http_request_id)](
               const infernix::GenerationSchedulingObservation& observation) {
        request_jsonl_.write_request_scheduling(request_id, http_request_id, observation);
    };
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    metrics_.done(outcome);
    request_jsonl_.write_request_done(context, outcome);
    operational_log_.request_done(context, outcome);
    if (console_stats_) { console_stats_->request_done(outcome); }
}

void HttpServer::record_request_failure(const RequestLogContext& context,
                                        const RequestFailure& failure) {
    metrics_.failed(failure.classification == RequestFailureClass::ClientDisconnected);
    request_jsonl_.write_request_error(context, failure.machine_message);
    operational_log_.request_failure(context, failure);
    if (console_stats_) { console_stats_->request_failure(failure); }
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    metrics_.response_failed();
    operational_log_.response_failure(request_id, failure);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock                     = std::chrono::steady_clock;
    infernix::RuntimeStats previous   = service_->runtime_stats();
    Clock::time_point previous_time = Clock::now();
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);
    Clock::time_point next_deadline = previous_time + interval;
    // An exception leaving this thread would terminate the server: a failed report is noted on
    // stderr (once; the log writers may be what failed) and the next interval reports again.
    bool failure_noted       = false;
    const auto note_failure = [&failure_noted](const char* what) noexcept {
        if (failure_noted) { return; }
        failure_noted = true;
        std::fprintf(stderr, "[infernix-serve] throughput report failed: %s; reporting continues\n",
                     what);
    };

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }

        try {
            const infernix::RuntimeStats current = service_->runtime_stats();
            const Clock::time_point now        = Clock::now();
            const ThroughputReport report      = make_throughput_report(
                previous, current, std::chrono::duration<double>(now - previous_time).count());
            previous      = current;
            previous_time = now;
            if (report_has_activity(report)) { record_throughput(report); }
            if (console_stats_) { console_stats_->runtime(current); }
        } catch (const std::exception& error) {
            note_failure(error.what());
        } catch (...) {
            note_failure("unknown error");
        }
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }

    try {
        const infernix::RuntimeStats current = service_->runtime_stats();
        const Clock::time_point now        = Clock::now();
        ThroughputReport tail              = make_throughput_report(
            previous, current, std::chrono::duration<double>(now - previous_time).count());
        // The exact partial interval remains useful to measurement consumers. Pretty throughput is
        // a fixed-cadence operational record and deliberately has no irregular shutdown tail.
        tail.final_interval = true;
        request_jsonl_.write_throughput(tail);
    } catch (const std::exception& error) {
        note_failure(error.what());
    } catch (...) {
        note_failure("unknown error");
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    // HTTP keep-alive window after a response finishes (cpp-httplib defaults to 5 s, which
    // closes pooled connections between agent turns; clients then pay a reconnect — or race
    // the close if their pool outlives it). The library's timeout close is already graceful
    // (drain_and_close_socket: a half-close, then a bounded drain), and a live request re-arms
    // the window on both sides, so no per-response retirement is needed. A client that probes a
    // pooled socket before reuse still loses a request written between its probe and a close in
    // flight (a POST is not retried), so the server must not close first: clients that read the
    // Keep-Alive header retire at the advertised timeout, which the close follows by
    // kKeepAliveBufferSec; clients that do not (Bun's fetch: 4-5 minutes) are outlasted by the
    // default window. Idle connections hold a worker each — bounded by the pool ceiling
    // (--max-http-clients), not by the window.
    server_.set_keep_alive_timeout(options_.keep_alive_timeout_sec);
    server_.set_keep_alive_timeout_buffer(kKeepAliveBufferSec);
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta, "
              "anthropic-user-profile-id"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_http_request_id(req, res);
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Accept both the OpenAI-style bearer token and the Anthropic-style
        // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
        // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
        const bool bearer_ok =
            matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            // Render the 401 in the shape the target endpoint speaks.
            if (is_anthropic_path(req.path)) {
                write_anthropic_error(res, error, res.get_header_value("request-id"));
            } else {
                write_openai_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_http_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    operational_log_.http_failure(
                        endpoint_name(req.path),
                        make_request_failure(RequestFailurePhase::Http, e.error()),
                        response_request_id(res));
                }
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, e.error(), res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, e.error());
                }
            } catch (const std::exception& e) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                    response_request_id(res));
                if (is_anthropic_path(req.path)) {
                    ApiError error;
                    error.status  = 500;
                    error.message = e.what();
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_exception(res, e);
                }
            } catch (...) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                    response_request_id(res));
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, error);
                }
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"}}.dump(),
                        "application/json");
    });
    server_.Get(api_route_pattern("/models"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_models(req, res);
                });
    server_.Get("/admin/expert-placement",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_expert_placement_get(req, res);
                 });
    server_.Post("/admin/expert-placement",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_expert_placement_post(req, res);
                 });
    server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        const auto stats = service_->runtime_stats();
        const auto placement = service_->expert_placement_status();
        res.set_header("Cache-Control", "no-store");
        res.set_content(metrics_.render(stats, placement, service_->is_available()),
                        "text/plain; version=0.0.4; charset=utf-8");
    });
    server_.Get(api_route_pattern(R"(/models/(.+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_model(req, res);
                });
    server_.Post(api_route_pattern("/chat/completions"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post(api_route_pattern("/responses"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_responses(req, res);
                 });
    server_.Get(api_route_pattern("/responses"), handle_responses_upgrade);
    server_.Post(api_route_pattern("/responses/input_tokens"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post(api_route_pattern("/responses/compact"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(api_route_pattern(R"(/responses/([^/]+)/cancel)"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(api_route_pattern(R"(/responses/([^/]+)/input_items)"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(api_route_pattern(R"(/responses/([^/]+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(api_route_pattern(R"(/responses/([^/]+))"),
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post(api_route_pattern("/messages/count_tokens"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post(api_route_pattern("/messages"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_messages(req, res);
                 });
    // /v1/systemone is TypeSafe Jev's name for the same request, so a Jev client needs only a URL.
    for (const char* endpoint : {"/decide", "/systemone"}) {
        server_.Post(api_route_pattern(endpoint),
                     [this](const httplib::Request& req, httplib::Response& res) {
                         handle_decide(req, res);
                     });
    }
}


bool expert_placement_post_allowed(const httplib::Request& request, bool api_key_set,
                                   std::string* reason) {
    if (api_key_set) { return true; }
    if (!is_loopback_addr(request.remote_addr)) {
        if (reason != nullptr) {
            *reason = "POST /admin/expert-placement requires a loopback client or --api-key";
        }
        return false;
    }
    const std::string fetch_site = ascii_lower(request.get_header_value("Sec-Fetch-Site"));
    if (!fetch_site.empty() && fetch_site != "none" && fetch_site != "same-origin") {
        if (reason != nullptr) {
            *reason = "cross-origin POST /admin/expert-placement is refused";
        }
        return false;
    }
    const std::string origin = request.get_header_value("Origin");
    if (!origin.empty() && !is_loopback_origin(origin)) {
        if (reason != nullptr) {
            *reason = "cross-origin POST /admin/expert-placement is refused";
        }
        return false;
    }
    return true;
}

void HttpServer::handle_expert_placement_get(const httplib::Request& req, httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    if (req.has_param("export")) {
        res.status = 400;
        res.set_content(
            nlohmann::json{{"error", "server-side ?export=PATH is not supported; use GET /admin/expert-placement?format=csv"}}
                .dump(),
            "application/json");
        return;
    }
    if (req.has_param("format")) {
        const std::string format = req.get_param_value("format");
        if (format == "csv") {
            std::string csv;
            std::string error;
            if (!service_->export_expert_placement_csv(&csv, &error)) {
                res.status = 500;
                res.set_content(nlohmann::json{{"error", error.empty() ? "export failed" : error}}.dump(),
                                "application/json");
                return;
            }
            res.set_content(std::move(csv), "text/csv; charset=utf-8");
            return;
        }
        if (format != "json") {
            res.status = 400;
            res.set_content(nlohmann::json{{"error", "format must be json or csv"}}.dump(), "application/json");
            return;
        }
    }
    const infernix::ExpertPlacementReport report = service_->expert_placement_status();
    res.set_content(
        nlohmann::json{{"supported", report.supported},
                       {"resident", report.resident},
                       {"switching", report.switching},
                       {"frames", report.frames},
                       {"frame_limit", report.frame_limit},
                       {"target", report.target},
                       {"pinned", report.pinned},
                       {"residents", report.residents},
                       {"tier_slots", report.tier_slots},
                       {"tier_residents", report.tier_residents},
                       {"tier_target", report.tier_target},
                       {"fill_total", report.fill_total},
                       {"fill_seeded", report.fill_seeded},
                       {"last_switch", {{"ok", report.last_switch_ok}, {"message", report.last_switch_message}}},
                       {"mechanism",
                        {{"total_experts", report.total_experts},
                         {"vram", {{"experts", report.residents}, {"bytes", report.pool_bytes},
                                   {"frame_bytes", report.frame_bytes}, {"pinned", report.pinned}}},
                         {"ram", {{"experts", report.tier_residents}, {"shadows", report.tier_shadows},
                                  {"slots", report.tier_slots},
                                  {"record_bytes", report.expert_record_bytes},
                                  {"target", report.tier_target}}},
                         {"ssd", {{"experts", report.ssd_experts}}},
                         {"kv", {{"bytes", report.kv_bytes}}},
                         {"vram_free", report.vram_free},
                         {"vram_total", report.vram_total},
                         {"host_total", report.host_total},
                         {"host_available", report.host_available},
                         {"landing_slots", report.landing_slots},
                         {"swaps", {{"routed", report.swap_routed}, {"hits", report.swap_hits},
                                    {"promotions", report.swap_promotions}, {"demotions", report.swap_demotions},
                                    {"admitted", report.swap_admitted},
                                    {"promotion_bytes", report.swap_promotion_bytes},
                                    {"demotion_bytes", report.swap_demotion_bytes}}}}}}
            .dump(),
        "application/json");
}

void HttpServer::handle_expert_placement_post(const httplib::Request& req, httplib::Response& res) {
    res.set_header("Cache-Control", "no-store");
    std::string denied;
    if (!expert_placement_post_allowed(req, !options_.api_key.empty(), &denied)) {
        res.status = 403;
        res.set_content(nlohmann::json{{"error", denied}}.dump(), "application/json");
        return;
    }
    infernix::ExpertPlacementSwitch request;
    const bool dry_run = req.has_param("dry_run") && req.get_param_value("dry_run") != "0";
    std::string spec_text; // the new body's vram/ram/ssd, rebuilt as an --experts spec
    try {
        const nlohmann::json body = nlohmann::json::parse(req.body);
        // The new body: {"vram": N|"N%"|"all", "ram": N|"N%", "ssd": N|"N%"} or {"file": PATH}.
        // Shares resolve against the live placement's totals; counts pass through.
        if (body.contains("vram") || body.contains("ram") || body.contains("ssd")) {
            const infernix::ExpertPlacementReport now = service_->expert_placement_status();
            if (!now.supported || now.total_experts == 0) {
                throw std::invalid_argument("this model runs without the expert cache");
            }
            const auto term = [&](const char* tier) -> std::string {
                if (!body.contains(tier)) { return {}; }
                const nlohmann::json& value = body[tier];
                if (value.is_number_unsigned()) { return value.dump(); }
                if (value.is_string()) { return value.get<std::string>(); }
                throw std::invalid_argument(std::string(tier) + " must be a count or a share");
            };
            std::vector<std::string> terms;
            for (const std::string& tier : {std::string("vram"), std::string("ram"), std::string("ssd")}) {
                const std::string value = term(tier.c_str());
                if (!value.empty()) { terms.push_back(tier + "=" + value); }
            }
            spec_text = "";
            for (std::size_t i = 0; i < terms.size(); ++i) {
                spec_text += (i == 0 ? "" : ",") + terms[i];
            }
            const infernix::ExpertPlacementPreview preview =
                service_->preview_expert_placement(spec_text);
            if (dry_run) {
                res.set_content(nlohmann::json{{"dry_run", true},
                                               {"applied", false},
                                               {"total_experts", preview.total_experts},
                                               {"placement",
                                                {{"vram", preview.vram_experts},
                                                 {"ram", preview.ram_experts},
                                                 {"ssd", preview.ssd_experts}}},
                                               {"predicted",
                                                {{"vram_expert_bytes", preview.vram_expert_bytes},
                                                 {"vram_free_after", preview.vram_free_after},
                                                 {"ram_expert_bytes", preview.ram_expert_bytes},
                                                 {"ram_tier_slots", preview.ram_tier_slots},
                                                 {"fits", preview.fits},
                                                 {"ram_fits", preview.ram_fits}}}}
                                    .dump(),
                                "application/json");
                return;
            }
            const std::uint64_t vram_count = preview.vram_experts;
            const std::uint64_t ram_count  = preview.ram_experts;
            // vram=all maps to the resident default (the whole cache, no host expert bytes).
            request.vram_experts = vram_count >= now.total_experts ? now.frame_limit
                                                                   : static_cast<std::uint32_t>(vram_count);
            request.ram_experts = static_cast<std::uint32_t>(ram_count);
        }
        if (body.contains("file")) {
            if (!body["file"].is_string()) { throw std::invalid_argument("file must be a path"); }
            request.placement_file = body["file"].get<std::string>();
        }
        if (request.vram_experts == 0 && request.placement_file.empty()) {
            throw std::invalid_argument("the switch needs {\"vram\": N|\"N%\", \"ram\": ...} or {\"file\": PATH}");
        }
    } catch (const std::exception& parse) {
        res.status = 400;
        res.set_content(nlohmann::json{{"error", "the switch needs {\"vram\": N|\"N%\", \"ram\": ...} "
                                                 "or {\"file\": PATH}: " + std::string(parse.what())}}
                            .dump(),
                        "application/json");
        return;
    }
    std::string error;
    if (!service_->request_expert_placement(request, &error)) {
        res.status = 409;
        res.set_content(nlohmann::json{{"error", error.empty() ? "the switch was refused" : error}}.dump(),
                        "application/json");
        return;
    }
    const infernix::ExpertPlacementReport report = service_->expert_placement_status();
    res.set_content(nlohmann::json{{"accepted", true},
                                   {"target", report.target},
                                   {"switching", report.switching},
                                   {"note", "applied at the next round boundary; GET tracks progress"}}
                       .dump(),
                   "application/json");
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now(), options_.max_context,
                                     model_metadata_, chat_template_caps_, served_model_names_),
                    "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (!accepts_model_name(id, public_model_id_, served_model_names_)) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(make_model_object(id, unix_time_now(), options_.max_context,
                                      model_metadata_, chat_template_caps_),
                    "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationService& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const infernix::LoadSummary load = service.load_summary();
    // memory_summary waits for the completed worker boundary, including warmup publication.
    const infernix::MemorySummary memory  = service.memory_summary();
    const infernix::RuntimeStats baseline = service.runtime_stats();
    const infernix::ExpertPlacementReport placement_baseline = service.expert_placement_status();
    public_model_id_                    = resolve_public_model_id(options_, load.model_name);
    served_model_names_                 = resolve_served_model_names(options_, public_model_id_);
    model_metadata_                     = service.model_metadata();
    chat_template_caps_ = probe_chat_template_caps([&service](const GenerationRequest& request) {
        return service.count_prompt_tokens(request);
    });
    decide_labels_                      = build_decide_alphabet(
        [&service](std::string_view text) { return service.tokenize_text(text); });
    service_                            = &service;
    metrics_.configure(public_model_id_, service.engine_options(), memory, baseline, placement_baseline);
    request_jsonl_.write_server_start(options_, service.engine_options(),
                                      service.sampling_defaults(), public_model_id_, load, memory);
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (console_stats_) { console_stats_->show(); }
    if (options_.log_stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        stop_stats_reporter();
        return result;
    } catch (...) {
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() {
    server_.stop();
    if (service_ != nullptr) { service_->stop(); }
}

} // namespace infernix::serve
