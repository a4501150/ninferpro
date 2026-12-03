// Engine option combinations the Engine rejects before it reads any artifact.
#include "infernix/engine.h"
#include "models/registry.h"
#include "runtime/engine/engine_options.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// The exception an Engine over a nonexistent artifact raises for these options.
std::string construction_error(infernix::EngineOptions options, bool& invalid_argument,
                               const char* artifact = "absent-artifact-for-option-validation.ninfer") {
    options.artifact_path = artifact;
    try {
        infernix::Engine engine(std::move(options));
    } catch (const std::invalid_argument& error) {
        invalid_argument = true;
        return error.what();
    } catch (const std::exception& error) {
        invalid_argument = false;
        return error.what();
    }
    invalid_argument = false;
    return {};
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    infernix::EngineOptions options;
    // Both artifact extensions name the same container; any other is rejected before reading.
    for (const char* artifact : {"absent-artifact.infernix", "absent-artifact.ninfer"}) {
        bool invalid_argument  = false;
        const std::string what = construction_error(options, invalid_argument, artifact);
        failures += check(what.find("accepts only") == std::string::npos,
                          "an .infernix or .ninfer artifact path was rejected by its extension");
    }
    {
        bool invalid_argument  = false;
        const std::string what = construction_error(options, invalid_argument, "absent-artifact.gguf");
        failures += check(invalid_argument &&
                              what.find("accepts only .infernix and .ninfer") != std::string::npos,
                          "an artifact path with another extension was accepted");
    }
    // Every KV format passes option validation.
    for (const auto storage :
         {infernix::KvCacheStorage::BFloat16, infernix::KvCacheStorage::Int8Group64,
          infernix::KvCacheStorage::Nvfp4Group16}) {
        options.kv_cache       = storage;
        bool invalid_argument  = false;
        const std::string what = construction_error(options, invalid_argument);
        failures += check(what.find("INT8 KV") == std::string::npos &&
                              what.find("NVFP4 KV") == std::string::npos,
                          "a valid KV format was rejected");
    }
    // The prompt split workspace is bounded and applies to every KV cache.
    options.kv_cache = infernix::KvCacheStorage::BFloat16;
    for (const std::uint32_t mib : {0U, infernix::kMaximumPrefillSplitWorkspaceMiB}) {
        options.prefill_split_workspace_mib = mib;
        bool split_invalid                  = false;
        const std::string text              = construction_error(options, split_invalid);
        failures += check(text.find("prefill_split_workspace_mib") == std::string::npos,
                          "a prompt split workspace within [0,16384] MiB was rejected");
    }
    options.prefill_split_workspace_mib = infernix::kMaximumPrefillSplitWorkspaceMiB + 1;
    bool split_invalid                  = false;
    const std::string split_text        = construction_error(options, split_invalid);
    failures += check(split_invalid && split_text.find("prefill_split_workspace_mib") !=
                                           std::string::npos,
                      "a prompt split workspace above 16384 MiB was accepted");
    // --logits-dtype: Qwen3.8-Flash-Next takes either; the Qwen3.5 family's head writes BF16 only
    // and refuses FP32 logits (as upstream refuses a head format that cannot produce them).
    {
        infernix::EngineOptions logits;
        logits.artifact_path = "model.ninfer";
        try {
            infernix::runtime::validate_engine_options(
                logits,
                infernix::models::family_option_rules(infernix::models::Architecture::Qwen4Exp));
        } catch (const std::exception& error) {
            failures += check(false, (std::string("Qwen4Exp rejected the default FP32 logits: ") +
                                      error.what())
                                         .c_str());
        }
        logits.logits_dtype = infernix::LogitsDtype::BF16;
        try {
            infernix::runtime::validate_engine_options(
                logits,
                infernix::models::family_option_rules(infernix::models::Architecture::Qwen3_5));
        } catch (const std::exception& error) {
            failures += check(false, (std::string("Qwen3.5 rejected BF16 logits: ") + error.what())
                                         .c_str());
        }
        logits.logits_dtype = infernix::LogitsDtype::FP32;
        bool refused        = false;
        std::string message;
        try {
            infernix::runtime::validate_engine_options(
                logits,
                infernix::models::family_option_rules(infernix::models::Architecture::Qwen3_5));
        } catch (const std::invalid_argument& error) {
            refused = true;
            message = error.what();
        }
        failures += check(refused && message.find("logits") != std::string::npos,
                          "Qwen3.5 accepted FP32 head logits");
        for (const auto architecture : {infernix::models::Architecture::Qwen3_5,
                                        infernix::models::Architecture::Qwen3_5Moe}) {
            bool moe_refused = false;
            try {
                infernix::runtime::validate_engine_options(
                    logits, infernix::models::family_option_rules(architecture));
            } catch (const std::invalid_argument&) { moe_refused = true; }
            failures += check(moe_refused, "a Qwen3.5-family architecture accepted FP32 head logits");
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Engine option validation\n";
    return failures == 0 ? 0 : 1;
}
