#include "probe/probe.h"

#include "product/config/config_file.h"
#include "product/config/engine_config.h"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::probe {
namespace {

void print_probe_usage(std::ostream& out, std::string_view program_name) {
    out << "usage:\n"
        << "  " << program_name << " [MODEL.infernix] [options]\n\n"
        << "Probe local CUDA/host hardware and, when MODEL.infernix is given, run exact dry-run\n"
        << "artifact sizing to recommend a static TOML serving profile.\n\n"
        << "options:\n"
        << "  --device N                       CUDA device index (default: 0)\n"
        << "  --draft-model FILE               companion drafter artifact (DFlash2 / DSpark)\n"
        << "  --ngram-volume FILE              explicit n-gram volume path\n"
        << "  --ngram-residency volume|ram     n-gram residency (default: volume)\n"
        << "  --spec auto|none|mtp|dflash2|dspark  speculative decoding mode (default: auto)\n"
        << "  --kv-dtype TYPE                  KV dtype: int8, bf16, fp8, nvfp4, k8v4, vq2, k4v2\n"
        << "                                   (default: int8)\n"
        << "  --max-context N                  per-request context ceiling\n"
        << "  --kv-capacity N                  shared KV pool size in tokens\n"
        << "  --max-concurrency N              concurrent lanes, 1-8\n"
        << "  --prefill-chunk N                prefill chunk size (positive multiple of 128)\n"
        << "  --prefill-chunk-beside-decode N  mixed-round prefill chunk cap\n"
        << "  --host-context-mib N             pinned Host prefix-cache size in MiB\n"
        << "  --vram-headroom-mib N            explicit VRAM headroom in MiB\n"
        << "  --ram-headroom-mib N             explicit host RAM headroom in MiB\n"
        << "  --vision / --no-vision           enable or disable the vision tower\n"
        << "  --vision-offload on|off          stream vision weights from pinned RAM (default: on)\n"
        << "  --reserve-vram-gb X              extra VRAM GiB to keep free for other programs\n"
        << "  --reserve-ram-gb X               extra host RAM GiB to keep free for other programs\n"
        << "  --host ADDR                      [serve] listen host (default: 0.0.0.0)\n"
        << "  --port N                         [serve] listen port (default: 8000)\n"
        << "  --served-model-name NAME         optional [serve] model alias\n"
        << "  --no-pcie-bench                  skip the 64 MiB pinned H2D PCIe bandwidth probe\n"
        << "  --allow-busy                     allow probing when another compute workload holds the GPU\n"
        << "  --toml-only                      print only the recommended TOML to stdout\n"
        << "  --json                           print structured JSON to stdout\n"
        << "  --out FILE                       write recommended TOML to FILE\n"
        << "  --force                          allow --out FILE to overwrite an existing file\n"
        << "  -h, --help                       show this help\n";
}

double parse_nonneg_double(const char* text, const char* label) {
    if (text == nullptr || *text == '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": empty");
    }
    char* end        = nullptr;
    const double val = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(val) || val < 0.0) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return val;
}

} // namespace

int run_probe_cli(int argc, char** argv, std::string_view program_name) {
    try {
        ProbeRequest req;
        bool toml_only = false;
        bool as_json   = false;
        bool force     = false;
        std::filesystem::path out_file;

        for (int i = 0; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto need       = [&](const char* flag) -> const char* {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string(flag) + " requires a value");
                }
                return argv[++i];
            };

            if (arg == "-h" || arg == "--help") {
                print_probe_usage(std::cout, program_name);
                return 0;
            } else if (arg == "--device") {
                req.device = product::parse_nonnegative_int(need("--device"), "device");
            } else if (arg == "--draft-model") {
                req.draft_model_path = need("--draft-model");
            } else if (arg == "--ngram-volume") {
                req.ngram_volume_path = need("--ngram-volume");
            } else if (arg == "--ngram-residency") {
                const std::string val = need("--ngram-residency");
                if (val != "volume" && val != "ram") {
                    throw std::invalid_argument("--ngram-residency must be volume or ram");
                }
                req.ngram_residency = val;
            } else if (arg == "--spec") {
                req.spec = need("--spec");
            } else if (arg == "--kv-dtype") {
                req.kv_dtype = product::parse_kv_dtype(need("--kv-dtype"));
            } else if (arg == "--max-context") {
                req.max_context = product::parse_u32(need("--max-context"), "max-context");
            } else if (arg == "--kv-capacity") {
                req.kv_capacity = product::parse_kv_capacity(need("--kv-capacity"));
            } else if (arg == "--max-concurrency") {
                req.max_concurrency =
                    product::parse_u32(need("--max-concurrency"), "max-concurrency");
            } else if (arg == "--prefill-chunk") {
                req.prefill_chunk =
                    product::parse_prefill_chunk(need("--prefill-chunk"), "--prefill-chunk");
            } else if (arg == "--prefill-chunk-beside-decode") {
                req.prefill_chunk_beside_decode = product::parse_prefill_chunk(
                    need("--prefill-chunk-beside-decode"), "--prefill-chunk-beside-decode");
            } else if (arg == "--host-context-mib") {
                req.host_context_mib =
                    product::parse_u64(need("--host-context-mib"), "host-context-mib");
            } else if (arg == "--vram-headroom-mib") {
                req.vram_headroom_mib =
                    product::parse_u64(need("--vram-headroom-mib"), "vram-headroom-mib");
            } else if (arg == "--ram-headroom-mib") {
                req.ram_headroom_mib =
                    product::parse_u64(need("--ram-headroom-mib"), "ram-headroom-mib");
            } else if (arg == "--vision") {
                req.vision = true;
            } else if (arg == "--no-vision") {
                req.vision = false;
            } else if (arg == "--vision-offload") {
                req.vision_offload = product::parse_vision_offload(need("--vision-offload"));
            } else if (arg == "--reserve-vram-gb") {
                req.reserve_vram_gib = parse_nonneg_double(need("--reserve-vram-gb"), "reserve-vram-gb");
            } else if (arg == "--reserve-ram-gb") {
                req.reserve_ram_gib = parse_nonneg_double(need("--reserve-ram-gb"), "reserve-ram-gb");
            } else if (arg == "--host") {
                req.host = need("--host");
                if (req.host.empty()) { throw std::invalid_argument("--host must not be empty"); }
            } else if (arg == "--port") {
                req.port = product::parse_nonnegative_int(need("--port"), "port");
                if (req.port < 1 || req.port > 65535) {
                    throw std::invalid_argument("--port must be in [1,65535]");
                }
            } else if (arg == "--served-model-name") {
                req.served_model_name = need("--served-model-name");
            } else if (arg == "--no-pcie-bench") {
                req.measure_pcie = false;
            } else if (arg == "--allow-busy") {
                req.allow_busy = true;
            } else if (arg == "--toml-only") {
                toml_only = true;
            } else if (arg == "--json") {
                as_json = true;
            } else if (arg == "--out") {
                out_file = product::expand_user_path(need("--out"));
                if (out_file.empty()) { throw std::invalid_argument("--out needs a file path"); }
            } else if (arg == "--force") {
                force = true;
            } else if (!arg.starts_with("-") && req.artifact_path.empty()) {
                req.artifact_path = arg;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        if (toml_only && as_json) {
            throw std::invalid_argument("--toml-only and --json are mutually exclusive");
        }
        if ((toml_only || !out_file.empty()) && req.artifact_path.empty()) {
            throw std::invalid_argument("--toml-only and --out require a MODEL.infernix path");
        }

        if (!out_file.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(out_file, ec) && !force) {
                throw std::runtime_error("refusing to overwrite existing file " + out_file.string() +
                                         " (pass --force to overwrite)");
            }
        }

        const ProbeResult result = run_probe(req);

        if (!out_file.empty()) {
            std::ofstream ofs(out_file, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                throw std::runtime_error("cannot open " + out_file.string() + " for writing");
            }
            ofs << result.toml;
            ofs.flush();
            if (!ofs) {
                throw std::runtime_error("failed while writing " + out_file.string());
            }
        }

        if (as_json) {
            std::cout << to_json(result).dump(2) << '\n';
        } else if (toml_only) {
            std::cout << result.toml;
        } else {
            std::cout << format_human_report(result);
            if (!out_file.empty()) {
                std::cout << "Wrote profile to " << out_file.string() << '\n';
            }
        }
        return result.fits ? 0 : 2;
    } catch (const DeviceBusyError& e) {
        std::cerr << program_name << ": " << e.what() << '\n';
        return 3;
    } catch (const std::invalid_argument& e) {
        std::cerr << program_name << ": " << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << program_name << ": " << e.what() << '\n';
        return 1;
    }
}

} // namespace infernix::probe
