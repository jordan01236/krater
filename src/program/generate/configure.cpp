#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
#if defined(BASALT_BACKEND_HIP) && !defined(_WIN32)
    // HIP 7.13 shares hardware queues between streams and, to see whether one is idle, reads the last signal of every other
    // stream, which may be freed by then (VirtualGPU::IsQueueIdle keeps the bare handle).  Glimmer with pictures and long
    // prompts aborted there every few minutes, in the hipStreamSynchronize of a growing KV.  A queue per stream costs it
    // nothing; Nano on an RX 9070 XT would write 15% slower.  HIP reads this at its first call; a value from outside wins.
    if (adapter != nullptr && std::string(adapter->arch()) == "museglimmer") (void) setenv("DEBUG_HIP_DYNAMIC_QUEUES", "0", 0);
#endif
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
