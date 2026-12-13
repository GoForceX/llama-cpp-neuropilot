#include "neuron-adapter.h"

#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace ggml_neuron {

namespace {

#if !defined(_WIN32)

template <typename T>
bool load_required(Api * api, const char * name, T * fn) {
    void * sym = dlsym(api->handle, name);
    if (sym == nullptr) {
        api->error = std::string("missing symbol: ") + name;
        return false;
    }
    *fn = (T) sym;
    return true;
}

template <typename T>
void load_optional(Api * api, const char * name, T * fn) {
    void * sym = dlsym(api->handle, name);
    if (sym != nullptr) {
        *fn = (T) sym;
    }
}

bool open_library(Api * api, const char * name) {
    api->handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (api->handle == nullptr) {
        const char * err = dlerror();
        api->error = err != nullptr ? err : "dlopen failed";
        return false;
    }
    api->library_path = name;
    return true;
}

#endif

bool load_symbols(Api * api) {
#if defined(_WIN32)
    api->error = "NeuroPilot is only supported on Android and Linux";
    return false;
#else
    if (!load_required(api, "NeuronModel_create", &api->model_create) ||
        !load_required(api, "NeuronModel_free", &api->model_free) ||
        !load_required(api, "NeuronModel_addOperand", &api->model_add_operand) ||
        !load_required(api, "NeuronModel_setOperandValue", &api->model_set_operand_value) ||
        !load_required(api, "NeuronModel_addOperation", &api->model_add_operation) ||
        !load_required(api, "NeuronModel_identifyInputsAndOutputs", &api->model_identify_inputs_outputs) ||
        !load_required(api, "NeuronModel_finish", &api->model_finish) ||
        !load_required(api, "NeuronCompilation_create", &api->compilation_create) ||
        !load_required(api, "NeuronCompilation_free", &api->compilation_free) ||
        !load_required(api, "NeuronCompilation_finish", &api->compilation_finish) ||
        !load_required(api, "NeuronExecution_create", &api->execution_create) ||
        !load_required(api, "NeuronExecution_free", &api->execution_free) ||
        !load_required(api, "NeuronExecution_setInput", &api->execution_set_input) ||
        !load_required(api, "NeuronExecution_setOutput", &api->execution_set_output) ||
        !load_required(api, "NeuronExecution_compute", &api->execution_compute)) {
        return false;
    }

    load_optional(api, "NeuronModel_setOperandSymmPerChannelQuantParams", &api->model_set_symm_per_channel_quant_params);
    load_optional(api, "NeuronCompilation_createForDevices", &api->compilation_create_for_devices);
    load_optional(api, "NeuronCompilation_setPreference", &api->compilation_set_preference);
    load_optional(api, "NeuronCompilation_setCaching", &api->compilation_set_caching);
    load_optional(api, "NeuronCompilation_getCompiledNetworkSize", &api->compilation_get_compiled_network_size);
    load_optional(api, "NeuronCompilation_getInputPaddedSize", &api->compilation_get_input_padded_size);
    load_optional(api, "NeuronCompilation_getOutputPaddedSize", &api->compilation_get_output_padded_size);
    load_optional(api, "NeuronCompilation_setL1MemorySizeKb", &api->compilation_set_l1_memory_size_kb);
    load_optional(api, "NeuronExecution_setBoostHint", &api->execution_set_boost_hint);
    load_optional(api, "Neuron_getDeviceCount", &api->get_device_count);
    load_optional(api, "Neuron_getDevice", &api->get_device);
    load_optional(api, "NeuronDevice_getName", &api->device_get_name);
    load_optional(api, "Neuron_getVersion", &api->get_version);
    load_optional(api, "Neuron_getL1MemorySizeKb", &api->get_l1_memory_size_kb);

    if (api->get_version != nullptr && api->get_version(&api->version) != 0) {
        api->version = { 0, 0, 0 };
    }
    if (api->get_l1_memory_size_kb != nullptr &&
        api->get_l1_memory_size_kb(&api->l1_memory_kb) != 0) {
        api->l1_memory_kb = 0;
    }
    return true;
#endif
}

} // namespace

bool load(Api * api) {
    *api = Api();

#if defined(_WIN32)
    api->error = "NeuroPilot is only supported on Android and Linux";
    return false;
#else
    const char * env_library = std::getenv("GGML_NEURON_LIBRARY");
    std::vector<const char *> candidates;
    if (env_library != nullptr && env_library[0] != '\0') {
        candidates.push_back(env_library);
    }
    candidates.push_back("libneuronusdk_adapter.9.mtk.so");
    candidates.push_back("libneuronusdk_adapter.mtk.so");
    candidates.push_back("libneuronusdk_adapter.so");

    for (const char * candidate : candidates) {
        if (!open_library(api, candidate)) {
            GGML_LOG_DEBUG("%s: failed to load %s: %s\n",
                    __func__, candidate, api->error.c_str());
            continue;
        }
        if (!load_symbols(api)) {
            GGML_LOG_DEBUG("%s: %s does not provide the required API: %s\n",
                    __func__, candidate, api->error.c_str());
            dlclose(api->handle);
            api->handle = nullptr;
            api->library_path.clear();
            continue;
        }
        GGML_LOG_INFO("%s: loaded %s, NeuroPilot %d.%d.%d, L1 %d KB\n",
                __func__, candidate,
                api->version.major, api->version.minor, api->version.patch,
                api->l1_memory_kb);
        api->error.clear();
        return true;
    }

    if (api->error.empty()) {
        api->error = "NeuroPilot adapter library not found";
    }
    return false;
#endif
}

Api & api() {
    static Api instance;
    static std::once_flag once;
    std::call_once(once, []() {
        load(&instance);
    });
    return instance;
}

int score() {
    return api().ok() ? 100 : 0;
}

} // namespace ggml_neuron
