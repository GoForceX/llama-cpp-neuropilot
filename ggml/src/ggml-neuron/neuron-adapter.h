#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct NeuronModel;
struct NeuronCompilation;
struct NeuronExecution;
struct NeuronDevice;

struct NeuronOperandType {
    int32_t   type;
    uint32_t  dimensionCount;
    const uint32_t * dimensions;
    float     scale;
    int32_t   zeroPoint;
};

struct NeuronSymmPerChannelQuantParams {
    uint32_t channelDim;
    uint32_t scaleCount;
    const float * scales;
};

struct NeuronRuntimeVersion {
    int32_t major;
    int32_t minor;
    int32_t patch;
};

enum NeuronType {
    NEURON_INT32                        = 1,
    NEURON_TENSOR_FLOAT32               = 3,
    NEURON_TENSOR_INT32                 = 4,
    NEURON_TENSOR_QUANT8_ASYMM          = 5,
    NEURON_BOOL                         = 6,
    NEURON_TENSOR_FLOAT16               = 8,
    NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL = 11,
    NEURON_TENSOR_QUANT8_ASYMM_SIGNED   = 14,
};

enum NeuronOperation {
    NEURON_CONV_2D = 3,
};

enum NeuronPadding {
    NEURON_PADDING_VALID = 2,
};

enum NeuronFuse {
    NEURON_FUSED_NONE = 0,
};

enum NeuronPreference {
    NEURON_PREFER_FAST_SINGLE_ANSWER = 1,
};

namespace ggml_neuron {

using ModelCreateFn = int (*)(NeuronModel **);
using ModelFreeFn = int (*)(NeuronModel *);
using ModelAddOperandFn = int (*)(NeuronModel *, const NeuronOperandType *);
using ModelSetOperandValueFn = int (*)(NeuronModel *, int32_t, const void *, size_t);
using ModelSetSymmPerChannelQuantParamsFn =
    int (*)(NeuronModel *, int32_t, const NeuronSymmPerChannelQuantParams *);
using ModelAddOperationFn =
    int (*)(NeuronModel *, int32_t, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
using ModelIdentifyInputsOutputsFn =
    int (*)(NeuronModel *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
using ModelFinishFn = int (*)(NeuronModel *);

using CompilationCreateFn = int (*)(NeuronModel *, NeuronCompilation **);
using CompilationCreateForDevicesFn =
    int (*)(NeuronModel *, NeuronDevice * const *, uint32_t, NeuronCompilation **);
using CompilationFreeFn = int (*)(NeuronCompilation *);
using CompilationFinishFn = int (*)(NeuronCompilation *);
using CompilationSetPreferenceFn = int (*)(NeuronCompilation *, int32_t);
using CompilationSetCachingFn = int (*)(NeuronCompilation *, const char *, const uint8_t *);
using CompilationGetSizeFn = int (*)(NeuronCompilation *, size_t *);
using CompilationGetPaddedSizeFn = int (*)(NeuronCompilation *, int32_t, size_t *);
using CompilationSetL1MemoryFn = int (*)(NeuronCompilation *, uint32_t);

using ExecutionCreateFn = int (*)(NeuronCompilation *, NeuronExecution **);
using ExecutionFreeFn = int (*)(NeuronExecution *);
using ExecutionSetInputFn =
    int (*)(NeuronExecution *, int32_t, const NeuronOperandType *, const void *, size_t);
using ExecutionSetOutputFn =
    int (*)(NeuronExecution *, int32_t, const NeuronOperandType *, void *, size_t);
using ExecutionComputeFn = int (*)(NeuronExecution *);
using ExecutionSetBoostHintFn = int (*)(NeuronExecution *, uint8_t);

using DeviceCountFn = int (*)(uint32_t *);
using DeviceGetFn = int (*)(uint32_t, NeuronDevice **);
using DeviceGetNameFn = int (*)(const NeuronDevice *, const char **);
using GetVersionFn = int (*)(NeuronRuntimeVersion *);
using GetL1MemoryFn = int (*)(int32_t *);

struct Api {
    void * handle = nullptr;

    ModelCreateFn model_create = nullptr;
    ModelFreeFn model_free = nullptr;
    ModelAddOperandFn model_add_operand = nullptr;
    ModelSetOperandValueFn model_set_operand_value = nullptr;
    ModelSetSymmPerChannelQuantParamsFn model_set_symm_per_channel_quant_params = nullptr;
    ModelAddOperationFn model_add_operation = nullptr;
    ModelIdentifyInputsOutputsFn model_identify_inputs_outputs = nullptr;
    ModelFinishFn model_finish = nullptr;

    CompilationCreateFn compilation_create = nullptr;
    CompilationCreateForDevicesFn compilation_create_for_devices = nullptr;
    CompilationFreeFn compilation_free = nullptr;
    CompilationFinishFn compilation_finish = nullptr;
    CompilationSetPreferenceFn compilation_set_preference = nullptr;
    CompilationSetCachingFn compilation_set_caching = nullptr;
    CompilationGetSizeFn compilation_get_compiled_network_size = nullptr;
    CompilationGetPaddedSizeFn compilation_get_input_padded_size = nullptr;
    CompilationGetPaddedSizeFn compilation_get_output_padded_size = nullptr;
    CompilationSetL1MemoryFn compilation_set_l1_memory_size_kb = nullptr;

    ExecutionCreateFn execution_create = nullptr;
    ExecutionFreeFn execution_free = nullptr;
    ExecutionSetInputFn execution_set_input = nullptr;
    ExecutionSetOutputFn execution_set_output = nullptr;
    ExecutionComputeFn execution_compute = nullptr;
    ExecutionSetBoostHintFn execution_set_boost_hint = nullptr;

    DeviceCountFn get_device_count = nullptr;
    DeviceGetFn get_device = nullptr;
    DeviceGetNameFn device_get_name = nullptr;
    GetVersionFn get_version = nullptr;
    GetL1MemoryFn get_l1_memory_size_kb = nullptr;

    std::string library_path;
    std::string error;
    NeuronRuntimeVersion version = { 0, 0, 0 };
    int32_t l1_memory_kb = 0;

    bool ok() const {
        return handle != nullptr;
    }
};

// Loads the adapter once. Returns false and fills error when no compatible
// library is found.
bool load(Api * api);

Api & api();

int score();

} // namespace ggml_neuron
