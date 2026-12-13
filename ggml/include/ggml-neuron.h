#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// MediaTek NeuroPilot (MDLA) backend.
//
// The backend offloads 2D matrix multiplications with at least 16 rows, and smaller matrices stay on the CPU or Vulkan backend.
// The NeuroPilot runtime is loaded with dlopen at runtime, so the build needs no MediaTek headers or libraries.
//
// Environment:
//   GGML_NEURON_LIBRARY         adapter library name or path (default: 9.mtk, mtk, plain)
//   GGML_NEURON_PRECISION       f16 (default) or int8 (experimental)
//   GGML_NEURON_INT8_ACT_SCALE  fixed activation scale for int8
//   GGML_NEURON_DEVICE          device name substring (default: mdla, auto: default)
//   GGML_NEURON_CACHE_DIR       compilation cache directory
//   GGML_NEURON_NO_CACHE        disable the compilation cache
//   GGML_NEURON_MAX_M           largest compiled M, up to 4096 (default: 4096)
//   GGML_NEURON_IO_LIMIT_MB     staging buffer limit per execution (default: 64)
//   GGML_NEURON_COMPILE_THREADS parallel compilations (default: 6)
//   GGML_NEURON_COMPILE_BUDGET_MB  temporary memory for compilations (default: 1024)
//   GGML_NEURON_IO_THREADS      helpers for activation conversion (default: 2)
//   GGML_NEURON_EXEC_THREADS    concurrent MDLA executions (default: 2)
//   GGML_NEURON_NO_TILE_HEURISTIC  keep the full bucket for square-ish large filters
//   GGML_NEURON_TILE_CAP        bucket cap for those filters (default: 1024)
//   GGML_DISABLE_NEURON         disable static registration

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_neuron_reg(void);

GGML_BACKEND_API ggml_backend_t ggml_backend_neuron_init(void);

GGML_BACKEND_API bool ggml_backend_is_neuron(ggml_backend_t backend);

// Returns 100 when the NeuroPilot adapter can be loaded, 0 otherwise.
// Used by the dynamic backend loader to skip the backend on unsupported hosts.
GGML_BACKEND_API int ggml_backend_neuron_score(void);

#ifdef __cplusplus
}
#endif
