#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-neuron.h"

#include "neuron-adapter.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr int64_t NEURON_MIN_PREFILL_M = 16;

// Every execution streams the full filter again, so one large execution beats several small ones even when rows are padded away.
constexpr int64_t NEURON_M_BUCKETS[] = { 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096 };
constexpr int64_t NEURON_MAX_BUCKET = 4096;
// Very wide or very large filters need a huge FP16 copy and fall outside the
// MDLA tile limits, so they stay on the CPU. A 32000 column output layer of a
// 1B model still fits, the 248320 column one of a 4B model does not.
constexpr int64_t NEURON_MAX_FILTER_N = 32768;
constexpr int64_t NEURON_MAX_FILTER_ELEMS = 128ll * 1024 * 1024;

enum class neuron_precision {
    f16,
    int8,
};

struct neuron_config {
    neuron_precision precision = neuron_precision::f16;
    float int8_act_scale = 1.0f / 32.0f;
    bool cache_enabled = true;
    int64_t max_m = NEURON_MAX_BUCKET;
    size_t io_limit = 64u << 20;
    int compile_threads = 6;
    int io_threads = 2;
    int exec_threads = 2;
    bool tile_heuristic = true;
    int64_t tile_cap = 1024;
    size_t compile_budget = 1u << 30;
    std::string cache_dir;
};

// The cache token covers the full filter, so it must hash gigabytes at model load. Four independent 64-bit lanes run at several GB/s, which is enough.
struct hash4_state {
    uint64_t lane[4];
    uint64_t total;
};

static inline uint64_t rotl64(uint64_t x, int n) {
    return (x << n) | (x >> (64 - n));
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static void hash4_init(hash4_state * s, uint64_t seed) {
    s->lane[0] = 0x9e3779b97f4a7c15ULL ^ seed;
    s->lane[1] = 0xc2b2ae3d27d4eb4fULL + seed;
    s->lane[2] = 0x165667b19e3779f9ULL ^ (seed * 3 + 1);
    s->lane[3] = 0x85ebca77c2b2ae63ULL + (seed * 5 + 7);
    s->total = 0;
}

static void hash4_update(hash4_state * s, const void * data, size_t size) {
    const uint8_t * p = (const uint8_t *) data;
    s->total += size;

    while (size >= 32) {
        for (int i = 0; i < 4; i++) {
            uint64_t w;
            memcpy(&w, p + 8 * i, sizeof(w));
            s->lane[i] = rotl64(s->lane[i] ^ w, 27) * 0x9e3779b97f4a7c15ULL;
        }
        p += 32;
        size -= 32;
    }
    if (size > 0) {
        uint8_t tail[32] = { 0 };
        memcpy(tail, p, size);
        for (int i = 0; i < 4; i++) {
            uint64_t w;
            memcpy(&w, tail + 8 * i, sizeof(w));
            s->lane[i] = rotl64(s->lane[i] ^ w, 27) * 0x9e3779b97f4a7c15ULL;
        }
    }
}

static void hash4_final(const hash4_state * s, uint8_t digest[32]) {
    for (int i = 0; i < 4; i++) {
        const uint64_t v = mix64(s->lane[i] ^ (s->total * 0x9e3779b97f4a7c15ULL + (uint64_t) i));
        for (int b = 0; b < 8; b++) {
            digest[8 * i + b] = (uint8_t) (v >> (8 * b));
        }
    }
}

static std::string env_string(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr ? value : "";
}

static bool env_is_set(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && strcmp(value, "0") != 0;
}

static int64_t env_int(const char * name, int64_t fallback) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    char * end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    return end != value && parsed > 0 ? (int64_t) parsed : fallback;
}

static std::string path_string(const std::filesystem::path & path) {
    try {
        return path.string();
    } catch (...) {
        return "";
    }
}

static int64_t read_mem_available_mb() {
    FILE * file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) {
        return 0;
    }
    char line[256];
    int64_t kb = 0;
    while (std::fgets(line, sizeof(line), file) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %lld kB", (long long *) &kb) == 1) {
            break;
        }
    }
    std::fclose(file);
    return kb / 1024;
}

struct memory_budget {
    std::mutex mutex;
    std::unordered_set<const void *> charged;
    int64_t limit = -2;
    int64_t used = 0;
    bool reported = false;
};

// Compiled networks hold a private copy of every filter, so the process runs out of memory on big models unless the planner knows when to stop claiming layers.
static int64_t memory_budget_limit() {
    static std::once_flag once;
    static int64_t limit = 0;
    std::call_once(once, [&] {
        const char * value = std::getenv("GGML_NEURON_MEMORY_BUDGET_MB");
        if (value != nullptr && value[0] != '\0') {
            char * end = nullptr;
            const long long parsed = std::strtoll(value, &end, 10);
            if (end != value && parsed >= 0) {
                limit = (int64_t) parsed << 20;
                return;
            }
        }
        // Compiled networks plus the runtime scratch space cost more than the filter bytes alone, so keep a wide margin for the model and the rest of the system.
        const int64_t available = read_mem_available_mb();
        limit = available > 0 ? std::max<int64_t>(available * 3 / 10, 128) << 20 : 0;
    });
    return limit;
}

static size_t compiled_param_bytes() {
    static const size_t bytes = env_string("GGML_NEURON_PRECISION") == "int8" ? 1 : 2;
    return bytes;
}

static bool memory_budget_accept(const ggml_tensor * src0) {
    static memory_budget budget;

    const int64_t limit = memory_budget_limit();
    if (limit == 0) {
        return true;
    }

    const int64_t bytes = src0->ne[0] * src0->ne[1] * (int64_t) compiled_param_bytes();
    std::lock_guard<std::mutex> lock(budget.mutex);
    if (budget.charged.count(src0) != 0) {
        return true;
    }
    if (budget.used + bytes > limit) {
        if (!budget.reported) {
            budget.reported = true;
            GGML_LOG_INFO("%s: memory budget of %" PRId64 " MiB reached, remaining filters stay on the CPU\n",
                    __func__, limit >> 20);
        }
        return false;
    }
    budget.charged.insert(src0);
    budget.used += bytes;
    return true;
}

static std::string default_cache_dir() {
    std::string dir = env_string("GGML_NEURON_CACHE_DIR");
    if (!dir.empty()) {
        return dir;
    }

    const std::string xdg = env_string("XDG_CACHE_HOME");
    if (!xdg.empty()) {
        return path_string(std::filesystem::path(xdg) / "ggml-neuron");
    }

    const std::string home = env_string("HOME");
    if (!home.empty()) {
        return path_string(std::filesystem::path(home) / ".cache" / "ggml-neuron");
    }

    return "";
}

static neuron_config load_config() {
    neuron_config config;

    std::string precision = env_string("GGML_NEURON_PRECISION");
    std::transform(precision.begin(), precision.end(), precision.begin(),
            [](unsigned char c) { return (char) std::tolower(c); });
    config.precision = precision == "int8" ? neuron_precision::int8 : neuron_precision::f16;

    const std::string act_scale = env_string("GGML_NEURON_INT8_ACT_SCALE");
    if (!act_scale.empty()) {
        char * end = nullptr;
        const float value = std::strtof(act_scale.c_str(), &end);
        if (end != act_scale.c_str() && value > 0.0f) {
            config.int8_act_scale = value;
        }
    }

    config.cache_enabled = !env_is_set("GGML_NEURON_NO_CACHE");
    config.max_m = std::min<int64_t>(env_int("GGML_NEURON_MAX_M", NEURON_MAX_BUCKET), NEURON_MAX_BUCKET);
    config.io_limit = (size_t) env_int("GGML_NEURON_IO_LIMIT_MB", 64) << 20;
    config.compile_threads = (int) std::min<int64_t>(env_int("GGML_NEURON_COMPILE_THREADS", 6), 16);
    config.io_threads = (int) std::min<int64_t>(env_int("GGML_NEURON_IO_THREADS", 2), 8);
    config.exec_threads = (int) std::min<int64_t>(env_int("GGML_NEURON_EXEC_THREADS", 2), 8);
    config.tile_heuristic = !env_is_set("GGML_NEURON_NO_TILE_HEURISTIC");
    config.tile_cap = env_int("GGML_NEURON_TILE_CAP", 1024);
    config.compile_budget = (size_t) env_int("GGML_NEURON_COMPILE_BUDGET_MB", 1024) << 20;
    config.cache_dir = default_cache_dir();
    if (config.cache_dir.empty()) {
        config.cache_enabled = false;
    }
    if (config.cache_enabled && !config.cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(config.cache_dir, ec);
        if (ec) {
            GGML_LOG_WARN("%s: cannot create cache directory %s: %s\n",
                    __func__, config.cache_dir.c_str(), ec.message().c_str());
            config.cache_enabled = false;
        }
    }
    return config;
}

static const neuron_config & config() {
    static const neuron_config cfg = load_config();
    return cfg;
}

static void fp32_to_fp16_row(const float * src, ggml_fp16_t * dst, int64_t n) {
    int64_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        const float32x4_t lo = vld1q_f32(src + i);
        const float32x4_t hi = vld1q_f32(src + i + 4);
        vst1q_f16((__fp16 *) (dst + i), vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi)));
    }
#endif
    if (i < n) {
        ggml_fp32_to_fp16_row(src + i, dst + i, n - i);
    }
}

static void fp16_to_fp32_row(const ggml_fp16_t * src, float * dst, int64_t n) {
    int64_t i = 0;
#if defined(__aarch64__)
    for (; i + 8 <= n; i += 8) {
        const float16x8_t v = vld1q_f16((const __fp16 *) (src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
#endif
    if (i < n) {
        ggml_fp16_to_fp32_row(src + i, dst + i, n - i);
    }
}

// The staging buffers hold tens of megabytes per execution and the conversions run at memory speed, so a few helper threads pay off.
struct io_pool {
    std::mutex run_mutex;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    const std::function<void(int, int)> * task = nullptr;
    uint64_t generation = 0;
    int participants = 1;
    int remaining = 0;
    bool stopping = false;
    std::vector<std::thread> threads;

    void worker(int index) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int, int)> * job = nullptr;
            int total = 1;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [this, seen] { return stopping || generation != seen; });
                if (stopping) {
                    return;
                }
                seen = generation;
                job = task;
                total = participants;
            }
            if (job != nullptr && index < total) {
                (*job)(index, total);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (--remaining == 0) {
                    done.notify_all();
                }
            }
        }
    }

    void run(const std::function<void(int, int)> & job, int count) {
        std::lock_guard<std::mutex> serializer(run_mutex);
        const int available = [this] {
            std::lock_guard<std::mutex> lock(mutex);
            return (int) threads.size() + 1;
        }();
        count = std::max(1, std::min<int>(count, available));
        if (count == 1) {
            job(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            task = &job;
            participants = count;
            remaining = (int) threads.size();
            generation++;
        }
        wake.notify_all();
        job(0, count);
        {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [this] { return remaining == 0; });
            task = nullptr;
        }
    }

    void start(int count) {
        std::lock_guard<std::mutex> lock(mutex);
        while ((int) threads.size() + 1 < count) {
            threads.emplace_back(&io_pool::worker, this, (int) threads.size() + 1);
        }
    }

    ~io_pool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        wake.notify_all();
        for (auto & thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }
};

// Square-ish large filters fall into a slow tiling in this runtime: a bucket of
// 2048 runs 1.7x to 2x slower per row than 1024, while wide filters prefer
// 2048. Keep the cap for the measured slow regime.
static int64_t bucket_cap(const neuron_config & cfg, int64_t k, int64_t n) {
    if (cfg.tile_heuristic && k >= 4096 && n >= 4096 && n < 2 * k) {
        return cfg.tile_cap;
    }
    return cfg.max_m;
}

// Largest bucket that keeps both staging buffers inside the I/O limit.
static int64_t max_bucket_for(const neuron_config & cfg, int64_t k, int64_t n) {
    const int64_t cap = bucket_cap(cfg, k, n);
    for (size_t i = sizeof(NEURON_M_BUCKETS) / sizeof(NEURON_M_BUCKETS[0]); i-- > 0;) {
        const int64_t bucket = NEURON_M_BUCKETS[i];
        if (bucket > cap) {
            continue;
        }
        if ((size_t) bucket * (size_t) k * 2 <= cfg.io_limit &&
            (size_t) bucket * (size_t) n * 2 <= cfg.io_limit) {
            return bucket;
        }
    }
    return 0;
}

struct m_chunk {
    int64_t bucket;
    int64_t rows;
};

// Prefer one execution that covers all rows: padding is much cheaper than streaming the filter again. Larger batches are sliced at the bucket cap.
static std::vector<m_chunk> plan_chunks(int64_t max_bucket, int64_t rows) {
    std::vector<m_chunk> plan;
    int64_t remaining = rows;
    while (remaining > 0) {
        int64_t bucket = max_bucket;
        for (const int64_t candidate : NEURON_M_BUCKETS) {
            if (candidate >= remaining && candidate <= max_bucket) {
                bucket = candidate;
                break;
            }
        }
        plan.push_back({ bucket, std::min(bucket, remaining) });
        remaining -= plan.back().rows;
    }
    return plan;
}

struct cache_key {
    const void * data;
    uint64_t fingerprint;
    int64_t k;
    int64_t n;
    int64_t bucket;
    enum ggml_type type;
    neuron_precision precision;

    bool operator==(const cache_key & other) const {
        return data == other.data &&
               fingerprint == other.fingerprint &&
               k == other.k &&
               n == other.n &&
               bucket == other.bucket &&
               type == other.type &&
               precision == other.precision;
    }
};

struct cache_key_hash {
    size_t operator()(const cache_key & key) const {
        size_t h = std::hash<const void *>()(key.data);
        h ^= std::hash<uint64_t>()(key.fingerprint) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(key.n) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(key.bucket) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>()((int) key.type) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>()((int) key.precision) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static uint64_t fnv1a(uint64_t h, const void * data, size_t size) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t weight_fingerprint(const ggml_tensor * tensor) {
    uint64_t h = 1469598103934665603ULL;
    h = fnv1a(h, &tensor->type, sizeof(tensor->type));
    h = fnv1a(h, tensor->ne, sizeof(tensor->ne));
    h = fnv1a(h, tensor->name, strlen(tensor->name));

    const size_t size = ggml_nbytes(tensor);
    const size_t sample = 256;
    if (size <= 4 * sample) {
        return fnv1a(h, tensor->data, size);
    }
    const size_t offsets[4] = {
        0,
        size / 3,
        (2 * size) / 3,
        size - sample,
    };
    for (size_t offset : offsets) {
        h = fnv1a(h, (const uint8_t *) tensor->data + offset, sample);
    }
    return h;
}

struct compiled_weights {
    std::vector<ggml_fp16_t> f16;
    std::vector<int8_t> q8;
    std::vector<float> scales;
    float input_scale = 0.0f;
    float output_scale = 0.0f;
};

struct compiled_op {
    // Two graph nodes can share a filter, and one execution must not be re-entered from two threads.
    std::mutex mutex;
    NeuronCompilation * compilation = nullptr;
    NeuronExecution * execution = nullptr;
    NeuronModel * model = nullptr;
    int64_t k = 0;
    int64_t n = 0;
    int64_t bucket = 0;
    neuron_precision precision = neuron_precision::f16;
    float input_scale = 0.0f;
    float output_scale = 0.0f;
    size_t input_size = 0;
    size_t output_size = 0;
    // Bindings survive between executions, so repeated calls with the same staging buffers skip them.
    void * bound_input[8] = {};
    void * bound_output[8] = {};
    // The runtime keeps the bias pointer after model creation.
    std::vector<ggml_fp16_t> bias_f16;
    std::vector<int32_t> bias_i32;

    ~compiled_op() {
        if (execution != nullptr) {
            ggml_neuron::api().execution_free(execution);
        }
        if (compilation != nullptr) {
            ggml_neuron::api().compilation_free(compilation);
        }
        if (model != nullptr) {
            ggml_neuron::api().model_free(model);
        }
    }

};

struct compile_job {
    cache_key key;
    const ggml_tensor * src0;
    int64_t bucket;
};

struct io_slot {
    void * input = nullptr;
    size_t input_size = 0;
    void * output = nullptr;
    size_t output_size = 0;
};

struct neuron_context {
    neuron_config cfg;
    std::mutex mutex;
    std::condition_variable cv;
    std::unordered_map<cache_key, std::unique_ptr<compiled_op>, cache_key_hash> cache;
    std::unordered_set<cache_key, cache_key_hash> pending;
    std::unordered_set<cache_key, cache_key_hash> failed;
    std::atomic<bool> logged_device{false};

    // Compilation is the slowest part of a cold run and the runtime compiles networks independently, so compile all filters of a graph in parallel.
    std::deque<compile_job> jobs;
    std::condition_variable job_cv;
    std::vector<std::thread> workers;
    bool stopping = false;
    std::mutex budget_mutex;
    std::condition_variable budget_cv;
    size_t inflight_bytes = 0;

    io_pool io;

    // The runtime streams the filter on every call, so a private staging pair per compiled op only wastes memory. Each execution worker owns one slot.
    std::shared_mutex io_mutex;
    std::vector<io_slot> io_slots;
    std::vector<void *> io_retired;
    std::mutex graph_mutex;

    explicit neuron_context(neuron_config config) : cfg(std::move(config)) {
        io_slots.resize(std::max(1, cfg.exec_threads));
        io.start(std::max(1, cfg.io_threads));
    }

    ~neuron_context() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        job_cv.notify_all();
        budget_cv.notify_all();
        for (auto & worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        for (io_slot & slot : io_slots) {
            free(slot.input);
            free(slot.output);
        }
        for (void * ptr : io_retired) {
            free(ptr);
        }
    }
};

static bool row_to_float(const ggml_tensor * tensor, int64_t row, float * out, int64_t k) {
    const char * src = (const char *) tensor->data + row * tensor->nb[1];
    if (tensor->type == GGML_TYPE_F32) {
        memcpy(out, src, (size_t) k * sizeof(float));
        return true;
    }
    if (tensor->type == GGML_TYPE_F16) {
        fp16_to_fp32_row((const ggml_fp16_t *) src, out, k);
        return true;
    }
    const ggml_to_float_t to_float = ggml_get_type_traits(tensor->type)->to_float;
    if (to_float == nullptr) {
        return false;
    }
    to_float(src, out, k);
    return true;
}

static bool prepare_weights(const ggml_tensor * src0, compiled_weights * weights,
        neuron_precision precision) {
    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    weights->f16.clear();
    weights->q8.clear();
    weights->scales.clear();

    if (precision == neuron_precision::f16) {
        weights->f16.resize((size_t) k * (size_t) n);
        for (int64_t row = 0; row < n; row++) {
            ggml_fp16_t * dst = weights->f16.data() + (size_t) row * k;
            const char * src = (const char *) src0->data + row * src0->nb[1];
            if (src0->type == GGML_TYPE_F16) {
                memcpy(dst, src, (size_t) k * sizeof(ggml_fp16_t));
            } else if (src0->type == GGML_TYPE_F32) {
                fp32_to_fp16_row((const float *) src, dst, k);
            } else {
                std::vector<float> tmp(k);
                if (!row_to_float(src0, row, tmp.data(), k)) {
                    return false;
                }
                fp32_to_fp16_row(tmp.data(), dst, k);
            }
        }
        return true;
    }

    weights->q8.resize((size_t) k * (size_t) n);
    weights->scales.resize(n);
    float max_acc = 0.0f;
    std::vector<float> tmp(k);

    for (int64_t row = 0; row < n; row++) {
        if (!row_to_float(src0, row, tmp.data(), k)) {
            return false;
        }
        float max_abs = 0.0f;
        for (int64_t i = 0; i < k; i++) {
            max_abs = std::max(max_abs, std::fabs(tmp[i]));
        }
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : (1.0f / 127.0f);
        weights->scales[row] = scale;

        int8_t * dst = weights->q8.data() + (size_t) row * k;
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < k; i++) {
            const float q = std::nearbyintf(tmp[i] / scale);
            dst[i] = (int8_t) std::max(-127.0f, std::min(127.0f, q));
            sum_sq += (float) dst[i] * (float) dst[i];
        }
        // Row norm times the weight scale is the accumulator spread for a unit variance input.
        max_acc = std::max(max_acc, scale * std::sqrt(sum_sq));
    }

    weights->input_scale = config().int8_act_scale;
    // The output scale follows the width of the accumulator, not its worst case, so the int8 result keeps its resolution.
    weights->output_scale = weights->input_scale * max_acc * 2.0f;
    if (!(weights->output_scale > 0.0f)) {
        weights->output_scale = 1.0f / 127.0f;
    }
    return true;
}

static void make_token(const ggml_tensor * src0, int64_t bucket, neuron_precision precision,
        uint8_t token[32]) {
    hash4_state hash;
    hash4_init(&hash, 0x6e6575726f6e7632ULL);

    const char * tag = "ggml-neuron-v2";
    hash4_update(&hash, tag, strlen(tag));
    hash4_update(&hash, src0->name, strlen(src0->name));

    const int64_t shape[4] = { src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3] };
    hash4_update(&hash, shape, sizeof(shape));
    hash4_update(&hash, &bucket, sizeof(bucket));
    const int32_t type = (int32_t) src0->type;
    const int32_t prec = (int32_t) precision;
    hash4_update(&hash, &type, sizeof(type));
    hash4_update(&hash, &prec, sizeof(prec));
    const ggml_neuron::Api & api = ggml_neuron::api();
    const int32_t runtime_version[3] = {
        api.version.major, api.version.minor, api.version.patch,
    };
    hash4_update(&hash, runtime_version, sizeof(runtime_version));
    if (precision == neuron_precision::int8) {
        const float scale = config().int8_act_scale;
        hash4_update(&hash, &scale, sizeof(scale));
    }
    // The filter content must be part of the token: tensor names and shapes collide between different models.
    hash4_update(&hash, src0->data, ggml_nbytes(src0));
    hash4_final(&hash, token);
}

static NeuronDevice * find_device(const char * wanted) {
    const ggml_neuron::Api & api = ggml_neuron::api();
    if (api.get_device_count == nullptr || api.get_device == nullptr || api.device_get_name == nullptr) {
        return nullptr;
    }
    uint32_t count = 0;
    if (api.get_device_count(&count) != 0) {
        return nullptr;
    }
    for (uint32_t i = 0; i < count; i++) {
        NeuronDevice * device = nullptr;
        const char * name = nullptr;
        if (api.get_device(i, &device) != 0 || device == nullptr) {
            continue;
        }
        if (api.device_get_name(device, &name) != 0 || name == nullptr) {
            continue;
        }
        const size_t wanted_len = strlen(wanted);
        for (const char * p = name; *p != '\0'; p++) {
            size_t i = 0;
            while (i < wanted_len && p[i] != '\0' &&
                   std::tolower((unsigned char) p[i]) == std::tolower((unsigned char) wanted[i])) {
                i++;
            }
            if (i == wanted_len) {
                return device;
            }
        }
    }
    return nullptr;
}

// Device lookup touches runtime globals, so resolve it once instead of from
// every compile worker.
static NeuronDevice * cached_device() {
    static std::once_flag once;
    static NeuronDevice * device = nullptr;
    std::call_once(once, [] {
        std::string name = env_string("GGML_NEURON_DEVICE");
        if (name.empty()) {
            name = "mdla";
        }
        if (name != "auto") {
            device = find_device(name.c_str());
        }
        if (device == nullptr) {
            GGML_LOG_INFO("%s: device not found, using the default device\n", __func__);
        }
    });
    return device;
}

static NeuronCompilation * create_compilation(NeuronModel * model, neuron_context * ctx,
        const uint8_t token[32], bool use_cache) {
    const ggml_neuron::Api & api = ggml_neuron::api();
    NeuronCompilation * compilation = nullptr;

    if (api.compilation_create_for_devices != nullptr) {
        NeuronDevice * device = cached_device();
        if (device != nullptr) {
            NeuronDevice * devices[1] = { device };
            if (api.compilation_create_for_devices(model, devices, 1, &compilation) != 0) {
                compilation = nullptr;
            } else if (!ctx->logged_device.exchange(true)) {
                const char * name = nullptr;
                if (api.device_get_name != nullptr && api.device_get_name(device, &name) == 0 &&
                    name != nullptr) {
                    GGML_LOG_INFO("%s: using NeuroPilot device %s\n", __func__, name);
                }
            }
        }
    }

    if (compilation == nullptr) {
        if (api.compilation_create(model, &compilation) != 0) {
            return nullptr;
        }
    }

    if (api.compilation_set_preference != nullptr) {
        api.compilation_set_preference(compilation, NEURON_PREFER_FAST_SINGLE_ANSWER);
    }
    if (api.compilation_set_l1_memory_size_kb != nullptr && api.l1_memory_kb > 0) {
        api.compilation_set_l1_memory_size_kb(compilation, (uint32_t) api.l1_memory_kb);
    }
    if (use_cache && ctx->cfg.cache_enabled && api.compilation_set_caching != nullptr) {
        if (api.compilation_set_caching(compilation, ctx->cfg.cache_dir.c_str(), token) != 0) {
            GGML_LOG_WARN("%s: NeuroPilot compilation cache is unavailable\n", __func__);
        }
    }
    return compilation;
}

static void * alloc_aligned(size_t size) {
    if (size > SIZE_MAX - 4095) {
        return nullptr;
    }
    const size_t aligned = (size + 4095) & ~(size_t) 4095;
    void * ptr = nullptr;
    if (posix_memalign(&ptr, 4096, aligned) != 0) {
        return nullptr;
    }
    return ptr;
}

// Called from compile workers, so a slot can be executing right now. The old buffers stay alive until the next graph starts.
static bool reserve_io(neuron_context * ctx, size_t input_size, size_t output_size) {
    std::unique_lock<std::shared_mutex> lock(ctx->io_mutex);

    for (io_slot & slot : ctx->io_slots) {
        if (slot.input_size < input_size) {
            const size_t size = std::max(input_size, slot.input_size);
            void * ptr = alloc_aligned(size);
            if (ptr == nullptr) {
                return false;
            }
            ctx->io_retired.push_back(slot.input);
            slot.input = ptr;
            slot.input_size = size;
        }
        if (slot.output_size < output_size) {
            const size_t size = std::max(output_size, slot.output_size);
            void * ptr = alloc_aligned(size);
            if (ptr == nullptr) {
                return false;
            }
            ctx->io_retired.push_back(slot.output);
            slot.output = ptr;
            slot.output_size = size;
        }
    }
    return true;
}

static void release_retired_io(neuron_context * ctx) {
    std::unique_lock<std::shared_mutex> lock(ctx->io_mutex);
    for (void * ptr : ctx->io_retired) {
        free(ptr);
    }
    ctx->io_retired.clear();
}

static std::unique_ptr<compiled_op> compile_op(neuron_context * ctx, const ggml_tensor * src0,
        int64_t bucket) {
    const ggml_neuron::Api & api = ggml_neuron::api();
    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const neuron_precision precision = ctx->cfg.precision;

    if (precision == neuron_precision::int8 && api.model_set_symm_per_channel_quant_params == nullptr) {
        GGML_LOG_WARN("%s: per-channel INT8 is not supported by this NeuroPilot runtime\n", __func__);
        return nullptr;
    }

    compiled_weights weights;
    bool converted = false;
    try {
        converted = prepare_weights(src0, &weights, precision);
    } catch (const std::bad_alloc &) {
        converted = false;
    }
    if (!converted) {
        GGML_LOG_ERROR("%s: cannot convert weight %s to %s\n",
                __func__, src0->name, precision == neuron_precision::f16 ? "FP16" : "INT8");
        return nullptr;
    }

    uint8_t token[32];
    make_token(src0, bucket, precision, token);

    NeuronModel * model = nullptr;
    NeuronCompilation * compilation = nullptr;
    NeuronExecution * execution = nullptr;
    std::vector<ggml_fp16_t> bias_f16;
    std::vector<int32_t> bias_i32;
    size_t input_size = 0;
    size_t output_size = 0;
    bool ok = true;

    do {
        if (api.model_create(&model) != 0 || model == nullptr) {
            GGML_LOG_ERROR("%s: NeuronModel_create failed\n", __func__);
            ok = false;
            break;
        }

        const uint32_t input_dims[4]  = { 1, 1, (uint32_t) bucket, (uint32_t) k };
        const uint32_t filter_dims[4] = { (uint32_t) n, 1, 1, (uint32_t) k };
        const uint32_t bias_dims[1]   = { (uint32_t) n };
        const uint32_t output_dims[4] = { 1, 1, (uint32_t) bucket, (uint32_t) n };

        const int32_t input_type = precision == neuron_precision::f16
            ? NEURON_TENSOR_FLOAT16
            : NEURON_TENSOR_QUANT8_ASYMM_SIGNED;
        const int32_t filter_type = precision == neuron_precision::f16
            ? NEURON_TENSOR_FLOAT16
            : NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL;
        const int32_t bias_type = precision == neuron_precision::f16
            ? NEURON_TENSOR_FLOAT16
            : NEURON_TENSOR_INT32;
        const float input_scale = precision == neuron_precision::f16 ? 0.0f : weights.input_scale;
        const float output_scale = precision == neuron_precision::f16 ? 0.0f : weights.output_scale;

        auto add_operand = [&](int32_t type, uint32_t rank, const uint32_t * dims,
                float scale = 0.0f, int32_t zero_point = 0) {
            NeuronOperandType operand = { type, rank, dims, scale, zero_point };
            return api.model_add_operand(model, &operand) == 0;
        };

        if (!add_operand(input_type, 4, input_dims, input_scale, 0) ||
            !add_operand(filter_type, 4, filter_dims) ||
            !add_operand(bias_type, 1, bias_dims)) {
            GGML_LOG_ERROR("%s: failed to add NeuroPilot operands\n", __func__);
            ok = false;
            break;
        }

        if (precision == neuron_precision::f16) {
            if (api.model_set_operand_value(model, 1, weights.f16.data(),
                    weights.f16.size() * sizeof(ggml_fp16_t)) != 0) {
                GGML_LOG_ERROR("%s: failed to set FP16 weight operand\n", __func__);
                ok = false;
                break;
            }
            bias_f16.assign((size_t) n, 0);
            if (api.model_set_operand_value(model, 2, bias_f16.data(),
                    bias_f16.size() * sizeof(ggml_fp16_t)) != 0) {
                GGML_LOG_ERROR("%s: failed to set FP16 bias operand\n", __func__);
                ok = false;
                break;
            }
        } else {
            NeuronSymmPerChannelQuantParams params = {
                /* .channelDim = */ 0,
                /* .scaleCount = */ (uint32_t) weights.scales.size(),
                /* .scales     = */ weights.scales.data(),
            };
            if (api.model_set_symm_per_channel_quant_params(model, 1, &params) != 0 ||
                api.model_set_operand_value(model, 1, weights.q8.data(), weights.q8.size()) != 0) {
                GGML_LOG_ERROR("%s: failed to set INT8 weight operand\n", __func__);
                ok = false;
                break;
            }
            bias_i32.assign((size_t) n, 0);
            if (api.model_set_operand_value(model, 2, bias_i32.data(),
                    bias_i32.size() * sizeof(int32_t)) != 0) {
                GGML_LOG_ERROR("%s: failed to set INT32 bias operand\n", __func__);
                ok = false;
                break;
            }
        }

        const int32_t padding = NEURON_PADDING_VALID;
        const int32_t stride_w = 1;
        const int32_t stride_h = 1;
        const int32_t fused = NEURON_FUSED_NONE;
        const int32_t dilation_w = 1;
        const int32_t dilation_h = 1;
        const uint8_t data_format_nhwc = 0;

        auto add_scalar = [&](int32_t type, int32_t index, const void * data, size_t size) {
            if (!add_operand(type, 0, nullptr)) {
                return false;
            }
            return api.model_set_operand_value(model, index, data, size) == 0;
        };

        if (!add_scalar(NEURON_INT32, 3, &padding, sizeof(padding)) ||
            !add_scalar(NEURON_INT32, 4, &stride_w, sizeof(stride_w)) ||
            !add_scalar(NEURON_INT32, 5, &stride_h, sizeof(stride_h)) ||
            !add_scalar(NEURON_INT32, 6, &fused, sizeof(fused)) ||
            !add_scalar(NEURON_BOOL, 7, &data_format_nhwc, sizeof(data_format_nhwc)) ||
            !add_scalar(NEURON_INT32, 8, &dilation_w, sizeof(dilation_w)) ||
            !add_scalar(NEURON_INT32, 9, &dilation_h, sizeof(dilation_h)) ||
            !add_operand(input_type == NEURON_TENSOR_FLOAT16 ? NEURON_TENSOR_FLOAT16 : NEURON_TENSOR_QUANT8_ASYMM_SIGNED,
                4, output_dims, output_scale, 0)) {
            GGML_LOG_ERROR("%s: failed to add NeuroPilot CONV_2D parameters\n", __func__);
            ok = false;
            break;
        }

        const uint32_t operation_inputs[10] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const uint32_t operation_outputs[1] = { 10 };
        if (api.model_add_operation(model, NEURON_CONV_2D, 10, operation_inputs, 1, operation_outputs) != 0) {
            GGML_LOG_ERROR("%s: failed to add NeuroPilot CONV_2D\n", __func__);
            ok = false;
            break;
        }

        const uint32_t input_index = 0;
        const uint32_t output_index = 10;
        if (api.model_identify_inputs_outputs(model, 1, &input_index, 1, &output_index) != 0 ||
            api.model_finish(model) != 0) {
            GGML_LOG_ERROR("%s: failed to finish NeuroPilot model\n", __func__);
            ok = false;
            break;
        }

        compilation = create_compilation(model, ctx, token, true);
        if (compilation != nullptr && api.compilation_finish(compilation) != 0) {
            api.compilation_free(compilation);
            compilation = nullptr;
            if (ctx->cfg.cache_enabled) {
                GGML_LOG_WARN("%s: cached compilation failed, retrying without cache\n", __func__);
                compilation = create_compilation(model, ctx, token, false);
        if (compilation != nullptr && api.compilation_finish(compilation) != 0) {
                    api.compilation_free(compilation);
                    compilation = nullptr;
                }
            }
        }
        if (compilation == nullptr) {
            GGML_LOG_ERROR("%s: NeuroPilot compilation failed for %s [k=%" PRId64 ", n=%" PRId64 ", m=%" PRId64 "]\n",
                    __func__, src0->name, k, n, bucket);
            ok = false;
            break;
        }

        input_size = (size_t) bucket * (size_t) k * (precision == neuron_precision::f16 ? 2 : 1);
        output_size = (size_t) bucket * (size_t) n * (precision == neuron_precision::f16 ? 2 : 1);
        // Ignore absurd padded sizes so the staging buffers stay close to the logical shape.
        const size_t input_max = input_size * 2;
        const size_t output_max = output_size * 2;
        if (api.compilation_get_input_padded_size != nullptr) {
            size_t padded = 0;
            if (api.compilation_get_input_padded_size(compilation, 0, &padded) == 0 &&
                padded > input_size && padded <= input_max) {
                input_size = padded;
            }
        }
        if (api.compilation_get_output_padded_size != nullptr) {
            size_t padded = 0;
            if (api.compilation_get_output_padded_size(compilation, 0, &padded) == 0 &&
                padded > output_size && padded <= output_max) {
                output_size = padded;
            }
        }
        GGML_LOG_DEBUG("%s: padded I/O size: %zu, %zu bytes\n", __func__, input_size, output_size);

        if (api.execution_create(compilation, &execution) != 0 || execution == nullptr) {
            GGML_LOG_ERROR("%s: NeuronExecution_create failed\n", __func__);
            ok = false;
            break;
        }
        if (api.execution_set_boost_hint != nullptr) {
            api.execution_set_boost_hint(execution, 100);
        }
        if (api.compilation_get_compiled_network_size != nullptr) {
            size_t size = 0;
            if (api.compilation_get_compiled_network_size(compilation, &size) == 0) {
                GGML_LOG_DEBUG("%s: compiled %s: %zu bytes\n", __func__, src0->name, size);
            }
        }
    } while (0);

    if (ok) {
        std::unique_ptr<compiled_op> op(new compiled_op);
        op->k = k;
        op->n = n;
        op->bucket = bucket;
        op->precision = precision;
        op->input_scale = weights.input_scale;
        op->output_scale = weights.output_scale;
        op->input_size = input_size;
        op->output_size = output_size;
        if (!reserve_io(ctx, op->input_size, op->output_size)) {
            GGML_LOG_ERROR("%s: failed to reserve NeuroPilot I/O buffers\n", __func__);
            op.reset();
        } else {
            op->execution = execution;
            op->compilation = compilation;
            op->model = model;
            op->bias_f16 = std::move(bias_f16);
            op->bias_i32 = std::move(bias_i32);
            return op;
        }
    }

    if (execution != nullptr) {
        api.execution_free(execution);
    }
    if (compilation != nullptr) {
        api.compilation_free(compilation);
    }
    if (model != nullptr) {
        api.model_free(model);
    }
    return nullptr;
}

} // namespace

struct ggml_backend_neuron_context {
    neuron_context ctx;

    explicit ggml_backend_neuron_context(neuron_config config) : ctx(std::move(config)) {}
};

namespace {

static cache_key make_cache_key(const neuron_context * ctx, const ggml_tensor * src0, int64_t bucket) {
    return cache_key {
        /* .data        = */ src0->data,
        /* .fingerprint = */ weight_fingerprint(src0),
        /* .k           = */ src0->ne[0],
        /* .n           = */ src0->ne[1],
        /* .bucket      = */ bucket,
        /* .type        = */ src0->type,
        /* .precision   = */ ctx->cfg.precision,
    };
}

static void store_compiled(neuron_context * ctx, const cache_key & key,
        std::unique_ptr<compiled_op> op) {
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        ctx->pending.erase(key);
        if (op) {
            ctx->cache.emplace(key, std::move(op));
        } else {
            ctx->failed.insert(key);
        }
    }
    ctx->cv.notify_all();
}

static void compile_worker(neuron_context * ctx) {
    for (;;) {
        compile_job job;
        {
            std::unique_lock<std::mutex> lock(ctx->mutex);
            ctx->job_cv.wait(lock, [ctx] { return ctx->stopping || !ctx->jobs.empty(); });
            if (ctx->stopping) {
                return;
            }
            job = ctx->jobs.front();
            ctx->jobs.pop_front();
        }

        // Large filters need a lot of temporary memory. Let the biggest job run alone instead of exhausting RAM with several conversions at once.
        const size_t bytes = (size_t) job.src0->ne[0] * (size_t) job.src0->ne[1] * 2;
        {
            std::unique_lock<std::mutex> lock(ctx->budget_mutex);
            ctx->budget_cv.wait(lock, [ctx, bytes] {
                return ctx->stopping || ctx->inflight_bytes == 0 ||
                       ctx->inflight_bytes + bytes <= ctx->cfg.compile_budget;
            });
            ctx->inflight_bytes += bytes;
        }

        std::unique_ptr<compiled_op> op = compile_op(ctx, job.src0, job.bucket);
        store_compiled(ctx, job.key, std::move(op));

        {
            std::lock_guard<std::mutex> lock(ctx->budget_mutex);
            ctx->inflight_bytes -= bytes;
        }
        ctx->budget_cv.notify_all();
    }
}

static void start_compile_pool(neuron_context * ctx, size_t job_count) {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->stopping) {
        return;
    }
    const size_t count = std::min<size_t>(std::max(1, ctx->cfg.compile_threads),
            std::max<size_t>(1, job_count));
    while (ctx->workers.size() < count) {
        ctx->workers.emplace_back(compile_worker, ctx);
    }
}

// Queue every filter of the graph before the first node runs, so the pool fills the cache while the first layers already execute.
static void prepare_ops(neuron_context * ctx, const std::vector<compile_job> & jobs) {
    std::vector<compile_job> missing;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        for (const compile_job & job : jobs) {
            if (ctx->cache.count(job.key) || ctx->pending.count(job.key) ||
                ctx->failed.count(job.key)) {
                continue;
            }
            ctx->pending.insert(job.key);
            missing.push_back(job);
        }
    }
    if (missing.empty()) {
        return;
    }

    // The runtime initializes global state on its first compilation and that
    // path is not thread safe, so warm it up on this thread first.
    bool warm = false;
    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        warm = ctx->workers.empty();
    }
    if (missing.size() == 1 || warm) {
        std::unique_ptr<compiled_op> op = compile_op(ctx, missing[0].src0, missing[0].bucket);
        store_compiled(ctx, missing[0].key, std::move(op));
        if (missing.size() == 1) {
            return;
        }
        missing.erase(missing.begin());
    }

    {
        std::lock_guard<std::mutex> lock(ctx->mutex);
        for (const compile_job & job : missing) {
            ctx->jobs.push_back(job);
        }
    }
    start_compile_pool(ctx, missing.size());
    ctx->job_cv.notify_all();
}

static compiled_op * get_compiled(neuron_context * ctx, const ggml_tensor * src0, int64_t bucket) {
    const cache_key key = make_cache_key(ctx, src0, bucket);

    {
        std::unique_lock<std::mutex> lock(ctx->mutex);
        for (;;) {
            auto it = ctx->cache.find(key);
            if (it != ctx->cache.end()) {
                return it->second.get();
            }
            if (ctx->failed.count(key)) {
                return nullptr;
            }
            if (ctx->pending.count(key)) {
                ctx->cv.wait(lock);
                continue;
            }
            ctx->pending.insert(key);
            break;
        }
    }

    std::unique_ptr<compiled_op> op = compile_op(ctx, src0, bucket);
    compiled_op * result = op.get();
    store_compiled(ctx, key, std::move(op));
    return result;
}

static bool run_compiled(neuron_context * ctx, int slot_index, compiled_op * op,
        const ggml_tensor * src1, ggml_tensor * dst, int64_t row_offset, int64_t rows) {
    const ggml_neuron::Api & api = ggml_neuron::api();
    const int64_t k = op->k;
    const int64_t n = op->n;
    const int64_t bucket = op->bucket;
    const bool f16 = op->precision == neuron_precision::f16;
    const size_t elem = f16 ? sizeof(ggml_fp16_t) : sizeof(int8_t);

    std::lock_guard<std::mutex> lock(op->mutex);

    void * input = nullptr;
    void * output = nullptr;
    {
        // Snapshot only: the pointers stay valid until the next graph starts.
        std::shared_lock<std::shared_mutex> lock(ctx->io_mutex);
        const io_slot & slot = ctx->io_slots[slot_index];
        if (slot.input_size < op->input_size || slot.output_size < op->output_size) {
            GGML_LOG_ERROR("%s: I/O buffers are smaller than the compiled shapes\n", __func__);
            return false;
        }
        input = slot.input;
        output = slot.output;
    }
    const size_t used = (size_t) rows * (size_t) k * elem;
    if (used < op->input_size) {
        memset((uint8_t *) input + used, 0, op->input_size - used);
    }

    const int threads = ctx->cfg.io_threads;

    // INT8 needs the activation range of this batch, a fixed scale either clips or wastes most of the int8 range.
    float dyn_scale = 0.0f;
    if (!f16) {
        std::vector<float> partials((size_t) threads, 0.0f);
        auto scan = [&](int id, int count) {
            const int64_t begin = rows * id / count;
            const int64_t end = rows * (id + 1) / count;
            float amax = 0.0f;
            for (int64_t row = begin; row < end; row++) {
                const char * src = (const char *) src1->data + (row_offset + row) * src1->nb[1];
                if (src1->type == GGML_TYPE_F16) {
                    const ggml_fp16_t * src16 = (const ggml_fp16_t *) src;
                    for (int64_t i = 0; i < k; i++) {
                        amax = std::max(amax, std::fabs(ggml_fp16_to_fp32(src16[i])));
                    }
                } else {
                    const float * src32 = (const float *) src;
                    for (int64_t i = 0; i < k; i++) {
                        amax = std::max(amax, std::fabs(src32[i]));
                    }
                }
            }
            partials[(size_t) id] = amax;
        };
        if (rows * k >= (1 << 20)) {
            ctx->io.run(scan, threads);
        } else {
            scan(0, 1);
        }
        float amax = 0.0f;
        for (int i = 0; i < threads; i++) {
            amax = std::max(amax, partials[(size_t) i]);
        }
        dyn_scale = amax > 0.0f ? amax / 127.0f : op->input_scale;
    }

    auto convert_input = [&](int id, int count) {
        const int64_t begin = rows * id / count;
        const int64_t end = rows * (id + 1) / count;
        for (int64_t row = begin; row < end; row++) {
            const char * src = (const char *) src1->data + (row_offset + row) * src1->nb[1];
            void * tile = (uint8_t *) input + (size_t) row * (size_t) k * elem;
            if (f16) {
                if (src1->type == GGML_TYPE_F16) {
                    memcpy(tile, src, (size_t) k * sizeof(ggml_fp16_t));
                } else {
                    fp32_to_fp16_row((const float *) src, (ggml_fp16_t *) tile, k);
                }
            } else {
                int8_t * dst8 = (int8_t *) tile;
                const float inv = 1.0f / dyn_scale;
                if (src1->type == GGML_TYPE_F16) {
                    const ggml_fp16_t * src16 = (const ggml_fp16_t *) src;
                    for (int64_t i = 0; i < k; i++) {
                        const float q = std::nearbyintf(ggml_fp16_to_fp32(src16[i]) * inv);
                        dst8[i] = (int8_t) std::max(-127.0f, std::min(127.0f, q));
                    }
                } else {
                    const float * src32 = (const float *) src;
                    for (int64_t i = 0; i < k; i++) {
                        const float q = std::nearbyintf(src32[i] * inv);
                        dst8[i] = (int8_t) std::max(-127.0f, std::min(127.0f, q));
                    }
                }
            }
        }
    };
    if (rows * k >= (1 << 20)) {
        ctx->io.run(convert_input, threads);
    } else {
        convert_input(0, 1);
    }

    const uint32_t input_dims[4] = { 1, 1, (uint32_t) bucket, (uint32_t) k };
    const uint32_t output_dims[4] = { 1, 1, (uint32_t) bucket, (uint32_t) n };
    const NeuronOperandType input_type = {
        f16 ? NEURON_TENSOR_FLOAT16 : NEURON_TENSOR_QUANT8_ASYMM_SIGNED,
        4, input_dims, f16 ? 0.0f : op->input_scale, 0,
    };
    const NeuronOperandType output_type = {
        f16 ? NEURON_TENSOR_FLOAT16 : NEURON_TENSOR_QUANT8_ASYMM_SIGNED,
        4, output_dims, f16 ? 0.0f : op->output_scale, 0,
    };

    const size_t bind_slot = (size_t) slot_index & 7u;
    if (op->bound_input[bind_slot] != input || op->bound_output[bind_slot] != output) {
        if (api.execution_set_input(op->execution, 0, &input_type, input, op->input_size) != 0) {
            GGML_LOG_ERROR("%s: NeuronExecution_setInput failed\n", __func__);
            return false;
        }
        if (api.execution_set_output(op->execution, 0, &output_type, output, op->output_size) != 0) {
            GGML_LOG_ERROR("%s: NeuronExecution_setOutput failed\n", __func__);
            return false;
        }
        op->bound_input[bind_slot] = input;
        op->bound_output[bind_slot] = output;
    }
    if (api.execution_compute(op->execution) != 0) {
        GGML_LOG_ERROR("%s: NeuronExecution_compute failed\n", __func__);
        return false;
    }

    if (f16) {
        const ggml_fp16_t * out16 = (const ggml_fp16_t *) output;
        auto convert_output = [&](int id, int count) {
            const int64_t begin = rows * id / count;
            const int64_t end = rows * (id + 1) / count;
            for (int64_t row = begin; row < end; row++) {
                float * dst_row = (float *) ((char *) dst->data + (row_offset + row) * dst->nb[1]);
                fp16_to_fp32_row(out16 + (size_t) row * n, dst_row, n);
            }
        };
        if (rows * n >= (1 << 20)) {
            ctx->io.run(convert_output, threads);
        } else {
            convert_output(0, 1);
        }
    } else {
        // Undo the extra gain applied when the batch was normalized to the full int8 range.
        const float out_scale = op->output_scale * dyn_scale / op->input_scale;
        const int8_t * out8 = (const int8_t *) output;
        for (int64_t row = 0; row < rows; row++) {
            float * dst_row = (float *) ((char *) dst->data + (row_offset + row) * dst->nb[1]);
            for (int64_t i = 0; i < n; i++) {
                dst_row[i] = (float) out8[(size_t) row * n + i] * out_scale;
            }
        }
    }
    return true;
}

struct node_task {
    ggml_tensor * node = nullptr;
    std::vector<m_chunk> plan;
};

// A graph node may consume a view of an earlier node, so follow view chains.
static const ggml_tensor * base_tensor(const ggml_tensor * tensor) {
    while (tensor != nullptr && tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    return tensor;
}

struct exec_queue {
    neuron_context * ctx = nullptr;
    const std::vector<node_task> * tasks = nullptr;
    std::vector<int> pending;
    std::vector<std::vector<int>> successors;
    std::deque<int> ready;
    std::mutex mutex;
    std::condition_variable cv;
    int finished = 0;
    bool failed = false;

    bool run_task(int index, int slot);

    void worker(int slot) {
        for (;;) {
            int index = -1;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this] {
                    return failed || finished == (int) tasks->size() || !ready.empty();
                });
                if (failed || finished == (int) tasks->size()) {
                    return;
                }
                index = ready.front();
                ready.pop_front();
            }

            const bool ok = run_task(index, slot);

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!ok) {
                    failed = true;
                } else {
                    finished++;
                    for (const int successor : successors[index]) {
                        if (--pending[successor] == 0) {
                            ready.push_back(successor);
                        }
                    }
                }
                cv.notify_all();
            }
            if (!ok) {
                return;
            }
        }
    }
};

bool exec_queue::run_task(int index, int slot) {
    const node_task & task = (*tasks)[index];
    if (task.plan.empty()) {
        return true;
    }

    const ggml_tensor * src0 = task.node->src[0];
    const ggml_tensor * src1 = task.node->src[1];

    std::vector<compiled_op *> ops;
    ops.reserve(task.plan.size());
    for (const m_chunk & chunk : task.plan) {
        compiled_op * op = get_compiled(ctx, src0, chunk.bucket);
        if (op == nullptr) {
            return false;
        }
        ops.push_back(op);
    }

    int64_t offset = 0;
    for (size_t i = 0; i < task.plan.size(); i++) {
        if (!run_compiled(ctx, slot, ops[i], src1, task.node, offset, task.plan[i].rows)) {
            return false;
        }
        offset += task.plan[i].rows;
    }
    return true;
}

static bool graph_has_work(const std::vector<node_task> & tasks) {
    for (const node_task & task : tasks) {
        if (!task.plan.empty()) {
            return true;
        }
    }
    return false;
}

static bool neuron_supports_op(const ggml_tensor * op);

static ggml_status build_tasks(neuron_context * ctx, ggml_cgraph * cgraph,
        std::vector<node_task> * tasks, std::vector<compile_job> * jobs) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) {
            switch (node->op) {
                case GGML_OP_NONE:
                case GGML_OP_RESHAPE:
                case GGML_OP_VIEW:
                case GGML_OP_PERMUTE:
                case GGML_OP_TRANSPOSE:
                    continue;
                default:
                    GGML_LOG_ERROR("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
                    return GGML_STATUS_FAILED;
            }
        }

        if (!neuron_supports_op(node)) {
            GGML_LOG_ERROR("%s: op is not supported\n", __func__);
            return GGML_STATUS_FAILED;
        }

        const ggml_tensor * src0 = node->src[0];
        const int64_t max_bucket = max_bucket_for(ctx->cfg, src0->ne[0], src0->ne[1]);
        if (max_bucket == 0) {
            GGML_LOG_ERROR("%s: no NeuroPilot bucket fits k=%" PRId64 " n=%" PRId64 "\n",
                    __func__, src0->ne[0], src0->ne[1]);
            return GGML_STATUS_FAILED;
        }

        node_task task;
        task.node = node;
        task.plan = plan_chunks(max_bucket, node->src[1]->ne[1]);
        for (const m_chunk & chunk : task.plan) {
            jobs->push_back({ make_cache_key(ctx, src0, chunk.bucket), src0, chunk.bucket });
        }
        tasks->push_back(std::move(task));
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status run_graph(neuron_context * ctx, const std::vector<node_task> & tasks) {
    if (!graph_has_work(tasks)) {
        return GGML_STATUS_SUCCESS;
    }

    std::unordered_map<const ggml_tensor *, int> producers;
    for (size_t i = 0; i < tasks.size(); i++) {
        producers[tasks[i].node] = (int) i;
    }

    exec_queue queue;
    queue.ctx = ctx;
    queue.tasks = &tasks;
    queue.pending.assign(tasks.size(), 0);
    queue.successors.resize(tasks.size());
    for (size_t i = 0; i < tasks.size(); i++) {
        for (int s = 0; s < 2; s++) {
            const ggml_tensor * src = tasks[i].node->src[s];
            if (src == nullptr) {
                continue;
            }
            auto it = producers.find(base_tensor(src));
            if (it == producers.end() || it->second >= (int) i) {
                continue;
            }
            queue.pending[i]++;
            queue.successors[it->second].push_back((int) i);
        }
    }
    for (size_t i = 0; i < tasks.size(); i++) {
        if (queue.pending[i] == 0) {
            queue.ready.push_back((int) i);
        }
    }

    const int threads = std::max(1, std::min<int>(ctx->cfg.exec_threads, (int) tasks.size()));
    if (threads == 1) {
        for (size_t i = 0; i < tasks.size() && !queue.failed; i++) {
            if (!queue.run_task((int) i, 0)) {
                queue.failed = true;
            }
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(threads - 1);
        for (int i = 1; i < threads; i++) {
            workers.emplace_back(&exec_queue::worker, &queue, i);
        }
        {
            std::lock_guard<std::mutex> lock(queue.mutex);
            queue.cv.notify_all();
        }
        queue.worker(0);
        for (std::thread & worker : workers) {
            worker.join();
        }
    }

    if (queue.failed) {
        GGML_LOG_ERROR("%s: NeuroPilot execution failed\n", __func__);
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static bool tensor_type_supported(enum ggml_type type) {
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16) {
        return true;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    return traits != nullptr && traits->to_float != nullptr;
}

static bool neuron_supports_op(const ggml_tensor * op) {
    if (!ggml_neuron::api().ok()) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        case GGML_OP_MUL_MAT:
            break;
        default:
            return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    if (ggml_get_src_scale(op, 0) != nullptr) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0] || src0->ne[0] <= 0 || src0->ne[1] <= 0) {
        return false;
    }
    // Filters are converted and compiled once, so they must be constant leaves.
    if (src0->op != GGML_OP_NONE || src0->view_src != nullptr) {
        return false;
    }
    if (src0->ne[1] > NEURON_MAX_FILTER_N || src0->ne[0] * src0->ne[1] > NEURON_MAX_FILTER_ELEMS) {
        return false;
    }
    if (src1->ne[1] < NEURON_MIN_PREFILL_M) {
        return false;
    }
    if (max_bucket_for(config(), src0->ne[0], src0->ne[1]) == 0) {
        return false;
    }
    if (!memory_budget_accept(src0)) {
        return false;
    }
    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }
    if (!tensor_type_supported(src0->type)) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) {
        return false;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(src0->type);
    if (src0->type != GGML_TYPE_F32 &&
        traits->blck_size > 1 &&
        src0->ne[0] % traits->blck_size != 0) {
        return false;
    }
    return true;
}

static const char * neuron_backend_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "Neuron";
}

static void neuron_backend_free(ggml_backend_t backend) {
    delete (ggml_backend_neuron_context *) backend->context;
    delete backend;
}

static enum ggml_status neuron_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_neuron_context *) backend->context;
    std::lock_guard<std::mutex> graph_lock(ctx->ctx.graph_mutex);

    release_retired_io(&ctx->ctx);

    // Plan the whole graph first so every filter compiles in parallel while the first layers already run.
    std::vector<node_task> tasks;
    std::vector<compile_job> jobs;
    const ggml_status status = build_tasks(&ctx->ctx, cgraph, &tasks, &jobs);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    prepare_ops(&ctx->ctx, jobs);

    return run_graph(&ctx->ctx, tasks);
}

static ggml_guid_t neuron_backend_guid() {
    static ggml_guid guid = {
        0x82, 0x4f, 0x32, 0x6b, 0x3d, 0x9a, 0x45, 0xc1,
        0xb2, 0x09, 0x27, 0x6e, 0x5f, 0x83, 0xa4, 0x19,
    };
    return &guid;
}

static ggml_backend_i neuron_backend_i = {
    /* .get_name                = */ neuron_backend_get_name,
    /* .free                    = */ neuron_backend_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ neuron_backend_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static const char * neuron_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "Neuron";
}

static const char * neuron_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "MediaTek NeuroPilot (MDLA)";
}

static void neuron_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free = 0;
    *total = 0;
}

static enum ggml_backend_dev_type neuron_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void neuron_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name = neuron_device_get_name(dev);
    props->description = neuron_device_get_description(dev);
    props->type = neuron_device_get_type(dev);
    neuron_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t neuron_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_neuron_init();
}

static ggml_backend_buffer_type_t neuron_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cpu_buffer_type();
}

static ggml_backend_buffer_t neuron_device_buffer_from_host_ptr(ggml_backend_dev_t dev,
        void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool neuron_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return neuron_supports_op(op);
}

static bool neuron_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i neuron_device_i = {
    /* .get_name             = */ neuron_device_get_name,
    /* .get_description      = */ neuron_device_get_description,
    /* .get_memory           = */ neuron_device_get_memory,
    /* .get_type             = */ neuron_device_get_type,
    /* .get_props            = */ neuron_device_get_props,
    /* .init_backend         = */ neuron_device_init_backend,
    /* .get_buffer_type      = */ neuron_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ neuron_device_buffer_from_host_ptr,
    /* .supports_op          = */ neuron_device_supports_op,
    /* .supports_buft        = */ neuron_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * neuron_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "Neuron";
}

static size_t neuron_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t neuron_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = {
        /* .iface   = */ neuron_device_i,
        /* .reg     = */ nullptr,
        /* .context = */ nullptr,
    };
    device.reg = reg;
    return &device;
}

static void * neuron_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i neuron_reg_i = {
    /* .get_name         = */ neuron_reg_get_name,
    /* .get_device_count = */ neuron_reg_get_device_count,
    /* .get_device       = */ neuron_reg_get_device,
    /* .get_proc_address = */ neuron_reg_get_proc_address,
};

} // namespace

ggml_backend_reg_t ggml_backend_neuron_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ neuron_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

ggml_backend_t ggml_backend_neuron_init(void) {
    if (!ggml_neuron::api().ok()) {
        GGML_LOG_WARN("%s: NeuroPilot adapter is not available, CPU fallback only: %s\n",
                __func__, ggml_neuron::api().error.c_str());
    }

    auto * ctx = new ggml_backend_neuron_context(config());
    if (ctx->ctx.cfg.precision == neuron_precision::int8 &&
        ggml_neuron::api().model_set_symm_per_channel_quant_params == nullptr) {
        GGML_LOG_WARN("%s: per-channel INT8 unsupported, using FP16\n", __func__);
        ctx->ctx.cfg.precision = neuron_precision::f16;
    }

    return new ggml_backend {
        /* .guid    = */ neuron_backend_guid(),
        /* .iface   = */ neuron_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_neuron_reg(), 0),
        /* .context = */ ctx,
    };
}

bool ggml_backend_is_neuron(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, neuron_backend_guid());
}

int ggml_backend_neuron_score(void) {
    return ggml_neuron::score();
}

GGML_BACKEND_DL_IMPL(ggml_backend_neuron_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_neuron_score)
