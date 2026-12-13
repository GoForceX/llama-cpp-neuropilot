if (NOT (CMAKE_SYSTEM_NAME MATCHES "Android" OR CMAKE_SYSTEM_NAME MATCHES "Linux"))
    message(FATAL_ERROR "ggml-neuron is only supported on Android and Linux")
endif()

ggml_add_backend_library(ggml-neuron
                         ggml-neuron.cpp
                         neuron-adapter.cpp)

target_link_libraries(ggml-neuron PRIVATE ${CMAKE_DL_LIBS})
