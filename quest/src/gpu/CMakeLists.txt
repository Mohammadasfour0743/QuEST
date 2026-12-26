# @author Oliver Thomson Brown

target_sources(QuEST
  PRIVATE
  gpu_config.cpp
  gpu_subroutines.cpp
)

if (QUEST_ENABLE_CUDA)
  target_sources(QuEST PRIVATE gpu_fp16.cpp)

  set_source_files_properties(
    gpu_config.cpp
    gpu_subroutines.cpp
    gpu_fp16.cpp
    TARGET_DIRECTORY QuEST
    PROPERTIES
    LANGUAGE CUDA
  )
endif()

if (QUEST_ENABLE_HIP)
  set_source_files_properties(
    gpu_config.cpp
    gpu_subroutines.cpp
    TARGET_DIRECTORY QuEST
    PROPERTIES
    LANGUAGE HIP
  )
endif()