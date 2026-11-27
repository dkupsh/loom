add_mlir_library(LoomSyntheticWitness
  ShapeWitness.cpp
  WitnessGraph.cpp
  ComputeWitness.cpp
  ControlMemoryWitness.cpp

  ADDITIONAL_HEADER_DIRS
  ${LOOM_SOURCE_DIR}/include/Synthetic
)

target_link_libraries(LoomSyntheticWitness PUBLIC LoomFrontendLowering)
