add_mlir_library(LoomSyntheticWitness
  ShapeWitness.cpp
  WitnessGraph.cpp
  ComputeWitness.cpp
  ControlMemoryWitness.cpp

  PARTIAL_SOURCES_INTENDED
  ADDITIONAL_HEADER_DIRS
  ${LOOM_SOURCE_DIR}/include/Synthetic
)

target_link_libraries(LoomSyntheticWitness PUBLIC LoomFrontendLowering)

add_mlir_library(LoomSynthetic
  Catalog.cpp
  Admission.cpp
  Manifest.cpp
  Profile.cpp
  Signatures.cpp
  Element.cpp
  Emission.cpp
  ComputeEmission.cpp
  ControlMemoryEmission.cpp

  PARTIAL_SOURCES_INTENDED
  ADDITIONAL_HEADER_DIRS
  ${LOOM_SOURCE_DIR}/include/Synthetic
)
target_link_libraries(LoomSynthetic PUBLIC
  LoomADGBuilder
  MLIRDataflow
  LoomFrontendCompilation
  LoomSyntheticWitness
)
