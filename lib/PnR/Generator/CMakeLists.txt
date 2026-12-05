add_mlir_library(LoomPnRGenerator
  FabricTopologyQualityDiagnostic.cpp
  SpatialCorrectionTrace.cpp
  SpatialPnrAccounting.cpp
  SpatialPnrGenerator.cpp
  SpatialPnrExecution.cpp
  SpatialPnrPreRestart.cpp
  SpatialPnrReplay.cpp
  SpatialPnrRestart.cpp
  SpatialPnrCorrectionRestart.cpp
  SpatialCorrectionStorage.cpp
  SystemPnrGenerator.cpp

  LINK_LIBS PUBLIC
  LoomPnR
  LoomPnRCpSat
  LoomFabricArtifact
  LLVMSupport

  PRIVATE
  LoomEvaluation
)

target_include_directories(LoomPnRGenerator PRIVATE
  ${LOOM_SOURCE_DIR}/lib/PnR
)

set_source_files_properties(SpatialPnrReplay.cpp PROPERTIES
  COMPILE_DEFINITIONS "LOOM_ORTOOLS_SOURCE_COMMIT=\"${LOOM_ORTOOLS_SOURCE_COMMIT}\""
)
