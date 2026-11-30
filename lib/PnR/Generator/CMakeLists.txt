add_mlir_library(LoomPnRGenerator
  FabricTopologyQualityDiagnostic.cpp
  SpatialCorrectionTrace.cpp
  SpatialPnrAccounting.cpp
  SpatialPnrGenerator.cpp
  SpatialPnrExecution.cpp
  SpatialPnrPreRestart.cpp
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
