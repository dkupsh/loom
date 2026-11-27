add_mlir_library(LoomCorrectionEnvironment
  CorrectionEnvironment.cpp
  CorrectionEnvironmentView.cpp
  CorrectionReward.cpp
  CorrectionRoot.cpp
  CorrectionRootAssignment.cpp

  LINK_LIBS PUBLIC
  LoomPnRGenerator
  LoomEvaluation
  LLVMSupport
)

target_include_directories(LoomCorrectionEnvironment PRIVATE
  ${LOOM_SOURCE_DIR}/lib/PnR
)
