add_triton_library(CommonIRToHIVM
  CommonIRToHIVM.cpp
  SimdScope.cpp
  TileSimdUtils.cpp
  TileSimdDist.cpp
  TileSimdBarrierAnalysis.cpp
  TileSimdLowering.cpp
  ReduceSumStrengthPass.cpp

  DEPENDS
  CommonIRToHIVMConversionPassIncGen

  LINK_LIBS
  CommonIRIR
  BiShengIRHIVMDialect
  BiShengIRTensorViewDialect
  MLIRAVEDialect
  BiShengIRScopeDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
  TritonIR
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRBufferizationDialect
  MLIRArithDialect
)
