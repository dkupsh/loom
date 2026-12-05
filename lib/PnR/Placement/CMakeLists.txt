# Initial placement ordering and annealing realization-binding neighborhoods.
# Sources join the LoomPnR object library.
target_sources(obj.LoomPnR PRIVATE
  InitializerRelationSearch.cpp
  PlacementDistance.cpp
  PlacementOrdering.cpp
  RealizationNeighborhood.cpp
  RootPreference.cpp
)
