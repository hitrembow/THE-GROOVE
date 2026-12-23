cmake_minimum_required(VERSION 3.22)
project(TheGroove VERSION 0.9.14 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(GROOVE_EXPERIMENTAL_HANDDRUM096 "Opt into research family onset/combined-stem path" OFF)
option(GROOVE_EXPERIMENTAL_HANDDRUM097 "Opt into research 0.9.7 hand-drum transfer candidate" OFF)
option(GROOVE_ENGINE_ONLY "Build only the portable DSP tests" OFF)
add_library(GrooveEngine STATIC src/GrooveEngine.cpp src/EventRegions.cpp src/RhythmicContext.cpp src/DrumEngine.cpp src/OffgridEngine.cpp src/CreativeEngine.cpp)
set_target_properties(GrooveEngine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(GrooveEngine PUBLIC src)
add_executable(StructureTests tests/structure09_tests.cpp)
target_link_libraries(StructureTests PRIVATE GrooveEngine)
enable_testing()
add_test(NAME groove-structure COMMAND StructureTests)
add_executable(StructureTests091 tests/structure091_tests.cpp)
target_link_libraries(StructureTests091 PRIVATE GrooveEngine)
add_test(NAME groove-structure-091 COMMAND StructureTests091)
add_executable(StructureTests092 tests/structure092_tests.cpp)
target_link_libraries(StructureTests092 PRIVATE GrooveEngine)
add_test(NAME groove-structure-092 COMMAND StructureTests092)
add_executable(StructureTests099 tests/structure099_tests.cpp)
target_link_libraries(StructureTests099 PRIVATE GrooveEngine)
add_test(NAME groove-structure-099 COMMAND StructureTests099)
add_executable(RegionsTests0100 tests/regions0100_tests.cpp tests/state_persistence_bridge_tests.cpp src/StatePersistenceBridge.cpp)
target_link_libraries(RegionsTests0100 PRIVATE GrooveEngine)
add_test(NAME groove-atomic-regions COMMAND RegionsTests0100)
add_executable(ContextTests0101 tests/context0101_tests.cpp)
target_link_libraries(ContextTests0101 PRIVATE GrooveEngine)
add_test(NAME groove-context COMMAND ContextTests0101)
add_executable(AdaptiveTests0102 tests/adaptive0102_tests.cpp)
target_link_libraries(AdaptiveTests0102 PRIVATE GrooveEngine)
add_test(NAME groove-adaptive COMMAND AdaptiveTests0102)
add_executable(KnownHandTests tests/known_hand_tests.cpp)
target_link_libraries(KnownHandTests PRIVATE GrooveEngine)
add_test(NAME groove-known-source COMMAND KnownHandTests)
# Keep test assertions active even in Release CI builds.
foreach(t StructureTests StructureTests091 StructureTests092 StructureTests099 RegionsTests0100 ContextTests0101 AdaptiveTests0102 KnownHandTests)
  if(MSVC)
    target_compile_options(${t} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${t} PRIVATE -UNDEBUG)
  endif()
endforeach()
add_executable(DetectDiagnosticsTests tests/detect_diagnostics_tests.cpp)
target_link_libraries(DetectDiagnosticsTests PRIVATE GrooveEngine)
add_test(NAME groove-detect-diagnostics COMMAND DetectDiagnosticsTests)
add_executable(groove_cli tests/groove_cli.cpp)
target_link_libraries(groove_cli PRIVATE GrooveEngine)
# The real-audio benchmarks require the private authorized corpus; no audio
# files or generated drum sources are distributed to CI.
if(GROOVE_ENGINE_ONLY)
  return()
endif()
include(FetchContent)
# The builder can instead point JUCE_DIR at its own JUCE source checkout.
if(DEFINED JUCE_DIR)
  add_subdirectory("${JUCE_DIR}" JUCE-build)
else()
  FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.6 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(JUCE)
endif()
set(GROOVE_FORMATS VST3 Standalone)
if(APPLE)
  list(APPEND GROOVE_FORMATS AU)
endif()
juce_add_plugin(TheGroove
  COMPANY_NAME "OFFGRID Audio"
  BUNDLE_ID "audio.offgrid.thegroove.beta"
  PLUGIN_MANUFACTURER_CODE Ofgd
  PLUGIN_CODE TGbt
  PRODUCT_NAME "The Groove Beta"
  IS_SYNTH TRUE
  NEEDS_MIDI_INPUT TRUE
  NEEDS_MIDI_OUTPUT FALSE
  IS_MIDI_EFFECT FALSE
  FORMATS ${GROOVE_FORMATS}
  COPY_PLUGIN_AFTER_BUILD FALSE)
target_sources(TheGroove PRIVATE src/Plugin.cpp src/StatePersistenceBridge.cpp)
target_compile_definitions(TheGroove PRIVATE GROOVE_EXPERIMENTAL_HANDDRUM096=$<BOOL:${GROOVE_EXPERIMENTAL_HANDDRUM096}> GROOVE_EXPERIMENTAL_HANDDRUM097=$<BOOL:${GROOVE_EXPERIMENTAL_HANDDRUM097}> JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_USE_MP3AUDIOFORMAT=1)
target_link_libraries(TheGroove PRIVATE GrooveEngine juce::juce_audio_utils juce::juce_audio_formats juce::juce_gui_extra
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)

