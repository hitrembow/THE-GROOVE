cmake_minimum_required(VERSION 3.22)
project(TheGroove VERSION 0.6.1 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(GROOVE_ENGINE_ONLY "Build only the portable DSP tests" OFF)
add_library(GrooveEngine STATIC src/GrooveEngine.cpp src/DrumEngine.cpp src/OffgridEngine.cpp)
set_target_properties(GrooveEngine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(GrooveEngine PUBLIC src)
add_executable(GrooveEngineTests tests/engine_tests.cpp)
target_link_libraries(GrooveEngineTests PRIVATE GrooveEngine)
enable_testing()
add_test(NAME groove-engine COMMAND GrooveEngineTests)
add_executable(DrumEngineTests tests/drum_tests.cpp)
target_link_libraries(DrumEngineTests PRIVATE GrooveEngine)
add_test(NAME groove-drums COMMAND DrumEngineTests)
add_executable(OffgridEngineTests tests/offgrid_tests.cpp)
target_link_libraries(OffgridEngineTests PRIVATE GrooveEngine)
add_test(NAME groove-neural COMMAND OffgridEngineTests)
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
  BUNDLE_ID "audio.offgrid.thegroove"
  PLUGIN_MANUFACTURER_CODE Ofgd
  PLUGIN_CODE TGrv
  PRODUCT_NAME "The Groove"
  IS_SYNTH TRUE
  NEEDS_MIDI_INPUT FALSE
  NEEDS_MIDI_OUTPUT FALSE
  IS_MIDI_EFFECT FALSE
  FORMATS ${GROOVE_FORMATS}
  COPY_PLUGIN_AFTER_BUILD FALSE)
target_sources(TheGroove PRIVATE src/Plugin.cpp)
target_compile_definitions(TheGroove PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_USE_MP3AUDIOFORMAT=1)
target_link_libraries(TheGroove PRIVATE GrooveEngine juce::juce_audio_utils juce::juce_audio_formats juce::juce_gui_extra
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
