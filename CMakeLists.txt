cmake_minimum_required(VERSION 3.22)

project(Balancer VERSION 1.0.0)

# Configure with -DBALANCER_JUCE_PATH="C:/path/to/JUCE" or set JUCE_PATH.
set(BALANCER_JUCE_PATH "" CACHE PATH "Path to the JUCE source directory")

if(NOT BALANCER_JUCE_PATH AND DEFINED ENV{JUCE_PATH})
    set(BALANCER_JUCE_PATH "$ENV{JUCE_PATH}")
endif()

if(NOT BALANCER_JUCE_PATH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../JUCE/CMakeLists.txt")
    set(BALANCER_JUCE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../JUCE")
endif()

if(NOT BALANCER_JUCE_PATH OR NOT EXISTS "${BALANCER_JUCE_PATH}/CMakeLists.txt")
    message(FATAL_ERROR
        "JUCE was not found. Set BALANCER_JUCE_PATH to your JUCE source directory, "
        "or set the JUCE_PATH environment variable."
    )
endif()

add_subdirectory("${BALANCER_JUCE_PATH}" JUCE)

juce_add_plugin(Balancer
    COMPANY_NAME "Altered Sound"
    BUNDLE_ID "com.alteredsound.balancer"

    PLUGIN_MANUFACTURER_CODE AltS
    PLUGIN_CODE Blcr

    PRODUCT_NAME "Balancer"

    FORMATS VST3
    VST3_CAN_REPLACE_VST2 FALSE

    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE

    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
)

juce_generate_juce_header(Balancer)

target_compile_definitions(Balancer_VST3
    PRIVATE
        JUCE_VST3_CAN_REPLACE_VST2=0
)

target_sources(Balancer
    PRIVATE
        Source/PluginProcessor.cpp
        Source/PluginEditor.cpp
)

target_compile_features(Balancer PRIVATE cxx_std_20)

target_link_libraries(Balancer
    PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp

    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# Opt-in regression tests; the plugin build is unchanged when this is OFF.
option(BALANCER_BUILD_TESTS "Build the BalancerTests console app" OFF)

if(BALANCER_BUILD_TESTS)
    enable_testing()
    juce_add_console_app(BalancerTests PRODUCT_NAME "BalancerTests")
    juce_generate_juce_header(BalancerTests)
    target_sources(BalancerTests PRIVATE
        Tests/TrackDiagnosticsTests.cpp Tests/TonalMeasurementTests.cpp Tests/ProfileSelectionTests.cpp
        Source/PluginProcessor.cpp Source/PluginEditor.cpp)
    target_include_directories(BalancerTests PRIVATE Source/DSP)
    target_compile_features(BalancerTests PRIVATE cxx_std_20)
    target_compile_definitions(BalancerTests PRIVATE
        JUCE_USE_CURL=0 JUCE_WEB_BROWSER=0 BALANCER_ENABLE_DIAGNOSTICS=1
        BALANCER_ENABLE_TRACK_CUT_TEST_HOOK=1 JucePlugin_Name="Balancer")
    target_link_libraries(BalancerTests
        PRIVATE
            juce::juce_audio_utils
            juce::juce_dsp
            juce::juce_recommended_config_flags
    )
    add_test(NAME TrackDiagnosticsTests COMMAND BalancerTests)
endif()
