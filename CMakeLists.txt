
cmake_minimum_required(VERSION 3.22)

project(Balancer VERSION 1.0.0)

# Sökvägen till din JUCE-installation
add_subdirectory(
    "C:/Users/chris/source/repos/JUCE"
    JUCE
)

juce_add_plugin(Balancer
    COMPANY_NAME "Rabb Productions"
    BUNDLE_ID "com.rabbproductions.balancer"

    PLUGIN_MANUFACTURER_CODE Rabb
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
