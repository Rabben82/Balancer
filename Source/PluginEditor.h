#pragma once

#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "BalancerLookAndFeel.h"

class BalancerAudioProcessorEditor : public juce::AudioProcessorEditor,
	private juce::Timer
{
public:
	explicit BalancerAudioProcessorEditor(BalancerAudioProcessor&);
	~BalancerAudioProcessorEditor() override;

	void paint(juce::Graphics&) override;
	void paintOverChildren(juce::Graphics&) override;
	void resized() override;

private:
	void timerCallback() override;
	void updateProfileList();
	void handleLearnClicked();
	void handleABClicked();
	void handleBypassClicked();

	BalancerAudioProcessor& audioProcessor;
	BalancerLookAndFeel balancerLookAndFeel;

	// Header-kontroller
	juce::TextButton trackModeButton{ "TRACK" };
	juce::TextButton masterModeButton{ "MASTER" };
	juce::TextButton powerButton{ "" };
	juce::TextButton abButton{ "A / B" };

	// Reference Profile & Learn
	juce::ComboBox   profileComboBox;
	juce::TextButton prevProfileButton{ "<" };
	juce::TextButton nextProfileButton{ ">" };
	juce::TextButton learnButton{ "" };

	// Huvudrattar
	juce::Slider matchSlider;
	juce::Slider stereoMatchSlider;

	// Nedre kontroller
	juce::Slider     tiltSlider;
	juce::TextButton autoGainButton{ "AUTO GAIN" };
	juce::Slider     outputSlider;

	// Värdeetiketter
	juce::Label matchValueLabel;
	juce::Label stereoMatchValueLabel;
	juce::Label tiltValueLabel;
	juce::Label outputValueLabel;
	juce::Label autoGainStatusLabel;

	// APVTS Attachments (kopplade till befintliga parametrar i PluginProcessor)
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> matchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stereoMatchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> tiltAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoGainAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> outputAttachment;

	// UI-tillstånd (visuella / arbetsflödes-states tills DSP-motorn kopplas in)
	bool isMasterMode = false;
	bool isBypassed = false;
	bool isStateA = true;
	juce::ValueTree storedStateA;
	juce::ValueTree storedStateB;

	enum class LearnState { Idle, Listening, Learned };
	LearnState learnState = LearnState::Idle;
	float learnProgress = 0.0f;
	float animPhase = 0.0f;

	// Simulerade mätarvärden för visuell feedback
	float meterLevelL = 0.0f;
	float meterLevelR = 0.0f;

	// Layout-områden för målning av paneler och mätare
	juce::Rectangle<int> headerArea;
	juce::Rectangle<int> profileArea;
	juce::Rectangle<int> profileBoxRect;
	juce::Rectangle<int> mainArea;
	juce::Rectangle<int> bottomArea;
	juce::Rectangle<int> footerArea;
	juce::Rectangle<int> meterLeftRect;
	juce::Rectangle<int> meterRightRect;

	JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(BalancerAudioProcessorEditor)
};