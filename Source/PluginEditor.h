#pragma once

#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "BalancerLookAndFeel.h"
#include "ProfileCreatorComponent.h"

// Test diagnostics: per-band Track Match controller state, drawn as an opaque
// table so nothing underneath shows through and scrolling is preserved.
class TrackDiagnosticsTable : public juce::Component
{
public:
	static constexpr int numBands = AudioAnalyzer::numBands;
	static constexpr int rowHeight = 13;
	static constexpr int headerRows = 10;

	struct Data
	{
		MatchProcessor::TrackDiagnosticsSnapshot snapshot;
		TonalMeasurement::Snapshot measurement;
		bool valid = false;          // at least one consistent snapshot has been read
		uint32_t failedReads = 0;    // reads that found no consistent snapshot

		bool operator==(const Data&) const = default;
	};

	TrackDiagnosticsTable() { setOpaque(true); }

	static int getContentHeight() noexcept { return (headerRows + 2 * numBands) * rowHeight + 8; }

	const Data& getData() const noexcept { return data; }

	void setData(const Data& newData)
	{
		if (newData == data)
			return;
		data = newData;
		repaint();
	}

	void paint(juce::Graphics& g) override;

private:
	Data data;
};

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
	void handleProfileCreatorClicked();
	void handleABClicked();
	void handleBypassClicked();
	void updateTrackDiagnosticsView();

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
	juce::TextButton profileCreatorButton{ "PROFILE CREATOR" };
	ProfileCreatorComponent profileCreatorComponent;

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
	juce::Label stereoDiagnosticLabel;
	juce::Label tiltValueLabel;
	juce::Label outputValueLabel;
	juce::Label autoGainStatusLabel;

	// Test diagnostics: per-band Track Match controller state.
	juce::TextButton trackDiagnosticsButton{ "DIAG" };
	juce::Viewport trackDiagnosticsView;
	TrackDiagnosticsTable trackDiagnosticsTable;
	int trackDiagnosticsTicks = 0;

	// APVTS Attachments
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> matchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stereoMatchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> tiltAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoGainAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> outputAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttachment;

	// UI-tillstånd
	bool isMasterMode = false;
	bool isBypassed = false;
	bool isStateA = true;

	enum class LearnState { Idle, Listening, Learned, Failed, FailedOverrun };
	LearnState learnState = LearnState::Idle;
	float learnProgress = 0.0f;
	int learnFailureTicks = 0;
	float animPhase = 0.0f;

	float inMeterLevelL = 0.0f;
	float inMeterLevelR = 0.0f;
	float meterLevelL = 0.0f;
	float meterLevelR = 0.0f;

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