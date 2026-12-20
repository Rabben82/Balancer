#pragma once

#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "BalancerLookAndFeel.h"
#include "ProfileCreatorComponent.h"
#include <utility>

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
#if defined(BALANCER_ENABLE_DIAGNOSTICS)
	friend struct ProfileSelectionTestAccess;
#endif
	void timerCallback() override;
	void updateProfileList();
	void updateLearnControls();
	void handleLearnClicked();
	bool canChangeLearnMode() const;
	juce::PopupMenu createLearnModeMenu() const;
	void showLearnModeMenu();
	void applyLearnModeSelection(int);
	void handleFinishLearnClicked();
	void handleProfileCreatorClicked();
	void handleABClicked();
	void handleBypassClicked();
	std::pair<juce::String, juce::String> getLearnStatusText() const;
	juce::Rectangle<int> getLearnTextBounds(const juce::String&, const juce::Font&) const;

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
	class LearnButton : public juce::TextButton
	{
	public:
		std::function<void()> onShowMenu;
		bool menuOpen = false;
		void mouseDown(const juce::MouseEvent&) override;
		void mouseUp(const juce::MouseEvent&) override;
		bool keyPressed(const juce::KeyPress&) override;
		std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;
	private:
		bool popupGesture = false;
	};
	LearnButton learnButton;
	juce::TextButton finishLearnButton{ juce::String::charToString(0x2713) };
	juce::TextButton profileCreatorButton{ "PROFILE CREATOR" };
	ProfileCreatorComponent profileCreatorComponent;
	juce::TooltipWindow tooltipWindow{ this, 600 };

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

	// APVTS Attachments
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> matchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> stereoMatchAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> tiltAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> autoGainAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> outputAttachment;
	std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> bypassAttachment;

	// UI-tillstånd
	bool isMasterMode = false;
	int displayedProfileIndex = 0;
	bool fullLearnSelected = false;
	bool isBypassed = false;
	bool isStateA = true;

	enum class LearnState { Idle, Listening, Learned, Failed, FailedOverrun, FailedInvalidData };
	LearnState learnState = LearnState::Idle;
	float learnProgress = 0.0f;
	double learnActiveSeconds = 0.0;
	int learnFailureTicks = 0;
	int learnCancelTooLateTicks = 0;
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