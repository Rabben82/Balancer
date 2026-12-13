#pragma once

#include <JuceHeader.h>
#include <atomic>
#include "DSP/BalancerEngine.h"

class BalancerAudioProcessor : public juce::AudioProcessor
{
public:
	BalancerAudioProcessor();
	~BalancerAudioProcessor() override = default;

	void prepareToPlay(double sampleRate, int samplesPerBlock) override;
	void releaseResources() override;

	bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

	void processBlock(
		juce::AudioBuffer<float>&,
		juce::MidiBuffer&) override;

	juce::AudioProcessorEditor* createEditor() override;
	bool hasEditor() const override;

	const juce::String getName() const override;

	bool acceptsMidi() const override;
	bool producesMidi() const override;
	bool isMidiEffect() const override;

	double getTailLengthSeconds() const override;

	int getNumPrograms() override;
	int getCurrentProgram() override;
	void setCurrentProgram(int index) override;
	const juce::String getProgramName(int index) override;
	void changeProgramName(int index, const juce::String& newName) override;

	void getStateInformation(juce::MemoryBlock& destData) override;
	void setStateInformation(const void* data, int sizeInBytes) override;

	juce::AudioProcessorValueTreeState& getParameters() noexcept { return parameters; }
	BalancerEngine& getEngine() noexcept { return engine; }
	const BalancerEngine& getEngine() const noexcept { return engine; }

	void setMasterMode(bool enabled) noexcept;
	void setProfileIndex(int index) noexcept;

	// A/B snapshots belong to the processor so the host can persist both states.
	void initializeABStates();
	void switchABState();
	bool isStateAActive() const noexcept { return activeStateA; }

	bool getMasterMode() const noexcept { return masterMode.load(std::memory_order_relaxed); }
	int getProfileIndex() const noexcept { return profileIndex.load(std::memory_order_relaxed); }

	// Parameter-ID:n
	static constexpr const char* matchAmountId = "matchAmount";
	static constexpr const char* stereoMatchId = "stereoMatch";
	static constexpr const char* tiltId = "tilt";
	static constexpr const char* autoGainId = "autoGain";
	static constexpr const char* outputId = "output";
	static constexpr const char* bypassId = "bypass";

	// State-properties för UI-val som ska följa med i projektfilen
	static constexpr const char* masterModeProp = "isMasterMode";
	static constexpr const char* profileIndexProp = "selectedProfileIndex";

private:
	static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

	juce::AudioProcessorValueTreeState parameters;
	BalancerEngine engine;

	juce::ValueTree stateA;
	juce::ValueTree stateB;
	bool activeStateA = true;
	bool abStatesInitialized = false;

	void syncModeAndProfileFromState() noexcept;

	std::atomic<bool> masterMode{ false };
	std::atomic<int> profileIndex{ 0 };

	JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(BalancerAudioProcessor)
};