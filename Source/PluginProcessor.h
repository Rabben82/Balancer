
#pragma once

#include <JuceHeader.h>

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

	// Gör parametrarna tillgängliga för pluginens gränssnitt.
	juce::AudioProcessorValueTreeState& getParameters() noexcept
	{
		return parameters;
	}

	// Parameter-ID:n
	static constexpr const char* matchAmountId = "matchAmount";
	static constexpr const char* stereoMatchId = "stereoMatch";
	static constexpr const char* tiltId = "tilt";
	static constexpr const char* autoGainId = "autoGain";
	static constexpr const char* outputId = "output";

private:
	static juce::AudioProcessorValueTreeState::ParameterLayout
		createParameterLayout();

	juce::AudioProcessorValueTreeState parameters;

	JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(BalancerAudioProcessor)
};
