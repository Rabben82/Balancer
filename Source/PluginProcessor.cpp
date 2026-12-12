
#include "PluginProcessor.h"
#include "PluginEditor.h"

BalancerAudioProcessor::BalancerAudioProcessor()
	: AudioProcessor(BusesProperties()
		.withInput("Input", juce::AudioChannelSet::stereo(), true)
		.withOutput("Output", juce::AudioChannelSet::stereo(), true)),
	parameters(*this, nullptr, "BALANCER_STATE", createParameterLayout())
{}

juce::AudioProcessorValueTreeState::ParameterLayout
BalancerAudioProcessor::createParameterLayout()
{
	juce::AudioProcessorValueTreeState::ParameterLayout layout;

	// Match Amount: hur mycket EQ-korrigering som appliceras.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ matchAmountId, 1 },
		"Match Amount",
		juce::NormalisableRange<float>{ 0.0f, 100.0f, 0.1f },
		75.0f));

	// Stereo Match: mängden Mid/Side-korrigering.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ stereoMatchId, 1 },
		"Stereo Match",
		juce::NormalisableRange<float>{ 0.0f, 100.0f, 0.1f },
		50.0f));

	// Tilt: tonbalans från mörkare till ljusare.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ tiltId, 1 },
		"Tilt",
		juce::NormalisableRange<float>{ -6.0f, 6.0f, 0.1f },
		0.0f,
		juce::AudioParameterFloatAttributes().withLabel("dB")));

	// Auto Gain: automatisk nivåkompensering.
	layout.add(std::make_unique<juce::AudioParameterBool>(
		juce::ParameterID{ autoGainId, 1 },
		"Auto Gain",
		true));

	// Output: slutlig utgångsnivå.
	layout.add(std::make_unique<juce::AudioParameterFloat>(
		juce::ParameterID{ outputId, 1 },
		"Output",
		juce::NormalisableRange<float>{ -12.0f, 12.0f, 0.1f },
		0.0f,
		juce::AudioParameterFloatAttributes().withLabel("dB")));

	return layout;
}

void BalancerAudioProcessor::prepareToPlay(double, int)
{}

void BalancerAudioProcessor::releaseResources()
{}

bool BalancerAudioProcessor::isBusesLayoutSupported(
	const BusesLayout& layouts) const
{
	const auto mainInput = layouts.getMainInputChannelSet();
	const auto mainOutput = layouts.getMainOutputChannelSet();

	return mainInput == mainOutput
		&& (mainInput == juce::AudioChannelSet::mono()
			|| mainInput == juce::AudioChannelSet::stereo());
}

void BalancerAudioProcessor::processBlock(
	juce::AudioBuffer<float>& buffer,
	juce::MidiBuffer&)
{
	juce::ScopedNoDenormals noDenormals;

	// Ljudet passerar oförändrat tills DSP-motorn implementeras.
}

juce::AudioProcessorEditor* BalancerAudioProcessor::createEditor()
{
	return new BalancerAudioProcessorEditor(*this);
}

bool BalancerAudioProcessor::hasEditor() const
{
	return true;
}

const juce::String BalancerAudioProcessor::getName() const
{
	return JucePlugin_Name;
}

bool BalancerAudioProcessor::acceptsMidi() const { return false; }
bool BalancerAudioProcessor::producesMidi() const { return false; }
bool BalancerAudioProcessor::isMidiEffect() const { return false; }

double BalancerAudioProcessor::getTailLengthSeconds() const
{
	return 0.0;
}

int BalancerAudioProcessor::getNumPrograms() { return 1; }
int BalancerAudioProcessor::getCurrentProgram() { return 0; }

void BalancerAudioProcessor::setCurrentProgram(int) {}

const juce::String BalancerAudioProcessor::getProgramName(int)
{
	return {};
}

void BalancerAudioProcessor::changeProgramName(
	int,
	const juce::String&)
{}

void BalancerAudioProcessor::getStateInformation(
	juce::MemoryBlock& destData)
{
	const auto state = parameters.copyState();
	std::unique_ptr<juce::XmlElement> xml(state.createXml());

	copyXmlToBinary(*xml, destData);
}

void BalancerAudioProcessor::setStateInformation(
	const void* data,
	int sizeInBytes)
{
	std::unique_ptr<juce::XmlElement> xml(
		getXmlFromBinary(data, sizeInBytes));

	if (xml != nullptr && xml->hasTagName(parameters.state.getType()))
	{
		parameters.replaceState(
			juce::ValueTree::fromXml(*xml));
	}
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
	return new BalancerAudioProcessor();
}
