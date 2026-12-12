#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <cmath>

class GainProcessor
{
public:
	GainProcessor() = default;

	void prepare(double newSampleRate, int maxBlockSize, int numChannels)
	{
		sampleRate = newSampleRate > 0.0 ? newSampleRate : 44100.0;

		dryBuffer.setSize(numChannels, maxBlockSize, false, true, true);

		outputGainSmoothed.reset(sampleRate, 0.020);   // 20 ms ramp
		autoGainDbSmoothed.reset(sampleRate, 0.250);   // 250 ms mjuk utjämning för Auto Gain
		bypassMixSmoothed.reset(sampleRate, 0.015);    // 15 ms klickfri crossfade

		outputGainSmoothed.setCurrentAndTargetValue(1.0f);
		autoGainDbSmoothed.setCurrentAndTargetValue(0.0f);
		bypassMixSmoothed.setCurrentAndTargetValue(1.0f); // 1.0 = aktiv, 0.0 = bypassed

		// Tidskonstant för ~300 ms RMS envelope follower
		const double tauSeconds = 0.300;
		rmsCoeff = static_cast<float>(1.0 - std::exp(-1.0 / (sampleRate * tauSeconds)));

		// Tidskonstant för UI-mätare (~180 ms falltid)
		meterReleaseCoeff = static_cast<float>(std::exp(-1.0 / (sampleRate * 0.180)));

		reset();
	}

	void reset()
	{
		dryBuffer.clear();
		inMeanSquare = 0.0f;
		outMeanSquare = 0.0f;
		heldAutoDb = 0.0f;
		meterEnvL = 0.0f;
		meterEnvR = 0.0f;

		outputLevelL.store(0.0f, std::memory_order_relaxed);
		outputLevelR.store(0.0f, std::memory_order_relaxed);
		autoGainCompDb.store(0.0f, std::memory_order_relaxed);
	}

	// Kallas FÖRE EQ/Match-bearbetning för att spara torr signal (för bypass & input RMS)
	void captureInput(const juce::AudioBuffer<float>& buffer)
	{
		const int numChannels = juce::jmin(buffer.getNumChannels(), dryBuffer.getNumChannels());
		const int numSamples = juce::jmin(buffer.getNumSamples(), dryBuffer.getNumSamples());

		for (int ch = 0; ch < numChannels; ++ch)
			dryBuffer.copyFrom(ch, 0, buffer, ch, 0, numSamples);
	}

	// Kallas EFTER EQ/Match-bearbetning
	void process(juce::AudioBuffer<float>& buffer, float outputGainDb, bool autoGainEnabled, bool bypassed)
	{
		const int numChannels = buffer.getNumChannels();
		const int numSamples = buffer.getNumSamples();

		if (numChannels == 0 || numSamples == 0)
			return;

		outputGainSmoothed.setTargetValue(juce::Decibels::decibelsToGain(outputGainDb));
		bypassMixSmoothed.setTargetValue(bypassed ? 0.0f : 1.0f);

		const int dryChannels = dryBuffer.getNumChannels();
		const float invChannels = 1.0f / static_cast<float>(numChannels);

		float latestCompDb = autoGainDbSmoothed.getCurrentValue();

		for (int i = 0; i < numSamples; ++i)
		{
			// 1. Beräkna medelkvadrat (RMS^2) för torr insignal och bearbetad signal (före Output-gain)
			float sumSqIn = 0.0f;
			float sumSqOut = 0.0f;

			for (int ch = 0; ch < numChannels; ++ch)
			{
				const float drySample = (ch < dryChannels) ? dryBuffer.getSample(ch, i) : 0.0f;
				const float wetSample = buffer.getSample(ch, i);
				sumSqIn += drySample * drySample;
				sumSqOut += wetSample * wetSample;
			}

			sumSqIn *= invChannels;
			sumSqOut *= invChannels;

			inMeanSquare += rmsCoeff * (sumSqIn - inMeanSquare);
			outMeanSquare += rmsCoeff * (sumSqOut - outMeanSquare);

			// 2. Beräkna Auto Gain-kompensation (behåll senaste värdet vid tysta pauser)
			if (!autoGainEnabled)
			{
				heldAutoDb = 0.0f;
			}
			else if (inMeanSquare > 1.0e-7f && outMeanSquare > 1.0e-7f)
			{
				const float inDb = 10.0f * std::log10(inMeanSquare);
				const float outDb = 10.0f * std::log10(outMeanSquare);
				heldAutoDb = juce::jlimit(-12.0f, 12.0f, inDb - outDb);
			}

			autoGainDbSmoothed.setTargetValue(heldAutoDb);
			latestCompDb = autoGainDbSmoothed.getNextValue();

			const float autoGainLinear = juce::Decibels::decibelsToGain(latestCompDb);
			const float outGainLinear = outputGainSmoothed.getNextValue();
			const float totalWetGain = autoGainLinear * outGainLinear;
			const float wetMix = bypassMixSmoothed.getNextValue();
			const float dryMix = 1.0f - wetMix;

			// 3. Applicera Gain & Klickfri Bypass-crossfade per kanal
			for (int ch = 0; ch < numChannels; ++ch)
			{
				const float drySample = (ch < dryChannels) ? dryBuffer.getSample(ch, i) : 0.0f;
				const float wetSample = buffer.getSample(ch, i) * totalWetGain;
				const float finalSample = drySample * dryMix + wetSample * wetMix;

				buffer.setSample(ch, i, finalSample);

				// Uppdatera mätar-envelope
				const float absVal = std::abs(finalSample);
				if (ch == 0)
					meterEnvL = absVal > meterEnvL ? absVal : meterEnvL * meterReleaseCoeff;
				else if (ch == 1)
					meterEnvR = absVal > meterEnvR ? absVal : meterEnvR * meterReleaseCoeff;
			}
		}

		// Vid mono kopierar vi vänster mätare till höger
		if (numChannels == 1)
			meterEnvR = meterEnvL;

		// Konvertera linjär peak till logaritmisk mätarskala (0.0 till 1.0 motsvarar -60 dBFS till 0 dBFS)
		auto toMeterNorm = [](float linearPeak) -> float
			{
				if (linearPeak <= 1.0e-5f)
					return 0.0f;
				const float db = juce::Decibels::gainToDecibels(linearPeak, -60.0f);
				return juce::jlimit(0.0f, 1.0f, (db + 60.0f) / 60.0f);
			};

		outputLevelL.store(toMeterNorm(meterEnvL), std::memory_order_relaxed);
		outputLevelR.store(toMeterNorm(meterEnvR), std::memory_order_relaxed);
		autoGainCompDb.store(autoGainEnabled ? latestCompDb : 0.0f, std::memory_order_relaxed);
	}

	float getOutputLevelL() const noexcept { return outputLevelL.load(std::memory_order_relaxed); }
	float getOutputLevelR() const noexcept { return outputLevelR.load(std::memory_order_relaxed); }
	float getAutoGainCompDb() const noexcept { return autoGainCompDb.load(std::memory_order_relaxed); }

private:
	double sampleRate = 44100.0;
	juce::AudioBuffer<float> dryBuffer;

	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Multiplicative> outputGainSmoothed;
	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> autoGainDbSmoothed;
	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> bypassMixSmoothed;

	float rmsCoeff = 0.001f;
	float meterReleaseCoeff = 0.999f;
	float inMeanSquare = 0.0f;
	float outMeanSquare = 0.0f;
	float heldAutoDb = 0.0f;

	float meterEnvL = 0.0f;
	float meterEnvR = 0.0f;

	std::atomic<float> outputLevelL{ 0.0f };
	std::atomic<float> outputLevelR{ 0.0f };
	std::atomic<float> autoGainCompDb{ 0.0f };
};