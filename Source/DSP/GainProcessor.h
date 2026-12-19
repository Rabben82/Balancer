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
		capturedSamples = 0;

		outputGainSmoothed.reset(sampleRate, 0.020);   // 20 ms ramp
		bypassMixSmoothed.reset(sampleRate, 0.015);    // 15 ms klickfri crossfade

		outputGainSmoothed.setCurrentAndTargetValue(1.0f);
		autoGainDbCurrent = 0.0f;
		bypassMixSmoothed.setCurrentAndTargetValue(1.0f); // 1.0 = aktiv, 0.0 = bypassed

		// Längre RMS-fönster gör Auto Gain mindre känslig för korta fills och luckor.
		const double rmsTauSeconds = 1.000;
		rmsCoeff = static_cast<float>(1.0 - std::exp(-1.0 / (sampleRate * rmsTauSeconds)));

		// Asymmetrisk, sample-baserad gain-utjämning. Till skillnad från
		// SmoothedValue som får ett nytt mål varje sample jagar denna inte
		// om rampen vid varje liten förändring i RMS-mätningen.
		const double autoGainAttackSeconds = 0.800;
		const double autoGainReleaseSeconds = 1.500;
		const double autoGainDisableSeconds = 0.030;
		autoGainAttackCoeff = static_cast<float>(std::exp(-1.0 / (sampleRate * autoGainAttackSeconds)));
		autoGainReleaseCoeff = static_cast<float>(std::exp(-1.0 / (sampleRate * autoGainReleaseSeconds)));
		autoGainDisableCoeff = static_cast<float>(std::exp(-1.0 / (sampleRate * autoGainDisableSeconds)));

		// Tidskonstant för UI-mätare (~250 ms falltid)
		meterReleaseCoeff = static_cast<float>(std::exp(-1.0 / (sampleRate * 0.250)));

		reset();
	}

	void reset()
	{
		dryBuffer.clear();
		capturedSamples = 0;
		inMeanSquare = 0.0f;
		outMeanSquare = 0.0f;
		heldAutoDb = 0.0f;
		autoGainDbCurrent = 0.0f;
		inMeterEnvL = 0.0f;
		inMeterEnvR = 0.0f;
		outMeterEnvL = 0.0f;
		outMeterEnvR = 0.0f;

		inputLevelL.store(0.0f, std::memory_order_relaxed);
		inputLevelR.store(0.0f, std::memory_order_relaxed);
		outputLevelL.store(0.0f, std::memory_order_relaxed);
		outputLevelR.store(0.0f, std::memory_order_relaxed);
		autoGainCompDb.store(0.0f, std::memory_order_relaxed);
	}

	// Kallas FÖRE EQ/Match-bearbetning för att spara torr signal (för bypass & input RMS)
	void captureInput(const juce::AudioBuffer<float>& buffer)
	{
		const int numChannels = juce::jmin(buffer.getNumChannels(), dryBuffer.getNumChannels());
		capturedSamples = juce::jmin(buffer.getNumSamples(), dryBuffer.getNumSamples());

		for (int ch = 0; ch < numChannels; ++ch)
			dryBuffer.copyFrom(ch, 0, buffer, ch, 0, capturedSamples);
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

		float latestCompDb = autoGainDbCurrent;

		for (int i = 0; i < numSamples; ++i)
		{
			// 1. Beräkna medelkvadrat (RMS^2) för torr insignal och bearbetad signal (före Output-gain)
			float sumSqIn = 0.0f;
			float sumSqOut = 0.0f;

			for (int ch = 0; ch < numChannels; ++ch)
			{
				const float drySample = getDrySample(buffer, ch, i, dryChannels);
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

			// Följ målvärdet kontinuerligt utan att starta om en ramp varje sample.
			// Gainökning går något snabbare än återgång, men båda är avsiktligt långsamma.
			const float smoothingCoeff = !autoGainEnabled
				? autoGainDisableCoeff
				: (heldAutoDb > autoGainDbCurrent ? autoGainAttackCoeff : autoGainReleaseCoeff);
			autoGainDbCurrent = heldAutoDb + smoothingCoeff * (autoGainDbCurrent - heldAutoDb);
			latestCompDb = autoGainDbCurrent;

			const float autoGainLinear = juce::Decibels::decibelsToGain(latestCompDb);
			const float outGainLinear = outputGainSmoothed.getNextValue();
			const float totalWetGain = autoGainLinear * outGainLinear;
			const float wetMix = bypassMixSmoothed.getNextValue();
			const float dryMix = 1.0f - wetMix;

			// 3. Applicera Gain & Klickfri Bypass-crossfade per kanal
			for (int ch = 0; ch < numChannels; ++ch)
			{
				const float drySample = getDrySample(buffer, ch, i, dryChannels);
				const float wetSample = buffer.getSample(ch, i) * totalWetGain;
				const float finalSample = drySample * dryMix + wetSample * wetMix;

				buffer.setSample(ch, i, finalSample);

				// Uppdatera Input- och Output-mätar-envelope
				const float absIn = std::abs(drySample);
				const float absOut = std::abs(finalSample);

				if (ch == 0)
				{
					inMeterEnvL = absIn > inMeterEnvL ? absIn : inMeterEnvL * meterReleaseCoeff;
					outMeterEnvL = absOut > outMeterEnvL ? absOut : outMeterEnvL * meterReleaseCoeff;
				}
				else if (ch == 1)
				{
					inMeterEnvR = absIn > inMeterEnvR ? absIn : inMeterEnvR * meterReleaseCoeff;
					outMeterEnvR = absOut > outMeterEnvR ? absOut : outMeterEnvR * meterReleaseCoeff;
				}
			}
		}

		if (numChannels == 1)
		{
			inMeterEnvR = inMeterEnvL;
			outMeterEnvR = outMeterEnvL;
		}

		// Konvertera linjär peak till logaritmisk mätarskala (-36 dBFS till 0 dBFS = 3 dB per LED-segment)
		auto toMeterNorm = [](float linearPeak) -> float
			{
				if (linearPeak <= 1.0e-5f)
					return 0.0f;
				const float db = juce::Decibels::gainToDecibels(linearPeak, -36.0f);
				return juce::jlimit(0.0f, 1.0f, (db + 36.0f) / 36.0f);
			};

		inputLevelL.store(toMeterNorm(inMeterEnvL), std::memory_order_relaxed);
		inputLevelR.store(toMeterNorm(inMeterEnvR), std::memory_order_relaxed);
		outputLevelL.store(toMeterNorm(outMeterEnvL), std::memory_order_relaxed);
		outputLevelR.store(toMeterNorm(outMeterEnvR), std::memory_order_relaxed);
		autoGainCompDb.store(autoGainEnabled ? latestCompDb : 0.0f, std::memory_order_relaxed);
	}

	float getInputLevelL() const noexcept { return inputLevelL.load(std::memory_order_relaxed); }
	float getInputLevelR() const noexcept { return inputLevelR.load(std::memory_order_relaxed); }
	float getOutputLevelL() const noexcept { return outputLevelL.load(std::memory_order_relaxed); }
	float getOutputLevelR() const noexcept { return outputLevelR.load(std::memory_order_relaxed); }
	float getAutoGainCompDb() const noexcept { return autoGainCompDb.load(std::memory_order_relaxed); }

private:
	float getDrySample(const juce::AudioBuffer<float>& wetBuffer, int channel, int sample, int dryChannels) const noexcept
	{
		// En DAW kan i vissa lägen skicka större block än prepareToPlay angav.
		// Utanför den förallokerade torrbufferten faller vi tillbaka till den
		// aktuella signalen i stället för att läsa utanför bufferten.
		if (channel >= dryChannels)
			return 0.0f;

		return sample < capturedSamples
			? dryBuffer.getSample(channel, sample)
			: wetBuffer.getSample(channel, sample);
	}

	double sampleRate = 44100.0;
	juce::AudioBuffer<float> dryBuffer;
	int capturedSamples = 0;

	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Multiplicative> outputGainSmoothed;
	juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> bypassMixSmoothed;

	float rmsCoeff = 0.001f;
	float autoGainAttackCoeff = 0.999f;
	float autoGainReleaseCoeff = 0.9995f;
	float autoGainDisableCoeff = 0.999f;
	float autoGainDbCurrent = 0.0f;
	float meterReleaseCoeff = 0.999f;
	float inMeanSquare = 0.0f;
	float outMeanSquare = 0.0f;
	float heldAutoDb = 0.0f;

	float inMeterEnvL = 0.0f;
	float inMeterEnvR = 0.0f;
	float outMeterEnvL = 0.0f;
	float outMeterEnvR = 0.0f;

	std::atomic<float> inputLevelL{ 0.0f };
	std::atomic<float> inputLevelR{ 0.0f };
	std::atomic<float> outputLevelL{ 0.0f };
	std::atomic<float> outputLevelR{ 0.0f };
	std::atomic<float> autoGainCompDb{ 0.0f };
};