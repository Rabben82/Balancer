#pragma once

#include <JuceHeader.h>
#include <array>
#include <vector>
#include "AudioAnalyzer.h"

class ProfileManager
{
public:
	static constexpr int numBands = AudioAnalyzer::numBands;

	struct ReferenceProfile
	{
		juce::String name;
		bool isMaster = false;
		std::array<float, numBands> targetMidDb{};
		std::array<float, numBands> targetSideDb{};
	};

	ProfileManager()
	{
		buildBuiltInProfiles();
	}

	const ReferenceProfile& getProfile(bool isMasterMode, int index) const noexcept
	{
		const auto& list = isMasterMode ? masterProfiles : trackProfiles;
		const int safeIdx = juce::jlimit(0, static_cast<int>(list.size()) - 1, index);
		return list[static_cast<size_t>(safeIdx)];
	}

private:
	// Hjälpfunktion som bygger en musikalisk 32-bands målprofil från 6 nyckelpunkter
	// (Sub 40Hz, Bass 110Hz, LowMid 320Hz, Presence 2.5kHz, Air 10kHz, samt Side-bredd)
	static ReferenceProfile makeProfile(const juce::String& name, bool isMaster,
		float subDb, float bassDb, float lowMidDb,
		float midDb, float presDb, float airDb,
		float sideLowDb, float sideHighDb)
	{
		ReferenceProfile p;
		p.name = name;
		p.isMaster = isMaster;

		// 6 logaritmiska ankarpunkter över de 32 banden (index 0..31)
		const float anchors[6] = { subDb, bassDb, lowMidDb, midDb, presDb, airDb };
		const float positions[6] = { 0.0f, 6.5f, 12.0f, 18.5f, 24.5f, 31.0f };

		double meanSum = 0.0;
		for (int b = 0; b < numBands; ++b)
		{
			const float pos = static_cast<float>(b);
			float val = anchors[5];

			for (int k = 0; k < 5; ++k)
			{
				if (pos >= positions[k] && pos <= positions[k + 1])
				{
					const float t = (pos - positions[k]) / (positions[k + 1] - positions[k]);
					// Smoothstep-interpolation för mjuka, analoga kurvor
					const float smoothT = t * t * (3.0f - 2.0f * t);
					val = anchors[k] + smoothT * (anchors[k + 1] - anchors[k]);
					break;
				}
			}

			p.targetMidDb[static_cast<size_t>(b)] = val;
			meanSum += static_cast<double>(val);

			// Side-kurva: kontrollerad mono-bas under ~150 Hz och luftig bredd uppåt
			const float normB = pos / static_cast<float>(numBands - 1);
			const float sideOffset = sideLowDb + (sideHighDb - sideLowDb) * (normB * normB);
			p.targetSideDb[static_cast<size_t>(b)] = val + sideOffset;
		}

		// Normalisera Mid-kurvan runt 0 dB medelvärde så den matchar AudioAnalyzer
		const float meanDb = static_cast<float>(meanSum / static_cast<double>(numBands));
		for (int b = 0; b < numBands; ++b)
		{
			p.targetMidDb[static_cast<size_t>(b)] -= meanDb;
			p.targetSideDb[static_cast<size_t>(b)] -= meanDb;
		}

		return p;
	}

	void buildBuiltInProfiles()
	{
		// --- TRACK PROFILES (matchar exakt ordningen i PluginEditor::updateProfileList) ---
		trackProfiles.push_back(makeProfile(
			"Modern Pop - Male Vocal", false,
			-6.0f, -1.5f, -2.5f, 0.5f, 3.2f, 2.8f, -10.0f, -4.0f));

		trackProfiles.push_back(makeProfile(
			"Modern Pop - Female Vocal", false,
			-7.0f, -2.5f, -2.0f, 0.8f, 3.5f, 3.8f, -10.0f, -3.5f));

		trackProfiles.push_back(makeProfile(
			"Intimate R&B Vocal", false,
			-5.0f, 0.5f, -1.5f, 0.2f, 2.2f, 3.2f, -9.0f, -3.0f));

		trackProfiles.push_back(makeProfile(
			"Punchy Rap / Trap Lead", false,
			-6.5f, -1.0f, -3.0f, 1.5f, 3.8f, 2.5f, -11.0f, -5.0f));

		trackProfiles.push_back(makeProfile(
			"Acoustic Guitar - Warm", false,
			-5.5f, 1.2f, -1.8f, 0.4f, 1.8f, 2.6f, -8.0f, -2.0f));

		trackProfiles.push_back(makeProfile(
			"Snare Drum - Modern Rock", false,
			-4.5f, 2.2f, -3.2f, 1.0f, 3.0f, 2.0f, -9.0f, -4.5f));

		trackProfiles.push_back(makeProfile(
			"Rock Guitars - Mono Low End", false,
			-5.0f, 1.0f, -1.5f, 0.0f, 2.5f, 2.0f, -30.0f, -2.5f));

		// --- MASTER PROFILES ---
		masterProfiles.push_back(makeProfile(
			"Modern Pop - Streaming Master", true,
			2.2f, 1.5f, -1.2f, 0.0f, 1.4f, 1.8f, -12.0f, -3.5f));

		masterProfiles.push_back(makeProfile(
			"Hip-Hop / Trap - Heavy Low", true,
			4.2f, 2.4f, -1.8f, -0.4f, 1.2f, 1.6f, -14.0f, -4.0f));

		masterProfiles.push_back(makeProfile(
			"Melodic House / Techno", true,
			3.5f, 2.0f, -1.5f, -0.2f, 1.0f, 2.2f, -13.0f, -2.5f));

		masterProfiles.push_back(makeProfile(
			"Indie / Alternative Rock", true,
			0.8f, 1.6f, -0.8f, 0.6f, 1.5f, 0.8f, -10.0f, -4.5f));

		masterProfiles.push_back(makeProfile(
			"Acoustic / Singer-Songwriter", true,
			-0.5f, 1.2f, -0.6f, 0.3f, 1.0f, 1.5f, -9.0f, -3.0f));
	}

	std::vector<ReferenceProfile> trackProfiles;
	std::vector<ReferenceProfile> masterProfiles;
};