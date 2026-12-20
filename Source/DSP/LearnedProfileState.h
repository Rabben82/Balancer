#pragma once

#include "AudioAnalyzer.h"
#include <cmath>

namespace LearnedProfileState
{
inline bool hasValidGroups(const AudioAnalyzer::SpectralProfile& profile) noexcept
{
	if (!profile.hasGroupWeights || !std::isfinite(profile.groupSampleRate) || profile.groupSampleRate <= 0.0f)
		return false;
	for (int band = 0; band < AudioAnalyzer::numBands; ++band)
	{
		double total = 0.0;
		for (int group = 0; group < AudioAnalyzer::spectralGroupsPerBand; ++group)
		{
			const auto index = static_cast<size_t>(band * AudioAnalyzer::spectralGroupsPerBand + group);
			const float bin = profile.groupBin[index];
			const float weight = profile.groupWeight[index];
			if (!std::isfinite(bin) || !std::isfinite(weight) || weight < 0.0f
				|| (weight > 0.0f && (bin < 1.0f || bin >= static_cast<float>(AudioAnalyzer::numBins))))
				return false;
			total += weight;
		}
		if (std::abs(total - 1.0) > 0.01)
			return false;
	}
	return true;
}

inline void write(juce::XmlElement& node, const AudioAnalyzer::SpectralProfile& profile)
{
	node.setAttribute("version", 5);
	node.setAttribute("hasSideEnergy", profile.hasSideEnergy);
	node.setAttribute("hasSeparateStereoProfile", profile.hasSeparateStereoProfile);
	node.setAttribute("stereoProfileValid", profile.stereoProfileValid);
	node.setAttribute("stereoProfileHasSideEnergy", profile.stereoProfileHasSideEnergy);
	for (int band = 0; band < AudioAnalyzer::numBands; ++band)
	{
		const auto index = static_cast<size_t>(band);
		node.setAttribute("stereo" + juce::String(band), static_cast<double>(profile.stereoDb[index]));
		node.setAttribute("width" + juce::String(band), static_cast<double>(profile.widthDb[index]));
		if (profile.hasSideEnergy)
			node.setAttribute("sideEnergy" + juce::String(band), static_cast<double>(profile.sideEnergyDb[index]));
		if (profile.hasSeparateStereoProfile)
		{
			node.setAttribute("stereoSource" + juce::String(band), static_cast<double>(profile.stereoSourceDb[index]));
			node.setAttribute("stereoWidth" + juce::String(band), static_cast<double>(profile.stereoWidthDb[index]));
			node.setAttribute("stereoSideEnergy" + juce::String(band), static_cast<double>(profile.stereoSideEnergyDb[index]));
		}
	}
	if (!hasValidGroups(profile))
		return;

	auto* groups = node.createNewChildElement("TRACK_GROUPS");
	groups->setAttribute("sampleRate", static_cast<double>(profile.groupSampleRate));
	for (int group = 0; group < AudioAnalyzer::spectralGroups; ++group)
	{
		const auto index = static_cast<size_t>(group);
		groups->setAttribute("bin" + juce::String(group), static_cast<double>(profile.groupBin[index]));
		groups->setAttribute("weight" + juce::String(group), static_cast<double>(profile.groupWeight[index]));
	}
}

inline AudioAnalyzer::SpectralProfile read(const juce::XmlElement& node)
{
	AudioAnalyzer::SpectralProfile profile;
	const int version = node.getIntAttribute("version", 0);
	if (version != 2 && version != 3 && version != 4 && version != 5)
		return profile;
	for (int band = 0; band < AudioAnalyzer::numBands; ++band)
	{
		const auto stereoName = "stereo" + juce::String(band);
		const auto widthName = "width" + juce::String(band);
		if (!node.hasAttribute(stereoName) || !node.hasAttribute(widthName))
			return {};
		const double stereo = node.getDoubleAttribute(stereoName);
		const double width = node.getDoubleAttribute(widthName);
		if (!std::isfinite(stereo) || !std::isfinite(width)
			|| !std::isfinite(static_cast<float>(stereo)) || !std::isfinite(static_cast<float>(width)))
			return {};
		profile.stereoDb[static_cast<size_t>(band)] = static_cast<float>(stereo);
		profile.widthDb[static_cast<size_t>(band)] = static_cast<float>(width);
	}
	profile.isValid = true;
	if (version >= 4 && node.getBoolAttribute("hasSideEnergy"))
	{
		profile.hasSideEnergy = true;
		for (int band = 0; band < AudioAnalyzer::numBands; ++band)
		{
			const auto name = "sideEnergy" + juce::String(band);
			const double value = node.getDoubleAttribute(name);
			if (!node.hasAttribute(name) || !std::isfinite(value)
				|| !std::isfinite(static_cast<float>(value)))
			{
				profile.hasSideEnergy = false;
				break;
			}
			profile.sideEnergyDb[static_cast<size_t>(band)] = static_cast<float>(value);
		}
	}
	if (version >= 5 && node.getBoolAttribute("hasSeparateStereoProfile"))
	{
		profile.hasSeparateStereoProfile = true;
		profile.stereoProfileValid = node.getBoolAttribute("stereoProfileValid");
		profile.stereoProfileHasSideEnergy = node.getBoolAttribute("stereoProfileHasSideEnergy");
		for (int band = 0; band < AudioAnalyzer::numBands; ++band)
		{
			const auto suffix = juce::String(band);
			const auto sourceName = "stereoSource" + suffix;
			const auto widthName = "stereoWidth" + suffix;
			const auto energyName = "stereoSideEnergy" + suffix;
			if (!node.hasAttribute(sourceName) || !node.hasAttribute(widthName) || !node.hasAttribute(energyName))
				return {};
			const float source = static_cast<float>(node.getDoubleAttribute(sourceName));
			const float width = static_cast<float>(node.getDoubleAttribute(widthName));
			const float energy = static_cast<float>(node.getDoubleAttribute(energyName));
			if (!std::isfinite(source) || !std::isfinite(width) || !std::isfinite(energy))
				return {};
			const auto index = static_cast<size_t>(band);
			profile.stereoSourceDb[index] = source;
			profile.stereoWidthDb[index] = width;
			profile.stereoSideEnergyDb[index] = energy;
		}
	}
	if (version < 3)
		return profile;

	const auto* groups = node.getChildByName("TRACK_GROUPS");
	if (groups == nullptr || !groups->hasAttribute("sampleRate"))
		return profile;
	profile.groupSampleRate = static_cast<float>(groups->getDoubleAttribute("sampleRate"));
	if (!std::isfinite(profile.groupSampleRate) || profile.groupSampleRate <= 0.0f)
		return profile;
	for (int group = 0; group < AudioAnalyzer::spectralGroups; ++group)
	{
		const auto binName = "bin" + juce::String(group);
		const auto weightName = "weight" + juce::String(group);
		if (!groups->hasAttribute(binName) || !groups->hasAttribute(weightName))
			return profile;
		const double bin = groups->getDoubleAttribute(binName);
		const double weight = groups->getDoubleAttribute(weightName);
		if (!std::isfinite(bin) || !std::isfinite(weight)
			|| !std::isfinite(static_cast<float>(bin)) || !std::isfinite(static_cast<float>(weight)))
			return profile;
		profile.groupBin[static_cast<size_t>(group)] = static_cast<float>(bin);
		profile.groupWeight[static_cast<size_t>(group)] = static_cast<float>(weight);
	}
	profile.hasGroupWeights = true;
	profile.hasGroupWeights = hasValidGroups(profile);
	return profile;
}
}
