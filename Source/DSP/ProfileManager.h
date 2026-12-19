#pragma once
#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cmath>
#include <vector>
#include <utility>
#include "AudioAnalyzer.h"

class ProfileManager
{
public:
    static constexpr int numBands = AudioAnalyzer::numBands;
    static constexpr int maxUserProfiles = 32;

    struct ReferenceProfile
    {
        juce::String name;
        juce::String description;
        bool isMaster = false;
        bool isUserCreated = false;
        std::array<float, numBands> targetStereoDb{};
        std::array<float, numBands> targetWidthDb{};
        int analyzedTrackCount = 0;
        int totalTrackCount = 0;
        int analyzedFrames = 0;
        juce::String analysisDate;
        juce::StringArray sourceTrackNames;
        juce::StringArray skippedTrackDetails;
    };

    ProfileManager()
    {
        buildBuiltInProfiles();
        loadUserProfiles(true);
        loadUserProfiles(false);
    }

    const ReferenceProfile& getProfile(bool isMasterMode, int index) const noexcept
    {
        if (!isMasterMode)
        {
            const int builtInCount = static_cast<int>(trackProfiles.size());
            const int userCount = trackUserProfileCount.load(std::memory_order_acquire);
            const int totalCount = builtInCount + userCount;
            const int safeIndex = juce::jlimit(0, juce::jmax(0, totalCount - 1), index);
            if (safeIndex < builtInCount)
                return trackProfiles[static_cast<size_t>(safeIndex)];
            return trackUserProfiles[static_cast<size_t>(safeIndex - builtInCount)];
        }

        const int builtInCount = static_cast<int>(masterProfiles.size());
        const int userCount = userProfileCount.load(std::memory_order_acquire);
        const int totalCount = builtInCount + userCount;
        const int safeIndex = juce::jlimit(0, juce::jmax(0, totalCount - 1), index);
        if (safeIndex < builtInCount)
            return masterProfiles[static_cast<size_t>(safeIndex)];

        return userProfiles[static_cast<size_t>(safeIndex - builtInCount)];
    }

    int getProfileCount(bool isMasterMode) const noexcept
    {
        return isMasterMode
            ? static_cast<int>(masterProfiles.size()) + userProfileCount.load(std::memory_order_acquire)
            : static_cast<int>(trackProfiles.size()) + trackUserProfileCount.load(std::memory_order_acquire);
    }

    juce::String getProfileName(bool isMasterMode, int index) const
    {
        if (index < 0 || index >= getProfileCount(isMasterMode))
            return {};
        return getProfile(isMasterMode, index).name;
    }

    bool addUserProfile(bool isMasterMode, const juce::String& profileName, const juce::String& profileDescription,
        const std::array<float, numBands>& stereoDb, const std::array<float, numBands>& widthDb,
        juce::StringArray sourceTrackNames = {}, juce::StringArray skippedTrackDetails = {},
        int analyzedFrames = 0, int totalTrackCount = 0)
    {
        const auto cleanName = profileName.trim();
        if (cleanName.isEmpty())
            return false;

        const int currentCount = isMasterMode
            ? userProfileCount.load(std::memory_order_acquire)
            : trackUserProfileCount.load(std::memory_order_acquire);
        if (currentCount >= maxUserProfiles)
            return false;

        ReferenceProfile profile;
        profile.name = cleanName;
        profile.description = profileDescription.trim();
        profile.isMaster = isMasterMode;
        profile.isUserCreated = true;
        profile.targetStereoDb = stereoDb;
        profile.targetWidthDb = widthDb;
        profile.sourceTrackNames = std::move(sourceTrackNames);
        profile.skippedTrackDetails = std::move(skippedTrackDetails);
        profile.analyzedTrackCount = profile.sourceTrackNames.size();
        profile.totalTrackCount = totalTrackCount > 0
            ? totalTrackCount
            : profile.analyzedTrackCount + profile.skippedTrackDetails.size();
        profile.analyzedFrames = juce::jmax(0, analyzedFrames);
        profile.analysisDate = juce::Time::getCurrentTime().toISO8601(true);

        for (int band = 0; band < numBands; ++band)
        {
            const auto i = static_cast<size_t>(band);
            if (!std::isfinite(profile.targetStereoDb[i]) || !std::isfinite(profile.targetWidthDb[i]))
                return false;
        }

        if (!writeUserProfiles(isMasterMode, &profile))
            return false;

        if (isMasterMode)
        {
            userProfiles[static_cast<size_t>(currentCount)] = std::move(profile);
            userProfileCount.store(currentCount + 1, std::memory_order_release);
        }
        else
        {
            trackUserProfiles[static_cast<size_t>(currentCount)] = std::move(profile);
            trackUserProfileCount.store(currentCount + 1, std::memory_order_release);
        }
        return true;
    }

private:
    static ReferenceProfile makeProfile(const juce::String& name, bool isMaster,
        float subDb, float bassDb, float lowMidDb, float midDb, float presDb, float airDb,
        float sideLowDb, float sideHighDb)
    {
        ReferenceProfile p;
        p.name = name;
        p.isMaster = isMaster;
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
                    const float smoothT = t * t * (3.0f - 2.0f * t);
                    val = anchors[k] + smoothT * (anchors[k + 1] - anchors[k]);
                    break;
                }
            }
            p.targetStereoDb[static_cast<size_t>(b)] = val;
            meanSum += static_cast<double>(val);
            const float normB = pos / static_cast<float>(numBands - 1);
            p.targetWidthDb[static_cast<size_t>(b)] = sideLowDb + (sideHighDb - sideLowDb) * (normB * normB);
        }

        const float meanDb = static_cast<float>(meanSum / static_cast<double>(numBands));
        for (int b = 0; b < numBands; ++b)
        {
            p.targetStereoDb[static_cast<size_t>(b)] -= meanDb;
        }
        return p;
    }

    juce::File getUserProfilesFile(bool isMasterMode) const
    {
        const auto fileName = isMasterMode ? "UserProfiles.xml" : "UserTrackProfiles.xml";
        return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
            .getChildFile("Altered Sound").getChildFile("Balancer").getChildFile(fileName);
    }

    bool writeUserProfiles(bool isMasterMode, const ReferenceProfile* additionalProfile = nullptr) const
    {
        const auto file = getUserProfilesFile(isMasterMode);
        const auto directory = file.getParentDirectory();
        if (!directory.exists() && directory.createDirectory().failed())
            return false;

        juce::XmlElement root("BALANCER_USER_PROFILES");
        const int count = isMasterMode
            ? userProfileCount.load(std::memory_order_acquire)
            : trackUserProfileCount.load(std::memory_order_acquire);
        const auto& profiles = isMasterMode ? userProfiles : trackUserProfiles;
        auto writeOne = [&](const ReferenceProfile& profile)
        {
            auto* node = root.createNewChildElement("PROFILE");
            node->setAttribute("name", profile.name);
            node->setAttribute("description", profile.description);
            node->setAttribute("analyzedTrackCount", profile.analyzedTrackCount);
            node->setAttribute("totalTrackCount", profile.totalTrackCount);
            node->setAttribute("analyzedFrames", profile.analyzedFrames);
            node->setAttribute("analysisDate", profile.analysisDate);

            auto* sourceTracks = node->createNewChildElement("SOURCE_TRACKS");
            for (const auto& trackName : profile.sourceTrackNames)
                sourceTracks->createNewChildElement("TRACK")->setAttribute("name", trackName);

            auto* skippedTracks = node->createNewChildElement("SKIPPED_TRACKS");
            for (const auto& detail : profile.skippedTrackDetails)
                skippedTracks->createNewChildElement("TRACK")->setAttribute("detail", detail);
            for (int b = 0; b < numBands; ++b)
            {
                const auto i = static_cast<size_t>(b);
                node->setAttribute("stereo" + juce::String(b), static_cast<double>(profile.targetStereoDb[i]));
                node->setAttribute("width" + juce::String(b), static_cast<double>(profile.targetWidthDb[i]));
            }
        };

        for (int i = 0; i < count; ++i)
            writeOne(profiles[static_cast<size_t>(i)]);
        if (additionalProfile != nullptr)
            writeOne(*additionalProfile);
        return file.replaceWithText(root.toString());
    }

    void loadUserProfiles(bool isMasterMode)
    {
        const auto file = getUserProfilesFile(isMasterMode);
        if (!file.existsAsFile())
            return;
        auto xml = juce::XmlDocument::parse(file);
        if (xml == nullptr || !xml->hasTagName("BALANCER_USER_PROFILES"))
            return;

        int loaded = 0;
        for (auto* node = xml->getFirstChildElement();
            node != nullptr && loaded < maxUserProfiles; node = node->getNextElement())
        {
            if (!node->hasTagName("PROFILE"))
                continue;
            ReferenceProfile profile;
            profile.name = node->getStringAttribute("name").trim();
            profile.description = node->getStringAttribute("description");
            profile.isMaster = isMasterMode;
            profile.isUserCreated = true;
            profile.analyzedTrackCount = node->getIntAttribute("analyzedTrackCount", 0);
            profile.totalTrackCount = node->getIntAttribute("totalTrackCount", 0);
            profile.analyzedFrames = node->getIntAttribute("analyzedFrames", 0);
            profile.analysisDate = node->getStringAttribute("analysisDate");

            if (auto* sourceTracks = node->getChildByName("SOURCE_TRACKS"))
                for (auto* track = sourceTracks->getFirstChildElement(); track != nullptr; track = track->getNextElement())
                    if (track->hasTagName("TRACK"))
                        profile.sourceTrackNames.add(track->getStringAttribute("name"));

            if (auto* skippedTracks = node->getChildByName("SKIPPED_TRACKS"))
                for (auto* track = skippedTracks->getFirstChildElement(); track != nullptr; track = track->getNextElement())
                    if (track->hasTagName("TRACK"))
                        profile.skippedTrackDetails.add(track->getStringAttribute("detail"));

            if (profile.name.isEmpty())
                continue;

            bool valid = true;
            for (int b = 0; b < numBands; ++b)
            {
                const auto stereoName = "stereo" + juce::String(b);
                const auto widthName = "width" + juce::String(b);
                if (!node->hasAttribute(stereoName) || !node->hasAttribute(widthName))
                {
                    valid = false;
                    break;
                }
                const double stereo = node->getDoubleAttribute(stereoName);
                const double width = node->getDoubleAttribute(widthName);
                if (!std::isfinite(stereo) || !std::isfinite(width))
                {
                    valid = false;
                    break;
                }
                profile.targetStereoDb[static_cast<size_t>(b)] = static_cast<float>(stereo);
                profile.targetWidthDb[static_cast<size_t>(b)] = static_cast<float>(width);
            }
            if (valid)
            {
                if (isMasterMode)
                    userProfiles[static_cast<size_t>(loaded++)] = std::move(profile);
                else
                    trackUserProfiles[static_cast<size_t>(loaded++)] = std::move(profile);
            }
        }
        if (isMasterMode)
            userProfileCount.store(loaded, std::memory_order_release);
        else
            trackUserProfileCount.store(loaded, std::memory_order_release);
    }

    void buildBuiltInProfiles()
    {
        trackProfiles.push_back(makeProfile("Modern Pop - Male Vocal", false, -6.0f, -1.5f, -2.5f, 0.5f, 3.2f, 2.8f, -10.0f, -4.0f));
        trackProfiles.push_back(makeProfile("Modern Pop - Female Vocal", false, -7.0f, -2.5f, -2.0f, 0.8f, 3.5f, 3.8f, -10.0f, -3.5f));
        trackProfiles.push_back(makeProfile("Intimate R&B Vocal", false, -5.0f, 0.5f, -1.5f, 0.2f, 2.2f, 3.2f, -9.0f, -3.0f));
        trackProfiles.push_back(makeProfile("Punchy Rap / Trap Lead", false, -6.5f, -1.0f, -3.0f, 1.5f, 3.8f, 2.5f, -11.0f, -5.0f));
        trackProfiles.push_back(makeProfile("Acoustic Guitar - Warm", false, -5.5f, 1.2f, -1.8f, 0.4f, 1.8f, 2.6f, -8.0f, -2.0f));
        trackProfiles.push_back(makeProfile("Snare Drum - Modern Rock", false, -4.5f, 2.2f, -3.2f, 1.0f, 3.0f, 2.0f, -9.0f, -4.5f));
        trackProfiles.push_back(makeProfile("Rock Guitars - Mono Low End", false, -5.0f, 1.0f, -1.5f, 0.0f, 2.5f, 2.0f, -30.0f, -2.5f));

        masterProfiles.push_back(makeProfile("Modern Pop - Streaming Master", true, 2.2f, 1.5f, -1.2f, 0.0f, 1.4f, 1.8f, -12.0f, -3.5f));
        masterProfiles.push_back(makeProfile("Hip-Hop / Trap - Heavy Low", true, 4.2f, 2.4f, -1.8f, -0.4f, 1.2f, 1.6f, -14.0f, -4.0f));
        masterProfiles.push_back(makeProfile("Melodic House / Techno", true, 3.5f, 2.0f, -1.5f, -0.2f, 1.0f, 2.2f, -13.0f, -2.5f));
        masterProfiles.push_back(makeProfile("Indie / Alternative Rock", true, 0.8f, 1.6f, -0.8f, 0.6f, 1.5f, 0.8f, -10.0f, -4.5f));
        masterProfiles.push_back(makeProfile("Acoustic / Singer-Songwriter", true, -0.5f, 1.2f, -0.6f, 0.3f, 1.0f, 1.5f, -9.0f, -3.0f));
    }

    std::vector<ReferenceProfile> trackProfiles;
    std::vector<ReferenceProfile> masterProfiles;
    std::array<ReferenceProfile, maxUserProfiles> userProfiles{};
    std::atomic<int> userProfileCount{ 0 };
    std::array<ReferenceProfile, maxUserProfiles> trackUserProfiles{};
    std::atomic<int> trackUserProfileCount{ 0 };
};
