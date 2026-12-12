#pragma once

#include <JuceHeader.h>

namespace BalancerTheme
{
    const juce::Colour bgDark        { 0xFF1B2024 };
    const juce::Colour bgLight       { 0xFF272E34 };
    const juce::Colour panelRecessed { 0xFF15191C };
    const juce::Colour panelRaised   { 0xFF2C343B };
    const juce::Colour dividerDark   { 0xFF111417 };
    const juce::Colour dividerLight  { 0xFF363F47 };

    const juce::Colour cyanActive    { 0xFF5CE1E6 };
    const juce::Colour cyanGlow      { 0x335CE1E6 };
    const juce::Colour cyanPillBg    { 0xFF26464F };

    const juce::Colour knobDark      { 0xFF23282D };
    const juce::Colour knobLight     { 0xFF464F57 };
    const juce::Colour tickInactive  { 0xFF4A545E };

    const juce::Colour textPrimary   { 0xFFE6ECEF };
    const juce::Colour textSecondary { 0xFF9BA6B0 };
    const juce::Colour textMuted     { 0xFF636E78 };

    const juce::Colour meterGreen    { 0xFF2ECC71 };
    const juce::Colour meterYellow   { 0xFFF59E0B };
}

class BalancerLookAndFeel : public juce::LookAndFeel_V4
{
public:
    BalancerLookAndFeel()
    {
        setColour(juce::ComboBox::backgroundColourId, BalancerTheme::panelRecessed);
        setColour(juce::ComboBox::textColourId, BalancerTheme::textPrimary);
        setColour(juce::ComboBox::outlineColourId, BalancerTheme::dividerLight);
        setColour(juce::ComboBox::arrowColourId, BalancerTheme::textSecondary);

        setColour(juce::PopupMenu::backgroundColourId, BalancerTheme::bgDark);
        setColour(juce::PopupMenu::textColourId, BalancerTheme::textPrimary);
        setColour(juce::PopupMenu::highlightedBackgroundColourId, BalancerTheme::cyanPillBg);
        setColour(juce::PopupMenu::highlightedTextColourId, BalancerTheme::textPrimary);
    }

    void drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                          float sliderPos, float rotaryStartAngle, float rotaryEndAngle,
                          juce::Slider& slider) override
    {
        auto bounds = juce::Rectangle<float>((float)x, (float)y, (float)width, (float)height).reduced(6.0f);
        auto radius = juce::jmin(bounds.getWidth(), bounds.getHeight()) * 0.5f;
        auto centre = bounds.getCentre();
        auto angle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

        bool isLargeKnob = radius > 55.0f;
        bool isBipolar = slider.getProperties().getWithDefault("bipolar", false);
        bool isEnabled = slider.isEnabled();

        float arcRadius = radius - (isLargeKnob ? 7.0f : 5.0f);
        float knobRadius = radius * (isLargeKnob ? 0.72f : 0.73f);

        juce::Colour activeCol = isEnabled ? BalancerTheme::cyanActive : BalancerTheme::textMuted;
        juce::Colour glowCol = isEnabled ? BalancerTheme::cyanGlow : juce::Colours::transparentBlack;

        // 1. Gradering (Ticks)
        int numTicks = isLargeKnob ? 21 : 13;
        for (int i = 0; i < numTicks; ++i)
        {
            float prop = (float)i / (float)(numTicks - 1);
            float tickAngle = rotaryStartAngle + prop * (rotaryEndAngle - rotaryStartAngle);

            bool isLit = false;
            if (isBipolar)
                isLit = (sliderPos >= 0.5f) ? (prop >= 0.5f && prop <= sliderPos) : (prop <= 0.5f && prop >= sliderPos);
            else
                isLit = prop <= sliderPos + 0.001f;

            float innerTick = arcRadius + (isLargeKnob ? 5.0f : 3.5f);
            float outerTick = innerTick + (isLargeKnob ? 4.5f : 3.0f);

            juce::Point<float> p1(centre.x + std::sin(tickAngle) * innerTick,
                                  centre.y - std::cos(tickAngle) * innerTick);
            juce::Point<float> p2(centre.x + std::sin(tickAngle) * outerTick,
                                  centre.y - std::cos(tickAngle) * outerTick);

            g.setColour(isLit ? activeCol.withAlpha(0.8f) : BalancerTheme::tickInactive);
            g.drawLine(juce::Line<float>(p1, p2), 1.3f);
        }

        // 2. Bakgrundsspår för LED-bågen
        juce::Path bgArc;
        bgArc.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f, rotaryStartAngle, rotaryEndAngle, true);
        g.setColour(BalancerTheme::panelRecessed);
        g.strokePath(bgArc, juce::PathStrokeType(isLargeKnob ? 4.5f : 3.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        // 3. Aktiv LED-båge
        float startArc = isBipolar ? (rotaryStartAngle + 0.5f * (rotaryEndAngle - rotaryStartAngle)) : rotaryStartAngle;
        if (std::abs(angle - startArc) > 0.01f)
        {
            juce::Path valueArc;
            valueArc.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f, startArc, angle, true);

            g.setColour(glowCol);
            g.strokePath(valueArc, juce::PathStrokeType(isLargeKnob ? 11.0f : 7.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

            g.setColour(activeCol);
            g.strokePath(valueArc, juce::PathStrokeType(isLargeKnob ? 4.0f : 2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

        // 4. Skugga under metallratten
        g.setColour(juce::Colours::black.withAlpha(0.55f));
        g.fillEllipse(centre.x - knobRadius, centre.y - knobRadius + 4.0f, knobRadius * 2.0f, knobRadius * 2.0f);

        // 5. Rattens kropp (Borstad metall)
        juce::ColourGradient metalGrad(BalancerTheme::knobLight, centre.x - knobRadius * 0.6f, centre.y - knobRadius * 0.6f,
                                       BalancerTheme::knobDark, centre.x + knobRadius * 0.8f, centre.y + knobRadius * 0.8f, false);
        g.setGradientFill(metalGrad);
        g.fillEllipse(centre.x - knobRadius, centre.y - knobRadius, knobRadius * 2.0f, knobRadius * 2.0f);

        // Roterande ljusreflektion (konisk känsla)
        {
            juce::Graphics::ScopedSaveState state(g);
            g.addTransform(juce::AffineTransform::rotation(angle, centre.x, centre.y));
            juce::Path sheen;
			sheen.startNewSubPath(centre.x, centre.y);
            sheen.lineTo(centre.x - knobRadius * 0.42f, centre.y - knobRadius * 0.88f);
            sheen.lineTo(centre.x + knobRadius * 0.42f, centre.y - knobRadius * 0.88f);
            sheen.closeSubPath();
            g.setColour(juce::Colours::white.withAlpha(0.06f));
            g.fillPath(sheen);
        }

        // Fasad kant
        g.setColour(BalancerTheme::dividerDark);
        g.drawEllipse(centre.x - knobRadius, centre.y - knobRadius, knobRadius * 2.0f, knobRadius * 2.0f, 1.5f);
        g.setColour(juce::Colours::white.withAlpha(0.11f));
        g.drawEllipse(centre.x - knobRadius + 1.2f, centre.y - knobRadius + 1.2f, (knobRadius - 1.2f) * 2.0f, (knobRadius - 1.2f) * 2.0f, 1.0f);

        // 6. Indikatorstreck på ratten
        float indLength = knobRadius * (isLargeKnob ? 0.28f : 0.32f);
        float indStart  = knobRadius * 0.50f;
        juce::Point<float> p1(centre.x + std::sin(angle) * indStart, centre.y - std::cos(angle) * indStart);
        juce::Point<float> p2(centre.x + std::sin(angle) * (indStart + indLength), centre.y - std::cos(angle) * (indStart + indLength));

        g.setColour(activeCol);
        g.drawLine(juce::Line<float>(p1, p2), isLargeKnob ? 3.2f : 2.4f);
    }

    void drawButtonBackground(juce::Graphics& g, juce::Button& button, const juce::Colour&,
                              bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto bounds = button.getLocalBounds().toFloat().reduced(1.0f);
        bool isOn = button.getToggleState();
        bool isLearnBtn = button.getProperties().getWithDefault("isLearnButton", false);
        bool isLearning = button.getProperties().getWithDefault("isLearning", false);

        float cornerRadius = button.getProperties().getWithDefault("pill", false) ? bounds.getHeight() * 0.5f : 6.0f;

        juce::Colour bg = isOn ? BalancerTheme::cyanPillBg : BalancerTheme::panelRaised;
        if (isLearning)
            bg = BalancerTheme::cyanPillBg.brighter(0.15f);

        if (shouldDrawButtonAsDown) bg = bg.darker(0.15f);
        else if (shouldDrawButtonAsHighlighted) bg = bg.brighter(0.08f);

        if (isLearnBtn || isOn || isLearning)
        {
            g.setColour(BalancerTheme::cyanGlow);
            g.drawRoundedRectangle(bounds.expanded(1.5f), cornerRadius + 1.0f, 3.0f);
        }

        g.setColour(bg);
        g.fillRoundedRectangle(bounds, cornerRadius);

        juce::Colour borderCol = (isOn || isLearnBtn || isLearning) ? BalancerTheme::cyanActive.withAlpha(0.85f) : BalancerTheme::dividerLight;
        g.setColour(borderCol);
        g.drawRoundedRectangle(bounds, cornerRadius, (isOn || isLearnBtn) ? 1.3f : 1.0f);
    }

    void drawComboBox(juce::Graphics& g, int width, int height, bool,
                      int, int, int, int, juce::ComboBox& box) override
    {
        auto bounds = juce::Rectangle<float>(0.0f, 0.0f, (float)width, (float)height).reduced(0.5f);
        g.setColour(BalancerTheme::panelRecessed);
        g.fillRoundedRectangle(bounds, 6.0f);

        g.setColour(BalancerTheme::dividerLight);
        g.drawRoundedRectangle(bounds, 6.0f, 1.0f);

        // Pil till höger
        auto arrowZone = juce::Rectangle<float>((float)width - 28.0f, 0.0f, 20.0f, (float)height);
        juce::Path path;
        path.startNewSubPath(arrowZone.getCentreX() - 4.0f, arrowZone.getCentreY() - 2.0f);
        path.lineTo(arrowZone.getCentreX(), arrowZone.getCentreY() + 3.0f);
        path.lineTo(arrowZone.getCentreX() + 4.0f, arrowZone.getCentreY() - 2.0f);

        g.setColour(box.isEnabled() ? BalancerTheme::textSecondary : BalancerTheme::textMuted);
        g.strokePath(path, juce::PathStrokeType(1.6f));
    }
};