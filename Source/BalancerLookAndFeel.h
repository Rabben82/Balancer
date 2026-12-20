#pragma once

#include <JuceHeader.h>

namespace BalancerTheme
{
	// Djup indigo / mörk studio-bakgrund (Altered Sound)
	const juce::Colour bgDark{ 0xFF0E0E17 };
	const juce::Colour bgLight{ 0xFF1A192B };
	const juce::Colour panelRecessed{ 0xFF0B0B13 };
	const juce::Colour panelRaised{ 0xFF1E1D30 };
	const juce::Colour dividerDark{ 0xFF08080E };
	const juce::Colour dividerLight{ 0xFF2D2B45 };

	// Enhetlig Magenta <-> Cyan-palett
	const juce::Colour magentaActive{ 0xFFD946EF };
	const juce::Colour purpleMid{ 0xFF9333EA };
	const juce::Colour cyanActive{ 0xFF38BDF8 };
	const juce::Colour cyanBright{ 0xFF5CE1E6 };

	// Nedtonade knappfärger (~20% mjukare för hög textkontrast & visuell balans)
	const juce::Colour btnMagenta{ 0xFF8B2E9E };
	const juce::Colour btnCyan{ 0xFF237A9E };

	const juce::Colour magentaGlow{ 0x44D946EF };
	const juce::Colour cyanGlow{ 0x4438BDF8 };

	// Metallrattar
	const juce::Colour knobDark{ 0xFF171724 };
	const juce::Colour knobLight{ 0xFF34334C };
	const juce::Colour tickInactive{ 0xFF3B3954 };

	// Text (med lyft sekundär kontrast)
	const juce::Colour textPrimary{ 0xFFF1F5F9 };
	const juce::Colour textSecondary{ 0xFFA3B1C6 };
	const juce::Colour textMuted{ 0xFF7B869E };

	// LED-mätare (Grön -> Gul -> Magenta)
	const juce::Colour meterGreen{ 0xFF22C55E };
	const juce::Colour meterYellow{ 0xFFF59E0B };
	const juce::Colour meterTop{ 0xFFD946EF };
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
		setColour(juce::PopupMenu::highlightedBackgroundColourId, BalancerTheme::purpleMid.withAlpha(0.55f));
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

		// Dynamisk intensitet för stora MATCH-ratten (0.0 vid 0%, 1.0 vid 100%)
		float glowIntensity = isEnabled ? (isLargeKnob ? juce::jlimit(0.05f, 1.0f, sliderPos) : 0.75f) : 0.0f;

		float arcRadius = radius - (isLargeKnob ? 8.0f : 5.0f);
		float knobRadius = radius * (isLargeKnob ? 0.68f : 0.72f);

		// 0. Dynamisk omgivande aura bakom den stora MATCH-ratten
		if (isLargeKnob && isEnabled && glowIntensity > 0.06f)
		{
			float auraR = radius * 1.18f;
			juce::ColourGradient auraGrad(
				BalancerTheme::magentaActive.withAlpha(0.28f * glowIntensity), centre.x - radius * 0.35f, centre.y,
				juce::Colours::transparentBlack, centre.x + auraR, centre.y, true);
			g.setGradientFill(auraGrad);
			g.fillEllipse(centre.x - auraR, centre.y - auraR, auraR * 2.0f, auraR * 2.0f);

			juce::ColourGradient auraGradCyan(
				BalancerTheme::cyanActive.withAlpha(0.24f * glowIntensity), centre.x + radius * 0.35f, centre.y,
				juce::Colours::transparentBlack, centre.x - auraR, centre.y, true);
			g.setGradientFill(auraGradCyan);
			g.fillEllipse(centre.x - auraR, centre.y - auraR, auraR * 2.0f, auraR * 2.0f);
		}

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

			float innerTick = arcRadius + (isLargeKnob ? 5.5f : 3.5f);
			float outerTick = innerTick + (isLargeKnob ? 4.5f : 3.0f);

			juce::Point<float> p1(centre.x + std::sin(tickAngle) * innerTick,
				centre.y - std::cos(tickAngle) * innerTick);
			juce::Point<float> p2(centre.x + std::sin(tickAngle) * outerTick,
				centre.y - std::cos(tickAngle) * outerTick);

			if (isLit && isEnabled)
			{
				juce::Colour tickCol = BalancerTheme::cyanBright.interpolatedWith(BalancerTheme::magentaActive, prop);
				g.setColour(tickCol.withAlpha(isLargeKnob ? (0.45f + 0.55f * glowIntensity) : 0.85f));
			}
			else
			{
				g.setColour(BalancerTheme::tickInactive);
			}

			g.drawLine(juce::Line<float>(p1, p2), 1.4f);
		}

		// 2. Bakgrundsspår för LED-bågen
		juce::Path bgArc;
		bgArc.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f, rotaryStartAngle, rotaryEndAngle, true);
		g.setColour(BalancerTheme::panelRecessed);
		g.strokePath(bgArc, juce::PathStrokeType(isLargeKnob ? 4.8f : 3.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

		// 3. Aktiv LED-båge med Cyan -> Magenta-gradient
		float startArc = isBipolar ? (rotaryStartAngle + 0.5f * (rotaryEndAngle - rotaryStartAngle)) : rotaryStartAngle;
		if (std::abs(angle - startArc) > 0.01f)
		{
			juce::Path valueArc;
			valueArc.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f, startArc, angle, true);

			if (isEnabled)
			{
				float arcAlpha = isLargeKnob ? (0.35f + 0.65f * glowIntensity) : 0.95f;
				juce::ColourGradient glowGrad(
					BalancerTheme::cyanActive.withAlpha(0.38f * arcAlpha), centre.x - arcRadius, centre.y + arcRadius * 0.5f,
					BalancerTheme::magentaActive.withAlpha(0.45f * arcAlpha), centre.x + arcRadius, centre.y - arcRadius * 0.5f, false);
				g.setGradientFill(glowGrad);
				g.strokePath(valueArc, juce::PathStrokeType(isLargeKnob ? 13.0f : 7.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

				juce::ColourGradient lineGrad(
					BalancerTheme::cyanBright.withAlpha(arcAlpha), centre.x - arcRadius, centre.y + arcRadius * 0.5f,
					BalancerTheme::magentaActive.withAlpha(arcAlpha), centre.x + arcRadius, centre.y - arcRadius * 0.5f, false);
				g.setGradientFill(lineGrad);
				g.strokePath(valueArc, juce::PathStrokeType(isLargeKnob ? 4.4f : 2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
			}
			else
			{
				g.setColour(BalancerTheme::textMuted);
				g.strokePath(valueArc, juce::PathStrokeType(isLargeKnob ? 4.0f : 2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
			}
		}

		// 4. Skugga under metallratten
		g.setColour(juce::Colours::black.withAlpha(0.65f));
		g.fillEllipse(centre.x - knobRadius, centre.y - knobRadius + 4.0f, knobRadius * 2.0f, knobRadius * 2.0f);

		// 5. Rattens kropp (Mörk indigo-borstad metall)
		juce::ColourGradient metalGrad(BalancerTheme::knobLight, centre.x - knobRadius * 0.65f, centre.y - knobRadius * 0.65f,
			BalancerTheme::knobDark, centre.x + knobRadius * 0.85f, centre.y + knobRadius * 0.85f, false);
		g.setGradientFill(metalGrad);
		g.fillEllipse(centre.x - knobRadius, centre.y - knobRadius, knobRadius * 2.0f, knobRadius * 2.0f);

		// Konisk ljusreflektion
		{
			juce::Graphics::ScopedSaveState state(g);
			g.addTransform(juce::AffineTransform::rotation(angle, centre.x, centre.y));
			juce::Path sheen;
			sheen.startNewSubPath(centre.x, centre.y);
			sheen.lineTo(centre.x - knobRadius * 0.42f, centre.y - knobRadius * 0.88f);
			sheen.lineTo(centre.x + knobRadius * 0.42f, centre.y - knobRadius * 0.88f);
			sheen.closeSubPath();
			g.setColour(juce::Colours::white.withAlpha(0.05f));
			g.fillPath(sheen);
		}

		// Yttre mörk kant
		g.setColour(BalancerTheme::dividerDark);
		g.drawEllipse(centre.x - knobRadius, centre.y - knobRadius, knobRadius * 2.0f, knobRadius * 2.0f, 1.5f);

		// 6. Lysande inre neon-ring på den stora MATCH-ratten
		if (isLargeKnob)
		{
			float ringR = knobRadius * 0.78f;
			if (isEnabled && glowIntensity > 0.05f)
			{
				juce::ColourGradient innerGlow(
					BalancerTheme::magentaActive.withAlpha(0.35f * glowIntensity), centre.x - ringR, centre.y,
					BalancerTheme::cyanActive.withAlpha(0.35f * glowIntensity), centre.x + ringR, centre.y, false);
				g.setGradientFill(innerGlow);
				g.drawEllipse(centre.x - ringR, centre.y - ringR, ringR * 2.0f, ringR * 2.0f, 5.5f);

				juce::ColourGradient innerRing(
					BalancerTheme::magentaActive.withAlpha(0.25f + 0.75f * glowIntensity), centre.x - ringR, centre.y - ringR * 0.3f,
					BalancerTheme::cyanBright.withAlpha(0.25f + 0.75f * glowIntensity), centre.x + ringR, centre.y + ringR * 0.3f, false);
				g.setGradientFill(innerRing);
				g.drawEllipse(centre.x - ringR, centre.y - ringR, ringR * 2.0f, ringR * 2.0f, 2.2f);
			}
			else
			{
				g.setColour(BalancerTheme::tickInactive.withAlpha(0.45f));
				g.drawEllipse(centre.x - ringR, centre.y - ringR, ringR * 2.0f, ringR * 2.0f, 1.2f);
			}
		}
		else
		{
			g.setColour(juce::Colours::white.withAlpha(0.10f));
			g.drawEllipse(centre.x - knobRadius + 1.2f, centre.y - knobRadius + 1.2f, (knobRadius - 1.2f) * 2.0f, (knobRadius - 1.2f) * 2.0f, 1.0f);
		}

		// 7. Indikatorstreck på ratten
		float indLength = knobRadius * (isLargeKnob ? 0.24f : 0.32f);
		float indStart = knobRadius * (isLargeKnob ? 0.44f : 0.50f);
		juce::Point<float> p1(centre.x + std::sin(angle) * indStart, centre.y - std::cos(angle) * indStart);
		juce::Point<float> p2(centre.x + std::sin(angle) * (indStart + indLength), centre.y - std::cos(angle) * (indStart + indLength));

		if (isEnabled)
		{
			juce::Colour indCol = BalancerTheme::cyanBright.interpolatedWith(BalancerTheme::magentaActive, sliderPos);
			g.setColour(indCol);
		}
		else
		{
			g.setColour(BalancerTheme::textMuted);
		}
		g.drawLine(juce::Line<float>(p1, p2), isLargeKnob ? 3.2f : 2.4f);
	}

	void drawButtonBackground(juce::Graphics& g, juce::Button& button, const juce::Colour&,
		bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
	{
		auto bounds = button.getLocalBounds().toFloat().reduced(1.0f);
		bool isOn = button.getToggleState();
		bool isLearnBtn = button.getProperties().getWithDefault("isLearnButton", false);
		bool isLearning = button.getProperties().getWithDefault("isLearning", false);
		bool isABBtn = button.getProperties().getWithDefault("isABButton", false);
		bool isPill = button.getProperties().getWithDefault("pill", false);
		bool isEnabled = button.isEnabled();

		float cornerRadius = isPill ? bounds.getHeight() * 0.5f : 7.0f;

		// Specialritning för delad A/B-knapp med tydlig aktiv halva
		if (isABBtn)
		{
			bool isStateA = button.getProperties().getWithDefault("isStateA", true);

			g.setColour(BalancerTheme::panelRecessed);
			g.fillRoundedRectangle(bounds, cornerRadius);

			auto activeHalf = isStateA ? bounds.withWidth(bounds.getWidth() * 0.5f)
				: bounds.withTrimmedLeft(bounds.getWidth() * 0.5f);

			juce::Colour c1 = isStateA ? BalancerTheme::btnMagenta : BalancerTheme::btnCyan.darker(0.15f);
			juce::Colour c2 = isStateA ? BalancerTheme::btnCyan.darker(0.15f) : BalancerTheme::btnCyan;
			if (shouldDrawButtonAsHighlighted && isEnabled)
			{
				c1 = c1.brighter(0.12f);
				c2 = c2.brighter(0.12f);
			}

			juce::Graphics::ScopedSaveState clipState(g);
			juce::Path clipPath;
			clipPath.addRoundedRectangle(bounds, cornerRadius);
			g.reduceClipRegion(clipPath);

			juce::ColourGradient halfGrad(c1, activeHalf.getX(), activeHalf.getY(),
				c2, activeHalf.getRight(), activeHalf.getBottom(), false);
			g.setGradientFill(halfGrad);
			g.fillRect(activeHalf);

			// Mjuk glödkant runt hela A/B-knappen
			g.setColour(BalancerTheme::magentaActive.withAlpha(0.35f));
			g.drawRoundedRectangle(bounds, cornerRadius, 1.1f);
			return;
		}

		// Nedtonad, sofistikerad Magenta -> Cyan-gradient för aktiva knappar samt LEARN
		if (isEnabled && (isOn || isLearnBtn || isLearning))
		{
			g.setColour(BalancerTheme::magentaActive.withAlpha(isLearnBtn ? 0.12f : 0.16f));
			g.drawRoundedRectangle(bounds.expanded(1.5f), cornerRadius + 1.5f, 2.5f);

			if (isLearnBtn && !isLearning)
			{
				juce::ColourGradient fillGrad(
					BalancerTheme::btnMagenta.withAlpha(0.28f), bounds.getX(), bounds.getY(),
					BalancerTheme::btnCyan.withAlpha(0.24f), bounds.getRight(), bounds.getBottom(), false);
				if (shouldDrawButtonAsHighlighted)
					fillGrad.multiplyOpacity(1.25f);
				g.setGradientFill(fillGrad);
				g.fillRoundedRectangle(bounds, cornerRadius);

				juce::ColourGradient borderGrad(
					BalancerTheme::magentaActive.withAlpha(0.85f), bounds.getX(), bounds.getY(),
					BalancerTheme::cyanBright.withAlpha(0.85f), bounds.getRight(), bounds.getBottom(), false);
				g.setGradientFill(borderGrad);
				g.drawRoundedRectangle(bounds, cornerRadius, 1.3f);
			}
			else
			{
				juce::Colour c1 = BalancerTheme::btnMagenta;
				juce::Colour c2 = BalancerTheme::btnCyan;

				if (shouldDrawButtonAsDown)
				{
					c1 = c1.darker(0.18f);
					c2 = c2.darker(0.18f);
				}
				else if (shouldDrawButtonAsHighlighted)
				{
					c1 = c1.brighter(0.12f);
					c2 = c2.brighter(0.12f);
				}

				juce::ColourGradient btnGrad(c1, bounds.getX(), bounds.getY(),
					c2, bounds.getRight(), bounds.getBottom(), false);
				g.setGradientFill(btnGrad);
				g.fillRoundedRectangle(bounds, cornerRadius);

				g.setColour(juce::Colours::white.withAlpha(0.28f));
				g.drawRoundedRectangle(bounds, cornerRadius, 1.0f);
			}
		}
		else
		{
			// Inaktiv / Avstängd knapp
			juce::Colour bg = BalancerTheme::panelRaised;
			if (shouldDrawButtonAsDown) bg = bg.darker(0.15f);
			else if (shouldDrawButtonAsHighlighted && isEnabled) bg = bg.brighter(0.08f);

			g.setColour(bg);
			g.fillRoundedRectangle(bounds, cornerRadius);

			g.setColour(BalancerTheme::dividerLight);
			g.drawRoundedRectangle(bounds, cornerRadius, 1.0f);
		}
	}

	void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override
	{
		constexpr int arrowReserve = 30;
		constexpr int leftInset = 7;
		const auto font = getComboBoxFont(box);
		auto bounds = box.getLocalBounds().reduced(1);
		const auto symmetric = bounds.reduced(arrowReserve - 1, 0);
		const int textWidth = juce::roundToInt(std::ceil(
			juce::GlyphArrangement::getStringWidth(font, box.getText()))) + 10;
		if (textWidth <= symmetric.getWidth())
			label.setBounds(symmetric);
		else
		{
			// Long names stay as close to the centre as possible without reaching the arrow.
			const int right = bounds.getRight() - (arrowReserve - 1);
			const int left = juce::jmax(bounds.getX() + leftInset, right - textWidth);
			label.setBounds(left, bounds.getY(), right - left, bounds.getHeight());
		}
		label.setFont(font);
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

		g.setColour(box.isEnabled() ? BalancerTheme::magentaActive.interpolatedWith(BalancerTheme::cyanBright, 0.5f)
			: BalancerTheme::textMuted);
		g.strokePath(path, juce::PathStrokeType(1.6f));
	}
};