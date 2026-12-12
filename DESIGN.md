# Hearth design system (every frontend follows this)

Reference: the Laughtrack landing page running at http://localhost:3000. Source of truth for the look:
`/Users/sahid/Documents/Personal/Hackathons/Ship-or-die/app/src/app/{globals.css,landing.css,page.tsx}` and
`.../src/components/landing/*`. Read them; copy the feel, not the content. Polished, intuitive, simple, calm.

## Tokens
- Paper `#f2ece1` (page), paper-2 `#e8e0d1` (bands/wells), slip `#fffdf6` (cards), coal `#16130f` (text, dark
  sections), coal-2 `#24201a`, soft `#6e6759` (secondary text), chilli `#e2412a` (single accent: live, savings,
  primary action), marigold `#f0b429` (sparingly: warnings/training). Hairlines `rgb(22 19 15 / .13)`.
  On coal sections, hairlines `rgb(242 236 225 / .13)`.
- Fonts (Google Fonts): **Fraunces** (display: weight 330-360, tight tracking -0.03em, optical sizing,
  `font-variation-settings: "SOFT" 50`, italic for emphasis words), **Geist** (UI/body), **Geist Mono** (labels:
  11.5px, uppercase, letter-spacing .14em, soft colour; and all numbers/code).
- Ease: `cubic-bezier(.16,1,.3,1)`. Reveals: fade + 28px rise, staggered 55ms. Respect prefers-reduced-motion.

## Patterns to reuse
- Pill nav: floating, transparent at top, becomes a blurred paper pill with hairline and soft shadow on scroll.
- Kicker: mono label with a pulsing chilli dot (use it for "LIVE").
- Big numbers in Fraunces light (e.g. "$41.20 saved"), unit/caption in mono label below.
- `.hl` highlight: chilli box, paper text, rotated -2deg, for exactly one key word per screen.
- Cards are "paper slips": slip background, 1px hairline, 6px radius, a dashed hairline separating the header strip
  (mono label left, meta right), long soft drop shadow `0 26px 40px -32px rgb(22 19 15 / .55)`.
- Buttons: pill, coal background, label rolls up on hover (`.btn-roll`); line variant for secondary.
- Dark band sections (coal background, paper text) for contrast moments, e.g. the before/after.
- Generous whitespace, max width 1240px, 48px side padding on desktop. No gradients-everywhere, no neon,
  no emoji, no heavy borders, no default chart-library look (draw charts as clean inline SVG in the palette).
- Status colours stay in the palette: live = chilli dot, training = marigold, idle/neutral = soft, not-ours = 35% opacity.
