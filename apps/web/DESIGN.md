# Design

A dense analyst tool, not a landing page. Every pixel must earn its place.

## Principles

1. **Information first.** Chrome exists only to separate signals. No decorative
   panels, no card shadows, no gradients, no rounded chrome. Hairline rules and
   spacing carry structure.
2. **Snap.** A click changes pixel state in the same frame. No CSS transitions
   on interactive state. Hover effects must be honest: if hover doesn't change
   meaning, don't tint it.
3. **Contrast or silence.** Text is `text` (≥21:1) or `dim` (≥12:1). A third
   tier `mute` (≥6:1) is allowed only on rules, ticks, and inactive numbers —
   never for prose.
4. **One accent.** Warm amber `#f0a830` for action and active state. Cool
   `#a8e063` and warm `#ff8a65` only for signed numerical signal in the graph.
   Nothing else gets color.
5. **Typography is the system.** One face, one body size (12.5px), one micro
   (10.5px). Caps + 0.14em letterspacing reserved for system labels — used
   sparingly, not as decoration.
6. **No icons unless they carry information.** Text labels read faster than
   glyphs at this density.
7. **Native widgets if they match the bar; custom if they don't.** OS combobox
   styling clashes with the surface — replace it. OS range slider is fine
   inside a custom track.

## Color

```
--bg:        #000        true black
--bg-1:      #0d0d0d     panel
--bg-2:      #161616     panel-2
--rule:      #2e2e2e     hairline
--rule-on:   #4a4a4a     hairline-strong (selected/hover)
--text:      #ffffff     primary  (21:1)
--dim:       #c8c8c5     secondary (≥12:1)
--mute:      #7a7a78     tertiary, structure only (≥6:1)
--accent:    #ffb547     action/active
--pos:       #b8e57a     signed positive
--neg:       #ff9d80     signed negative
```

No fourth grey. No tints. No gradients.

## Motion

- Interactive state (hover, active, on/off): `transition: none`.
- Animations only for time-based truth: timeline playback, polling spinners.
- Tooltip + dropdown open: instantaneous (no fade).

## Hit targets

- Buttons / clickable text rows: ≥24px tall.
- Native selects replaced when chrome matters.
- Range inputs sit inside custom tracks; we own all visible pixels.

## Timeline

Modeled on a DAW/Blender ruler:

```
┌─ frame ruler ─────────────────────────────────────────┐
│ 0    5    10   15   20   25   30   35   40   45   50  │
├─ marker lane (click to drop) ────────────────────────┤
│   ▾                ▾                       ▾          │
├─ scrub track ─────────────────────────────────────────┤
│ ────────────●──────────────────────────────────────── │
└───────────────────────────────────────────────────────┘
```

- Click anywhere in the ruler or scrub track → seek.
- Click marker lane → drop a marker at that frame.
- Markers are persistent; click a marker → seek; alt-click → delete.
- Observed-data ticks live on the scrub track itself, so coverage is visible
  without a separate lane.

## Density

- Top bar 36px. Overlay bar 28px. Timeline 52px (3 lanes). Pane heads 28px.
- Section labels are caps 10px on a 1px rule, no margins above small.
- KV grids: 88px label column, monospace numbers, no padding cells.

## What we do not have

- No drop shadows.
- No backdrop blur.
- No emoji or icon set.
- No "guide" or "help" surfaces; the chat is the help.
- No pill buttons. Buttons are text. Action buttons are caps text in accent.
- No spinners except inline `…` and the busy text in the top bar.
