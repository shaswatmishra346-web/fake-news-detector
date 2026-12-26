# Design System — Verascope Verification Desk

## Visual World

A well-lit daytime newsroom verification desk built from archival paper sheets, crisp hairline rules, carbon-black ink, pressroom cobalt actions, and stamp-ink verdict signals. No dark-mode neon, no glassmorphism orbs, no gradient text.

## Surface Mode

**Operate** (Verification Desk workspace, live engine status, session case log, interactive follow-up assistant) paired with compact **Read** sections (methodology, real API docs, honest limitations).

## Color Palette

| Role | Token | Value | Usage |
|---|---|---|---|
| Canvas ground | `--bg-canvas` | `#F5F3EE` | Warm archival desk surface |
| Primary sheet | `--bg-sheet` | `#FFFFFF` | Intake desk, verdict dossier, code panels |
| Secondary panel | `--bg-panel` | `#ECE8DF` | Rail surfaces, tabs, subtle wells |
| Hairline border | `--border` | `#D8D3C8` | Structural dividers & card outlines |
| Strong border | `--border-strong` | `#B8B1A2` | Active controls & input focus baseline |
| Primary ink | `--ink` | `#161614` | Headings, verdicts, body text |
| Secondary ink | `--ink-secondary` | `#4A4740` | Descriptions, labels, checklist copy |
| Muted ink | `--ink-muted` | `#635E54` | Metadata, counters, timestamps |
| Primary accent | `--accent` | `#1D4B8F` | Primary CTA, active links, focus ring |
| Accent hover | `--accent-hover` | `#163B70` | Button hover state |
| Accent tint | `--accent-tint` | `#EAF0F8` | Active tab / chip wash |
| Verdict REAL | `--real-ink` / `--real-bg` / `--real-border` | `#146644` / `#E8F4EE` / `#9CD0B6` | Real / credible signal |
| Verdict FAKE | `--fake-ink` / `--fake-bg` / `--fake-border` | `#A62626` / `#FBECEC` / `#E5A9A9` | Fake / flagged signal |
| Caution / Note | `--warn-ink` / `--warn-bg` / `--warn-border` | `#7A4900` / `#FDF4E3` / `#E5C484` | Disagreement & offline fallback notices |

## Typography

- **UI, Headings & Body:** `Public Sans` (400, 500, 600, 700, 800) with crisp fixed rem scale and `65–75ch` prose measure.
- **Data, Code & Endpoints:** `JetBrains Mono` (400, 500, 600) strictly for API payloads, curl commands, confidence readouts, and case IDs.
- **Tabular numerals:** Applied to all confidence percentages, word counts, probabilities, and timestamps.

## Layout & Spacing

- Max content width: `1160px`, centered with `20px`–`32px` horizontal padding.
- Sticky compact masthead: `58px` height.
- Primary desk grid (`lg ≥ 980px`): `minmax(0, 1fr) 320px` (dossier left, session case log + verification checklist right); collapses cleanly to a single column below `980px`.
- Consistent 4px/8px spacing scale with more vertical space above headings than below.

## Component Rules

- Full hairline borders + subtle tonal fills (never one-sided accent stripes on rounded boxes).
- Border radius: `6px` small controls, `10px` sheets/panels, `999px` status pills only.
- Transitions: fast `150ms–200ms` ease-out for state feedback; zero decorative page-load animations or idle pulse loops.
- Every interactive control defines default, hover, `:focus-visible`, active, disabled, loading, and error states.
