# DESIGN.md — MED-04 Bidirectional ISL Telehealth

> Portable visual and interaction specification. Read this file before creating or modifying any UI component, page, or stylesheet.

**Design School / Reference Base:** Option 04 — Tactile Clinical Bento (`SW-281` adapted light theme)  
**Contract Reference:** `./design-contract.md`  
**Last Updated:** 2026-12-19

---

## Visual Direction & Atmosphere

- **Core intent:** A bright, calm, 2D clinical telehealth workspace where Deaf ISL patients feel safe within 3 seconds and doctors scan live transcripts and safety confirmations effortlessly mid-consultation.
- **Primary mode:** Light-first (`#F5F8FA` ground, `#FFFFFF` elevated bento cards), with a dedicated high-contrast `#0B1220` caption panel for `>= 7:1` WCAG AAA live speech readability.
- **Surface philosophy:** Flat and softly elevated 2D cards separated by crisp `1px` hairline borders (`#CBD5E1`) and tonal surface steps (`#EAF1F5`). Zero glassmorphism blur, zero heavy gradients, zero 3D/WebGL.
- **Density target:** Balanced clinical product (generous `8pt` grid breathing room, clear focal hierarchy).
- **Hard bans:** No dark-mode-first surfaces on main workspace, no purple/cyan gradients, no neon glows, no emoji UI icons, no internal jargon (`MED5`, `landmarks`, `inference`, `GRU`) in user-facing copy.

## Color Tokens & Surface Elevation

| Token | Role | Light hex | Contrast / usage notes |
| :--- | :--- | :--- | :--- |
| `--ground` | Page canvas (60% area) | `#F5F8FA` | Bright low-glare clinical background |
| `--surface-1` | Default bento card (30% area) | `#FFFFFF` | Primary card surface |
| `--surface-2` | Inset well / hover / secondary bar | `#EAF1F5` | Interactive subtle container |
| `--surface-3` | Popover / modal / telemetry drawer | `#FFFFFF` | Elevated dialog with dual-layer light shadow |
| `--border-subtle` | Card & row hairlines | `#CBD5E1` | `1px` crisp divider |
| `--border-strong` | Input outlines, active controls | `#64748B` | `>= 3:1` WCAG UI component contrast |
| `--ink-primary` | Headings, primary body, active icons | `#0F172A` | `17.7:1` on `#FFFFFF` |
| `--ink-secondary` | Descriptions, subheadings | `#334155` | `10.0:1` on `#FFFFFF` |
| `--ink-tertiary` | Timestamps, muted labels | `#475569` | `7.1:1` on `#FFFFFF` |
| `--accent-primary` | Primary CTA fill, active focus ring | `#005770` | White text `#FFFFFF` = `7.6:1` (AAA) |
| `--accent-secondary` | Connected / confirmed accent | `#006B64` | White text `#FFFFFF` = `6.1:1` (AA+) |
| `--status-success` | Connected / confirmed | `#166534` on `#DCFCE7` | Paired with check icon + label |
| `--status-warning` | Needs confirmation / uncertain NMM | `#92400E` on `#FEF3C7` | Paired with alert icon + label |
| `--status-danger` | Error / End call | `#B91C1C` on `#FEF2F2` | White on `#B91C1C` = `6.4:1` |
| `--caption-bg` | Patient live caption panel | `#0B1220` | `#FFFFFF` (`18.6:1`) final, `#FDE047` (`13.4:1`) interim |

## Typography Scale & Pairing

- **Display font:** `Space Grotesk` — weights `600, 700`, tracking `-0.02em`, `text-wrap: balance`
- **UI Sans font:** `Inter` — weights `400, 500, 600, 700`, `text-wrap: pretty`, base `16px`
- **Tabular Mono font:** `JetBrains Mono` — weights `400, 500, 600`, `font-variant-numeric: tabular-nums`

| Role | Size | Weight | Line height | Usage |
| :--- | :--- | :--- | :--- | :--- |
| Display / Page Title | `24px–30px` | `700` | `1.2` | Route header titles |
| Section / Card Heading | `18px–20px` | `600` | `1.3` | Bento card titles |
| Body | `16px` | `400` | `1.55` | Guidance, transcripts, notices (`max-inline-size: 65ch`) |
| UI Label / Button | `14px–16px` | `600` | `1.4` | Buttons, chips, form labels |
| Metadata / Mono | `12px` | `500` | `1.35` | Timestamps, room IDs, latency |
| Patient Live Captions | `24px / 30px / 36px` | `700` | `1.35` | User-resizable WCAG AAA caption output |

## Spacing & Layout Grid

- **Allowed spacing scale (px):** `4, 8, 12, 16, 24, 32, 48, 64`
- **Desktop grid (`>= 1024px`):** `12 columns`, max container `1320px`, gutter `24px`, outer padding `24px`.
- **Tablet (`768px–1023px`):** Single/2-column responsive bento stack, gutter `16px`.
- **Mobile (`< 768px`):** Single column, `16px` padding, `100dvh` safe layout.
- **Touch targets:** All standalone buttons, toggles, and form controls `>= 44×44px` (`48px` for Start/End call).

## Component Patterns

- **Buttons:** `44px` (`md`) and `48px` (`lg`), radius `10px`, primary (`--accent-primary`), secondary (`--surface-1` + `1px solid --border-strong`), danger (`--status-danger`), `:active { transform: scale(0.98) }`, `3px` `:focus-visible` ring.
- **Bento Cards:** `24px` padding (`16px` compact), `1px solid --border-subtle`, `16px` outer radius (`R_outer = R_inner + padding` -> `8px–10px` inner controls).
- **Status Chips & Badges:** Pill radius `9999px`, always icon + text label (never color alone).
- **Inputs:** `44px` height, `>= 16px` font-size, visible `<label>`, inline error with `aria-describedby`.

## Copy Voice

- **Tone:** Calm, literal, empathetic, zero technical jargon.
- **Privacy line:** `"Video goes directly between you and your doctor"`
- **Reassurance line:** `"Your signing is being understood"`

## Learned Taste Rules

- **[2026-12-19] Patient Camera & Face Tracking:** Keep `DEFAULT_INCLUDE_FACE = false` in `PatientCamera.tsx` (no face landmark points, no facial reaction tracking, no avatar facial expressions) while keeping the UI clean and ready if face calibration is ever enabled. *Why:* User explicitly requested hands + upper-body tracking only without facial landmark/reaction clutter.
