# Frontend Changes

## Light theme color variant

Added a `[data-theme="light"]` variable block in `frontend/style.css` so a light
palette is available alongside the existing dark theme. No toggle mechanism is
wired up yet — this only defines the palette; something (button, script, or a
future feature) needs to set `data-theme="light"` on the root element to
activate it.

**Palette (`frontend/style.css`):**
- `--background: #ffffff`, `--surface: #f8fafc`, `--surface-hover: #e2e8f0` — light backgrounds with a subtle slate tint for layered surfaces.
- `--text-primary: #0f172a` on white — ~17.5:1 contrast, well above WCAG AA/AAA for normal text.
- `--text-secondary: #475569` on white — ~7.5:1 contrast, passes AA for normal text.
- `--border-color: #cbd5e1` — visible but not harsh against white/`--surface`.
- `--primary-color: #1d4ed8` / `--primary-hover: #1e40af` — darkened from the dark-theme's `#2563eb` since blue-600 text/borders on white don't reliably clear 4.5:1; blue-700/800 do.
- `--user-message: #1d4ed8` matches the adjusted primary so user chat bubbles stay legible (white text on blue-700, ~6:1 contrast).
- `--shadow` and `--focus-ring` adjusted for a light background (darker/softer shadow, slightly more opaque focus ring so it stays visible on white).
- `--welcome-bg` / `--welcome-border` given light equivalents (currently unused by any rule, kept for parity with the dark theme's variable set).

**Hardcoded-color overrides added:**
Several rules used fixed hex/rgba values tuned for the dark background instead
of the CSS variables, so they needed explicit `[data-theme="light"]` overrides
to stay accessible:
- `.source-tag` / `a.source-tag:hover` — light-theme text was `#93c5fd`/`#bfdbfe` (light blue), which fails contrast on a white background. Overridden to `#1d4ed8`/`#1e40af`.
- `.error-message` — text was `#f87171` (red-400), too light on white. Overridden to `#b91c1c` (red-700).
- `.success-message` — text was `#4ade80` (green-400), too light on white. Overridden to `#15803d` (green-700).

## Not yet done

The toggle button (icon-based, top-right, keyboard-navigable) that switches
`data-theme` was proposed but not implemented in this session — those edits
were rejected before landing. This file currently only covers the color
variant; the switch mechanism (HTML button + JS) is a separate follow-up.
