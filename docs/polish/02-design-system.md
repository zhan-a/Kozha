# Design system

The December 2026 redesign. This file is the rulebook for every page of the
site, the authoring tool and the browser extension. The values live in two
files:

| File | Purpose |
|---|---|
| `public/styles/tokens.css` | Every `--kozha-*` custom property, and the `@font-face` rules for the self-hosted fonts. |
| `public/styles/components.css` | Base element rules and the shared `.kz-*` classes, all at zero specificity. |

Older notes in this folder (`01-design-tokens.md`, `01-component-inventory.md`,
`01-voice-inventory.md`) describe the previous warm paper and terracotta
design. They are history. Where they disagree with this file, this file wins.

## 1. Direction

Kozha is a research tool. It turns text into sign language through a formal
notation (HamNoSys, then SiGML) and plays the result on an avatar. The site
should look like the instrument it is: white page, black text, thin rules,
one typeface, one accent colour, and the avatar as the only thing that moves.

The reader is a Deaf signer, a teacher, a linguist or a contributor. They
came to translate something, to check a sign or to add one. Nothing on a
page should compete with that.

Three rules decide most questions:

1. If an element carries no information and does nothing when pressed, remove it.
2. Colour means something. Teal is "you can press this" or "this is selected". Yellow is "this sign is playing now". Green, red and amber are states, and each comes with a word.
3. A hovered thing changes colour. It does not move, grow or cast a shadow.

## 2. Colour

| Token | Value | Use | Contrast |
|---|---|---|---|
| `--kozha-color-paper` | `#ffffff` | The page. | |
| `--kozha-color-paper-2` | `#f4f6f8` | Panels, table stripes, hover fill, footer. | |
| `--kozha-color-paper-3` | `#e8ecf0` | Pressed fill, progress track, disabled fill. | |
| `--kozha-color-surface-avatar` | `#e6e9ed` | Backdrop of every avatar stage. | |
| `--kozha-color-ink` | `#101820` | Headings and body text. | 17.9 on paper |
| `--kozha-color-ink-2` | `#36414d` | Secondary text. | 10.4 on paper |
| `--kozha-color-ink-3` | `#5a6572` | Captions, help text, placeholders. | 5.9 on paper, 5.5 on paper-2, 5.0 on paper-3, 4.9 on the avatar surface |
| `--kozha-color-accent` | `#0a6a72` | Links, the primary button, the selected state. | 6.3 on paper, 5.8 on paper-2, 5.5 on accent-light. White on it: 6.3 |
| `--kozha-color-accent-hover` | `#07525a` | Hover and pressed state of accent things. | White on it: 8.9 |
| `--kozha-color-accent-light` | `#e2f1f2` | Fill behind a selected row or an informational note. | |
| `--kozha-color-highlight` | `#ffe27a` | Background of the word or sign that is playing now. | Ink on it: 14.0 |
| `--kozha-color-success` / `-light` | `#1c6e3d` / `#e1f2e6` | Success text and its fill. | 6.3 on paper, 5.4 on its fill |
| `--kozha-color-danger` / `-hover` / `-light` | `#b3261e` / `#8f1d17` / `#fbeceb` | Errors, destructive buttons, recording. | 6.5 on paper, 5.7 on its fill. White on danger: 6.5 |
| `--kozha-color-warning` / `-light` | `#855600` / `#fdf1d7` | Warnings. | 6.3 on paper, 5.6 on its fill |
| `--kozha-color-border` | `rgba(16,24,32,0.14)` | Hairline between regions and around panels. | |
| `--kozha-color-border-strong` | `#7d8894` | Edge of a form control or a secondary button. | 3.6 on paper |
| `--kozha-color-focus` | `#101820` | Keyboard focus outline. | |
| `--kozha-color-scrim` | `rgba(16,24,32,0.5)` | The dimmed page behind an open dialog. | |

Teal is the accent because turquoise is the colour of sign language on the
Deaf flag that the World Federation of the Deaf adopted in 2023. Yellow is
the flag's third colour.

The extension draws over other people's pages (a video on YouTube), so it
keeps a dark panel. Its values cannot come from `tokens.css` and are written
as literals:

| Role | Value |
|---|---|
| Panel background | `#0f1720` |
| Raised surface (header, inputs) | `#18222d` |
| Hover fill | `#223040` |
| Border | `rgba(255,255,255,0.14)` |
| Text | `#e7ecf1` |
| Secondary text | `#9aa7b4` |
| Accent (links, primary button fill with `#0f1720` text) | `#5cc9cd` |
| Playing-now highlight | `#ffe27a` with `#101820` text |
| Error text | `#ff8a80` |
| Success text | `#6fd39a` |
| Edge of a form control at rest | `#9aa7b4` (6.6 on `#18222d`, 7.4 on `#0f1720`). On hover: `#e7ecf1` |
| Hover fill of the filled button | `#e7ecf1` |
| Keyboard focus | 2px `#e7ecf1` outline, 2px offset. Inputs and selects: 2px inset `#5cc9cd` outline |
| Avatar backdrop | `#e6e9ed` (the site's avatar surface) |
| Panel shadow (it floats over a page) | `0 6px 20px rgba(0,0,0,0.35)` |

### Old to new

When a file still carries a literal from the previous palette, replace it
with the token. Never keep the old value.

| Old literal | New |
|---|---|
| `#1a1612`, `#1a1a1a`, `#0f0f0f`, `#111` as text | `--kozha-color-ink` |
| `#3d3630` | `--kozha-color-ink-2` |
| `#5e5c57`, `#685d54`, `#555`, `#717171`, `#999` as text | `--kozha-color-ink-3` |
| `#f5f1eb`, `#fafafa` | `--kozha-color-paper` |
| `#ede8e0` | `--kozha-color-paper-2` |
| `#e4ddd3` | `--kozha-color-paper-3` |
| `#e9e6df` | `--kozha-color-surface-avatar` |
| `#b3441b`, `#c96a2e`, `#e8843e` | `--kozha-color-accent` (hover states: `--kozha-color-accent-hover`) |
| `#faeee0`, `#f5e4d6` | `--kozha-color-accent-light` |
| `rgba(201,106,46,a)`, `rgba(232,132,62,a)` | as a border: `--kozha-color-border-accent`. As a fill: `--kozha-color-accent-light`. As a glow or shadow: delete the declaration. |
| `rgba(26,22,18,a)` | as a border: `--kozha-color-border`. As a shadow: delete the declaration. |
| `rgba(245,241,235,a)` | text on a dark surface: `--kozha-color-paper-muted`. A translucent page background: `--kozha-color-paper`. |
| `#2d6a4f`, `#2d7a46` / `#d4edda` | `--kozha-color-success` / `--kozha-color-success-light` |
| `#c0392b`, `#e74c3c`, `#a02b1f` / `#fdf0ee`, `#f7d8d3` | `--kozha-color-danger` (hover: `-danger-hover`) / `--kozha-color-danger-light` |
| `#b07a14`, `#9a6b00` / `#faecc7` | `--kozha-color-warning` / `--kozha-color-warning-light` |
| `white`, `#fff` as a surface | `--kozha-color-paper`. As text on accent or danger: `--kozha-color-on-accent`. |

Page-level aliases (`--ink`, `--paper`, `--accent`, `--accent-2`, `--border`,
`--radius` and so on) may stay as names, but each must be defined as the
matching `--kozha-*` token, not as a literal.

## 3. Type

One family. IBM Plex Sans for all text, IBM Plex Mono for code. Both are
served from `/fonts/` by the `@font-face` rules at the top of `tokens.css`.
A page gets them by linking `tokens.css`. No page loads a font from Google
or any other third party, and no page has a `preconnect` to a font host.

- `--kozha-font-sans` for everything a person reads.
- `--kozha-font-mono` for SiGML, HamNoSys tag names, ids, file names and keyboard keys. It is not a label font. A caption, a count, a status or a field label is sans.
- HamNoSys glyphs keep their own font (`HamNoSysUnicode`, declared in `contribute.css`).
- There is no serif, and no token for one.

| Role | Size token | Weight | Notes |
|---|---|---|---|
| Page title (h1) | `--kozha-text-hero-h1` | 600 | line-height 1.15, tracking -0.01em |
| Section heading (h2) | `--kozha-text-section-title` | 600 | line-height 1.25 |
| Sub-heading (h3), wordmark | `--kozha-text-step-title` (18px) | 600 | |
| Panel or item title | `--kozha-text-card-title` (16px) | 600 | |
| Lead paragraph | `--kozha-text-hero-sub` (17px) | 400 | ink-2, at most 68 characters wide |
| Reading copy | `--kozha-text-body-lg` (15px) | 400 | line-height 1.6 |
| UI copy, controls | `--kozha-text-body` (14px) | 400 or 500 | |
| Caption, help text | `--kozha-text-caption-lg` (13px) | 400 | ink-3 |
| Field label, badge | `--kozha-text-caption` (12px) | 500 | |

Rules:

- Weights are 400, 500 and 600. Nothing lighter than 400. No 700 or above.
- Sentence case everywhere: headings, buttons, labels, table headers, navigation.
- No `text-transform: uppercase` and no tracked-out letters. The single exception is a sign gloss (THANK-YOU, ELECTRON), which sign linguistics writes in capitals. Glosses are capitals in the content itself, not by CSS, and may take `letter-spacing: var(--kozha-tracking-gloss)`.
- No italic for emphasis or decoration. Italic is for a title of a work or a term being defined, in running text.
- No single word of a heading in another colour, weight or style.
- Text is left aligned. Centred text is allowed for a short empty state inside a panel and for the 404 page.
- Paragraphs are at most `--kozha-measure` (68ch) wide.
- Numbers in tables and counters use `font-variant-numeric: tabular-nums`.
- The smallest text is 11px (`--kozha-text-micro`), and only for a legend inside a diagram.

## 4. Shape, depth and motion

| Thing | Rule |
|---|---|
| Radius | `--kozha-radius-tag` 3px for badges and chips. `--kozha-radius-sm` 4px for buttons, inputs, selects. `--kozha-radius` 6px for panels. `--kozha-radius-lg` 8px for the avatar stage and dialogs. `--kozha-radius-circle` for dots and the spinner. Nothing is pill shaped: no `999px`. |
| Border | 1px `--kozha-color-border` around panels and between regions. Form controls use `--kozha-color-border-strong`. |
| Shadow | None on anything that rests on the page, hovered or not. `--kozha-shadow-overlay` only for a layer that floats above the page: a menu, a dialog, a toast, the extension panel. No inset highlights, no glows. |
| Gradient | None. Every fill is one flat colour. This includes background washes, grids drawn with gradients, masks that fade an edge, and gradient text. |
| Blur | None. No `backdrop-filter`. The header is solid white with a rule under it. |
| Hover | A change of text colour, fill or border colour in 150ms. No `transform`, no `translateY`, no scale, no shadow. |
| Focus | Global rule in `components.css`: 2px `--kozha-color-focus` outline, 2px offset. Text inputs: 2px inset accent outline. Never remove an outline without giving an equal replacement. |
| Motion | Only in answer to an action or to show real progress: a spinner while something loads, a progress bar, a menu opening, the avatar. No entrance animation on load or scroll (`fade-up`, staggered delays), no pulsing dot, no shimmer, no looping decoration. |
| Reduced motion | Handled globally in `components.css`. Page rules that already set `animation: none` under `prefers-reduced-motion` stay as they are. |

## 5. Layout

- The page is a single column up to `--kozha-layout-page-max` (1100px), left aligned. Tools (the translator, the contribute flow, the authoring tool) keep their working layouts.
- Sections are separated by white space and, where it helps, one hairline. No alternating coloured bands, no dark sections on the site.
- Do not wrap every group of text in a box. A list of items is a list: a title and a paragraph each, separated by a hairline. A box (`.kz-card`) is for a thing that is one object: a form, the avatar stage, a result.
- A sequence that really is a sequence (the three translation steps, the contribute steps) is an ordered list with plain numerals: 1, 2, 3. No zero-padded `01`, no oversized numerals.
- Data goes in a table (`.kz-table`): a 2px ink rule above the header, a 1px ink rule below it and at the foot, hairlines between rows, no vertical lines, numbers right aligned.
- State labels use `.kz-tag` or the review badges: a small rectangle with a word in it.
- A note or warning is a panel with a `--kozha-color-paper-2` fill (or the light fill of its state) and a 1px border. It starts with a word that says what it is ("Note", "Warning"). No thick coloured bar on one side.
- Touch targets are at least 44px high on mobile.

## 6. What was removed, and stays removed

These are the marks of a generated page. None of them may come back.

- The cream background, the terracotta accent, the serif display face, DM Sans.
- A small label above a heading (an "eyebrow"), in capitals or not. If it says something the heading does not, fold it into the heading or the first sentence. Otherwise delete it.
- Pills: rounded-full chips, badges and buttons.
- Emoji and pictographs in the interface: ✏️ 🎙 🎬 ✋ ★ ✦ ● ▶ ✓ × → and the like. Use a word: a close button says "Close", a review badge says "Reviewed". Two marks stay because they are notation, not decoration: the multiplication sign in a playback speed (0.5×, 2×), and the check that marks a finished step in the contribute step strip, which carries the text alternative "done". Where a control has no room for a word (a player's play and pause), use a simple inline SVG drawn with `stroke="currentColor"` at 1.5px, `fill="none"`, `aria-hidden="true"`, and give the button an `aria-label`.
- An arrow glued to a link or button label: "Open full app →", "Add a sign →". The label is the words alone.
- Meta strings joined with middle dots (`A · B · C`). Use commas or separate elements.
- Big number, small label "stat" rows used as decoration. A fact is a sentence or a table cell.
- Identical cards in a grid with a hover lift.
- Decorative backgrounds: radial washes, grid patterns, noise, glows.
- Glass: translucent bars with a blur.
- Entrance animations and pulsing dots.
- Two-tone wordmark. The wordmark is the word "Kozha" in ink.

## 7. Words

The interface speaks plainly and states facts. It does not sell.

- Say what the thing is or does. "Translate text into sign language." Not "Bridge the gap between worlds."
- One idea per sentence. Short sentences. Active voice. Address the reader as "you" when telling them what to do.
- No em dash and no en dash in interface text, typed or as an entity (`&mdash;`, `&ndash;`). Use a full stop, a comma, a colon or parentheses. Ranges are written with "to" (5 to 10 minutes, © 2025 to 2026). A page range in a citation takes a hyphen (263-277). A hyphen inside a compound word or a gloss (THANK-YOU, open-source) is fine.
- A value that is missing in a table is written "n/a", with a legend. A dash is not used as a placeholder.
- A page title reads "Page name | Kozha".
- No slogans, no one-line closers that repeat the point ("Every signal helps.", "This is how the project grows."), no rows of fragments ("No accounts. No installs. No cost.").
- No "not X but Y" contrasts and no lists of three made for rhythm. Keep three items only when there are three things.
- No sales words: seamless, powerful, effortless, unlock, empower, journey, vibrant, robust, cutting-edge, magic, simply, just.
- No exclamation marks.
- Headings name what the section holds: "How it works", "What gets reviewed". Not a clever phrase.
- A button says what happens: "Translate", "Record", "Submit for review". The same action keeps the same name everywhere.
- An error says what happened and what to do next. It does not apologise and it is not vague.
- Terms stay exact: Deaf (capital D) for the community and its members, "sign language", "Deaf native signer", gloss, HamNoSys, SiGML. Sign language names and abbreviations (BSL, ASL, DGS and so on) are never changed.
- Do not change a fact while rewording. No number, date, name, license, credit, privacy statement or governance rule may be added, dropped or altered. If a sentence makes a claim that cannot be checked from the repository, keep its meaning and only simplify its wording. When in doubt, leave the sentence alone.
- Text with a `data-i18n` attribute is replaced at run time from `public/strings.en.json`. Change both places together, and only inside the namespace of the page being edited.

## 8. How to build with it

A new surface links the two stylesheets and nothing else for type:

```html
<link rel="stylesheet" href="/styles/tokens.css">
<link rel="stylesheet" href="/styles/components.css">
<link rel="preload" href="/fonts/ibm-plex-sans-latin-wght-normal.woff2" as="font" type="font/woff2" crossorigin>
<meta name="theme-color" content="#ffffff">
```

- Pages that show the avatar also load the vendored `/cwa/cwasa.css`. That file styles the whole document: a grey page, 95% text, blue `h3` and `h4`, a blue backdrop and a black frame around the avatar. It cannot be edited. The "Vendor guard" block at the top of `components.css` undoes the heading colour, the page colour and the avatar backdrop for every page. It also makes `<body>` the scrolling element on those pages, which is why scripts there must not assume `window.scrollY`.
- The server answers every stylesheet and script with `Cache-Control: no-cache` (the middleware in `server/server.py`), so a browser checks for a new copy on each load and gets a cheap 304 when nothing changed. Before 7 December 2026 it did not, and browsers kept stylesheets for weeks. The `?v=20261207` on the stylesheet and script links was added once to get past those old copies. It does not need to change when a file changes.
- Use a `.kz-*` class when one fits. Write page CSS only for what is different.
- Every value in page CSS is a token. If a value has no token, add the token to `tokens.css` and a row to this file.
- Keep every `id`, `data-*` attribute, ARIA attribute and class that a script or a test reads. Restyle a class. Do not rename it.

## 9. Checking a change

```bash
# static markup tests (fast, no browser)
python3 -m pytest server/tests/test_contribute_page_loads.py \
  server/tests/test_contribute_notation_markup.py \
  server/tests/test_contribute_preview_markup.py \
  server/tests/test_contribute_preview_wiring.py -q

# pixel baselines for the landing page, the translator and contribute
npm run visual            # compare
npm run visual:baseline   # accept an intended change

# accessibility (axe and pa11y)
npm run a11y
```

A search that should return nothing in `public/` (outside `cwa/` and
`_deprecated/`) and in `extension/`:

```bash
grep -rnE "fonts\.googleapis|DM Sans|Instrument Serif|backdrop-filter|gradient\(|999px|#b3441b|#c96a2e|#e8843e|#f5f1eb" public extension \
  --include='*.html' --include='*.css' --include='*.js' | grep -vE "/cwa/|/_deprecated/"
```
