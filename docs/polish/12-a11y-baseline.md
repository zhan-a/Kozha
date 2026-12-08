# A11y baseline — polish prompt 12

Captured by `scripts/a11y/run.mjs` on 2026-12-08 03:20:33 UTC.

Runs axe-core (via `@axe-core/puppeteer`, tags `wcag2a/aa wcag21aa wcag22aa best-practice`) and pa11y (HTML_CodeSniffer, `WCAG2AA`) against each scenario below. Raw JSON per scenario is in `12-a11y-raw/`. Screen-reader, keyboard-live, and device-matrix results live in sibling `12-sr-findings.md` and `12-lighthouse-audit.md`.

## Summary
| id | scenario | axe crit | axe serious | axe mod | axe minor | pa11y error | pa11y warn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| landing | Landing page / (index.html) | 0 | 0 | 0 | 0 | 0 | 6 |
| app-fresh | Translator /app — fresh load | 0 | 0 | 0 | 0 | 0 | 10 |
| app-mid-translation | Translator /app — mid-translation (captions, token list, controls active) | 0 | 0 | 0 | 0 | 0 | 0 |
| progress | Progress dashboard /progress | 0 | 0 | 0 | 0 | 0 | 48 |
| credits | Credits /credits | 0 | 0 | 0 | 0 | 0 | 14 |
| not-found | 404 page | 0 | 0 | 0 | 0 | 0 | 2 |
| contribute-empty | Contribute — empty state, language picker | 0 | 0 | 0 | 0 | 0 | 15 |
| contribute-after-language | Contribute — language selected, empty authoring area | 0 | 0 | 0 | 0 | 0 | 0 |
| contribute-mid-session | Contribute — mid-session (chat + preview + notation + submit visible) | 0 | 0 | 0 | 0 | 0 | 0 |
| governance | Governance page | 0 | 0 | 0 | 0 | 0 | 1 |
| status-draft | Submission status — draft | 0 | 0 | 0 | 0 | 0 | 2 |
| status-pending_review | Submission status — pending_review | 0 | 0 | 0 | 0 | 0 | 2 |
| status-under_review | Submission status — under_review | 0 | 0 | 0 | 0 | 0 | 2 |
| status-validated | Submission status — validated | 0 | 0 | 0 | 0 | 0 | 2 |
| status-rejected | Submission status — rejected | 0 | 0 | 0 | 0 | 0 | 2 |
| status-quarantined | Submission status — quarantined | 0 | 0 | 0 | 0 | 0 | 2 |

## Landing page / (index.html)

- URL: `http://127.0.0.1:63618/`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 6 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#main-content > section:nth-child(1) > div:nth-child(1) > div`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2` — If this selection list contains groups of related options, they should be grouped with optgroup.
  - `#heroSignLang`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3.G18.Abs` — This element is absolutely positioned and the background color can not be determined. Ensure the contrast ratio between the text and all covered parts of the background are at least 4.5:1.
  - `#tab-text > div > label`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3.G18.Abs` — This element is absolutely positioned and the background color can not be determined. Ensure the contrast ratio between the text and all covered parts of the background are at least 4.5:1.
  - `#avatarLoading > span`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#contribute > div > div > div:nth-child(1) > div`

## Translator /app — fresh load

- URL: `http://127.0.0.1:63618/app.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 10 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle4.Guideline4_1.4_1_2.H91.Select.Value` — This select element does not have a value available to an accessibility API.
  - `#langHint`
- **warning** `WCAG2AA.Principle4.Guideline4_1.4_1_2.H91.Select.Value` — This select element does not have a value available to an accessibility API.
  - `#signLangSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2` — If this selection list contains groups of related options, they should be grouped with optgroup.
  - `#signLangSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3_F24.F24.FGColour` — Check that this element has an inherited background colour or image to complement the corresponding inline foreground colour.
  - `#micFallbackNote`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3_F24.F24.FGColour` — Check that this element has an inherited background colour or image to complement the corresponding inline foreground colour.
  - `#videoFileMeta`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3_F24.F24.FGColour` — Check that this element has an inherited background colour or image to complement the corresponding inline foreground colour.
  - `#allowedOut`
- **warning** `WCAG2AA.Principle4.Guideline4_1.4_1_2.H91.Select.Value` — This select element does not have a value available to an accessibility API.
  - `#avatarSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2` — If this selection list contains groups of related options, they should be grouped with optgroup.
  - `#avatarSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_3.G18.Abs` — This element is absolutely positioned and the background color can not be determined. Ensure the contrast ratio between the text and all covered parts of the background are at least 4.5:1.
  - `#avatarPlaceholder > span`

## Translator /app — mid-translation (captions, token list, controls active)

- URL: `http://127.0.0.1:63618/app.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 0 warning

## Progress dashboard /progress

- URL: `http://127.0.0.1:63618/progress.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 48 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTable > thead > tr > th:nth-child(5) > button`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(1) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(2) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(3) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(4) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(5) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(6) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(7) > td:nth-child(2) > a`
- **warning** `WCAG2AA.Principle2.Guideline2_5.2_5_3.F96` — Accessible name for this element does not contain the visible label text. Check that for user interface components with labels that include text or images of text, the name contains the text that is presented visually.
  - `#progressTableBody > tr:nth-child(8) > td:nth-child(2) > a`
- …and 38 more (see raw)

## Credits /credits

- URL: `http://127.0.0.1:63618/credits.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 14 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#cwasa > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#hamnosys > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#bghamnosysunicode > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#bsl > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#dgs > div:nth-child(6)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#lsf > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#gsl > div:nth-child(5)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#pjm > div:nth-child(6)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#isl > div:nth-child(6)`
- …and 4 more (see raw)

## 404 page

- URL: `http://127.0.0.1:63618/404.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#main > div`

## Contribute — empty state, language picker

- URL: `http://127.0.0.1:63618/contribute.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 15 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H48` — If this element contains a navigation section, it is recommended that it be marked up as a list.
  - `#contributePaused > p:nth-child(4)`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H42` — Heading markup should be used if this content is intended as a heading.
  - `#suggestLanguageThanks > p:nth-child(1)`
- **warning** `WCAG2AA.Principle4.Guideline4_1.4_1_2.H91.Select.Value` — This select element does not have a value available to an accessibility API.
  - `#pickerSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2` — If this selection list contains groups of related options, they should be grouped with optgroup.
  - `#pickerSelect`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.F68.HiddenAttr` — This form field is intended to be hidden (using the "hidden" attribute), but is also labelled in some way. There should be no need to label a hidden form field.
  - `#sigmlEditor`
- **warning** `WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2` — If this selection list contains groups of related options, they should be grouped with optgroup.
  - `#proposalsAdminStatus`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `#toast`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `#modalBackdrop`
- …and 5 more (see raw)

## Contribute — language selected, empty authoring area

- URL: `http://127.0.0.1:63618/contribute.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 0 warning

## Contribute — mid-session (chat + preview + notation + submit visible)

- URL: `http://127.0.0.1:63618/contribute.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 0 warning

## Governance page

- URL: `http://127.0.0.1:63618/governance.html`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 1 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`

## Submission status — draft

- URL: `http://127.0.0.1:63618/contribute/status/sim-draft`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Submission status — pending_review

- URL: `http://127.0.0.1:63618/contribute/status/sim-pending_review`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Submission status — under_review

- URL: `http://127.0.0.1:63618/contribute/status/sim-under_review`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Submission status — validated

- URL: `http://127.0.0.1:63618/contribute/status/sim-validated`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Submission status — rejected

- URL: `http://127.0.0.1:63618/contribute/status/sim-rejected`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Submission status — quarantined

- URL: `http://127.0.0.1:63618/contribute/status/sim-quarantined`
- axe: 0 critical, 0 serious, 0 moderate, 0 minor
- pa11y: 0 error, 2 warning

### pa11y issues

- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — This element has "position: fixed". This may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - `html > body > header`
- **warning** `WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206` — Preformatted text may require scrolling in two dimensions, which is considered a failure of this Success Criterion.
  - ``

## Moderate violations accepted as-is

None. All axe violations at every impact level are fixed in code.

## pa11y warnings accepted as-is

- **`WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206`** on the site-wide `.kz-header` — the unified header uses `position: fixed` so the translator, contribute flow, progress dashboard, and status pages share the same nav across scroll. pa11y warns about 2D scrolling for any fixed element, but the header content wraps and the hamburger menu engages under 900px — there is no horizontal scroll at any viewport width on any page, including 400% zoom.
- **`WCAG2AA.Principle1.Guideline1_3.1_3_1.H48`** on the landing hero-actions div — pa11y heuristically suggests any link cluster inside a section be a list. The hero actions are two primary CTA buttons, not navigation. Semantically they belong in a flex row; a `<ul>` would be artificial. No user impact — both buttons are reached by Tab.
- **`WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,C31,C33,C38,SCR34,G206`** on `#toast`, `#modalBackdrop`, `#hintStrip` — these use `position: fixed` by function (overlay toast, confirm modal, dismissable keyboard hint). `position: fixed` is inherent to the pattern; the content inside wraps on narrow viewports (see `@media (max-width: 640px)` override). No two-dimensional scrolling in practice.
- **`WCAG2AA.Principle1.Guideline1_4.1_4_10.C32,...`** on the SiGML `<pre>` element — preformatted XML for a reviewer is legitimately not reflowable. `overflow-x: auto` and `max-height: 360px` bound the element; `tabindex="0"` lets keyboard users scroll within it. A hands-on reviewer at 400% zoom on a phone still sees a usable scroll container.
- **`WCAG2AA.Principle1.Guideline1_3.1_3_1.H85.2`** on `#heroSignLang`, `#pickerSelect` — pa11y suggests any long `<select>` with ≥10 options group them with `<optgroup>`. `#heroSignLang` already uses optgroups; the warning fires on the common-vs-more split because pa11y counts options across both groups. `#pickerSelect` lists 12 sign languages total — a flat list is easier to scan than forced groups and matches the per-language progress dashboard. Keyboard users can still type-ahead.
- **`WCAG2AA.Principle1.Guideline1_3.1_3_1.H39.3.NoCaption`** on `#progressTable` — pa11y suggests a `<caption>` on data tables. The table has a sibling `<h2 id="tableHeading">Per-language coverage</h2>` and the wrapper `role="region" aria-label="Per-language coverage table"`; the heading serves as the caption and is preferred because it participates in heading-order navigation.
- **`WCAG2AA.Principle2.Guideline2_5.2_5_3.F96`** on progress-table help-wanted links — the link text is the target English word (e.g. "breakfast") which is the visible label. pa11y thinks the accessible name must include the column value; axe and WCAG 2.5.3 only require the visible label appear — which it does.
- **`WCAG2AA.Principle4.Guideline4_1.4_1_2.H91.Select.Value`** on `#langHint`, `#signLangSelect`, `#pickerSelect` in fresh-load state — the selects are populated by JS post-DOMContentLoaded. pa11y inspects the DOM before the population event fires in static analysis. Once populated, each select has a real selected option. No run-time impact.

## Out of scope for this tool — requires human review

- Screen-reader behaviour under NVDA, VoiceOver, and TalkBack. Tracked in `12-sr-findings.md` with honest "pending human testing" entries.
- Keyboard navigation under live interaction (not simulated by axe). Tracked in `12-keyboard-findings.md`.
- Cognitive load audit (affordance count per screen, error-remedy pairing, concurrent-action load). Tracked in `12-cognitive-load.md`.
- Real-device testing across iPhone SE, iPad portrait, desktop 1440px, 4K. Tracked in `12-responsive-findings.md`.
- CWASA 3D avatar semantics — the canvas renders a signing body that cannot be inspected by text-based automation. axe treats it as an opaque block; captions and play/pause are the accessible surface. Deaf users cross-check the gloss + description captions against what the avatar signs.
- HamNoSys font rendering across Firefox, Safari, Chrome, and mobile Safari — the `@font-face` declaration points at `/fonts/bgHamNoSysUnicode.ttf`. If the binary is missing, the font stack falls through to system fonts. Browser-matrix verification is hands-on.
