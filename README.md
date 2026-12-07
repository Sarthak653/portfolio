# Portfolio — Sarthak Rimal

A single-page personal portfolio (vanilla HTML/CSS/JS, no build step) focused on AI evaluations and safety, featuring two live interactive Canvas instruments that preview the flagship project.

## Structure

| File | Purpose |
| --- | --- |
| `index.html` | Page shell, meta/SEO tags, static markup |
| `styles.css` | Design system (CSS variables, dark/light themes) |
| `app.js` | Config loading, page rendering, canvas instruments, theme toggle |
| `portfolio-config.json` | **Single source of truth** — name, bio, links, project, reading log |
| `profile.jpg` | Portrait shown in the hero card |

## Run locally

`fetch()` does not work over `file://`, so serve the folder over HTTP:

```powershell
cd site
python -m http.server 8000
```

Open <http://localhost:8000/>.

> To test the project CTAs (`../projects/...`), serve the **repository root** instead and open `/site/`.

## Edit your content

Everything visitor-facing lives in `portfolio-config.json` — name, greeting, bio, links, featured project, foundations, and reading notes. `app.js` reads it at load time and renders the page; there are no hardcoded placeholders to hunt down.

- **Photo:** replace `profile.jpg` (or change the `photo` path).
- **Theme:** toggle in the top bar; choice is stored in `localStorage` under `portfolio-theme`, and the default follows `prefers-color-scheme`.
- **Project links:** `demo_path`, `walkthrough_path`, and `code_path` are relative to this folder.

## Interactive instruments

Both charts are deterministic (seeded PRNG) so the numbers never drift:

- **Preview A — Calibration curve:** scrub temperature `T` to watch ECE/NLL update as post-hoc scaling aligns confidence with accuracy.
- **Preview B — Abstention gate:** drag threshold `τ` to trade coverage for fewer wrong answers.

Shared constants (plot padding, ECE thresholds) are defined once at the top of `app.js`.

## Accessibility notes

Skip link, labelled range inputs, `aria-pressed` preset toggles, `role="img"` canvases, and a `prefers-reduced-motion` override are built in.
