# Week 1 competition wiki

Open [the entry page](../index.html) in a browser. The site is static and uses no network requests for core functionality. For a URL, serve the repository's `docs/` folder as the web root. GitHub Pages can publish that directory after the documentation is merged into a publishing branch.

## Files

- `docs/index.html` contains the competition terms and technical pages.
- `wiki.css` and `league.js` provide navigation, layouts, scheduling, scoring and CSV exports. All scores are local to the active tab.
- The three arena plans use canonical geometry and candidate spawns from `data/arenas/` at `bcf7a5b`. The cover is an original generated illustration.
- `league.test.cjs` exercises the planner with Node's built-in assertion library.

Run from the repository root with Node and Python 3.10 or newer.

```sh
node docs/week1/league.test.cjs
python3 docs/week1/export.py week-1.html
```

The export embeds all assets in a single file suitable for sharing offline. Changing tournament terms may require corresponding updates to the calculator and its tests.

The planner generates fixtures and computes standings from manually entered series scores. It does not execute policies or replace the competition runner.
