# Week 1 competition wiki

[Open the shared wiki](https://htmlpreview.github.io/?https://github.com/ammarfatehi/boomerangFuu-Sim/blob/gh-pages/index.html) or open [the source page](../index.html) locally. The shared link uses HTML Preview to render the self-contained file on the `gh-pages` branch. The editable source lives on `docs/week-1`.

The planner generates fixtures, calculates standings from entered results and exports CSV files. Results stay in the current tab until reload. The Week 1 v3 interface and host timing rules are specifications. The simulator currently supports v1 and v2.

## Rebuild and verify

From the repository root, fetch `release/v0.1.0` and check the pinned revision before publishing. Run the planner tests and export a single HTML file with embedded images, styles and scripts.

```sh
git fetch origin release/v0.1.0
python3 docs/week1/audit.py FETCH_HEAD
node docs/week1/league.test.cjs
python3 docs/week1/export.py week-1.html
```

Publish the export as `index.html` at the root of `gh-pages`. Preserve `.nojekyll`. Check the public preview after publication. The three diagrams use geometry and candidate spawns from the tested simulator maps. The cover is an original illustration.

## Test evidence

The [tested release](https://github.com/ammarfatehi/boomerangFuu-Sim/commit/c29f555e72eacaa438af06b10a3c588b78749aa9) is `c29f555`. The documentation branch includes that release. Run the following in a Linux VM with the Python test and training dependencies installed and the virtual environment active.

```sh
maturin develop --locked --release
python -m pytest -o addopts= -q -s tests
cargo test --locked --release --manifest-path sim_core/Cargo.toml
cargo test --locked --release --manifest-path recorder/sim/Cargo.toml
python -m docs.week1.duel_smoke
```

The first three suites passed 116, 21 and 10 tests respectively. The Python suite includes the 1,000-match six-player soak. The separate duel script ran 336 games per arena with the built-in v1 bots. It checks simulator state and outcomes. It does not qualify v3 submissions or measure inference latency.
