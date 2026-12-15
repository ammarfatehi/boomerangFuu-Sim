# Week 1 competition wiki

[Open the shared wiki](https://htmlpreview.github.io/?https://github.com/ammarfatehi/boomerangFuu-Sim/blob/gh-pages/index.html) or open [the source page](../index.html) locally. The shared link uses HTML Preview to render the self-contained file on the `gh-pages` branch. The editable source lives on `docs/week-1`.

The planner generates fixtures, calculates standings from entered results and exports CSV files. Results stay in the current tab until reload. The release implements v3 training and local PPO evaluation. See the [training guide](https://github.com/ammarfatehi/boomerangFuu-Sim/blob/b2df16283c179d85838227175f3792431d7eafaf/training/README.md). Tournament host qualification is pending.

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

The [tested release](https://github.com/ammarfatehi/boomerangFuu-Sim/commit/b2df16283c179d85838227175f3792431d7eafaf) is `b2df162`. The documentation branch includes that release. Run the following in a Linux VM with the Python test and training dependencies installed and the virtual environment active.

```sh
maturin develop --locked --release
python -m pytest -o addopts= -q -s tests
cargo test --locked --release --manifest-path sim_core/Cargo.toml
cargo test --locked --release --manifest-path recorder/sim/Cargo.toml
python -m docs.week1.duel_smoke
```

The first three suites passed 133, 23 and 10 tests respectively. The Python suite includes the 1,000-match six-player soak. The separate duel script ran 336 games per arena with the built-in v1 bots. It checks the v3 observations, native input queue, simulator state and outcomes. Submission qualification requires separate timing tests on the tournament host.
