# Plan: merge Using_Cross_Corr into a single `src/` that runs all 3 capital models

## Context

There are two copies of the Monte Carlo program: `src/` (asset-class portfolios, Morningstar or JPM stats, selected by editing the `.toml`) and `src/Using_Cross_Corr/` (portfolio by ticker, with per-ticker stats from `holdings_cross_corr.py`). The two simulation classes differ only in how they read the portfolio. Cross_Corr has the newer code (`custom_logger`, typed `utilities`, worker logging, timer, initial-confidence report).

Goal:
- `run_montecarlo_simulation.py` runs Morningstar, JPM and Cross_Corr one after the other by default.
- `--capm <model>` runs one model only.
- The run logs an error and stops if `Positions_<date>.xlsx` is newer than a model's mapped input.
- The old `src/` is archived as `src_2026_12_03/`.

Decisions you made: bring back the simulation, its input tools (mappers, holdings_cross_corr) and the active tools market_value and WFA_to_positions; merge the two mappers into one; apply the date check to all 3 models; end with a summary table in the log.

## Data facts that drive the design

| Model | Portfolio input (type) | Stats file | Mapped input for the date check | Tool that refreshes it |
|---|---|---|---|---|
| Morningstar | `Morningstar/portfolio_by_Asset_class` (asset class) | `Morningstar/Morningstar_asset_stats` | portfolio file | `map_etf_asset_class.py --capm morningstar` |
| JPM | `JPM/portfolio_by_Asset_class` (asset class) | `JPM/jpm_capital_markets_stats` | portfolio file | `map_etf_asset_class.py --capm jpm` |
| Cross_Corr | `Positions` (ticker) | `Cross_Corr/holdings_cross_corr_out` | stats file | `holdings_cross_corr.py` |

The mapper names `portfolio_by_Asset_class_<date>` with the date of the Positions file it read, so comparing dates is exact.
**Today the default run stops:** JPM is 2026_06_10, Positions is 2026_11_04. Run the JPM mapper first.

## Steps

### 0. Save this plan
- After the rebuild in step 1, save this plan as `src/Merge Capital Models Plan.md`.

### 1. Archive and rebuild `src/`
1. `git mv src src_2026_12_03` (keeps all subfolders: BenPlan_src, Risk_Parity, Color_Map, Deprecated, Using_Cross_Corr).
2. Create `src/` and copy these files from the archive (copy, so the archive stays a full snapshot):
   - From `Using_Cross_Corr/`: `arrayrandgen_class.py`, `capital_markets_class.py`, `configuration_manager_class.py`, `custom_logger.py`, `file_cache.py`, `find_most_recent.py`, `holdings_cross_corr.py/.toml`, `montecarlo_simulation_class.py`, `run_montecarlo_simulation.py/.toml`, `show_cache.py`, `simulation_worker_class.py`, `tick_timer_class.py`, `ticker_class.py`, `utilities.py`.
   - From `src/`: `map_etf_asset_class.py/.toml` (merged in step 5), `etf_mapping_merge.py`, `claude_model_manager.py/.toml`, `market_value.py/.toml` and `mv_*.py` (5 files, unchanged), `WFA_to_positions.py/.toml`, `scaffold_class.py`.
   - Not copied: `logger.py`, `map_etf_asset_class_jpm.py/.toml`, `*_old`, `*_SAVE`, dated files, logs, `__pycache__`.
3. Replace `from logger import logger` with `from custom_logger import custom_logger as logger` in the copied files. Call `setup_logger(...)` in each `main()`, and add `[meta] log_level` to each `.toml`.

### 2. Paths: one rule for every config
- `ConfigurationManager.resolve_path(path) -> Path` resolves a relative path against the folder of the `.toml`. `holdings_cross_corr.py` already does this.
- All `.toml` files use `../Data/...`. Programs then work from any current folder.
- `MontecarloSimulationDataLoader` and `CapitalMarkets` call `resolve_path` before `find_most_recent`.

### 3. Capital model selection — new `src/capital_model_class.py`
- `CapitalModel` dataclass: `name`, `portfolio_type` (`"asset_class"` | `"ticker"`), `portfolio_file_prefix`, `capital_markets_file_prefix`, `mapped_file_prefix`, `refresh_tool`.
- `load_capital_models(config_manager) -> list[CapitalModel]` reads `[capital_models.<Name>]` sections from `run_montecarlo_simulation.toml` (in that order) and keeps only `--capm` if given (case-insensitive). An unknown name logs the valid names and exits.
- `check_inputs_current(capital_model_lst, positions_dir)` runs **before any simulation starts**. For each model it compares the newest `Positions_<date>` against the newest `<mapped_file_prefix>_<date>`. If the Positions file is newer, or either file is missing, it logs `logger.error(...)` with both dates and the refresh tool, then calls `error_exit`.
- `ConfigurationManager._get_config`: add the long option `--capm=` to `getopt` → `cmd_line_param['capm']`.

### 4. Portfolio readers — new `src/portfolio_reader_class.py`
- `PortfolioReader` base class: `read(file) -> pd.Series` (market value indexed by holding).
- `AssetClassPortfolioReader`: the old `src` logic (`read_excel(index_col=0)`, `clean_excel_text`, squeeze).
- `TickerPortfolioReader`: `read_positions_market_values` from Cross_Corr.
- `make_portfolio_reader(portfolio_type, config)` factory.

### 5. Wire the model through the simulation
- `MontecarloSimulationDataLoader(config_manager, capital_model)`: portfolio prefix and reader come from `capital_model`. Log labels change "Ticker" → "Holding".
- `CapitalMarkets(config_manager, capital_markets_file_prefix)`: the prefix is a constructor argument (no longer in `[CapitalMarkets]`).
- `RunMontecarloSimulation(config_manager, capital_model)`: same body; worker processes start and close per model.
- `run_montecarlo_simulation.py`:
  - `run_capital_model(config_manager, capital_model) -> ModelResult` — the current iteration loop, moved out of `main()`.
  - `ModelResult` dataclass: model, iterations, initial confidence, final multiplier, adjusted portfolio value, final confidence.
  - `main()`: setup logger → load models → `check_inputs_current` → run each model → log a summary `DataFrame` (one row per model). The execution timer stays.

### 6. Merge the two mappers — `src/map_etf_asset_class.py --capm morningstar|jpm`
- No `--capm` maps both models, in the same way as the simulation.
- Differences between the two scripts go into the `.toml` as `[capital_models.Morningstar]` / `[capital_models.JPM]`: stats dir/prefix/sheet, output dir/prefix, `fixed_mappings`, `model_label` (prompt text), `use_rules`, `use_category_fast_path` (JPM has that step commented out today).
- Prompts use `{categories}` / `{model_label}` placeholders instead of two copies.
- Keep the `Asset_class` output column order identical to today for each model.
- Behaviour must not change: the existing `tests/test_map_etf_asset_class.py` must pass for both models.
- Note (unchanged, flagged only): the Morningstar rule table uses older class names ("US Large Cap Growth"), not the current stats names ("U.S. Lg Cap Growth").

### 7. Tests (`tests/`)
- Remove `code_dir_isolation.py` and the folder switch in `conftest.py`: there is only one code folder. Remove `CODE_DIR` from the Cross_Corr test files.
- Update: `test_montecarlo_data_loader.py`, `test_montecarlo_positions.py`, `test_run_montecarlo_simulation.py`, `test_capital_markets_class.py`, `test_simulation_worker.py` (worker now takes `prog_name`), `test_map_etf_asset_class.py` (one module, both models).
- New: `test_capital_model_class.py` (`--capm` select / unknown name / default order; date check passes, stops on a newer Positions file, stops on a missing file — files made in `tmp_path`); `test_portfolio_reader_class.py` (both readers).
- New test files are executable with the `#!/usr/local/bin/python3` shebang, mode 100755; outputs go to `tests/`.

### 8. Docs
- `Financial_Plan README.md`: new layout, `--capm`, the date rule and the refresh order (WFA_to_positions → mapper / holdings_cross_corr → simulation).
- `Financial_Plan Release Notes.md`: add a 12/03/2026 row. No commit unless you ask.

## Verification
1. `pytest tests/` — all pass.
2. `src/run_montecarlo_simulation.py --capm morningstar -c 120` — completes, prints the summary row and "Done in …".
3. `src/run_montecarlo_simulation.py --capm jpm` — logs the stale-input error (Positions 2026_11_04 > JPM 2026_06_10) and stops before any worker starts.
4. `src/run_montecarlo_simulation.py --capm cross_corr -c 120` — completes; results match the old Cross_Corr run with the same seed and count.
5. `src/run_montecarlo_simulation.py --capm bogus` — logs the valid names and exits.
6. Run from the project root and from `src/` — both work (path rule).

## Implementation notes (12/03/2026)

Changes from the plan above:
- `src_2026_12_03/BenPlan_src/` was deleted on request. Its 27 files are in git history (`git checkout HEAD -- src/BenPlan_src`).
- The model check is a class, `CapitalModelLoader` (`select_models`, `check_inputs_current`), not two functions. Its settings are in `[CapitalModelLoader]` of `run_montecarlo_simulation.toml`.
- The mapper has no `use_rules` setting: the rule step was already turned off (its call is commented out) in both old mappers.
- The mapper has a `model_long_label` setting: the JPM prompt names the model "JP Morgan Chase (JPM)" in its first sentence. The prompts of both models are identical to the old prompts.
- `--tickers` in the mapper now writes no files for both models (JPM behaviour). The old Morningstar version failed at the end of a `--tickers` run (`date_str` was not set).
- The Morningstar mapper read its stats from `./Data/Morningstar_asset_stats_*`, which does not exist; it now reads `Data/Morningstar/`.
- `check_inputs_current` reports a missing model folder as a missing file (`find_most_recent` fails on a missing folder).
