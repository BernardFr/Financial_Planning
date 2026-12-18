# Financial_Planning

**NOTE**: All executable files use the shared **.venv**, i.e. `/Users/bfraenkel/Documents/Code/.venv/bin/python`. Shared code is in the `Fin_shared` package.

## ToDo

* in `portfolio_class.py` : get today's market value of assets rather than the one at time of download
* Find another source for historical asset statistics - Morningstar seems to be dated 2023
  * See JP [Morgan	](https://am.jpmorgan.com/us/en/asset-management/liq/insights/portfolio-insights/ltcma/interactive-assumptions-matrices/)	
  * See [Guggenheim Investments](https://www.guggenheiminvestments.com/advisor-resources/interactive-tools/asset-class-correlation-map) (2024)
  * Using different capital models (WF, JPMC) - will require remapping the holdings to the selected model
    * Note most models don't have the cross-correlation matrix

## Other Models

* [Vanguard](https://corporate.vanguard.com/content/corporatesite/us/en/corp/vemo/vemo-return-forecasts.html) 

## Computation of Stats & Correlation directly from Price History

See file **`Cross-Correlation of Holdings - Claude Instructions.md`**

# Release Notes

| Date | Changes |
|------|---------|
| 12/17/2026 | • Pylance uses the shared `.venv` for type checks - the `fin_shared` imports are resolved<br />• The architecture document is renamed `docs/Financial Plan Architecture.md` |
| 12/08/2026 | • `WFA_to_positions`: removed an unused import<br />• "Ruin" is now "bust" in the Cross-Correlation instructions |
| 12/07/2026 | • `WFA_to_positions` uses `fin_shared.wfa_to_positions`; it accepts the $0.18 lot-rounding difference of the latest WFA export<br />• `find_most_recent` comes from `Fin_shared`<br />• `mv_data_loader` reads the WFA .xls export with calamine (xlrd is deprecated) - same data<br />• Every Excel read and write uses openpyxl; xlsxwriter is removed<br />• Test result files are tracked in git<br />• The Monte Carlo simulation uses `fin_shared.montecarlo` - seeded results are unchanged<br />• `Ticker` downloads prices with `fin_shared.market_data`<br />• `custom_logger`, `utilities`, `excel_utilities` and `mv_utils` moved to the shared package `Fin_shared`<br />• All programs use the shared virtual environment `~/Documents/Code/.venv`<br />• Moved "Risk Parity" files to "Portfolio_risk_analysis" folder |
| 12/06/2026 | • The simulation can adjust the withdrawals of the first N years instead of the starting portfolio - new `adjustment_modes`, `cashflow_adjust_years` and `max_cashflow_adjustment` in `run_montecarlo_simulation.toml`<br />• For each N, the simulation finds the highest level of withdrawals that meets the target confidence level - never less than 80% of the plan. If no N meets the target, it tries larger values of N up to the length of the plan<br />• When the target is unreachable, the simulation logs a warning and continues with the next adjustment<br />• The summary table shows one row for each model and adjustment, with the status (Target reached, Unreachable, Max iterations)<br />• `delta_assets_multiplier` is renamed `delta_multiplier` in the `.toml` file<br />• Each simulation run logs a line with the model, the adjustment, the multiplier, the number of runs and of CPUs<br />• Each run of `run_montecarlo_simulation.py` writes its own log file in `src/Logs/`; its first line gives the git version and the start time<br />• The ReadMe file is named `Financial_Plan ReadMe.md` again<br />• Faster simulation: each capital markets model loads its data and starts its worker processes once for all its adjustments (about 4x faster with the cashflow search)<br />• At the end, the simulation shows a table of all simulation runs (all models and adjustments) and saves it, with the summary, to an Excel file in `Results/`<br />• Test output files (`tests/*.xlsx`, `tests/*.pdf`) are no longer shown by git<br />• The simulation results in `Results/` are stored in git<br />• New adjustment mode `late_cashflow`: years 1 to N do not change, and the withdrawals after year N are adjusted. If the largest N meets the target, the simulation finds the largest N that meets it<br />• In the Excel summary, the whole row is shaded green when the target is reached<br />• Fixed type-checking (Pylance) errors<br />• New `docs/Architecture.md`: architecture of the project with diagrams - data pipeline, simulation classes, worker processes, cashflow search<br />• `docs/Architecture.md`: new section 7 "Companion Programs" - the other main programs, their configuration files and outputs; the Configuration section explains that each main program has its own configuration file<br />• Added the results of the 12/06/2026 18:21 simulation run to `Results/`<br />• Removed the duplicate ReadMe file made by a file-sync conflict - the ReadMe is `Financial_Plan Read_Me.md`<br />• Updated `scaffold_class.py`, the starting point for a new program: log file for each run with the git version, settings validation, formatted Excel output, elapsed time. New `scaffold_class.toml` and `tests/test_scaffold_class.py` templates<br />• All the executable scripts in `src/` and `tests/` use the Python of the project `.venv`<br />• The ReadMe has a diagram of the Synopsis flow: data preparation steps, programs, data files and the simulation<br />• The assets search stops when it steps across the target confidence level, and keeps the run that meets the target<br />• The final results of the assets search show the multiplier of the run that the search keeps<br />• Removed old files, test outputs, IDE settings and unused code, settings and command-line options<br />• Fixed the type-check errors in the ETF mapping merge<br />• Added the results of the 12/06/2026 19:11 and 19:17 simulation runs to `Results/`<br />• Every main program writes the log of each run to `src/Logs/`, with the git version and start time as the first line<br />• The market value program uses the project logger<br />• `extract_outflows_from_lifeplan.py` always writes to the project `Data/` folder, wherever you start it from<br />• Added tests for `extract_outflows_from_lifeplan.py`<br />• Fixed all type-check errors in `src/` and `tests/`<br />• Moved the WFA reference files from the project root to `Data/`<br />• Removed unused imports and an unused calculation |
| 12/03/2026 | • `run_montecarlo_simulation.py` now runs the 3 capital markets models (Morningstar, JPM, Cross_Corr) one after the other, and logs a summary table<br />• New option `--capm <model>` runs one model only<br />• The simulation logs an error and stops if a model's mapped input is older than the newest Positions file<br />• `map_etf_asset_class.py` maps the tickers for both Morningstar and JPM (`--capm` maps one) - replaces `map_etf_asset_class_jpm.py`<br />• The `Using_Cross_Corr` version is merged into `src/`; the previous `src/` is archived in `src_2026_12_03/`<br />• Paths in the `.toml` files are relative to `src/`, so the programs run from any folder<br />• Execution time is shown at the end of the simulation<br />• Log files are no longer stored in git (`*.log` in `.gitignore`)<br />• Details: see [Appendix: Refactoring 12-03-2026](#appendix-refactoring-12-03-2026) |
| 11/9/2026 | • Started `holdings_cross_corr` to compute stats (mean, variance, cross_corr) directly for a series of tickers (instead of mapping to asset classes - which is far from perfect)<br />• Finished full computation using technique explained in `Cross-Correlation of Holdings - Claude Instructions.md`<br />• Created a new version of `run_montecarlo_simulation.py` with associated files in `./src/Using_Cross_Corr` folder, where we use the tickers' statistics and correlation (generated by `holdings_cross_corr.py`) instead of mapping to Asset Classes (like Morningstar or JPM) and then using the assets' statistics for the Monte Carlo pseudo random number generators. |
| 11/5/2026 | • Optimized for M6 (6 CPU cores are optimal)<br />• The common data is only loaded once for each process<br />• Cleaned up code and file locations |
| 7/21/2026 | • Added `capital_markets_stats.py` to separate reading the stats (from a simulation run) from generating/refreshing the stats (which is infrequent)<br>• **Now need to update the data gathering for both Morningstar and JPM (and others)**<br>• **Also need to make it easy to select a model (JPM vs MS vs other) in running simulations - e.g risk parity model** |
| 7/8/2026 | • Added Risk_Parity directory under `src` with scripts to experiment with risk-parity asset allocation strategy |
| 6/16/26 | • Added utilities for JP Morgan Chase Capital Market model: `map_etf_asset_class_jpm.py` and `extract_jpm_stats.py` |
| 6/15/2026 | • Improved `test_run_one_year.py` to create a spreadsheet  output to verify calculations ... see file `test_run_one_year_DATE_with_formulas.xlsx` for the formulas<br>• Fine-tuned `run_montecarlo_simulation.py` |
| 6/11/2026 | • Kinda working version of `run_montecarlo_simulation_class.py` & `montecarlo_simulation_class.py` |
| 6/6/2026 | • Refactored `montecarlo_simulation_class.py` to read inputs from files (rather than computing them) |
| 6/5/2026 | • Added `test_dedupe_results_map_etf_asset_class.py` to validate deduping strategy<br>• finished `map_etf_asset_class.py` to map positions to asset classes and aggregate market value by asset class |
| 6/4/2026 | • refactored `map_etf_asset_class.py` and `WFA_to_positions.py` to be more object oriented and have more consistent coding style |
| 5/26/2026 | • Added `extract_outflows_from_lifeplan.py`to handle the new file formats for Envision_New from WFA |
| 2/27/2026 | • Updated code for multi-cpu: all use cases work: {1, multi-CPU} x `correlated_rvs`= {false, true}<br>• Updated code for multi-cpu - use case: 1-CPU with `correlated_rvs = false` works |
| 2/25/2026 | • eplaced `default_rng` with `scipy.stats.norm.rvs` as random number generator in `ArrayRandGen` |
| 2/24/2026 | • Added `default_rng_vs_rvs.py` which shows that `spipy.stats.norm.rvs`  is better than `np.random.default_rng.normal`  used in `ArrayRandGen` |
| 2/23/2026 | • In `montecarlo_simulation_class`, added `initialize_data_for_riskless_ror` to run the simulation with a single asset that has a fixed interest rate as parameter (`stddev = 0`) |
| 2/20/2026 | • Working version of `run_montecarlo_simulation` - including with `cross_correlated_rvs`<br>&nbsp;&nbsp;&nbsp;&nbsp;◦ `correlated_rvs_flag` true works ... but likely bugs in `mk_ror_df`<br>• WIP - montecarlo_simiulation_class is probably good - run_montecarlo_simulation Not good<br>• WIP - structure is correct - calculations are wrong |
| 2/11/2026 | • Created `test_rng.py` to validate the proper way to run the random number generator - including w/ multiple CPUs<br>&nbsp;&nbsp;&nbsp;&nbsp;◦ Removed the tests in `arrayrandgen_class.py` |
| 2/10/2026 | • Added various tests to validate RoR generation |
| 1/21/2026 | • added option to use `correlated_rvs` to `montecarlo_simulation_class` |
| 1/20/2026 | • working version of `montecarlo_simulation_class` |
| 1/19/2026 | • working version of `montecarlo_simulation_class` |
| 1/12/2026 | • `test_ror.py`: test creating the ror array<br>&nbsp;&nbsp;&nbsp;&nbsp;◦ **NOTE**: added a floor and a ceiling (currently +/- 40%) for a given year to align with reality -- See ReadMe<br>• `test_one_year.py`: test the one year loop |
| 1/11/2026 | • Merged `Morningstar_stats_class`, `cashflow_class` and `holdings_class` into `montecarlo_multi` |
| 1/10/2026 | • Basic version `holdings_class.py`: reads holdings, maps them to asset class - with market value<br>• Basic `cashflow_class` |
| 1/9/2026 | • Optimized `Morningstar_stats_class.py` |
| 1/7/2026 | • Basic version of `Morningstar_stats_class.py`:  fetches the data correctly from Morningstar |


# Appendix: Refactoring 12-03-2026

The `Using_Cross_Corr` version is merged into `src/`. `run_montecarlo_simulation.py` runs the Morningstar, JPM and Cross_Corr models, in that order, and logs a summary table. `--capm <model>` runs one model only. The plan is in `src/Merge Capital Models Plan.md`.

## What changed

* **Archive:** the previous `src/` is in `src_2026_12_03/`. `BenPlan_src` was deleted from the archive; its files are in git history.
* **New `src/`:** the Cross_Corr code is the base. The mapper, `holdings_cross_corr.py`, `market_value.py` and `WFA_to_positions.py` are also in `src/`.
* **Date check:** before any simulation starts, the program logs an error and stops if the mapped input of a model is missing, or older than the newest `Positions_<date>.xlsx`. The error names the program that refreshes the input.
* **One mapper:** `map_etf_asset_class.py` maps the tickers for Morningstar and JPM (`--capm` maps one). It replaces `map_etf_asset_class_jpm.py`. The prompts of both models are identical to the old prompts.
* **Paths:** all `.toml` paths are relative to `src/`, so the programs run from any folder.
* **New modules:** `capital_model_class.py` (model selection and date check) and `portfolio_reader_class.py` (portfolio by asset class or by ticker).

## Verification

* **Tests:** 112 tests pass (`pytest tests`).
* **Cross_Corr:** a short run (60 runs, 2 CPUs) gives the same result as the archived version: 3 iterations, 73.33% → 78.33%, $4,184,213.
* **Morningstar:** a short run completes.
* **Errors:** `--capm jpm` and the default run stop with the stale-input error. `--capm bogus` lists the valid model names. This works from `/tmp`, from the project root and from `src/`.

## Bugs fixed

* **Mapper `--tickers`:** the old Morningstar mapper failed at the end of a `--tickers` run. Both models now write no files with `--tickers`.
* **Mapper stats folder:** the Morningstar mapper read its stats from a folder that did not contain them. It now reads `Data/Morningstar/`.
* **Summary multiplier:** when a run stops at `max_iter`, the final log line shows the next multiplier with the confidence of the last run. The summary table shows the multiplier of the last run. The log line is unchanged.
* **Missing model folder:** the date check reports a missing folder as a missing file, instead of a crash.
* **pandas deprecation:** the `inplace=True` drop in `capital_markets_class.py` that raised a warning is replaced.

## Open items

* **Unused code:** `DEBUG` and `max_iter_to_print_param` in `run_montecarlo_simulation.py`; `BASE_RESULT_FIELDS` and the rule-based mapping method in `map_etf_asset_class.py`.
* **pandas deprecation:** four more `inplace=True` calls in an unrelated function of `capital_markets_class.py`.
* **Standalone `main()`:** `capital_markets_class.py` and `montecarlo_simulation_class.py` need a `.toml` file that does not exist (also in the archive).
* **Removed imports:** unused imports in `configuration_manager_class.py` (`os`, `re`, `string`, `datetime`, `Dict`, `Tuple`).
