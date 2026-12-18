Financial Plan
===

**NOTE**: All executable files use **.venv**, i.e. `xxx/Financial_Plan/.venv/bin/python3`

# Synopsis

1. Get the latest data files - if necessary
   1. Holdings from WF -- Manually update the holdings file in `/Users/bfraenkel/Documents/Code/BenPlan/Holdings` - format: `WFA_Portfolio_Positions_mmddyy_nnnn.xlsx`
   2. Capital Markets Assumptions / Asset statistics: Morningstart, JPM, Vanguard, etc.
      1. Manually download the "raw" files
      2. Use the provider-specific to extract asset_statistics in 1 Excel file with Return & Stddev in 1 tab `Stats` and, if available, asset cross-correlation matrix, tab: `Correlation`
         1. e.g. Use `morningstar_stats_class.py` to generate `Morningstar_asset_stats_2025_12_21.xlsx`
      
   3. if either of the above is updated: 
      1. Map holdings to positions by asset class. `WFA_to_positions.py`: Find the most recent holdings file, and aggregate positions by ETF ticker - save in `Positions_YYYY_mm_dd.xlsx`: 1 row per ticker with number of shares and market value (computed at the time when the holdings file was downloaded)
      2. Run `map_etf_asset_class.py`. It maps the tickers for each asset-class model (Morningstar, JPM). Use `--capm morningstar` or `--capm jpm` to map one model only.
         1. Update ETF- to-asset-class mapping -> `Data/<Model>/etf_asset_class_map*_YYYY_mm_dd.xlsx`
         2. Map portfolio to assset classes (from tickers) -> `Data/<Model>/portfolio_by_Asset_class_YYYY_mm_dd.xlsx`. The date is the date of the Positions file.
      3. Run `holdings_cross_corr.py` for the Cross_Corr model -> `Data/Cross_Corr/holdings_cross_corr_out_YYYY_mm_dd.xlsx`
      
   4. Load expected cashflow from latest Envision/Money file - don't recompute if the cashflow data  has not changed.  `extract_outflows_from_lifeplan.py` `/Users/bfraenkel/Documents/Home/Finances/WFAdvisors/Envision_and_Performance` - format: `fraenkel.davis.life.plan.m{m}.d{d}.yy.pdf`  (month and day can be 1 or 2 digits). Output: `./Data/WFA_life_plan_YYYY_MM_DD.xlsx`
   
2. Run Monte Carlo Simulation: `src/run_montecarlo_simulation.py`
   1. Load config. The capital markets models are in `[CapitalModelLoader.models]` of `run_montecarlo_simulation.toml`.
      1. Inputs are in `./Data`:
         1. Portfolio of each model: by asset class (Morningstar, JPM) or by ticker (Cross_Corr, the Positions file)
         2. Stats of each model
         3. Life plan cashflow
   2. Check the inputs. The program logs an error and stops before any simulation if a model's mapped file is missing or older than the newest `Positions_YYYY_mm_dd.xlsx`. The error names the program to run.
   3. For each model, in order (Morningstar, JPM, Cross_Corr):
      1. Generate sequences of RoR - Use `cross_correlated_rvs_flag`
      2. Run the simulation with N = `nb_cpu` worker processes. For each adjustment mode in `adjustment_modes` (`assets`, `cashflow`, `late_cashflow`), adjust the multiplier until the confidence level reaches the target
   4. Show the table of all simulation runs and a summary table: one row per model and adjustment. Save both to `Results/run_montecarlo_simulation_<timestamp>.xlsx`

## Synopsis Flow

The numbers in the boxes are the step numbers of the Synopsis.

```mermaid
flowchart TD
    subgraph S1["1. Get the latest data files - if necessary"]
        H["1.1 Download the WF holdings<br/>WFA_Portfolio_Positions_*.xlsx"]:::manual
        C["1.2 Download the capital markets assumptions<br/>and extract the stats - Stats and Correlation tabs"]:::manual
        U{"1.3 Holdings or<br/>stats updated?"}:::decision
        W2P["1.3.1 WFA_to_positions.py"]:::program
        POS[("Positions_*.xlsx")]:::data
        MAP["1.3.2 map_etf_asset_class.py<br/>Morningstar, JPM"]:::program
        PAC[("Data/&lt;Model&gt;/<br/>portfolio_by_Asset_class_*.xlsx")]:::data
        HCC["1.3.3 holdings_cross_corr.py<br/>Cross_Corr"]:::program
        CC[("Data/Cross_Corr/<br/>holdings_cross_corr_out_*.xlsx")]:::data
        LP["1.4 Download the new life plan PDF<br/>if the cashflow changed"]:::manual
        EXT["1.4 extract_outflows_from_lifeplan.py"]:::program
        CF[("WFA_life_plan_*.xlsx")]:::data

        H --> U
        C --> U
        U -- Yes --> W2P --> POS
        POS --> MAP --> PAC
        POS --> HCC --> CC
        LP --> EXT --> CF
    end

    subgraph S2["2. src/run_montecarlo_simulation.py"]
        CFG["2.1 Load the config and the inputs in Data/"]:::program
        CHK{"2.2 Inputs current?"}:::decision
        STOP(["Stop - the log names the program to run"]):::stop
        LOOP["2.3 For each model: Morningstar, JPM, Cross_Corr<br/>2.3.1 Generate the RoR sequences<br/>2.3.2 For each adjustment mode, adjust the multiplier<br/>until the confidence level reaches the target"]:::program
        OUT[("2.4 Summary and all runs<br/>Results/run_montecarlo_simulation_*.xlsx")]:::data

        CFG --> CHK
        CHK -- No --> STOP
        CHK -- Yes --> LOOP --> OUT
    end

    U -- No --> CFG
    PAC --> CFG
    CC --> CFG
    CF --> CFG

    classDef manual fill:#FFF2CC,stroke:#B7950B
    classDef program fill:#DAE8FC,stroke:#6C8EBF
    classDef data fill:#E2EFDA,stroke:#548235
    classDef decision fill:#F8CECC,stroke:#B85450
    classDef stop fill:#F5F5F5,stroke:#666666
```

Legend: yellow - manual step, blue - program, green - data file, red - decision.


### Options / Flags

* `rebalance_flag` if True [default **??**], assets are rebalanced to initial allocation each year
* `cross_correlated_rvs_flag` Determines whether we use Morningstar stats as is (false) or if we create cross-correlated RoR ===> **modify** so that by default we use cross correlation for the models that have it with option to disable it
* `--capm <model>`: run one capital markets model only: `morningstar`, `jpm` or `cross_corr` (case is ignored). Without `--capm`, the program runs all the models.
* "make it work": i.e. adjust spending in down years

## Code Layout

* `src/`: the current code. All `.toml` paths are relative to `src/`, so you can run the programs from any folder.
* `src_2026_12_03/`: archive of `src/` before the merge of the `Using_Cross_Corr` version (12/03/2026).
* `tests/`: the test suite. Run `pytest tests`.
* `docs/Financial Plan Architecture.md`: the architecture of the project - data pipeline, simulation classes, worker processes, cashflow search, data entities and configuration, with diagrams.

## Cross_Corr Model (was `Using_Cross_Corr`)

The Cross_Corr model runs using statistics computed on the Tickers directly - rather than mapping tickers to Asset Classes (like Morningstar) and then using the statistics of the Asset Classes to run the simulation. It was a separate version in `src/Using_Cross_Corr`. It is now one of the models of `src/run_montecarlo_simulation.py`.

The main motivations for this are:

1. It's difficult to find statistics on asset classes ... they vary quite a bit depending on the source
2. The mapping of holdings (tickers) to asset classes is widely imperfect

The stats on the Tickers are computed using `holdings_cross_corr.py` , which aggregates the latest positions, refreshes the day-close prices ("adjusted" to include dividends, etc), and computes Expected Return, Standard Deviation and Cross Correlation using a 10 year price history.

* The price history is cached in `./Data/Cross_Corr_Cache` and is refreshed if the data is more than 1 month old

NOTE: there are **quite a bit of subtelties in computing the stats** - see `Cross-Correlation of Holdings - Claude Instructions.md` for details.

## Capital Market Models

### `capital_markets_stats_class.py`

Read the stats (and correlation matrix) for the capital markets stats from input file 
e.g. Morningstar / JP Morgan Capital Market 

Synopsis:
- Determine which capital market model to use (Morningstar, JP Morgan, etc.) based on the configuration file
- Read the stats and correlation matrix from the input file
- Validate that the correlation matrix is positive definite (i.e. all eigen values are positive)
- Validate that the stats and correlation matrix are consistent with each other (i.e. the correlation matrix is consistent with the stats) and consistent with the assets in the portfolio
- Generate correlated random variables based on the stats and correlation matrix

#### Filename Conventions

Files are in sub-directory of the master directory. Each capital market model has its directory.
The directory contains one Excel file for Stats and Correlation matrix. The file is in Excel format with 2 sheets: Stats and Correlation. 
The directory also contains the asset allocation of the portfolio in a separate file - and a file to map ETF to Asset Class 

Filename convention - assume Capital Market Model is CMM (Morningstar, JPM, etc.)
Master directory: `./Data`
Sub-directory: `./Data/CMM`
Stats and Correlation matrix file: `./Data/CMM/CMM_Stats_YYYY_MM_DD.xlsx`
Portfolio allocation file: `./Data/CMM/CMM_Portfolio_Allocations_YYYY_MM_DD.xlsx`
ETF to Asset Class mapping file: `./Data/CMM/CMM_ETF_Asset_Class_Mapping_YYYY_MM_DD.xlsx`

Note that `YYYY_MM_DD` are the date of the file creation and will be different for each file. The program will use the latest file based on the date in the filename.

## ETF Mapping



## Montecarlo_Simulation

### Inputs

* N = `run_cnt` number of iterations 
* `initial_holdings`:  DF of asset classes x Market Value
* `asset_alloc`: is the allocation of assets.  `target_asset_alloc`  is equal to `initial_holdings` . When one of the assets for an asset class goes negative/zero - then the portfolio is rebalanced to match `target_asset_alloc` 
* `cashflow_ser`: series of cashflows indexed by age
* `ror_df`: DF indexed by asset classes with `run_cnt * nb_ages` columns of rate of returns. 

### Each Step

* Computes the new values of each holding based on the returns of the corresponding asset class, read from `ror_df`
* Subtracts the `cashflow` for that age, and the management fee, proportianately to each asset class
* Detects if the portfolio busted
* Rebalances the holdings to `target_asset_alloc`

### To Fix

* `Morningstar - cross_correlated_rvs`: should use a generator rather than computing all the RoR at once
*  `MorningstarStats - generate_correlated_rvs`   Figure out how to clip the rvs_df - like `ArrayRandGen` class

# Programs

| Program | What It Does |
| --- | --- |
| `financing_retirement` | Creates a plot of how much you need to save based on when you start saving |
| `get_morningstar_stats` | Retrieves the latest stats (mean, stddev, correlation) for main asset classes published by Morningstar. Output is `"./Data/Morningstar_asset_stats"` |
| ----- | ----- |
| `make_it_work_simple` | |
| `montecarlo_simulate` | |
| `montecarlo_scenario` | |
| `montecarlo_scenario_rtmt_trvl` | |
| `montecarlo_scenario_stock_val` | |
| `compute_cashflow_discount` | |
| `init_asset_scenario` | |
| `montecarlo_multi` | |
| `miw_plt` | |
| `MonteCarlo_utilities` | |
| `asset_stats_util` | |
| `WF_capital_market_data` | |

# Notes on Rate of Returns

Per Gemini on 1/12/2026

The S&P 500's biggest yearly gain was over **+40%** (with some sources citing over 50% in periods like 1928 or 1997), while its worst annual loss was around **-38% to -47%**, with significant drops in 2008 and 1931, showcasing extreme volatility with massive booms and devastating crashes in market history. [[1](https://www.macrotrends.net/2526/sp-500-historical-annual-returns#:~:text=Interactive chart showing the annual percentage change,the last trading day of each year.), [2](https://www.pyrfordfp.com/post/the-s-p-500-lost-decade-how-to-protect-your-retirement#:~:text=If we look over the whole period,a greater maximum drawdown (-50.97% vs -34.86%).)]  

**Biggest Returns (Gains)** 

- **+53.1%** (around 1950s era). 
- **+49.5%** (1947-1957 period). 
- **+40% to +50%** (multiple years). 
- **+37.88%** in 1928. 
- **+31.01%** in 1997. [[1](https://www.macrotrends.net/2526/sp-500-historical-annual-returns#:~:text=Interactive chart showing the annual percentage change,the last trading day of each year.), [3](https://www.investopedia.com/ask/answers/042415/what-average-annual-return-sp-500.asp#:~:text=Annual Real Returns for the S&P 500,−6.1% 28.2% 16.5% 19.9% −23.0% 22.3% 22.7%), [4](https://www.sensiblefinancial.com/how-has-the-sp-500-performed-over-the-last-98-years/)]  

**Smallest Returns (Losses)** 

- **-47.07%** in 1931 (Great Depression). 
- **-38.49%** in 2008 (Great Financial Crisis). 
- **-36.61%** in 2008. 
- **-30%** in 1987 (Black Monday). [[1](https://www.macrotrends.net/2526/sp-500-historical-annual-returns#:~:text=Interactive chart showing the annual percentage change,the last trading day of each year.), [4](https://www.sensiblefinancial.com/how-has-the-sp-500-performed-over-the-last-98-years/), [5](https://www.sofi.com/learn/content/average-stock-market-return/#:~:text=Over the past 25 years%2C from 1998,is precisely 10% in any given year.), [6](https://carry.com/learn/average-stock-market-returns)]  

*AI responses may include mistakes.*

[1] [https://www.macrotrends.net/2526/sp-500-historical-annual-returns](https://www.macrotrends.net/2526/sp-500-historical-annual-returns#:~:text=Interactive chart showing the annual percentage change,the last trading day of each year.)

[2] [https://www.pyrfordfp.com/post/the-s-p-500-lost-decade-how-to-protect-your-retirement](https://www.pyrfordfp.com/post/the-s-p-500-lost-decade-how-to-protect-your-retirement#:~:text=If we look over the whole period,a greater maximum drawdown (-50.97% vs -34.86%).)

[3] [https://www.investopedia.com/ask/answers/042415/what-average-annual-return-sp-500.asp](https://www.investopedia.com/ask/answers/042415/what-average-annual-return-sp-500.asp#:~:text=Annual Real Returns for the S&P 500,−6.1% 28.2% 16.5% 19.9% −23.0% 22.3% 22.7%)

[4] https://www.sensiblefinancial.com/how-has-the-sp-500-performed-over-the-last-98-years/

[5] [https://www.sofi.com/learn/content/average-stock-market-return/](https://www.sofi.com/learn/content/average-stock-market-return/#:~:text=Over the past 25 years%2C from 1998,is precisely 10% in any given year.)

[6] https://carry.com/learn/average-stock-market-returns



# Random Number Generator

* `spipy.stats.norm.rvs`  is better than `np.random.default_rng.normal` - see test in `default_rng_vs_rvs.py`

# Managing Seeds for RNGs for Multi-CPU

Assuming we need X random number generators (# of assets) and running N (4) CPUs

**NOTE**: **we use the seed sequence to generate rngs, which in turn are passed to `spipy.stats.norm.rvs` as `random_state` arguments**

```python
import numpy as np

master = np.random.SeedSequence(seed)

cpu_seqs = master.spawn(N)  *# one per CPU*

rngs_by_cpu = []  # random number generators

for cpu_seq in cpu_seqs:

​    child_seqs = cpu_seq.spawn(X)          # one per RNG on that CPU*

​    rngs = [np.random.default_rng(s) for s in child_seqs]

​    rngs_by_cpu.append(rngs) # these are fed to the scipy.stats.norm.rvs as randow_state
```

# References

* [Cholesky Decomposition](https://en.wikipedia.org/wiki/Cholesky_decomposition) - see "Applications/Monte Carlo" simulation section		
