# Financial Plan - Architecture

This document describes the architecture of the Financial Plan project: the data pipeline, the Monte Carlo simulation, the data entities and the code organization.

For the operating procedure and the project notes, see [Financial_Plan Read_Me.md](../Financial_Plan%20Read_Me.md).
For the change history, see [Financial_Plan Release Notes.md](../Financial_Plan%20Release%20Notes.md).

## 1. Purpose

The project calculates the probability that a retirement portfolio can pay for the planned withdrawals of a life plan.

The main program is `src/run_montecarlo_simulation.py`.
It simulates the portfolio for each year of the plan, many times, with random rates of return (RoR).
The confidence level is the percentage of simulations in which the portfolio does not go to zero.
When the confidence level is not at the target, the program changes one item (the adjustment) and runs the simulation again. There are 3 adjustment modes:

* **Assets**: the starting portfolio value is adjusted.
* **Cashflow**: the withdrawals (cashflow) of the first N years  are adjusted.
* **Late cashflow**: the withdrawals after the first N years.

The program does this for each capital markets model: Morningstar, JPM and Cross_Corr.

## 2. Data Pipeline

Programs in `src/` prepare the input files in `Data/`.
The simulation reads these files and writes its results to `Results/` and its log to `src/Logs/`.
All file names end with a date (`YYYY_MM_DD`). Each program uses the most recent file (`find_most_recent.py`).

```mermaid
flowchart LR
    subgraph Sources["External sources"]
        WFA["WFA holdings export<br/>WFA_Portfolio_Positions_*.xlsx"]
        PDF["Life plan PDF<br/>fraenkel.davis.life.plan.*.pdf"]
        CMA["Capital market assumptions<br/>Morningstar, JPM"]
        YF["Yahoo Finance<br/>price history"]
        ETFDB["etfdb.com and Claude API<br/>ETF classification"]
    end

    subgraph Prep["Preparation programs - src/"]
        W2P["WFA_to_positions.py"]
        EXT["extract_outflows_from_lifeplan.py"]
        MAP["map_etf_asset_class.py"]
        HCC["holdings_cross_corr.py"]
    end

    subgraph Data["Data/"]
        POS["Positions_*.xlsx"]
        LP["WFA_life_plan_*.xlsx"]
        STATS["Morningstar/ and JPM/<br/>stats files"]
        PAC["Morningstar/ and JPM/<br/>portfolio_by_Asset_class_*.xlsx"]
        CC["Cross_Corr/<br/>holdings_cross_corr_out_*.xlsx"]
    end

    SIM["run_montecarlo_simulation.py"]
    RES["Results/<br/>run_montecarlo_simulation_*.xlsx"]
    LOG["src/Logs/<br/>run_montecarlo_simulation_*.log"]

    WFA --> W2P --> POS
    PDF --> EXT --> LP
    CMA --> STATS
    POS --> MAP
    STATS --> MAP
    ETFDB --> MAP
    MAP --> PAC
    POS --> HCC
    YF --> HCC
    HCC --> CC
    POS --> SIM
    LP --> SIM
    STATS --> SIM
    PAC --> SIM
    CC --> SIM
    SIM --> RES
    SIM --> LOG
```

Before the first simulation, `CapitalModelLoader.check_inputs_current()` compares the dates of the mapped files with the newest `Positions` file.
If a mapped file is older, the program stops and gives the name of the program to run.

## 3. Capital Markets Models

A capital markets model is a set of statistics (expected return, standard deviation, correlation) and the portfolio that matches it.
The `[CapitalModelLoader.models.<Name>]` tables of `run_montecarlo_simulation.toml` configure the models.

| Model | Portfolio type | Portfolio file | Statistics file |
| --- | --- | --- | --- |
| Morningstar | `asset_class` | `Morningstar/portfolio_by_Asset_class_*.xlsx` | `Morningstar/Morningstar_asset_stats_*.xlsx` |
| JPM | `asset_class` | `JPM/portfolio_by_Asset_class_*.xlsx` | `JPM/jpm_capital_markets_stats_*.xlsx` |
| Cross_Corr | `ticker` | `Positions_*.xlsx` | `Cross_Corr/holdings_cross_corr_out_*.xlsx` |

The asset class models map each ETF to an asset class and use the statistics of the asset classes.
The Cross_Corr model uses the statistics of each ticker, from 10 years of price history.
`portfolio_reader_class.py` has one reader for each portfolio type.

## 4. Simulation Architecture

### 4.1 Classes

```mermaid
classDiagram
    direction TB

    class main {
        run_montecarlo_simulation.main()
    }
    class RunMontecarloSimulation {
        capital_model
        adjustment
        multiplier
        worker_list
        simulation_run_lst
        start_adjustment(adjustment)
        run()
        evaluate(multiplier) float
        analyze_results()
        adjusted_value(multiplier) float
        close()
    }
    class CashflowAdjuster {
        mode
        min_multiplier
        run(nb_years_lst) list~ModelResult~
        search(nb_years) ModelResult
    }
    class MontecarloSimulationDataLoader {
        cashflow_df
        initial_holdings_ser
        stats_df
        corr_df
        load_data()
    }
    class SimulationWorker {
        process
        submit(adjustment, multiplier)
        result()
        close()
    }
    class MontecarloSimulation {
        adjustment
        multiplier
        set_adjustment(adjustment, multiplier)
        initialize_data()
        run() tuple
        run_one_year()
    }
    class CapitalModelLoader {
        select_models() list~CapitalModel~
        check_inputs_current(capital_model_lst)
    }
    class CapitalMarkets {
        load_capital_markets_stats()
        match_stats_vs_assets(holdings_ser)
        generate_correlated_ror(rng_list) DataFrame
    }
    class ArrayRandGen {
        independent RoR per asset
    }
    class PortfolioReader {
        <<abstract>>
        read(portfolio_file) Series
    }

    main --> CapitalModelLoader : selects models
    main --> RunMontecarloSimulation : one per model
    main --> CashflowAdjuster : one per cashflow mode
    CashflowAdjuster --> RunMontecarloSimulation : evaluate()
    RunMontecarloSimulation *-- MontecarloSimulationDataLoader : loads data once
    RunMontecarloSimulation *-- "nb_cpu" SimulationWorker
    SimulationWorker o-- MontecarloSimulation : copy in worker process
    MontecarloSimulationDataLoader --> CapitalMarkets
    MontecarloSimulationDataLoader --> PortfolioReader
    MontecarloSimulationDataLoader --> ArrayRandGen : when cross_correlated_rvs_flag is false
    MontecarloSimulation --> CapitalMarkets : correlated RoR table
```

* `main()` makes one `RunMontecarloSimulation` (the runner) for each capital markets model.
  The runner loads the data and starts the worker processes one time.
  All the adjustments of the model use the same runner.
* `run_assets_adjustment()` adjusts the starting portfolio.
  It changes the multiplier by `delta_multiplier` until the confidence level is in the tolerance of the target.
* `CashflowAdjuster` adjusts the withdrawals. See [4.3](#43-cashflow-search).
* `MontecarloSimulation` simulates the portfolio, year by year, for `run_cnt / nb_cpu` simulations.
  Each year, it applies the RoR, subtracts the withdrawal and the management fee, and rebalances the portfolio.

### 4.2 Worker Processes

Each runner has `nb_cpu` worker processes (`simulation_worker_class.py`).
Each worker keeps one prepared `MontecarloSimulation` for all the iterations.
For each iteration, the worker runs a new copy of it, so each iteration starts from the same random numbers (common random numbers).
Thus, the adjustment and the multiplier are the only differences between two iterations.

```mermaid
sequenceDiagram
    participant Main as main()
    participant Runner as RunMontecarloSimulation
    participant Worker as SimulationWorker - 1 of nb_cpu
    participant Sim as MontecarloSimulation - worker copy

    Main->>Runner: create for one capital markets model
    Runner->>Runner: load the data - MontecarloSimulationDataLoader
    Runner->>Worker: start the process with a prepared simulation
    Worker->>Worker: generate the correlated RoR table - one time
    loop each adjustment
        Main->>Runner: start_adjustment(adjustment)
        loop each iteration
            Runner->>Worker: submit(adjustment, multiplier)
            Worker->>Sim: deep copy, set_adjustment(), initialize_data()
            Sim-->>Worker: final values, busted years, busted count
            Worker-->>Runner: result
            Runner->>Runner: confidence level, record SimulationRun
        end
    end
    Main->>Runner: close() - stop the workers
```

The workers write to the log file of the main program.
`SimulationWorker` receives the log path and gives it to `setup_logger()` in the worker process.

### 4.3 Cashflow Search

`CashflowAdjuster` finds, for each N of `cashflow_adjust_years`, the highest multiplier that meets the target.
A multiplier meets the target when its confidence level is at least `target_confidence_level - confidence_level_tolerance`.
The multiplier cannot be less than `1 - max_cashflow_adjustment` (the floor).

```mermaid
flowchart TD
    START(["search(N)"]) --> EMPTY{"Withdrawals<br/>to adjust?"}
    EMPTY -- No --> SKIP(["Skip N - log a warning"])
    EMPTY -- Yes --> R100["Run at 100%"]
    R100 --> M100{"Meets the target?"}
    M100 -- Yes --> UP1["Increase by delta_multiplier<br/>while it meets the target"]
    UP1 --> REACHED(["Target reached:<br/>highest multiplier that meets it"])
    M100 -- No --> RFLOOR["Run at the floor"]
    RFLOOR --> MFLOOR{"Meets the target?"}
    MFLOOR -- No --> UNREACH(["Unreachable"])
    MFLOOR -- Yes --> UP2["Increase by delta_multiplier<br/>below 100%, while it meets the target"]
    UP2 --> REACHED
```

After the search of each N in the list, `CashflowAdjuster.run()` tries more values of N:

| Condition | Cashflow | Late cashflow |
| --- | --- | --- |
| No N of the list meets the target | Try max + 1, max + 2, ... up to the length of the plan. Stop at the first N that meets the target. | Try min - 1, min - 2, ... down to 1. Stop at the first N that meets the target. |
| The largest N of the list meets the target | No more values. | Try max + 1, max + 2, ... Keep the largest N that meets the target. |

The summary gets one more row for the N that the extra search finds.
If no N meets the target, the summary gets the row of the last N tried.

## 5. Data Entities

| Entity | Module | Description |
| --- | --- | --- |
| `CapitalModel` | `capital_model_class.py` | One capital markets model: name, portfolio type, file prefixes. |
| `AdjustmentMode` | `montecarlo_simulation_class.py` | `assets`, `cashflow` or `late_cashflow`. |
| `Adjustment` | `montecarlo_simulation_class.py` | A mode and N. `year_slice()` gives the cashflow years that the multiplier scales. |
| `ModelResult` | `run_montecarlo_simulation.py` | The result of one adjustment of one model: one row of the summary. |
| `SimulationRun` | `run_montecarlo_simulation.py` | The result of one simulation run: one row of the table of all runs. |
| `cashflow_df` | `MontecarloSimulationDataLoader` | Withdrawals by year. A positive value is a withdrawal. A negative value is income. |
| `initial_holdings_ser` | `MontecarloSimulationDataLoader` | Market value by asset class or by ticker. |
| `stats_df`, `corr_df` | `CapitalMarkets` | Expected return and standard deviation, and the correlation matrix, in the order of the holdings. |

The adjustments never change income (negative cashflow values).

## 6. Outputs

| Output | Location | Content |
| --- | --- | --- |
| Log file | `src/Logs/run_montecarlo_simulation_<YYYY_MM_DD_HHMMSS>.log` | First line: git version and start time. One header line for each simulation run. The table of all runs and the summary at the end. |
| Excel file | `Results/run_montecarlo_simulation_<YYYY_MM_DD_HHMMSS>.xlsx` | Sheet `Summary`: one row for each model and adjustment. The rows that reach the target are green. Sheet `All Runs`: one row for each simulation run. |

The log file and the Excel file of a run have the same timestamp.

Every main program writes the log of each run to `src/Logs/<program>_<YYYY_MM_DD_HHMMSS>.log`. `utilities.start_run_log()` creates the file and writes the git version and the start time as its first line.

## 7. Companion Programs

`run_montecarlo_simulation.py` is the main program of the project. The companion programs below are also main programs.
They make the input files of the simulation, or do related tasks. Each one has its own configuration file in `src/`.
For the order in which to run them, see the Synopsis of [Financial_Plan Read_Me.md](../Financial_Plan%20Read_Me.md).

<table width="100%">
  <tr>
    <th width="17%" align="left">Program</th>
    <th width="17%" align="left">Configuration file</th>
    <th width="44%" align="left">Function</th>
    <th width="22%" align="left">Output</th>
  </tr>
  <tr>
    <td valign="top"><code>WFA_<wbr>to_<wbr>positions.py</code></td>
    <td valign="top"><code>WFA_<wbr>to_<wbr>positions.toml</code></td>
    <td valign="top">Finds the most recent holdings export from Wells Fargo Advisors (WFA) and adds the positions of each ETF ticker.</td>
    <td valign="top"><code>Data/<wbr>Positions_<wbr>YYYY_MM_DD.xlsx</code></td>
  </tr>
  <tr>
    <td valign="top"><code>extract_<wbr>outflows_<wbr>from_<wbr>lifeplan.py</code></td>
    <td valign="top"><code>extract_<wbr>outflows_<wbr>from_<wbr>lifeplan.toml</code></td>
    <td valign="top">Extracts the total withdrawals of each year from the most recent life plan PDF.</td>
    <td valign="top"><code>Data/<wbr>WFA_<wbr>life_<wbr>plan_<wbr>YYYY_MM_DD.xlsx</code></td>
  </tr>
  <tr>
    <td valign="top"><code>map_<wbr>etf_<wbr>asset_<wbr>class.py</code></td>
    <td valign="top"><code>map_<wbr>etf_<wbr>asset_<wbr>class.toml</code></td>
    <td valign="top">Maps each ETF of the newest Positions file to an asset class of each asset class model (Morningstar, JPM). It uses etfdb.com and the Claude API. <code>--capm &lt;model&gt;</code> maps one model.</td>
    <td valign="top"><code>Data/<wbr>&lt;Model&gt;/<wbr>etf_<wbr>asset_<wbr>class_<wbr>map*_<wbr>YYYY_MM_DD.xlsx</code><br><code>Data/<wbr>&lt;Model&gt;/<wbr>portfolio_<wbr>by_<wbr>Asset_<wbr>class_<wbr>YYYY_MM_DD.xlsx</code></td>
  </tr>
  <tr>
    <td valign="top"><code>holdings_<wbr>cross_<wbr>corr.py</code></td>
    <td valign="top"><code>holdings_<wbr>cross_<wbr>corr.toml</code></td>
    <td valign="top">Gets 10 years of daily prices from Yahoo Finance for each ticker of the newest Positions file. Calculates the expected return, the standard deviation and the cross-correlation of the tickers. Keeps the prices in a cache, <code>Data/Cross_Corr_Cache/</code>.</td>
    <td valign="top"><code>Data/<wbr>Cross_<wbr>Corr/<wbr>holdings_<wbr>cross_<wbr>corr_<wbr>out_<wbr>YYYY_MM_DD.xlsx</code></td>
  </tr>
  <tr>
    <td valign="top"><code>market_<wbr>value.py</code></td>
    <td valign="top"><code>market_<wbr>value.toml</code></td>
    <td valign="top">Calculates the market value of the portfolio for today with the last close prices from Yahoo Finance, and compares it with the history. It is independent of the simulation and uses its own <code>mv_*.py</code> modules.</td>
    <td valign="top"><code>market_<wbr>value.xlsx</code> in the holdings folder (<code>HOME_DIR</code> + <code>DATA_DIR</code>): one sheet for today, and one line in the <code>Market Value</code> sheet</td>
  </tr>
  <tr>
    <td valign="top"><code>claude_<wbr>model_<wbr>manager.py</code></td>
    <td valign="top"><code>claude_<wbr>model_<wbr>manager.toml</code></td>
    <td valign="top">Validates and selects the Claude model, and keeps the selection in a cache. <code>map_etf_asset_class.py</code> uses it. It can also run alone.</td>
    <td valign="top"><code>claude_<wbr>model_<wbr>cache.json</code></td>
  </tr>
</table>

`show_cache.py` shows the cached price series of a ticker. It reads `holdings_cross_corr.toml`.

## 8. Configuration

Each main program has its own configuration file in `src/`, with the same name as the program: for example, `map_etf_asset_class.py` reads `map_etf_asset_class.toml`.
All the settings of the simulation are in `src/run_montecarlo_simulation.toml`.

In a program, `ConfigurationManager.get_class_config(<class name>)` merges the `[default]` table with the table of that class.
A relative path in a `.toml` file starts at `src/`.
`[meta] log_level` sets the log level.

The main settings of `run_montecarlo_simulation.toml`:

| Table | Key | Description |
| --- | --- | --- |
| `[default]` | `run_cnt` | Number of simulations for each iteration. |
| `[default]` | `nb_cpu` | Number of worker processes. The command-line option `-u` overrides it. |
| `[default]` | `cross_correlated_rvs_flag` | `true`: use the correlation matrix to make the RoR. `false`: independent RoR for each asset (`ArrayRandGen`). |
| `[default]` | `seed`, `max_iter` | Random seed. Maximum number of iterations for each adjustment. |
| `[RunMontecarloSimulation]` | `target_confidence_level`, `confidence_level_tolerance` | The target and its tolerance, in percent. |
| `[RunMontecarloSimulation]` | `delta_multiplier` | Step of the multiplier. |
| `[RunMontecarloSimulation]` | `adjustment_modes` | One or more of `assets`, `cashflow`, `late_cashflow`. |
| `[RunMontecarloSimulation]` | `cashflow_adjust_years` | The values of N for the cashflow modes. |
| `[RunMontecarloSimulation]` | `max_cashflow_adjustment` | The largest decrease of the withdrawals, for example `0.2` (20%). |
| `[RunMontecarloSimulation]` | `results_directory` | Folder of the Excel results. |
| `[MontecarloSimulation]` | `mgt_fee`, `rebalance_flag` | Yearly management fee. Rebalance to the initial allocation each year. |
| `[CapitalModelLoader.models.<Name>]` | `portfolio_type`, file prefixes | One table for each capital markets model. |

Command-line options: `--capm <model>` runs one model. `-u <nb_cpu>` and `-c <run_cnt>` override the `.toml` values.

## 9. Code Organization

| Group | Modules | Role |
| --- | --- | --- |
| Simulation | `run_montecarlo_simulation.py`, `montecarlo_simulation_class.py`, `simulation_worker_class.py` | Main program, simulation, worker processes. |
| Capital markets | `capital_model_class.py`, `capital_markets_class.py`, `arrayrandgen_class.py`, `portfolio_reader_class.py` | Models, statistics, random RoR, portfolio files. |
| Data preparation | `WFA_to_positions.py`, `extract_outflows_from_lifeplan.py`, `map_etf_asset_class.py`, `etf_mapping_merge.py`, `holdings_cross_corr.py`, `ticker_class.py`, `file_cache.py`, `show_cache.py` | Make the input files in `Data/`. |
| Infrastructure | `configuration_manager_class.py`, `custom_logger.py`, `utilities.py`, `find_most_recent.py`, `excel_utilities.py`, `tick_timer_class.py`, `claude_model_manager.py` | Configuration, logging, file search, Excel format, Claude model selection. |
| Market value | `market_value.py`, `mv_*.py` | A separate program: the market value of the portfolio for today. It has its own copies of some infrastructure modules (`mv_configuration_manager_class.py`, `mv_utils.py`, `mv_tick_timer_class.py`). It logs with `custom_logger`. |
| Template | `scaffold_class.py` | The starting point for a new program. |

### Module Dependencies of the Simulation

```mermaid
flowchart TD
    RMS["run_montecarlo_simulation"] --> MSC["montecarlo_simulation_class"]
    RMS --> SWC["simulation_worker_class"]
    RMS --> CMC["capital_model_class"]
    RMS --> EXU["excel_utilities"]
    MSC --> CMK["capital_markets_class"]
    MSC --> ARG["arrayrandgen_class"]
    MSC --> PRC["portfolio_reader_class"]
    MSC --> CMC
    PRC --> CMC
    subgraph Infra["Infrastructure - used by all"]
        CFG["configuration_manager_class"]
        LOGR["custom_logger"]
        UTL["utilities"]
        FMR["find_most_recent"]
    end
    RMS --> Infra
    MSC --> Infra
```

## 10. Tests

The test suite is in `tests/`. To run it:

1. Go to the project folder.
2. Run `pytest tests`.

Some tests read the real input files in `Data/`.
The tests of the search logic (`test_cashflow_adjuster.py`) use a fake runner, so they do not run simulations.
The tests write their output files to `tests/`. Git ignores these files.
