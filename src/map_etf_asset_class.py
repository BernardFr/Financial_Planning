#!/Users/bfraenkel/Documents/Code/.venv/bin/python
"""
map_etf_asset_class.py

Maps the ETFs of the newest Positions file to the asset classes of each capital markets model (Morningstar, JPM), using:
  1. ETF category from etfdb.com  (fast path, if use_category_fast_path - name-similarity match via Claude)
  2. ETF Database Themes table     (fallback if category alone is ambiguous)

Matching is delegated to Claude (model/prompt configured in map_etf_asset_class.toml).
The models and their differences are in the [capital_models.<Name>] tables of map_etf_asset_class.toml.
For each model, writes the ETF map and portfolio_by_Asset_class_<Positions date>.xlsx - the input of
run_montecarlo_simulation.py.

Requirements:
    pip install playwright anthropic openpyxl
    playwright install chromium

Usage:
    python map_etf_asset_class.py                     # maps every model in map_etf_asset_class.toml
    python map_etf_asset_class.py --capm jpm          # maps one model (case is ignored)
    python map_etf_asset_class.py --tickers SPY QQQ   # classify these tickers only - no files are written
"""

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, cast
import pandas as pd
import anthropic
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
from configuration_manager_class import ConfigurationManager
from fin_shared.find_most_recent import find_most_recent
from fin_shared.custom_logger import custom_logger as logger
from fin_shared.utilities import clean_excel_text, start_run_log
from claude_model_manager import ClaudeModelManager, ModelSelectionError
from etf_mapping_merge import ask_keep_new_mapping, ask_reuse_existing_mappings, apply_fixed_mappings, merge_mappings, KeepNewMapping

BASE_RESULT_FIELDS = [ "Ticker", "Category", "AssetClass", "Confidence", "Reasoning", "MatchStep" ]
CAPITAL_MODELS_SECTION = "capital_models"  # [capital_models.<Name>] tables of map_etf_asset_class.toml

# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class ETFData:
    Ticker:   str
    Category: str = ""
    Themes:   dict[str, str] = field(default_factory=dict)
    Error:    str = ""


@dataclass
class ClassificationResult:
    Ticker:       str
    Category:     str
    Themes:       dict[str, str]
    AssetClass:   str | None
    Confidence:   str
    Reasoning:    str
    MatchStep:    str   # "rules" | "category" | "themes" | "unmatched"


@dataclass(frozen=True)
class MappingModel:
    """Settings of one capital markets model - a [capital_models.<Name>] table of map_etf_asset_class.toml"""
    name:                   str
    model_label:            str   # model name in the prompts
    model_long_label:       str   # model name at its first mention in the system prompt
    stats_file_prefix:      str   # statistics file, relative to input_directory - its asset classes are the valid answers
    stats_sheet_name:       str
    output_directory:       str   # ETF map and portfolio_by_Asset_class files
    output_file_prefix:     str   # ETF map file
    fixed_mappings:         dict[str, str]  # tickers never sent to Claude
    use_category_fast_path: bool  # ask with the ETF category only first
    result_columns:         list[str]  # column order of a new ETF map file
    list_note:              str   # model-specific text in the system prompt
    extra_guidance:         str   # model-specific text in the system prompt


def load_mapping_models(config_manager: ConfigurationManager, capm: str | None) -> list[MappingModel]:
    """All the models in the configuration, in order - or only the model named by capm (case is ignored)"""
    model_lst = [MappingModel(name=name, **model_config)
                 for name, model_config in config_manager.full_config[CAPITAL_MODELS_SECTION].items()]
    if capm is None:
        return model_lst
    selected_lst = [model for model in model_lst if model.name.lower() == capm.lower()]
    if not selected_lst:
        logger.error(f"Unknown capital model {capm!r} - use one of: {[model.name for model in model_lst]}")
        sys.exit(1)
    return selected_lst


def get_claude_model(config_manager: ConfigurationManager) -> str:
    """Helper to resolve the Claude model to use from config, with error handling."""
    model_manager = ClaudeModelManager(config_manager)
    try:
        selected_model = model_manager.resolve_model()
        logger.info(f"Using Claude model: {selected_model}")
        return selected_model
    except ModelSelectionError as e:
        logger.error(f"[error] {e}")
        sys.exit(1)


class MapETFToAssetClass:
    """ MAP ETF positions to the Asset Classes of one capital markets model."""
    def __init__(self, config_manager: ConfigurationManager, mapping_model: MappingModel) -> None:
        self.config_manager = config_manager
        self.config = self.config_manager.get_class_config(self.__class__.__name__)
        self.mapping_model = mapping_model
        self.input_directory = str(config_manager.resolve_path(self.config["input_directory"]))
        self.output_directory = str(config_manager.resolve_path(mapping_model.output_directory))
        self.output_file_prefix = mapping_model.output_file_prefix
        self.maps_date_format = self.config["maps_date_format"]
        # Tickers whose asset class is set in the config and never sent to Claude (e.g. individual stocks such as BRK.B)
        self.fixed_mappings: dict[str, str] = dict(mapping_model.fixed_mappings)
        self.reuse_existing = True  # set by get_tickers()

        self.positions_file_prefix = str(self.config["positions_file_prefix"])
        self.positions_date_format = str(self.config["positions_date_format"])
        # Read the existing mapped tickers to avoid re-processing
        self.mapped_file, self.mapped_date_str = find_most_recent(
            self.output_directory,
            filename_prefix=self.output_file_prefix,
            date_format=self.maps_date_format,
        )
        if self.mapped_file:
            logger.info(f"Most recent mapped file: {self.mapped_file} (date: {self.mapped_date_str})")
        else:
            logger.info(f"No existing mapped file found with prefix '{self.output_file_prefix}' in {self.output_directory}")

        return None
    

    # ── Find unmapped tickers in Positions ──────────────────────────────────────────

    def get_tickers(self, reuse_existing: bool = True) -> tuple[list[str], str, str]:
        """Tickers to classify (fixed mappings excluded): only the unmapped ones when reuse_existing, else every ticker in the positions file"""
        self.reuse_existing = reuse_existing

        positions_file, date_str = find_most_recent(
            self.input_directory,
            filename_prefix=self.positions_file_prefix.rstrip("*."),
            date_format=self.positions_date_format,
        )
        logger.info(f"Most recent positions file: {positions_file} (date: {date_str})")
        if not positions_file:
            logger.error(f"No positions file found with prefix '{self.positions_file_prefix}' in {self.input_directory}")
            sys.exit(1)

        # Load tickers from positions file
        try:
            df = clean_excel_text(pd.read_excel(positions_file, header=0, usecols=["Ticker"], engine="openpyxl"))
            position_tickers = df["Ticker"].dropna().astype(str).str.strip().tolist()
            position_tickers = [t for t in position_tickers if t.lower() not in ['total', 'cash']]
            logger.info(f"Loaded position tickers:\n{position_tickers}")
        except Exception as e:        
            logger.info(f"Error loading tickers from {positions_file}: {e}")
            sys.exit(1)
        
        # Load mapped tickers from the existing results file to avoid re-mapping them.
        try:
            if self.mapped_file:
                self.df_mapped = clean_excel_text(pd.read_excel(self.mapped_file, header=0, engine="openpyxl"))
                # Mapped tickers are those already present in the results file, where the 'Asset_class' column is not empty.
                mapped_tickers = cast(pd.DataFrame, self.df_mapped[self.df_mapped["Asset_class"].notna()])["Ticker"].str.strip().tolist()
                logger.info(f"Loaded mapped tickers:\n{mapped_tickers}")
                if not reuse_existing:
                    logger.info("Refresh requested: re-classifying every ticker in the positions file")
                    mapped_tickers = []
            else:
                mapped_tickers = []
            tickers_to_map = [t for t in position_tickers if t not in mapped_tickers and t not in self.fixed_mappings]
        except Exception as e:
            logger.info(f"Error loading mapped tickers from {self.mapped_file}: {e}")
            sys.exit(1)

        if not tickers_to_map:  # All tickers in positions file are already mapped.
            logger.info(f"No unmapped tickers found in {positions_file} - {len(position_tickers)} total.")
        else:
            logger.info(f"Found {len(tickers_to_map)} unmapped tickers in {positions_file} (out of {len(position_tickers)} total).")
        return tickers_to_map, positions_file.name, date_str  
    
    
    def dedupe_results(self, in_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int, bool]:
        """
        Check for mismatched (different asset classes) - and unmapped (empty asset class) tickers in the results DataFrame.
        Use cases:
        1. if there are tickers with only empty asset classes, leave the entries, but report error for manual review, 
        2. If there are duplicate tickers with different asset classes, log an error and return a flag indicating a dupe error, along with the duplicated entries for manual review. This indicates a data issue that needs to be resolved manually in the map_etf_Asset_class function before re-running the script, as it may lead to duplicate entries in the output file.    
        3. If there are duplicate tickers with the same asset class, keep the last one and drop the rest. Also drop any entries with the same ticker but empty asset class, if they exist.    

        Incorrect rows are removed from the output DataFrame and collected in a dupe_df for reporting. Asset class is set to:
        "UNMAPPED": No entry for the ticker has an asset class value (all are empty)
        "EMPTY": The ticker has one (or more)   entries with an empty asset class, but at least one entry with a non-empty asset class 
        "EXTRA": Multiple entries with the same ticker have the same non-empty asset class (keep only one, mark the rest as EXTRA)
        "MISMATCHED": 2 or more entries with the same ticker have different non-empty asset classes
        The function returns the cleaned output DataFrame, the dupe_df for reporting, and a count of dupe errors found. The

        dupe_error_count counts the number of tickers for which there are mismatched or unmapped entries, with the exception of tickers 
        that have both multiple entries with the same non-empty asset class and entries with empty asset class
        In this case, dupe_error_count += 2 for this ticker (1 for dupe identical asset class entries, 1 for empty asset class entries)

        """
        dupe_error_count = 0
        fatal_dupe_error_flag = False
        dupe_df = pd.DataFrame(columns=in_df.columns)
        out_df = in_df.copy(deep=True)

        if in_df["Ticker"].duplicated().any(): 
            duplicated_tickers = in_df[in_df["Ticker"].duplicated()]["Ticker"].tolist()
            logger.info(f"Duplicate tickers found in combined results: {duplicated_tickers}. Attempting to resolve duplicates ...")  
            # for each duplicated ticker, check if the Asset_class is the same for all entries with that ticker. If not, log a warning.
            for ticker in set(duplicated_tickers):
                ticker_entries = cast(pd.DataFrame, in_df[in_df["Ticker"] == ticker]).copy(deep=True)
                # list unique non-empty asset classes for this ticker
                asset_class_ser = cast(pd.Series, ticker_entries["Asset_class"])
                dupe_Asset_classes = cast(pd.Series, asset_class_ser[
                    asset_class_ser.notna() & (asset_class_ser != "")
                ]).unique()
                #  count how many entries have empty asset class for this ticker
                empty_Asset_classes_count = int(asset_class_ser.isna().sum() + (asset_class_ser == "").sum())
                if len(dupe_Asset_classes) == 0:  # Use case 1
                    dupe_error_count += 1
                    fatal_dupe_error_flag = True  # This indicates a data issue that needs to be resolved manually
                    # move all the rows with this ticker to the dupe_df for reporting, and drop them from the out_df
                    # Assign Category UNMAPPED to these entries in the dupe_df 
                    ticker_entries.loc[:, "Asset_class"] = "UNMAPPED"
                    dupe_df = pd.concat([dupe_df, ticker_entries], ignore_index=True)
                    out_df = cast(pd.DataFrame, out_df[out_df["Ticker"] != ticker])
                    logger.error (f"Ticker {ticker} is UNMAPPED")
                elif len(dupe_Asset_classes) > 1:  # Use case 2
                    dupe_error_count += 1  
                    fatal_dupe_error_flag = True  # This indicates a data issue that needs to be resolved manually
                    # move all the rows with this ticker to the dupe_df for reporting, and drop them from the out_df
                    ticker_entries.loc[:, "Asset_class"] = "MISMATCHED" # 
                    dupe_df = pd.concat([dupe_df, ticker_entries], ignore_index=True)
                    out_df = cast(pd.DataFrame, out_df[out_df["Ticker"] != ticker])
                    logger.error(f"Ticker {ticker} is MISMATCHED: multiple different asset classes: {dupe_Asset_classes}")
                elif len(dupe_Asset_classes) == 1:  # Use case 3  - Not fatal
                    if empty_Asset_classes_count > 0:
                        dupe_error_count += 1  
                        # move the rows with empty asset class for this ticker to the dupe_df for reporting, and drop them from the out_df
                        empty_entries = cast(pd.DataFrame, ticker_entries[ticker_entries["Asset_class"].isna() | (ticker_entries["Asset_class"] == "")]).copy(deep=True)
                        empty_entries.loc[:, "Asset_class"] = "EMPTY" 
                        dupe_df = pd.concat([dupe_df, empty_entries], ignore_index=True)
                        out_df = cast(pd.DataFrame, out_df[~((out_df["Ticker"] == ticker) & (out_df["Asset_class"].isna() | (out_df["Asset_class"] == "")))])
                        logger.warning(f"Ticker {ticker} has {empty_Asset_classes_count} entries with empty asset class that will be dropped.")
                    # also move the non-empty duplicate entries to the dupe_df for reporting, and mark them as EXTRA, then drop them from the out_df
                    # Keep the last entry in out_df, and mark the rest as EXTRA in the dupe_df
                    non_empty_entries = cast(pd.DataFrame, ticker_entries[ticker_entries["Asset_class"].notna() & (ticker_entries["Asset_class"] != "")]).copy(deep=True)
                    if len(non_empty_entries) > 1:
                        dupe_error_count += 1
                        extra_entries = non_empty_entries.iloc[:-1].copy()
                        extra_entries.loc[:, "Asset_class"] = "EXTRA"
                        dupe_df = pd.concat([dupe_df, extra_entries], ignore_index=True)
                        out_df = cast(pd.DataFrame, out_df[~((out_df["Ticker"] == ticker) & (out_df.index.isin(extra_entries.index)))])
                        logger.warning(f"Ticker {ticker} has {len(extra_entries)} duplicate entries with the same asset class that will be dropped.")

        return out_df, dupe_df, dupe_error_count, fatal_dupe_error_flag


    def save_results(self, results: list[ClassificationResult], keep_new: KeepNewMapping = ask_keep_new_mapping) -> str:
        """ Merge classification results into the existing mappings (see merge_mappings) and save them.
        Re-use: the new mappings are added to the existing file. Refresh, or no existing file: new file with today's date.
        keep_new decides, for each ticker whose new asset class differs from the existing one, which mapping is kept. """
        if not results:
            logger.warning("No new results to save.")
            return ""
        previous_map_flag = True if self.mapped_file else False

        date_str = time.strftime(self.maps_date_format)  # Today's date
        if previous_map_flag and self.reuse_existing:
            result_file = str(self.mapped_file)
            logger.info(f"Adding new mappings to existing file: {result_file}")
        else:
            result_file = str(Path(self.output_directory) / f"{self.output_file_prefix}_{date_str}.xlsx")
            logger.info(f"Creating new mappings file: {result_file}")

        # Keep output schema stable even though dataclass attributes are capitalized.
        new_results_df = pd.DataFrame([
            {
                "Ticker": r.Ticker,
                "category": r.Category,
                "themes": r.Themes,
                "Asset_class": r.AssetClass,
                "confidence": r.Confidence,
                "reasoning": r.Reasoning,
                "match_step": r.MatchStep,
            }
            for r in results
        ], columns=self.mapping_model.result_columns)
        # Make sure that new_results_df has the same columns as the existing mapped file, if it exists, to avoid issues when appending.
        if previous_map_flag:
                missing_cols = set(self.df_mapped.columns) - set(new_results_df.columns)
                for col in missing_cols:
                    new_results_df[col] = ""  # Add missing columns with empty values
                new_results_df = cast(pd.DataFrame, new_results_df[self.df_mapped.columns])  # Reorder columns to match existing file
                new_results_df = merge_mappings(self.df_mapped, new_results_df, keep_new)

        new_results_df = apply_fixed_mappings(new_results_df, self.fixed_mappings)

        # check that all entries in new_results_df are unique by ticker, to avoid duplicates in the output file
        deduped_result_df, duplicates_df, dupe_error_count,fatal_error_flag = self.dedupe_results(new_results_df)

        # Save the successfully deduped results first, even if some tickers need manual review.
        try:
            deduped_result_df.to_excel(result_file, index=False, engine="openpyxl")
            logger.info(f"Results saved → {result_file}")
        except Exception as e:
            logger.error(f"Error saving results to {result_file}: {e}")

        if fatal_error_flag > 0:
            logger.error(f"{dupe_error_count} Mismatched - or unmatched - tickers found in results: fix the map_etf_Asset_class MANUALLY and re-run this script")
            tmp = cast(pd.DataFrame, duplicates_df[duplicates_df["Asset_class"] == "MISMATCHED"])
            if len(tmp) > 0:
                logger.error(f"Mismatched tickers and their asset classes:\n{tmp[['Ticker', 'Asset_class']]}")
            tmp = cast(pd.DataFrame, duplicates_df[duplicates_df["Asset_class"] == "UNMAPPED"])
            if len(tmp) > 0:
                # just print each ticker once
                tmp = tmp.drop_duplicates(subset=["Ticker"])
                logger.error(f"Unmapped tickers:\n{tmp[['Ticker', 'Asset_class']]}")
            sys.exit("-- Exit due Mismatched or unmapped ETFs that require manual fix")

        return result_file

# ── Scraper ───────────────────────────────────────────────────────────────────
class ETFDataScraper:

    def __init__(self, config_manager: ConfigurationManager) -> None:
        self.config_manager = config_manager
        self.config = self.config_manager.get_class_config(self.__class__.__name__)   
        self.url_template = self.config["etfdb_url_template"]     
        self.wait_s    = self.config["page_load_wait_s"]
        self.timeout   = self.config["timeout_ms"]
        self.headless  = self.config["headless"]        
        return None
    

    def scrape_etf(self, ticker: str) -> ETFData:
        """Use Playwright to fetch category and themes from etfdb.com."""
        ticker_url  = self.url_template.replace("{ticker}", ticker.upper())

        data = ETFData(Ticker=ticker)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1440, "height": 900},
            )
            page = context.new_page()
            themes: dict[str, str] = {}

            try:
                page.goto(ticker_url, wait_until="domcontentloaded", timeout=self.timeout)
                time.sleep(self.wait_s)

                # ── Category (top profile section) ──────────────────────────────
                # etfdb renders "ETF Database Category" as a labeled field in the
                # vitals / profile table near the top of the page.
                category = ""

                def extract_category_value(text: str) -> str:
                    """Return only the category value, not the 'Category:' label."""
                    if not text:
                        return ""
                    t = " ".join(text.split()).strip()
                    m = re.search(r"(?:ETF\s+Database\s+)?Category\s*:\s*(.+)$", t, re.IGNORECASE)
                    if m:
                        return m.group(1).strip()
                    return "" if t.lower() in {"category", "category:", "etf database category", "etf database category:"} else t

                for sel in [
                    "td:has-text('ETF Database Category') + td",
                    "th:has-text('Category') + td",
                    "[data-th='Category']",
                    "span:has-text('Category')",
                ]:
                    try:
                        loc = page.locator(sel).first
                        if loc.count() > 0:
                            raw = (loc.text_content(timeout=3000) or "").strip()
                            category = extract_category_value(raw)

                            # If selector matched only the label (e.g., "Category:"),
                            # parse the nearest row/container where value appears on same line.
                            if not category:
                                for container_xpath in [
                                    "xpath=ancestor::tr[1]",
                                    "xpath=ancestor::li[1]",
                                    "xpath=ancestor::div[1]",
                                ]:
                                    container = loc.locator(container_xpath).first
                                    if container.count() == 0:
                                        continue
                                    container_text = (container.inner_text() or "").strip()
                                    category = extract_category_value(container_text)
                                    if category:
                                        break

                            if category:
                                break
                    except Exception:
                        pass

                # Broader fallback: scan all table cells for a "Category" label
                if not category:
                    rows = page.locator("tr").all()
                    for row in rows:
                        cells = row.locator("td,th").all_text_contents()
                        if len(cells) >= 2 and "category" in cells[0].lower():
                            category = cells[1].strip()
                            break

                data.Category = category

                # ── ETF Database Themes table ────────────────────────────────────

                # The "ETF Database Themes" section has a table/list of theme tags.
                # Common patterns: a <table> or <ul> following an h* "ETF Database Themes".
                try:
                    # Find the section header
                    section = page.locator(
                        "h3:has-text('ETF Database Themes'), "
                        "h3:has-text('ETF Database Themes'), "
                        "h4:has-text('ETF Database Themes'), "
                        "th:has-text('ETF Database Themes')"
                    ).first

                    if section.count() > 0:
                        # Grab the next sibling table or list
                        parent = section.locator("xpath=..").first
                        # Preferred: parse row-wise key/value pairs.
                        for tr in parent.locator("tr").all():
                            cells = [c.strip() for c in tr.locator("td,th").all_text_contents() if c.strip()]
                            if len(cells) >= 2:
                                key = cells[0].rstrip(":").strip()
                                value = cells[1].strip()
                                if key and value:
                                    themes[key] = value

                        # Fallback: parse flat sequence as key/value pairs.
                        if not themes:
                            flat = [t.strip() for t in parent.locator("td, li").all_text_contents() if t.strip()]
                            for i in range(0, len(flat) - 1, 2):
                                themes[flat[i].rstrip(":").strip()] = flat[i + 1].strip()

                    # Fallback: find any table row that mentions "Theme"
                    if not themes:
                        for row in page.locator("tr").all():
                            cells = row.locator("td,th").all_text_contents()
                            if len(cells) >= 2 and "theme" in cells[0].lower():
                                clean = [c.strip() for c in cells if c.strip()]
                                for i in range(0, len(clean) - 1, 2):
                                    key = clean[i].rstrip(":").strip()
                                    value = clean[i + 1].strip()
                                    if key and value:
                                        themes[key] = value
                                break
                        

                    # Second fallback: look for links/tags inside a themes-labelled div
                    if not themes:
                        div = page.locator(
                            "div:has-text('ETF Database Themes')"
                        ).last
                        if div.count() > 0:
                            raw_text = [
                                a.strip()
                                for a in div.locator("a, span, td").all_text_contents()
                                if a.strip() and "ETF Database Themes" not in a
                            ]

                            # Preferred path: each entry may contain a full line
                            # where first/second text elements are key/value.
                            for line in raw_text:
                                parts = [p.strip() for p in line.splitlines() if p.strip()]
                                if len(parts) >= 2:
                                    themes[parts[0].rstrip(":").strip()] = parts[1].strip()

                            # Fallback: flat list interpreted as key/value/value triplets.
                            # In this block, the value is repeated; keep only the first value.
                            if not themes:
                                for i in range(0, len(raw_text) - 2, 3):
                                    key = raw_text[i].rstrip(":").strip()
                                    value = raw_text[i + 1].strip()
                                    if key and value:
                                        themes[key] = value

                except Exception as e:
                    data.Error = f"themes scrape error: {e}"

            except PlaywrightTimeout:
                data.Error = f"Timeout loading {ticker_url}"
            except Exception as e:
                data.Error = str(e)
            finally:
                browser.close()

                # Cap to avoid noise
                data.Themes = dict(list(themes.items())[:20])

            return data



# ── Claude classifier ─────────────────────────────────────────────────────────

class ClaudeClassifier:
    """
    Use Claude to classify ETFs to the asset classes of one capital markets model based on category and themes.
    Returns (Asset_class, confidence, reasoning, match_step).
    match_step is "rules", "category", "themes", or "unmatched".
    """
    def __init__(self, config_manager: ConfigurationManager, mapping_model: MappingModel) -> None:
        self.config_manager = config_manager
        self.mapping_model = mapping_model
        self.config = self.config_manager.get_class_config(self.__class__.__name__)          
        self.client  = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
        self.max_tokens = self.config["max_tokens"]
        self.request_delay_s   = self.config.get("request_delay_s", 1)      # polite delay between ETF requests

        self.prompt_cfg = self.config_manager.get_class_config("Prompts")
        # {model_label} is filled in now; the user prompts keep {ticker}, {category}, ... for str.format()
        self.system_prompt = (self.prompt_cfg["system_prompt"].replace("{model_long_label}", mapping_model.model_long_label)
                              .replace("{model_label}", mapping_model.model_label))
        self.full_match_prompt = self.prompt_cfg["full_match"].replace("{model_label}", mapping_model.model_label)
        self.category_match_prompt = self.prompt_cfg["category_match"].replace("{model_label}", mapping_model.model_label)
        self.categories = self._get_categories()

        try:
            self.claude_model = get_claude_model(config_manager)
            logger.info(f"Using Claude model: {self.claude_model}")
        except ModelSelectionError as e:
            logger.error(f"[error] {e}")
            sys.exit(1)
            return None
        
        # Insert the model's categories and model-specific text into the system prompt (str.replace: the prompt has JSON braces)
        self.system_prompt = (self.system_prompt.replace("{categories}", ", ".join(self.categories))
                              .replace("{list_note}", mapping_model.list_note)
                              .replace("{extra_guidance}", mapping_model.extra_guidance))
        logger.info(f"System prompt after inserting {mapping_model.model_label} categories:\n{self.system_prompt}")

    @staticmethod
    def _first_matching_rule( rules: list[tuple[bool, str, str]] ) -> tuple[str | None, str]:
        for condition, Asset_class, reason in rules:
            if condition:
                return Asset_class, reason
        return None, ""
    
    def _get_categories(self) -> List[str]:
        # Find the most recent stats file of the model to extract the list of valid asset classes for prompt injection.
        label = self.mapping_model.model_label
        stats_directory = self.config_manager.resolve_path(self.config_manager.get_class_config("MapETFToAssetClass")["input_directory"])
        stats_file, date_str = find_most_recent(
            str(stats_directory),
            filename_prefix=self.mapping_model.stats_file_prefix.rstrip("*."),
            date_format=self.config["stats_date_format"])
        if not stats_file:
            logger.error(f"No {label} stats file found with prefix '{self.mapping_model.stats_file_prefix}' in {stats_directory}")
            sys.exit(1)
        logger.info(f"Most recent {label} stats file: {stats_file} (date: {date_str})")
        try:
            stats_df = clean_excel_text(pd.read_excel(stats_file, sheet_name=self.mapping_model.stats_sheet_name, header=0, index_col=0, engine="openpyxl"))
            idx = stats_df.index.tolist()
            logger.info(f"Extracted {label} asset classes for prompt injection:\n{idx}")
        except Exception as e:
            logger.error(f"Error extracting {label} categories from {stats_file}: {e}")
            sys.exit(1)
        
        return idx  

        
    def _rule_based_Asset_class(self, etf_data: ETFData) -> tuple[str | None, str]:
        """Deterministic mapping using category and themes key/value semantics."""
        category = (etf_data.Category or "").lower()
        themes_text = " ".join( f"{k} {v}" for k, v in etf_data.Themes.items() if k or v ).lower()
        etf_text = " ".join([category, themes_text])

        def has(*terms: str) -> bool:
            """Helper to check if any of the given terms are present in the combined ETF text."""
            return any(term in etf_text for term in terms)

        # Set flags for common attributes to simplify rule conditions.
        flags = {
            "is_equity": has("equity", "equities", "stock", "stocks"),
            "is_bond": has("bond", "bonds", "treasury", "credit", "municipal", "muni", "tips"),
            "is_foreign": has("foreign", "international", "ex-us", "ex u.s", "non-us", "non us", "developed markets"),
            "is_emerging": has("emerging", "emrg", "em "),
        }

        # First apply direct rules that can be triggered by category or themes alone, without needing to distinguish equity vs bond.
        direct_rules = [
            (has("cash", "money market"), "Cash", "Rule match: cash/money-market"),
            (has("real estate", "reit"), "Real Estate", "Rule match: real estate/REIT"),
            (has("commodity", "commodities", "gold", "silver"), "Commodities", "Rule match: commodity exposure"),
            (has("inflation") and not flags["is_bond"], "Inflation", "Rule match: inflation exposure"),
        ]
        Asset_class, reason = self._first_matching_rule(direct_rules)
        if Asset_class:
            return Asset_class, reason

        # Next, apply rules that depend on whether it's an equity or bond fund, using the flags set above.
        if flags["is_bond"]:
            bond_rules = [
                (has("tips", "inflation-protected", "inflation protected"), "US Infl Protected Bonds", "Rule match: TIPS/inflation-protected bonds"),
                (has("municipal", "muni", "tax-exempt", "tax exempt"), "US Tax-Exempt Bonds", "Rule match: municipal/tax-exempt bonds"),
                (has("high yield", "high-yield", "junk"), "US High Yield Bonds", "Rule match: high-yield bonds"),
                (flags["is_emerging"] and (flags["is_foreign"] or has("sovereign", "emerging markets")), "Non-US Emrg Bonds", "Rule match: emerging-markets bonds"),
                (flags["is_foreign"] or has("international bond", "global bond", "non-us bond"), "Non-US Dev Bonds", "Rule match: non-US developed bonds"),
                (has("short", "1-3 year", "1-5 year"), "US Txbl Short Term Bonds", "Rule match: short-term taxable bonds"),
                (has("intermediate", "int term", "7-10 year"), "US Txbl Int Term Bonds", "Rule match: intermediate-term taxable bonds"),
                (has("long", "20+ year", "long-term"), "US Txbl Long Term Bonds", "Rule match: long-term taxable bonds"),
            ]
            Asset_class, reason = self._first_matching_rule(bond_rules)
            if Asset_class:
                return Asset_class, reason

        if flags["is_equity"]:
            is_us_equity = not (flags["is_foreign"] or flags["is_emerging"])
            equity_rules = [
                (has("large cap", "large-cap") and has("growth") and is_us_equity, "US Large Cap Growth", "Rule match: US large-cap growth"),
                (has("large cap", "large-cap") and has("value") and is_us_equity, "US Large Cap Value", "Rule match: US large-cap value"),
                (has("mid cap", "mid-cap") and has("growth") and is_us_equity, "US Mid Cap Growth", "Rule match: US mid-cap growth"),
                (has("mid cap", "mid-cap") and has("value") and is_us_equity, "US Mid Cap Value", "Rule match: US mid-cap value"),
                (has("small cap", "small-cap") and has("growth") and is_us_equity, "US Small Cap Growth", "Rule match: US small-cap growth"),
                (has("small cap", "small-cap") and has("value") and is_us_equity, "US Small Cap Value", "Rule match: US small-cap value"),
                (flags["is_emerging"], "Non-US Emrg Stk", "Rule match: emerging-markets equity"),
                (flags["is_foreign"] or has("developed"), "Non-US Dev Stk", "Rule match: non-US developed equity"),
            ]
            return self._first_matching_rule(equity_rules)

        return None, ""


    def _classify_with_claude(self, etf_data: ETFData) -> tuple[str | None, str, str, str]:
        # ── Step 1: deterministic rules for obvious mappings ───────────────────
        logger.info(f"classify_with_claude:  {etf_data}")
        # rule_Asset_class, rule_reason = self._rule_based_Asset_class(etf_data)
        # if rule_Asset_class:
        #     return rule_Asset_class, "high", rule_reason, "rules"

        # ── Step 2: category-only (fast path) ────────────────────────────────────
        if self.mapping_model.use_category_fast_path and etf_data.Category:
            user_msg = self.category_match_prompt.format(
                ticker=etf_data.Ticker,
                category=etf_data.Category,
            )
            result = self._call_claude(user_msg)
            if result and result.get("asset_class") and result.get("confidence") != "low":
                return (
                    result["asset_class"],
                    result["confidence"],
                    result.get("reasoning", ""),
                    "category",
                )

        # ── Step 3: full context (themes fallback) ───────────────────────────────
        themes_str = ", ".join(
            f"{k}: {v}" for k, v in etf_data.Themes.items()
        ) if etf_data.Themes else "(none found)"

        # Keep compatibility with prompts that still reference {region}.
        region_hint = etf_data.Themes.get("Region (General)") or etf_data.Themes.get("Region (Specific)") or "(not found in themes)"
        user_msg = self.full_match_prompt.format(
            ticker=etf_data.Ticker,
            category=etf_data.Category or "",
            region=region_hint,
            themes=themes_str,
        )
        result = self._call_claude( user_msg)
        if result and result.get("asset_class"):
            return (
                result["asset_class"],
                result.get("confidence", "low"),
                result.get("reasoning", ""),
                "themes",
            )
        else:
            logger.info(f"  [warn] Claude could not classify {etf_data.Ticker} with category or themes")
            logger.info(f"user_msg:\n{user_msg}")

        return None, "none", "Claude could not determine a match.", "unmatched"


    def _call_claude(self, user_msg: str ) -> dict | None:
        """Call the Claude API and parse the JSON response."""
        response_text = ""
        try:
            response = self.client.messages.create(
                model=self.claude_model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            # Extract text from the first TextBlock in response content
            response_text = next(
                (block.text for block in response.content if block.type == "text"),
                None
            )
            if response_text is None:
                raise ValueError("No text content in response")
            response_text = response_text.strip()

            # Strip markdown code fences if present
            response_text = response_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(response_text)

        except json.JSONDecodeError as e:
            logger.info(f"  [warn] JSON parse error: {e}  Raw: {response_text[:200] if response_text else 'None'}")
            return None
        except anthropic.APIError as e:
            logger.info(f"  [error] Claude API error: {e}")
            return None
        

    def run(self,etf_scraper,tickers_to_map: list[str]) -> list[ClassificationResult]:
        """ Run the classification process for a list of tickers, including scraping and Claude classification.
        Returns a list of ClassificationResult objects. """
        
        results : list[ClassificationResult] = []
        unmatched_count = 0

        for i, ticker in enumerate(tickers_to_map):
            ticker = ticker.upper()
            logger.info(f"[{i+1}/{len(tickers_to_map)}] {ticker}")

            # 1 — Scrape etfdb.com
            logger.info(f"  Scraping etfdb.com…")
            etf_data = etf_scraper.scrape_etf(ticker)
            if etf_data.Error:
                logger.warning(f"{etf_data.Error}")

            logger.info(f"  Category : {etf_data.Category or '(none)'}")
            theme_items = list(etf_data.Themes.items())
            theme_preview = ", ".join(f"{k}: {v}" for k, v in theme_items[:5]) if theme_items else "(none)"
            logger.info(f"  Themes   : {theme_preview}{'…' if len(theme_items) > 5 else ''}")

            # 2 — Classify with Claude
            logger.info(f"  Classifying…")
            Asset_class, confidence, reasoning, step = self._classify_with_claude( etf_data )

            result = ClassificationResult(
                Ticker=ticker,
                Category=etf_data.Category,
                Themes=etf_data.Themes,
                AssetClass=Asset_class,
                Confidence=confidence,
                Reasoning=reasoning,
                MatchStep=step,
            )
            results.append(result)

            if step == "unmatched":
                print_unmatched(result)
            else:
                icon = "✓" if Asset_class else "✗"
                logger.info(f"  {icon} {Asset_class or 'UNMATCHED'}  [{confidence}]  via {step}")
                logger.info(f"    → {reasoning}")

            if step == "unmatched":
                unmatched_count += 1
                # if unmatched_count >= 3:
                #     logger.info("\nStopping early: reached 3 unmatched ETFs.")
                #     break

            # Polite delay between ETFs
            if i < len(tickers_to_map) - 1:
                time.sleep(self.request_delay_s)

        return results


# ── Output helpers ────────────────────────────────────────────────────────────

unmatched_etfs = []  # Collect unmatched ETF messages for later review.

def print_unmatched(result: ClassificationResult):
    """ Nicely format unmatched results for easier debugging and prompt iteration.
    Save this message and output at program completion for review for all unmatched ETFs. """
    themes_text = ", ".join(f"{k}: {v}" for k, v in result.Themes.items()) if result.Themes else "(none)"
    unmatched_msg = (
        "\n" + "═" * 60 + "\n"
        f"  ⚠  UNMATCHED: {result.Ticker}\n"
        f"  Category : {result.Category or '(none)'}\n"
        f"  Themes   : {themes_text}\n"
        f"  Reasoning: {result.Reasoning}\n"
        + "═" * 60 + "\n"
    )
    unmatched_etfs.append(unmatched_msg)
    logger.info(unmatched_msg)

def map_positions_to_Asset_classes(positions_file: str, etf_Asset_class_map_file: str, date_str: str, fixed_mappings: dict[str, str] | None = None) -> str:
    """Map the Positions to their asset classes, aggregate market values by asset class, save to output file, and print summary of asset class distribution."""
    try:
        positions_df = clean_excel_text(pd.read_excel(positions_file, header=0, engine="openpyxl"))
        # remove the "Total" row if it exists, which can interfere with mapping and aggregation
        if positions_df["Ticker"].str.lower().eq("total").any():
            positions_df = positions_df[~positions_df["Ticker"].str.lower().eq("total")]
        logger.info(f"Total Market value in positions file: ${positions_df['Market Value'].sum():,.0f}")
        map_df = apply_fixed_mappings(clean_excel_text(pd.read_excel(etf_Asset_class_map_file, header=0, engine="openpyxl")), fixed_mappings or {})
        logger.info(f"Mapping positions to asset classes using positions file: {positions_file}, map file: {etf_Asset_class_map_file}")
        logger.info(f"{len(positions_df)} positions found, {len(map_df)} mapped ETFs found")
        merged_df = positions_df.merge(map_df[["Ticker", "Asset_class"]], on="Ticker", how="left")
        merged_df["Asset_class"] = merged_df["Asset_class"].fillna("UNMAPPED")
        # List any tickers in positions that did not get mapped to an asset class, for review
        unmapped_tickers = merged_df[merged_df["Asset_class"] == "UNMAPPED"]["Ticker"].tolist()
        if unmapped_tickers:
            logger.info(f"Unmapped tickers: {', '.join(unmapped_tickers)}")
        logger.info(f"After merging,    {merged_df['Asset_class'].isna().sum()} positions have UNMAPPED asset class")
        logger.info(f"Asset class distribution in merged data:\n{merged_df['Asset_class'].value_counts(dropna=False)}")

        # Aggregate market values by asset class
        agg_df = cast(pd.Series, merged_df.groupby("Asset_class")["Market Value"].sum()).reset_index()

        # Save to output file
        # Saved next to the ETF map of the model - where the Monte Carlo simulation reads it
        output_file = str(Path(etf_Asset_class_map_file).parent / f"portfolio_by_Asset_class_{date_str}.xlsx")
        agg_df.to_excel(output_file, index=False, engine="openpyxl")
        logger.info(f"Portfolio by asset class saved → {output_file}")

        # Print summary of asset class distribution
        logger.info("\nAsset Class Distribution:")
        for _, row in agg_df.iterrows():
            logger.info(f"  {row['Asset_class']}: ${row['Market Value']:,.2f}")
        logger.info(f"  Total: ${agg_df['Market Value'].sum():,.0f}")

        return output_file

    except Exception as e:
        logger.error(f"Error mapping positions to asset classes: {e}")
        sys.exit(1)


# ── Main ──────────────────────────────────────────────────────────────────────

def map_capital_model(config_manager: ConfigurationManager, mapping_model: MappingModel, etf_scraper: ETFDataScraper,
                      cli_ticker_lst: list[str] | None) -> None:
    """Map the ETFs to the asset classes of one capital markets model, and write its portfolio_by_Asset_class file"""
    logger.info(f"==== Capital model: {mapping_model.name} ====")
    unmatched_etfs.clear()  # messages of this model only
    etf_mapper = MapETFToAssetClass(config_manager, mapping_model)
    claude_classifier = ClaudeClassifier(config_manager, mapping_model)

    # 1. Get tickers to classify (either from CLI or from positions file)
    date_str = ""  # date of the positions file - not used for CLI tickers
    if cli_ticker_lst is not None:
        tickers_to_map = [t.upper() for t in cli_ticker_lst]
        logger.info(f"Classifying {len(tickers_to_map)} tickers from command line: {', '.join(tickers_to_map)}")
    else:
        reuse_existing = ask_reuse_existing_mappings(etf_mapper.mapped_file) if etf_mapper.mapped_file else True
        tickers_to_map, positions_file, date_str = etf_mapper.get_tickers(reuse_existing)
        print(f"Found {len(tickers_to_map)} unique tickers from positions file: {positions_file} (as of {date_str})")

    if not tickers_to_map:
        logger.info("No tickers to classify")
    else:  # classify the new tickers
        # 2. Classify the tickers with Claude (with scraping in same loop)
        results = claude_classifier.run(etf_scraper, tickers_to_map)

        # 3 — Save results (skip for ad-hoc CLI ticker runs)
        if cli_ticker_lst is not None:
            logger.info("\nSkipping file save because tickers were provided via --tickers.")
        else:
            etf_mapper.save_results(results)

        # 4 — Print unmatched messages (if any) before exit
        if unmatched_etfs:
            logger.info("\nUnmatched ETFs:")
            logger.info("".join(unmatched_etfs))

        # 5 — Summary
        matched   = sum(1 for r in results if r.AssetClass)
        unmatched = len(results) - matched
        logger.info(f"\nSummary: {matched} matched, {unmatched} unmatched out of {len(results)} ETFs.")

    # Map the Positions to their asset classes, aggregate market values by asset class, save to output file, and print
    # summary of asset class distribution - not for ad-hoc CLI ticker runs, which do not read the positions file
    if cli_ticker_lst is None:
        etf_Asset_class_map_file, _ = find_most_recent(etf_mapper.output_directory, etf_mapper.output_file_prefix)
        positions_file, _ = find_most_recent(etf_mapper.input_directory, etf_mapper.positions_file_prefix, etf_mapper.positions_date_format)
        portfolio_by_Asset_class_file = map_positions_to_Asset_classes(str(positions_file), str(etf_Asset_class_map_file), date_str, etf_mapper.fixed_mappings)
        logger.info(f"Done! Portfolio by asset class saved to: {portfolio_by_Asset_class_file}")


def main(cmd_line: list[str]) -> None:
    start_run_log(Path(cmd_line[0]).stem)  # one log file for each run, in src/Logs/
    parser = argparse.ArgumentParser(description="Map ETFs to the asset classes of each capital markets model.")
    parser.add_argument("--tickers", nargs="+", help="Override ticker list from config")
    parser.add_argument("--capm", help="Map one capital markets model only, e.g. morningstar or jpm")
    args = parser.parse_args(cmd_line[1:])
    if args.tickers is not None:
        logger.info(f"Tickers provided via command line: {', '.join(args.tickers)}")

    config_manager = ConfigurationManager(cmd_line[:1])  # the options are read above
    etf_scraper = ETFDataScraper(config_manager)
    for mapping_model in load_mapping_models(config_manager, args.capm):
        map_capital_model(config_manager, mapping_model, etf_scraper, args.tickers)


if __name__ == "__main__":
    main(sys.argv)
    sys.exit("---\nDone!")
