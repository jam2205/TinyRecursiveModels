"""Market Data Analysis Pipeline.

This module provides an end-to-end pipeline for loading market data,
preparing context, and analyzing it using Phi-4 via Ollama API.
"""

import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import pandas as pd
from datetime import datetime

from .ollama_client import OllamaClient, OllamaConfig
from .data_loader import MarketDataLoader, MarketDataConfig


logger = logging.getLogger(__name__)


class MarketDataPipeline:
    """End-to-end pipeline for market data analysis using Phi-4."""

    def __init__(
        self,
        ollama_config: Optional[OllamaConfig] = None,
        data_config: Optional[MarketDataConfig] = None,
        max_context_rows: int = 100
    ):
        """Initialize the pipeline.

        Args:
            ollama_config: Configuration for Ollama client.
            data_config: Configuration for data loader.
            max_context_rows: Maximum rows per dataset to include in context.
        """
        self.ollama = OllamaClient(ollama_config)
        self.loader = MarketDataLoader(data_config)
        self.max_context_rows = max_context_rows

        logger.info("Initialized MarketDataPipeline")

    def _format_dataframe_for_context(
        self,
        df: pd.DataFrame,
        name: str,
        max_rows: Optional[int] = None
    ) -> str:
        """Format a DataFrame for inclusion in the LLM context.

        Args:
            df: DataFrame to format.
            name: Name/description of the data.
            max_rows: Maximum number of rows to include.

        Returns:
            Formatted string representation.
        """
        if df.empty:
            return f"\n{name}: No data available\n"

        # Limit rows if specified
        max_rows = max_rows or self.max_context_rows
        if len(df) > max_rows:
            # Take most recent rows
            df_subset = df.tail(max_rows)
            truncated_msg = f" (showing most recent {max_rows} of {len(df)} rows)"
        else:
            df_subset = df
            truncated_msg = ""

        # Format as markdown table
        context = f"\n## {name}{truncated_msg}\n\n"

        # Add summary statistics if data is large
        if len(df) > 20:
            context += "### Summary Statistics:\n"
            context += df_subset.describe().to_markdown() + "\n\n"
            context += "### Recent Data (tail):\n"
            context += df_subset.tail(10).to_markdown(index=False) + "\n"
        else:
            context += df_subset.to_markdown(index=False) + "\n"

        return context

    def _build_market_context(
        self,
        data: Dict[str, Union[pd.DataFrame, Dict]],
        category_name: str = "Market Data"
    ) -> str:
        """Build a formatted context string from market data.

        Args:
            data: Dictionary of DataFrames or nested dict of DataFrames.
            category_name: Name of the data category.

        Returns:
            Formatted context string.
        """
        context = f"\n{'='*80}\n# {category_name}\n{'='*80}\n"

        if isinstance(data, pd.DataFrame):
            context += self._format_dataframe_for_context(data, category_name)
        elif isinstance(data, dict):
            for name, df in data.items():
                if isinstance(df, pd.DataFrame):
                    context += self._format_dataframe_for_context(
                        df,
                        name.replace("_", " ").title()
                    )
                elif isinstance(df, dict):
                    # Nested dict (e.g., all_data structure)
                    context += self._build_market_context(df, name.upper())

        return context

    def analyze_bonds(
        self,
        nrows: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """Analyze bond market data.

        Args:
            nrows: Number of rows to load from each file.
            custom_prompt: Optional custom analysis prompt.

        Returns:
            Analysis results from Phi-4.
        """
        logger.info("Loading bond market data...")
        bonds_data = self.loader.load_all_bonds(nrows=nrows)

        # Build context
        context = self._build_market_context(bonds_data, "Bond Market Data")

        # Build prompt
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + context
        else:
            prompt = f"""Analyze the following bond market data and provide insights on:
1. Yield curve shape and implications (normal, inverted, flat)
2. Treasury yield levels and trends
3. Bond market volatility (MOVE index)
4. Potential signals for economic conditions

{context}

Provide a comprehensive analysis with actionable insights."""

        system = "You are an expert fixed income analyst specializing in Treasury markets and yield curve analysis."

        logger.info("Generating bond market analysis...")
        return self.ollama.generate(prompt, system=system)

    def analyze_fx(
        self,
        nrows: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """Analyze foreign exchange market data.

        Args:
            nrows: Number of rows to load from each file.
            custom_prompt: Optional custom analysis prompt.

        Returns:
            Analysis results from Phi-4.
        """
        logger.info("Loading FX market data...")
        fx_data = self.loader.load_all_fx(nrows=nrows)

        # Build context
        context = self._build_market_context(fx_data, "Foreign Exchange Data")

        # Build prompt
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + context
        else:
            prompt = f"""Analyze the following foreign exchange data and provide insights on:
1. Dollar strength (DXY) and implications
2. Major currency pair trends (USD/JPY, EUR/USD)
3. Cross-currency relationships and divergences
4. Potential FX regime changes or carry trade dynamics

{context}

Provide a comprehensive analysis with actionable insights."""

        system = "You are an expert FX analyst specializing in currency markets and cross-asset relationships."

        logger.info("Generating FX market analysis...")
        return self.ollama.generate(prompt, system=system)

    def analyze_metals(
        self,
        nrows: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """Analyze precious metals market data.

        Args:
            nrows: Number of rows to load from each file.
            custom_prompt: Optional custom analysis prompt.

        Returns:
            Analysis results from Phi-4.
        """
        logger.info("Loading precious metals data...")
        metals_data = self.loader.load_all_metals(nrows=nrows)

        # Build context
        context = self._build_market_context(metals_data, "Precious Metals Data")

        # Build prompt
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + context
        else:
            prompt = f"""Analyze the following precious metals data and provide insights on:
1. Gold and silver price trends
2. Safe-haven flows and risk sentiment
3. Inflation hedge behavior
4. Gold/silver ratio implications

{context}

Provide a comprehensive analysis with actionable insights."""

        system = "You are an expert precious metals analyst specializing in gold and silver markets."

        logger.info("Generating precious metals analysis...")
        return self.ollama.generate(prompt, system=system)

    def analyze_indices(
        self,
        nrows: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """Analyze equity index futures data.

        Args:
            nrows: Number of rows to load from each file.
            custom_prompt: Optional custom analysis prompt.

        Returns:
            Analysis results from Phi-4.
        """
        logger.info("Loading equity index data...")
        indices_data = self.loader.load_all_indices(nrows=nrows)

        # Build context
        context = self._build_market_context(indices_data, "Equity Index Futures Data")

        # Build prompt
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + context
        else:
            prompt = f"""Analyze the following equity index futures data and provide insights on:
1. Major index trends (S&P 500, NASDAQ, Dow, Russell)
2. Market breadth and rotation signals
3. Risk appetite and sentiment indicators
4. Potential turning points or regime changes

{context}

Provide a comprehensive analysis with actionable insights."""

        system = "You are an expert equity market analyst specializing in index futures and market structure."

        logger.info("Generating equity index analysis...")
        return self.ollama.generate(prompt, system=system)

    def analyze_cross_asset(
        self,
        nrows: Optional[int] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """Perform cross-asset market analysis.

        Args:
            nrows: Number of rows to load from each file.
            custom_prompt: Optional custom analysis prompt.

        Returns:
            Comprehensive cross-asset analysis from Phi-4.
        """
        logger.info("Loading all market data for cross-asset analysis...")
        all_data = self.loader.load_all_data(nrows=nrows)

        # Build comprehensive context
        context = self._build_market_context(all_data, "Cross-Asset Market Data")

        # Build prompt
        if custom_prompt:
            prompt = custom_prompt + "\n\n" + context
        else:
            prompt = f"""Perform a comprehensive cross-asset market analysis covering bonds, FX, metals, and equities.

Analyze:
1. Current market regime (risk-on/risk-off/transition)
2. Cross-asset correlations and divergences
3. Safe-haven flows (bonds, gold, dollar)
4. Risk sentiment signals across asset classes
5. Yield curve implications for equities and currencies
6. Potential systemic risks or opportunities

{context}

Provide a comprehensive cross-asset analysis with actionable insights and risk assessment."""

        system = """You are a senior multi-asset strategist with expertise in:
- Fixed income and yield curve analysis
- Foreign exchange markets
- Precious metals as safe havens
- Equity index futures and market structure
- Cross-asset correlations and regime analysis

Provide holistic, interconnected analysis across all asset classes."""

        logger.info("Generating cross-asset market analysis...")
        return self.ollama.generate(prompt, system=system)

    def chat_about_markets(
        self,
        user_question: str,
        include_data: bool = True,
        nrows: Optional[int] = None,
        categories: Optional[List[str]] = None
    ) -> str:
        """Interactive chat interface for market questions.

        Args:
            user_question: User's question about the markets.
            include_data: Whether to include market data in context.
            nrows: Number of rows to load from each file.
            categories: List of categories to include ('bonds', 'fx', 'metals', 'indices').

        Returns:
            Response from Phi-4.
        """
        messages = []

        # System message
        messages.append({
            "role": "system",
            "content": "You are an expert financial market analyst with deep knowledge of bonds, FX, metals, and equity indices."
        })

        # Include market data if requested
        if include_data:
            categories = categories or ["bonds", "fx", "metals", "indices"]
            data_context = ""

            for category in categories:
                if category == "bonds":
                    data = self.loader.load_all_bonds(nrows=nrows)
                elif category == "fx":
                    data = self.loader.load_all_fx(nrows=nrows)
                elif category == "metals":
                    data = self.loader.load_all_metals(nrows=nrows)
                elif category == "indices":
                    data = self.loader.load_all_indices(nrows=nrows)
                else:
                    continue

                data_context += self._build_market_context(data, category.upper())

            # Add data as context message
            messages.append({
                "role": "user",
                "content": f"Here is the current market data:\n{data_context}"
            })

        # Add user question
        messages.append({
            "role": "user",
            "content": user_question
        })

        logger.info(f"Processing question: {user_question}")
        return self.ollama.chat(messages)


def main():
    """Example usage of MarketDataPipeline."""
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Initialize pipeline
    pipeline = MarketDataPipeline()

    # Check if Ollama is running
    if not pipeline.ollama.check_health():
        logger.error("Ollama server is not running. Start it with: ollama serve")
        logger.info("Then pull the Phi-4 model with: ollama pull phi4:4bit")
        sys.exit(1)

    # Example 1: Analyze bonds (using limited data for example)
    print("\n" + "="*80)
    print("BOND MARKET ANALYSIS")
    print("="*80)
    try:
        bond_analysis = pipeline.analyze_bonds(nrows=5)
        print(bond_analysis)
    except Exception as e:
        logger.error(f"Bond analysis failed: {e}")

    # Example 2: Interactive question
    print("\n" + "="*80)
    print("INTERACTIVE MARKET Q&A")
    print("="*80)
    try:
        question = "What does an inverted yield curve typically signal for equity markets?"
        answer = pipeline.chat_about_markets(
            question,
            include_data=True,
            nrows=5,
            categories=["bonds", "indices"]
        )
        print(f"\nQ: {question}\n")
        print(f"A: {answer}")
    except Exception as e:
        logger.error(f"Chat failed: {e}")


if __name__ == "__main__":
    main()
