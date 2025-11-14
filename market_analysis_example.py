#!/usr/bin/env python3
"""
Market Data Analysis Example using Phi-4 4-bit via Ollama API.

This script demonstrates how to use the market data pipeline to analyze
bonds, FX, metals, and equity indices using the Phi-4 model.

Prerequisites:
1. Install Ollama: https://ollama.ai/
2. Start Ollama server: ollama serve
3. Pull Phi-4 4-bit model: ollama pull phi4:4bit
4. Install dependencies: pip install -r requirements.txt

Usage:
    python market_analysis_example.py [--mode MODE] [--nrows NROWS]

    Modes:
        bonds     - Analyze bond market data
        fx        - Analyze foreign exchange data
        metals    - Analyze precious metals data
        indices   - Analyze equity index futures
        cross     - Cross-asset analysis (all markets)
        chat      - Interactive chat mode
        all       - Run all analyses
"""

import argparse
import logging
import sys
from pathlib import Path

from market_data import OllamaClient, MarketDataLoader, MarketDataPipeline
from market_data.ollama_client import OllamaConfig
from market_data.data_loader import MarketDataConfig


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_prerequisites():
    """Check if Ollama is running and Phi-4 model is available."""
    client = OllamaClient()

    # Check if server is running
    if not client.check_health():
        logger.error("Ollama server is not running!")
        logger.info("Please start Ollama with: ollama serve")
        return False

    # Check if phi4:4bit model is available
    models = client.list_models()
    phi4_available = any("phi4" in m.get("name", "") for m in models)

    if not phi4_available:
        logger.warning("Phi-4 4-bit model not found!")
        logger.info("Pulling model... (this may take a few minutes)")
        if client.pull_model("phi4:4bit"):
            logger.info("Model pulled successfully!")
        else:
            logger.error("Failed to pull model. Please run: ollama pull phi4:4bit")
            return False

    return True


def analyze_bonds(pipeline: MarketDataPipeline, nrows: int = None):
    """Run bond market analysis."""
    print("\n" + "="*80)
    print("BOND MARKET ANALYSIS")
    print("="*80 + "\n")

    try:
        analysis = pipeline.analyze_bonds(nrows=nrows)
        print(analysis)
    except Exception as e:
        logger.error(f"Bond analysis failed: {e}")
        return False

    return True


def analyze_fx(pipeline: MarketDataPipeline, nrows: int = None):
    """Run FX market analysis."""
    print("\n" + "="*80)
    print("FOREIGN EXCHANGE ANALYSIS")
    print("="*80 + "\n")

    try:
        analysis = pipeline.analyze_fx(nrows=nrows)
        print(analysis)
    except Exception as e:
        logger.error(f"FX analysis failed: {e}")
        return False

    return True


def analyze_metals(pipeline: MarketDataPipeline, nrows: int = None):
    """Run precious metals analysis."""
    print("\n" + "="*80)
    print("PRECIOUS METALS ANALYSIS")
    print("="*80 + "\n")

    try:
        analysis = pipeline.analyze_metals(nrows=nrows)
        print(analysis)
    except Exception as e:
        logger.error(f"Metals analysis failed: {e}")
        return False

    return True


def analyze_indices(pipeline: MarketDataPipeline, nrows: int = None):
    """Run equity index futures analysis."""
    print("\n" + "="*80)
    print("EQUITY INDEX FUTURES ANALYSIS")
    print("="*80 + "\n")

    try:
        analysis = pipeline.analyze_indices(nrows=nrows)
        print(analysis)
    except Exception as e:
        logger.error(f"Indices analysis failed: {e}")
        return False

    return True


def analyze_cross_asset(pipeline: MarketDataPipeline, nrows: int = None):
    """Run cross-asset market analysis."""
    print("\n" + "="*80)
    print("CROSS-ASSET MARKET ANALYSIS")
    print("="*80 + "\n")

    try:
        analysis = pipeline.analyze_cross_asset(nrows=nrows)
        print(analysis)
    except Exception as e:
        logger.error(f"Cross-asset analysis failed: {e}")
        return False

    return True


def interactive_chat(pipeline: MarketDataPipeline):
    """Interactive chat mode for market questions."""
    print("\n" + "="*80)
    print("INTERACTIVE MARKET ANALYSIS CHAT")
    print("="*80)
    print("Ask questions about the markets. Type 'quit' or 'exit' to end.\n")

    while True:
        try:
            question = input("\nYour question: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break

            if not question:
                continue

            # Ask if user wants to include market data
            include_data = input("Include market data in context? (y/n, default=y): ").strip().lower()
            include_data = include_data != 'n'

            if include_data:
                # Ask which categories
                print("Available categories: bonds, fx, metals, indices (comma-separated, or 'all')")
                cats_input = input("Categories (default=all): ").strip().lower()

                if cats_input == 'all' or not cats_input:
                    categories = ["bonds", "fx", "metals", "indices"]
                else:
                    categories = [c.strip() for c in cats_input.split(',')]

                nrows = input("Number of recent rows per dataset (default=100): ").strip()
                nrows = int(nrows) if nrows.isdigit() else 100
            else:
                categories = None
                nrows = None

            print("\nThinking...")
            answer = pipeline.chat_about_markets(
                question,
                include_data=include_data,
                nrows=nrows,
                categories=categories
            )

            print("\n" + "-"*80)
            print(answer)
            print("-"*80)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            continue


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Market Data Analysis using Phi-4 4-bit via Ollama"
    )
    parser.add_argument(
        '--mode',
        choices=['bonds', 'fx', 'metals', 'indices', 'cross', 'chat', 'all'],
        default='all',
        help='Analysis mode (default: all)'
    )
    parser.add_argument(
        '--nrows',
        type=int,
        default=None,
        help='Number of rows to load from each CSV file (default: all)'
    )
    parser.add_argument(
        '--ollama-url',
        default='http://localhost:11434',
        help='Ollama API base URL (default: http://localhost:11434)'
    )
    parser.add_argument(
        '--model',
        default='phi4:4bit',
        help='Model to use (default: phi4:4bit)'
    )
    parser.add_argument(
        '--data-root',
        default='data',
        help='Root directory for market data (default: data)'
    )

    args = parser.parse_args()

    # Check prerequisites
    logger.info("Checking prerequisites...")
    if not check_prerequisites():
        sys.exit(1)

    # Initialize pipeline
    logger.info("Initializing pipeline...")
    ollama_config = OllamaConfig(
        base_url=args.ollama_url,
        model=args.model
    )
    data_config = MarketDataConfig(
        data_root=args.data_root
    )

    pipeline = MarketDataPipeline(
        ollama_config=ollama_config,
        data_config=data_config
    )

    # Get data summary
    logger.info("Checking available data...")
    summary = pipeline.loader.get_data_summary()
    print("\nData Summary:")
    for category, stats in summary.items():
        print(f"  {category.upper()}: {stats['files']} files, {stats['total_rows']} rows")

    # Run analysis based on mode
    if args.mode == 'bonds':
        analyze_bonds(pipeline, args.nrows)
    elif args.mode == 'fx':
        analyze_fx(pipeline, args.nrows)
    elif args.mode == 'metals':
        analyze_metals(pipeline, args.nrows)
    elif args.mode == 'indices':
        analyze_indices(pipeline, args.nrows)
    elif args.mode == 'cross':
        analyze_cross_asset(pipeline, args.nrows)
    elif args.mode == 'chat':
        interactive_chat(pipeline)
    elif args.mode == 'all':
        analyze_bonds(pipeline, args.nrows)
        analyze_fx(pipeline, args.nrows)
        analyze_metals(pipeline, args.nrows)
        analyze_indices(pipeline, args.nrows)
        analyze_cross_asset(pipeline, args.nrows)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    main()
