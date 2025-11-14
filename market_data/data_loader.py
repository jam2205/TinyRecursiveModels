"""Market Data Loader for CSV files.

This module handles loading and processing market data from the organized
data directory structure (bonds/, fx/, metals/, indices/).
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class MarketDataConfig:
    """Configuration for market data loading."""

    data_root: str = "data"
    default_nrows: Optional[int] = None
    parse_dates: bool = True
    date_column: str = "timestamp"


class MarketDataLoader:
    """Loader for organized market data files."""

    def __init__(self, config: Optional[MarketDataConfig] = None):
        """Initialize the data loader.

        Args:
            config: Optional configuration object. If None, uses defaults.
        """
        self.config = config or MarketDataConfig()
        self.data_root = Path(self.config.data_root)

        if not self.data_root.exists():
            raise ValueError(f"Data root directory does not exist: {self.data_root}")

        logger.info(f"Initialized MarketDataLoader with root: {self.data_root}")

    def _load_csv(
        self,
        file_path: Path,
        nrows: Optional[int] = None,
        **kwargs
    ) -> pd.DataFrame:
        """Load a CSV file into a DataFrame.

        Args:
            file_path: Path to the CSV file.
            nrows: Optional number of rows to read.
            **kwargs: Additional arguments to pass to pd.read_csv.

        Returns:
            DataFrame containing the loaded data.
        """
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(
                file_path,
                nrows=nrows or self.config.default_nrows,
                **kwargs
            )

            # Parse dates if configured
            if self.config.parse_dates and self.config.date_column in df.columns:
                df[self.config.date_column] = pd.to_datetime(
                    df[self.config.date_column],
                    errors='coerce'
                )

            logger.info(f"Loaded {len(df)} rows from {file_path.name}")
            return df

        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return pd.DataFrame()

    # ==================== BONDS ====================

    def load_treasury_yield(
        self,
        tenor: str,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Load US Treasury yield data.

        Args:
            tenor: Tenor of the treasury ('2y', '5y', '10y').
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with treasury yield tick data.
        """
        file_path = self.data_root / "bonds" / f"ust{tenor}_tick.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_curve_slopes(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load yield curve slope data.

        Args:
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with curve slope calculations.
        """
        file_path = self.data_root / "bonds" / "curve_slopes.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_move_index(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load MOVE index (bond market volatility) data.

        Args:
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with MOVE index data.
        """
        file_path = self.data_root / "bonds" / "move_index.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_all_bonds(self, nrows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Load all bond market data.

        Args:
            nrows: Optional number of rows to read from each file.

        Returns:
            Dictionary mapping data names to DataFrames.
        """
        return {
            "ust2y": self.load_treasury_yield("2y", nrows),
            "ust5y": self.load_treasury_yield("5y", nrows),
            "ust10y": self.load_treasury_yield("10y", nrows),
            "curve_slopes": self.load_curve_slopes(nrows),
            "move_index": self.load_move_index(nrows),
        }

    # ==================== FX ====================

    def load_fx_pair(
        self,
        pair: str,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Load FX pair data.

        Args:
            pair: FX pair symbol (e.g., 'dxy', 'usdjpy', 'eurusd').
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with FX pair data.
        """
        file_path = self.data_root / "fx" / f"{pair}.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_all_fx(self, nrows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Load all FX data.

        Args:
            nrows: Optional number of rows to read from each file.

        Returns:
            Dictionary mapping pair names to DataFrames.
        """
        return {
            "dxy": self.load_fx_pair("dxy", nrows),
            "usdjpy": self.load_fx_pair("usdjpy", nrows),
            "eurusd": self.load_fx_pair("eurusd", nrows),
        }

    # ==================== METALS ====================

    def load_metal(
        self,
        metal: str,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Load precious metal data.

        Args:
            metal: Metal symbol (e.g., 'xauusd' for gold, 'xagusd' for silver).
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with metal price data.
        """
        file_path = self.data_root / "metals" / f"{metal}.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_all_metals(self, nrows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Load all precious metals data.

        Args:
            nrows: Optional number of rows to read from each file.

        Returns:
            Dictionary mapping metal names to DataFrames.
        """
        return {
            "gold": self.load_metal("xauusd", nrows),
            "silver": self.load_metal("xagusd", nrows),
        }

    # ==================== INDICES ====================

    def load_index(
        self,
        index: str,
        nrows: Optional[int] = None
    ) -> pd.DataFrame:
        """Load futures index data.

        Args:
            index: Index symbol (e.g., 'nq', 'es', 'ym', 'rty').
            nrows: Optional number of rows to read.

        Returns:
            DataFrame with index data.
        """
        file_path = self.data_root / "indices" / f"{index}.csv"
        return self._load_csv(file_path, nrows=nrows)

    def load_all_indices(self, nrows: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Load all futures indices data.

        Args:
            nrows: Optional number of rows to read from each file.

        Returns:
            Dictionary mapping index names to DataFrames.
        """
        return {
            "nasdaq": self.load_index("nq", nrows),
            "sp500": self.load_index("es", nrows),
            "dow": self.load_index("ym", nrows),
            "russell": self.load_index("rty", nrows),
        }

    # ==================== AGGREGATED ====================

    def load_all_data(self, nrows: Optional[int] = None) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Load all market data across all categories.

        Args:
            nrows: Optional number of rows to read from each file.

        Returns:
            Nested dictionary with structure:
            {
                'bonds': {...},
                'fx': {...},
                'metals': {...},
                'indices': {...}
            }
        """
        logger.info("Loading all market data...")

        all_data = {
            "bonds": self.load_all_bonds(nrows),
            "fx": self.load_all_fx(nrows),
            "metals": self.load_all_metals(nrows),
            "indices": self.load_all_indices(nrows),
        }

        # Count total rows loaded
        total_rows = sum(
            len(df) for category in all_data.values()
            for df in category.values()
        )

        logger.info(f"Loaded {total_rows} total rows across all categories")
        return all_data

    def get_data_summary(self) -> Dict[str, Dict[str, int]]:
        """Get a summary of available data files and their row counts.

        Returns:
            Dictionary mapping categories to file counts and row counts.
        """
        summary = {}

        categories = {
            "bonds": ["ust2y_tick", "ust5y_tick", "ust10y_tick", "curve_slopes", "move_index"],
            "fx": ["dxy", "usdjpy", "eurusd"],
            "metals": ["xauusd", "xagusd"],
            "indices": ["nq", "es", "ym", "rty"],
        }

        for category, files in categories.items():
            category_path = self.data_root / category
            file_count = 0
            total_rows = 0

            for file_name in files:
                file_path = category_path / f"{file_name}.csv"
                if file_path.exists():
                    file_count += 1
                    try:
                        # Quick row count without loading full data
                        with open(file_path, 'r') as f:
                            row_count = sum(1 for _ in f) - 1  # Subtract header
                        total_rows += row_count
                    except Exception:
                        pass

            summary[category] = {
                "files": file_count,
                "total_rows": total_rows
            }

        return summary


def main():
    """Example usage of MarketDataLoader."""
    import sys

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    try:
        # Initialize loader
        loader = MarketDataLoader()

        # Get data summary
        summary = loader.get_data_summary()
        print("\n" + "="*80)
        print("MARKET DATA SUMMARY")
        print("="*80)
        for category, stats in summary.items():
            print(f"{category.upper()}: {stats['files']} files, {stats['total_rows']} rows")
        print("="*80 + "\n")

        # Example: Load specific data
        logger.info("Loading US Treasury 10Y data...")
        ust10y = loader.load_treasury_yield("10y", nrows=10)
        if not ust10y.empty:
            print("\nSample UST 10Y data:")
            print(ust10y.head())

        # Example: Load all data in a category
        logger.info("Loading all bond data...")
        bonds = loader.load_all_bonds(nrows=5)
        print(f"\nLoaded {len(bonds)} bond datasets")

    except Exception as e:
        logger.error(f"Error in main: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
