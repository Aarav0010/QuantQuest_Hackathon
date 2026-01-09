"""
MACD (Moving Average Convergence Divergence) Strategy

Classic technical indicator combining trend-following and momentum.
"""

import pandas as pd
import numpy as np
from typing import Dict
from .base_strategy import BaseStrategy


class MACDStrategy(BaseStrategy):
    """
    MACD Strategy.
    
    MACD Line = Fast EMA - Slow EMA
    Signal Line = EMA of MACD Line
    Histogram = MACD Line - Signal Line
    
    Trading signals:
    - Buy when MACD crosses above Signal Line
    - Sell when MACD crosses below Signal Line
    - Optional: Use histogram divergence for additional confirmation
    """
    
    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        use_histogram: bool = True
    ):
        """
        Initialize MACD strategy.
        
        Args:
            fast_period: Fast EMA period (default 12)
            slow_period: Slow EMA period (default 26)
            signal_period: Signal line EMA period (default 9)
            use_histogram: Use histogram for additional confirmation
        """
        super().__init__(lookback_period=slow_period + signal_period + 10)
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.use_histogram = use_histogram
        self.previous_macd = {}
        self.previous_signal = {}
    
    def calculate_ema(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Calculate Exponential Moving Average.
        
        Args:
            prices: Price series
            period: EMA period
            
        Returns:
            EMA series
        """
        return prices.ewm(span=period, adjust=False).mean()
    
    def calculate_macd(self, prices: pd.Series) -> tuple:
        """
        Calculate MACD indicator components.
        
        Args:
            prices: Price series
            
        Returns:
            Tuple of (macd_line, signal_line, histogram)
        """
        fast_ema = self.calculate_ema(prices, self.fast_period)
        slow_ema = self.calculate_ema(prices, self.slow_period)
        
        macd_line = fast_ema - slow_ema
        signal_line = self.calculate_ema(macd_line, self.signal_period)
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals based on MACD crossovers.
        
        Args:
            market_data: DataFrame containing market data
            
        Returns:
            Dictionary of symbol -> signal
        """
        signals = {}
        
        if not self.validate_data(market_data):
            return signals
        
        symbols = market_data['symbol'].unique()
        
        for symbol in symbols:
            symbol_data = self.get_latest_data(market_data, symbol)
            
            if len(symbol_data) < self.slow_period + self.signal_period:
                signals[symbol] = 0
                continue
            
            # Calculate MACD
            macd_line, signal_line, histogram = self.calculate_macd(symbol_data['close'])
            
            current_macd = macd_line.iloc[-1]
            current_signal = signal_line.iloc[-1]
            current_histogram = histogram.iloc[-1]
            
            prev_macd = macd_line.iloc[-2] if len(macd_line) > 1 else current_macd
            prev_signal = signal_line.iloc[-2] if len(signal_line) > 1 else current_signal
            
            if pd.isna(current_macd) or pd.isna(current_signal):
                signals[symbol] = 0
                continue
            
            # Generate signal based on crossover
            signal = 0
            
            # Bullish crossover: MACD crosses above signal
            if prev_macd <= prev_signal and current_macd > current_signal:
                signal = 1
                # Additional confirmation: histogram turning positive
                if self.use_histogram and current_histogram < 0:
                    signal = 0  # Wait for histogram confirmation
            
            # Bearish crossover: MACD crosses below signal
            elif prev_macd >= prev_signal and current_macd < current_signal:
                signal = -1
                # Additional confirmation: histogram turning negative
                if self.use_histogram and current_histogram > 0:
                    signal = 0  # Wait for histogram confirmation
            
            signals[symbol] = signal
            self.previous_macd[symbol] = current_macd
            self.previous_signal[symbol] = current_signal
        
        return signals
    
    def __str__(self) -> str:
        return f"MACDStrategy({self.fast_period}/{self.slow_period}/{self.signal_period})"
