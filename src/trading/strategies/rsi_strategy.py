"""
RSI (Relative Strength Index) Mean Reversion Strategy

Buy when RSI indicates oversold conditions (<30)
Sell when RSI indicates overbought conditions (>70)
"""

import pandas as pd
import numpy as np
from typing import Dict
from .base_strategy import BaseStrategy


class RSIStrategy(BaseStrategy):
    """
    RSI Mean Reversion Strategy.
    
    Uses the Relative Strength Index to identify overbought/oversold conditions.
    - Buy when RSI < oversold_threshold (default 30)
    - Sell when RSI > overbought_threshold (default 70)
    
    RSI = 100 - (100 / (1 + RS))
    RS = Average Gain / Average Loss over period
    """
    
    def __init__(
        self,
        rsi_period: int = 14,
        oversold_threshold: float = 30,
        overbought_threshold: float = 70
    ):
        """
        Initialize RSI strategy.
        
        Args:
            rsi_period: Period for RSI calculation (default 14)
            oversold_threshold: RSI level below which to buy (default 30)
            overbought_threshold: RSI level above which to sell (default 70)
        """
        super().__init__(lookback_period=rsi_period + 10)
        self.rsi_period = rsi_period
        self.oversold_threshold = oversold_threshold
        self.overbought_threshold = overbought_threshold
        self.previous_rsi = {}
    
    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        """
        Calculate RSI for a price series.
        
        Args:
            prices: Series of closing prices
            
        Returns:
            Series of RSI values
        """
        # Calculate price changes
        delta = prices.diff()
        
        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = (-delta).where(delta < 0, 0)
        
        # Calculate average gains and losses (Wilder's smoothing)
        avg_gains = gains.rolling(window=self.rsi_period, min_periods=self.rsi_period).mean()
        avg_losses = losses.rolling(window=self.rsi_period, min_periods=self.rsi_period).mean()
        
        # Calculate RS and RSI
        rs = avg_gains / avg_losses
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals based on RSI levels.
        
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
            
            if len(symbol_data) < self.rsi_period + 1:
                signals[symbol] = 0
                continue
            
            # Calculate RSI
            rsi = self.calculate_rsi(symbol_data['close'])
            current_rsi = rsi.iloc[-1]
            
            if pd.isna(current_rsi):
                signals[symbol] = 0
                continue
            
            # Generate signal
            signal = 0
            
            # Buy signal: RSI crosses below oversold threshold
            if current_rsi < self.oversold_threshold:
                signal = 1
            
            # Sell signal: RSI crosses above overbought threshold
            elif current_rsi > self.overbought_threshold:
                signal = -1
            
            signals[symbol] = signal
            self.previous_rsi[symbol] = current_rsi
        
        return signals
    
    def __str__(self) -> str:
        return f"RSIStrategy(period={self.rsi_period}, oversold={self.oversold_threshold}, overbought={self.overbought_threshold})"
