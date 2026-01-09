"""
Bollinger Bands Strategy

Buy when price touches/crosses below the lower band (oversold)
Sell when price touches/crosses above the upper band (overbought)
"""

import pandas as pd
import numpy as np
from typing import Dict
from .base_strategy import BaseStrategy


class BollingerBandsStrategy(BaseStrategy):
    """
    Bollinger Bands Mean Reversion Strategy.
    
    Bollinger Bands consist of:
    - Middle Band: N-period SMA
    - Upper Band: SMA + (K * standard deviation)
    - Lower Band: SMA - (K * standard deviation)
    
    Trading Logic:
    - Buy when price crosses below lower band (oversold)
    - Sell when price crosses above upper band (overbought)
    """
    
    def __init__(
        self,
        period: int = 20,
        num_std: float = 2.0
    ):
        """
        Initialize Bollinger Bands strategy.
        
        Args:
            period: Period for SMA and standard deviation (default 20)
            num_std: Number of standard deviations for bands (default 2.0)
        """
        super().__init__(lookback_period=period + 10)
        self.period = period
        self.num_std = num_std
        self.previous_position = {}
    
    def calculate_bands(self, prices: pd.Series) -> tuple:
        """
        Calculate Bollinger Bands.
        
        Args:
            prices: Series of closing prices
            
        Returns:
            Tuple of (middle_band, upper_band, lower_band)
        """
        middle_band = prices.rolling(window=self.period).mean()
        std = prices.rolling(window=self.period).std()
        
        upper_band = middle_band + (self.num_std * std)
        lower_band = middle_band - (self.num_std * std)
        
        return middle_band, upper_band, lower_band
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals based on Bollinger Bands.
        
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
            
            if len(symbol_data) < self.period + 1:
                signals[symbol] = 0
                continue
            
            # Calculate Bollinger Bands
            middle, upper, lower = self.calculate_bands(symbol_data['close'])
            
            current_price = symbol_data['close'].iloc[-1]
            current_upper = upper.iloc[-1]
            current_lower = lower.iloc[-1]
            current_middle = middle.iloc[-1]
            
            if pd.isna(current_upper) or pd.isna(current_lower):
                signals[symbol] = 0
                continue
            
            # Calculate %B (where price is relative to bands)
            band_width = current_upper - current_lower
            if band_width > 0:
                percent_b = (current_price - current_lower) / band_width
            else:
                percent_b = 0.5
            
            # Generate signal
            signal = 0
            
            # Buy signal: Price below lower band (oversold)
            if current_price < current_lower:
                signal = 1
            
            # Sell signal: Price above upper band (overbought)
            elif current_price > current_upper:
                signal = -1
            
            # Alternative: Exit when price returns to middle
            prev_pos = self.previous_position.get(symbol, 0)
            if prev_pos == 1 and current_price > current_middle:
                signal = -1  # Take profit on long
            elif prev_pos == -1 and current_price < current_middle:
                signal = 1  # Cover short
            
            signals[symbol] = signal
            if signal != 0:
                self.previous_position[symbol] = signal
        
        return signals
    
    def __str__(self) -> str:
        return f"BollingerBandsStrategy(period={self.period}, std={self.num_std})"
