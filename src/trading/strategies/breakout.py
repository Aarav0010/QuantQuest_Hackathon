"""
Breakout Strategy

Buy when price breaks above recent high (resistance)
Sell when price breaks below recent low (support)
Uses ATR for volatility-adjusted breakout confirmation
"""

import pandas as pd
import numpy as np
from typing import Dict
from .base_strategy import BaseStrategy


class BreakoutStrategy(BaseStrategy):
    """
    Price Breakout Strategy with ATR confirmation.
    
    Identifies breakouts from consolidation ranges:
    - Buy when price breaks above N-period high
    - Sell when price breaks below N-period low
    - Uses ATR to filter noise and confirm significant breakouts
    """
    
    def __init__(
        self,
        lookback_period: int = 20,
        atr_period: int = 14,
        atr_multiplier: float = 0.5
    ):
        """
        Initialize Breakout strategy.
        
        Args:
            lookback_period: Period for high/low calculation (default 20)
            atr_period: Period for ATR calculation (default 14)
            atr_multiplier: ATR multiplier for breakout confirmation (default 0.5)
        """
        super().__init__(lookback_period=lookback_period + 10)
        self.channel_period = lookback_period
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.in_position = {}
    
    def calculate_atr(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate Average True Range.
        
        Args:
            data: DataFrame with high, low, close columns
            
        Returns:
            Series of ATR values
        """
        high = data['high']
        low = data['low']
        close = data['close']
        
        # True Range components
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        # True Range is max of the three
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # ATR is smoothed average of TR
        atr = tr.rolling(window=self.atr_period).mean()
        
        return atr
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals based on price breakouts.
        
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
            
            if len(symbol_data) < self.channel_period + 1:
                signals[symbol] = 0
                continue
            
            # Calculate channel (excluding current bar)
            lookback_data = symbol_data.iloc[:-1]
            channel_high = lookback_data['high'].rolling(window=self.channel_period).max().iloc[-1]
            channel_low = lookback_data['low'].rolling(window=self.channel_period).min().iloc[-1]
            
            # Calculate ATR
            atr = self.calculate_atr(symbol_data)
            current_atr = atr.iloc[-1]
            
            if pd.isna(channel_high) or pd.isna(channel_low) or pd.isna(current_atr):
                signals[symbol] = 0
                continue
            
            current_price = symbol_data['close'].iloc[-1]
            
            # Breakout thresholds with ATR buffer
            breakout_buffer = current_atr * self.atr_multiplier
            
            # Generate signal
            signal = 0
            
            # Bullish breakout: Price breaks above resistance
            if current_price > channel_high + breakout_buffer:
                signal = 1
                self.in_position[symbol] = 'long'
            
            # Bearish breakout: Price breaks below support
            elif current_price < channel_low - breakout_buffer:
                signal = -1
                self.in_position[symbol] = 'short'
            
            # Exit signals based on channel middle
            channel_middle = (channel_high + channel_low) / 2
            if self.in_position.get(symbol) == 'long' and current_price < channel_middle:
                signal = -1  # Exit long
                self.in_position[symbol] = None
            elif self.in_position.get(symbol) == 'short' and current_price > channel_middle:
                signal = 1  # Exit short
                self.in_position[symbol] = None
            
            signals[symbol] = signal
        
        return signals
    
    def __str__(self) -> str:
        return f"BreakoutStrategy(period={self.channel_period}, atr_mult={self.atr_multiplier})"
