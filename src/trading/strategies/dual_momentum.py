"""
Dual Momentum Strategy

Combines Absolute Momentum (time-series) and Relative Momentum (cross-sectional)
to select the best performing assets with positive momentum.

Based on Gary Antonacci's Dual Momentum research.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base_strategy import BaseStrategy


class DualMomentumStrategy(BaseStrategy):
    """
    Dual Momentum Strategy.
    
    Combines two types of momentum:
    1. Absolute Momentum: Is the asset trending up? (vs risk-free or zero)
    2. Relative Momentum: Which asset has the strongest momentum?
    
    Only buy assets with BOTH positive absolute momentum AND
    strong relative momentum compared to peers.
    """
    
    def __init__(
        self,
        momentum_period: int = 12,  # ~12 months equivalent for daily
        top_n: int = 2,  # Number of top assets to hold
        min_momentum: float = 0.0  # Minimum absolute momentum threshold
    ):
        """
        Initialize Dual Momentum strategy.
        
        Args:
            momentum_period: Lookback period for momentum calculation
            top_n: Number of top momentum assets to hold
            min_momentum: Minimum momentum required (absolute momentum filter)
        """
        super().__init__(lookback_period=momentum_period + 10)
        self.momentum_period = momentum_period
        self.top_n = top_n
        self.min_momentum = min_momentum
        self.current_holdings = set()
    
    def calculate_momentum(self, prices: pd.Series) -> float:
        """
        Calculate momentum as return over the lookback period.
        
        Args:
            prices: Series of prices
            
        Returns:
            Momentum value (return)
        """
        if len(prices) < self.momentum_period:
            return np.nan
        
        current_price = prices.iloc[-1]
        past_price = prices.iloc[-self.momentum_period]
        
        if past_price == 0:
            return np.nan
        
        return (current_price - past_price) / past_price
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals using dual momentum.
        
        Args:
            market_data: DataFrame containing market data
            
        Returns:
            Dictionary of symbol -> signal
        """
        signals = {}
        
        if not self.validate_data(market_data):
            return signals
        
        symbols = market_data['symbol'].unique()
        
        # Calculate momentum for all symbols
        momentum_scores = {}
        
        for symbol in symbols:
            symbol_data = self.get_latest_data(market_data, symbol)
            
            if len(symbol_data) < self.momentum_period:
                momentum_scores[symbol] = np.nan
                continue
            
            momentum = self.calculate_momentum(symbol_data['close'])
            momentum_scores[symbol] = momentum
        
        # Filter by absolute momentum (must be positive)
        valid_symbols = {
            s: m for s, m in momentum_scores.items() 
            if not pd.isna(m) and m > self.min_momentum
        }
        
        # Rank by relative momentum and select top N
        sorted_symbols = sorted(valid_symbols.items(), key=lambda x: x[1], reverse=True)
        top_symbols = set(s for s, _ in sorted_symbols[:self.top_n])
        
        # Generate signals
        for symbol in symbols:
            if symbol in top_symbols:
                # Buy signal if not already holding
                if symbol not in self.current_holdings:
                    signals[symbol] = 1
                else:
                    signals[symbol] = 0  # Hold
            else:
                # Sell signal if currently holding
                if symbol in self.current_holdings:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0  # Stay out
        
        # Update holdings
        self.current_holdings = top_symbols
        
        return signals
    
    def __str__(self) -> str:
        return f"DualMomentumStrategy(period={self.momentum_period}, top_n={self.top_n})"


class AdaptiveMomentumStrategy(BaseStrategy):
    """
    Adaptive Momentum Strategy.
    
    Adjusts momentum lookback period based on market volatility:
    - High volatility: Shorter lookback (faster adaptation)
    - Low volatility: Longer lookback (smoother signals)
    """
    
    def __init__(
        self,
        base_period: int = 20,
        min_period: int = 5,
        max_period: int = 50,
        volatility_window: int = 20,
        threshold: float = 0.02
    ):
        """
        Initialize Adaptive Momentum strategy.
        
        Args:
            base_period: Base momentum lookback period
            min_period: Minimum lookback in high volatility
            max_period: Maximum lookback in low volatility
            volatility_window: Window for volatility calculation
            threshold: Momentum threshold for signals
        """
        super().__init__(lookback_period=max_period + volatility_window)
        self.base_period = base_period
        self.min_period = min_period
        self.max_period = max_period
        self.volatility_window = volatility_window
        self.threshold = threshold
    
    def calculate_adaptive_period(self, returns: pd.Series) -> int:
        """
        Calculate adaptive lookback period based on volatility.
        
        Args:
            returns: Series of returns
            
        Returns:
            Adaptive lookback period
        """
        if len(returns) < self.volatility_window:
            return self.base_period
        
        # Current volatility
        current_vol = returns.iloc[-self.volatility_window:].std()
        
        # Historical average volatility
        avg_vol = returns.std()
        
        if avg_vol == 0:
            return self.base_period
        
        # Volatility ratio
        vol_ratio = current_vol / avg_vol
        
        # Inverse relationship: high vol -> shorter period
        if vol_ratio > 1.5:
            return self.min_period
        elif vol_ratio < 0.5:
            return self.max_period
        else:
            # Linear interpolation
            period = int(self.base_period / vol_ratio)
            return max(self.min_period, min(self.max_period, period))
    
    def generate_signals(self, market_data: pd.DataFrame) -> Dict[str, int]:
        """
        Generate trading signals using adaptive momentum.
        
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
            
            if len(symbol_data) < self.max_period:
                signals[symbol] = 0
                continue
            
            # Calculate returns
            returns = symbol_data['close'].pct_change().dropna()
            
            if len(returns) < self.volatility_window:
                signals[symbol] = 0
                continue
            
            # Get adaptive period
            adaptive_period = self.calculate_adaptive_period(returns)
            
            # Calculate momentum with adaptive period
            if len(symbol_data) < adaptive_period:
                signals[symbol] = 0
                continue
            
            current_price = symbol_data['close'].iloc[-1]
            past_price = symbol_data['close'].iloc[-adaptive_period]
            
            if past_price == 0:
                signals[symbol] = 0
                continue
            
            momentum = (current_price - past_price) / past_price
            
            # Generate signal
            signal = 0
            if momentum > self.threshold:
                signal = 1
            elif momentum < -self.threshold:
                signal = -1
            
            signals[symbol] = signal
        
        return signals
    
    def __str__(self) -> str:
        return f"AdaptiveMomentumStrategy(base={self.base_period}, range=[{self.min_period}-{self.max_period}])"
