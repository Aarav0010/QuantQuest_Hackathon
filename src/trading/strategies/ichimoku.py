"""
Ichimoku Cloud Trading Strategy

The Ichimoku Kinko Hyo (一目均衡表) is a comprehensive Japanese technical
analysis system that provides support/resistance, trend direction, and 
momentum all in one indicator system.

Components:
- Tenkan-sen (転換線): 9-period high+low / 2 - Conversion Line
- Kijun-sen (基準線): 26-period high+low / 2 - Base Line  
- Senkou Span A (先行スパンA): (Tenkan + Kijun) / 2, plotted 26 periods ahead
- Senkou Span B (先行スパンB): 52-period high+low / 2, plotted 26 periods ahead
- Chikou Span (遅行スパン): Current close, plotted 26 periods back

The cloud (Kumo) between Senkou Span A and B represents support/resistance.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from .base_strategy import BaseStrategy


class IchimokuCloudStrategy(BaseStrategy):
    """
    Full Ichimoku Kinko Hyo trading strategy.
    
    Trading Signals:
    - Price above cloud = Bullish
    - Price below cloud = Bearish
    - Tenkan crosses above Kijun = Buy (TK Cross)
    - Tenkan crosses below Kijun = Sell (TK Cross)
    - Cloud color (Senkou A vs B) = Future trend direction
    """
    
    def __init__(self,
                 tenkan_period: int = 9,
                 kijun_period: int = 26,
                 senkou_b_period: int = 52,
                 displacement: int = 26,
                 use_chikou_confirmation: bool = True):
        """
        Initialize Ichimoku strategy with traditional or custom periods.
        
        Traditional settings: 9, 26, 52 (based on Japanese trading week)
        Crypto/24-7 markets: 10, 30, 60 (some traders prefer)
        
        Args:
            tenkan_period: Conversion line period (default 9)
            kijun_period: Base line period (default 26)
            senkou_b_period: Senkou Span B period (default 52)
            displacement: Cloud displacement (default 26)
            use_chikou_confirmation: Require Chikou span confirmation
        """
        super().__init__("Ichimoku Cloud")
        self.lookback_period = senkou_b_period + displacement
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_b_period = senkou_b_period
        self.displacement = displacement
        self.use_chikou_confirmation = use_chikou_confirmation
        
        # Tracking previous values for crossover detection
        self.prev_tenkan: Dict[str, float] = {}
        self.prev_kijun: Dict[str, float] = {}
        
    def _calculate_period_midpoint(self, 
                                    highs: np.ndarray, 
                                    lows: np.ndarray,
                                    period: int) -> float:
        """
        Calculate the midpoint of highest high and lowest low over period.
        
        This is the core Ichimoku calculation: (highest_high + lowest_low) / 2
        
        Args:
            highs: Array of high prices
            lows: Array of low prices
            period: Lookback period
            
        Returns:
            Midpoint value
        """
        if len(highs) < period or len(lows) < period:
            return np.nan
            
        highest_high = np.max(highs[-period:])
        lowest_low = np.min(lows[-period:])
        
        return (highest_high + lowest_low) / 2
    
    def calculate_ichimoku(self, 
                           prices: np.ndarray,
                           highs: Optional[np.ndarray] = None,
                           lows: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate all Ichimoku components.
        
        If only close prices are provided, use them for high/low approximation.
        
        Args:
            prices: Close prices
            highs: High prices (optional)
            lows: Low prices (optional)
            
        Returns:
            Dictionary with all Ichimoku components
        """
        # Use close prices for high/low if not provided
        if highs is None:
            highs = prices
        if lows is None:
            lows = prices
            
        result = {}
        
        # Tenkan-sen (Conversion Line)
        result['tenkan'] = self._calculate_period_midpoint(
            highs, lows, self.tenkan_period
        )
        
        # Kijun-sen (Base Line)
        result['kijun'] = self._calculate_period_midpoint(
            highs, lows, self.kijun_period
        )
        
        # Senkou Span A (Leading Span A) - would be displaced forward
        if not np.isnan(result['tenkan']) and not np.isnan(result['kijun']):
            result['senkou_a'] = (result['tenkan'] + result['kijun']) / 2
        else:
            result['senkou_a'] = np.nan
            
        # Senkou Span B (Leading Span B) - would be displaced forward
        result['senkou_b'] = self._calculate_period_midpoint(
            highs, lows, self.senkou_b_period
        )
        
        # Current price for cloud comparison
        result['price'] = prices[-1]
        
        # Chikou Span is just current close (would be displaced backward)
        result['chikou'] = prices[-1]
        
        # Cloud boundaries
        if not np.isnan(result['senkou_a']) and not np.isnan(result['senkou_b']):
            result['cloud_top'] = max(result['senkou_a'], result['senkou_b'])
            result['cloud_bottom'] = min(result['senkou_a'], result['senkou_b'])
            result['cloud_bullish'] = result['senkou_a'] > result['senkou_b']
        else:
            result['cloud_top'] = np.nan
            result['cloud_bottom'] = np.nan
            result['cloud_bullish'] = None
            
        return result
    
    def _check_tk_cross(self, symbol: str, 
                        tenkan: float, kijun: float) -> int:
        """
        Check for Tenkan-Kijun crossover.
        
        Args:
            symbol: Asset symbol
            tenkan: Current Tenkan value
            kijun: Current Kijun value
            
        Returns:
            1 for bullish cross, -1 for bearish cross, 0 for no cross
        """
        if symbol not in self.prev_tenkan:
            self.prev_tenkan[symbol] = tenkan
            self.prev_kijun[symbol] = kijun
            return 0
            
        prev_t = self.prev_tenkan[symbol]
        prev_k = self.prev_kijun[symbol]
        
        # Update previous values
        self.prev_tenkan[symbol] = tenkan
        self.prev_kijun[symbol] = kijun
        
        # Check for crossover
        if prev_t <= prev_k and tenkan > kijun:
            return 1  # Bullish TK cross
        elif prev_t >= prev_k and tenkan < kijun:
            return -1  # Bearish TK cross
            
        return 0
    
    def _get_cloud_position(self, price: float, 
                            cloud_top: float, 
                            cloud_bottom: float) -> int:
        """
        Determine price position relative to cloud.
        
        Args:
            price: Current price
            cloud_top: Top of cloud
            cloud_bottom: Bottom of cloud
            
        Returns:
            1 = above cloud, -1 = below cloud, 0 = in cloud
        """
        if np.isnan(cloud_top) or np.isnan(cloud_bottom):
            return 0
            
        if price > cloud_top:
            return 1  # Above cloud - bullish
        elif price < cloud_bottom:
            return -1  # Below cloud - bearish
        else:
            return 0  # Inside cloud - neutral
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate trading signals based on Ichimoku analysis.
        
        Strong Buy: Price above cloud + Bullish TK cross + Bullish cloud
        Strong Sell: Price below cloud + Bearish TK cross + Bearish cloud
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        min_data = self.senkou_b_period + self.displacement
        
        for symbol, price_array in prices.items():
            if len(price_array) < min_data:
                signals[symbol] = 0
                continue
                
            # Calculate Ichimoku components
            ichimoku = self.calculate_ichimoku(price_array)
            
            # Skip if calculations failed
            if np.isnan(ichimoku['tenkan']) or np.isnan(ichimoku['kijun']):
                signals[symbol] = 0
                continue
            
            # Get individual signals
            tk_cross = self._check_tk_cross(
                symbol, ichimoku['tenkan'], ichimoku['kijun']
            )
            
            cloud_position = self._get_cloud_position(
                ichimoku['price'],
                ichimoku['cloud_top'],
                ichimoku['cloud_bottom']
            )
            
            cloud_bullish = ichimoku.get('cloud_bullish', None)
            
            # Composite signal logic
            signal_score = 0
            
            # TK Cross is primary signal
            if tk_cross != 0:
                signal_score += tk_cross * 2
                
            # Cloud position confirmation
            signal_score += cloud_position
            
            # Cloud color (future trend) confirmation
            if cloud_bullish is not None:
                signal_score += 1 if cloud_bullish else -1
            
            # Chikou confirmation (price vs price 26 periods ago)
            if self.use_chikou_confirmation and len(price_array) > self.displacement:
                chikou_vs_past = 1 if price_array[-1] > price_array[-self.displacement] else -1
                signal_score += chikou_vs_past * 0.5
            
            # Convert score to signal
            if signal_score >= 2:
                signals[symbol] = 1
            elif signal_score <= -2:
                signals[symbol] = -1
            else:
                signals[symbol] = 0
                
        return signals


class IchimokuMomentumStrategy(BaseStrategy):
    """
    Ichimoku with momentum confirmation.
    
    Combines Ichimoku cloud analysis with rate-of-change momentum
    for stronger signal confirmation.
    """
    
    def __init__(self,
                 tenkan_period: int = 9,
                 kijun_period: int = 26,
                 senkou_b_period: int = 52,
                 momentum_period: int = 14,
                 momentum_threshold: float = 0.02):
        """
        Initialize Ichimoku Momentum strategy.
        
        Args:
            tenkan_period: Conversion line period
            kijun_period: Base line period
            senkou_b_period: Senkou B period
            momentum_period: Momentum lookback
            momentum_threshold: Minimum momentum for signal
        """
        super().__init__("Ichimoku Momentum")
        self.lookback_period = max(senkou_b_period, momentum_period) + 10
        self.tenkan_period = tenkan_period
        self.kijun_period = kijun_period
        self.senkou_b_period = senkou_b_period
        self.momentum_period = momentum_period
        self.momentum_threshold = momentum_threshold
        
        self.prev_tenkan: Dict[str, float] = {}
        self.prev_kijun: Dict[str, float] = {}
        
    def _calc_midpoint(self, arr: np.ndarray, period: int) -> float:
        """Calculate Ichimoku-style midpoint."""
        if len(arr) < period:
            return np.nan
        return (np.max(arr[-period:]) + np.min(arr[-period:])) / 2
        
    def _calc_momentum(self, prices: np.ndarray) -> float:
        """Calculate rate of change momentum."""
        if len(prices) < self.momentum_period + 1:
            return 0
        return (prices[-1] - prices[-self.momentum_period - 1]) / prices[-self.momentum_period - 1]
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals using Ichimoku + Momentum.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        min_data = max(self.senkou_b_period, self.momentum_period) + 5
        
        for symbol, price_array in prices.items():
            if len(price_array) < min_data:
                signals[symbol] = 0
                continue
                
            # Calculate Ichimoku lines
            tenkan = self._calc_midpoint(price_array, self.tenkan_period)
            kijun = self._calc_midpoint(price_array, self.kijun_period)
            senkou_a = (tenkan + kijun) / 2 if not np.isnan(tenkan + kijun) else np.nan
            senkou_b = self._calc_midpoint(price_array, self.senkou_b_period)
            
            # Calculate momentum
            momentum = self._calc_momentum(price_array)
            current_price = price_array[-1]
            
            # TK Cross detection
            tk_signal = 0
            if symbol in self.prev_tenkan:
                prev_t, prev_k = self.prev_tenkan[symbol], self.prev_kijun[symbol]
                if prev_t <= prev_k and tenkan > kijun:
                    tk_signal = 1
                elif prev_t >= prev_k and tenkan < kijun:
                    tk_signal = -1
                    
            self.prev_tenkan[symbol] = tenkan
            self.prev_kijun[symbol] = kijun
            
            # Cloud position
            cloud_top = max(senkou_a, senkou_b) if not np.isnan(senkou_a) else np.nan
            cloud_bottom = min(senkou_a, senkou_b) if not np.isnan(senkou_a) else np.nan
            
            above_cloud = current_price > cloud_top if not np.isnan(cloud_top) else False
            below_cloud = current_price < cloud_bottom if not np.isnan(cloud_bottom) else False
            
            # Combined signal
            if tk_signal == 1 and above_cloud and momentum > self.momentum_threshold:
                signals[symbol] = 1
            elif tk_signal == -1 and below_cloud and momentum < -self.momentum_threshold:
                signals[symbol] = -1
            else:
                signals[symbol] = 0
                
        return signals
