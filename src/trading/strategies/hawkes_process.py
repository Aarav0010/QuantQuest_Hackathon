"""
Hawkes Process Trading Strategy

A self-exciting point process model that captures the clustering of market events.
The Hawkes process models how past events (trades, price movements) increase the 
probability of future events - capturing momentum cascades and herding behavior.

Mathematical Foundation:
λ(t) = μ + Σ α * exp(-β * (t - tᵢ))

Where:
- λ(t) is the intensity (rate) of events at time t
- μ is the baseline intensity
- α is the excitation factor (how much each event increases future intensity)
- β is the decay rate (how quickly the excitation fades)
- tᵢ are the times of past events
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .base_strategy import BaseStrategy


class HawkesProcessStrategy(BaseStrategy):
    """
    Hawkes Process-based trading strategy.
    
    Uses a self-exciting point process to detect momentum cascades
    and trade in the direction of clustering events.
    
    When the intensity λ(t) exceeds a threshold, it indicates
    a momentum cascade is occurring.
    """
    
    def __init__(self, 
                 mu: float = 0.1,           # Baseline intensity
                 alpha: float = 0.5,        # Excitation factor  
                 beta: float = 1.0,         # Decay rate
                 intensity_threshold: float = 0.3,  # Signal threshold
                 lookback: int = 50,        # Historical window
                 min_events: int = 5):      # Minimum events to calculate
        """
        Initialize Hawkes Process strategy.
        
        Args:
            mu: Baseline intensity (background rate of events)
            alpha: Excitation factor (must be < beta for stability)
            beta: Decay rate of excitation
            intensity_threshold: Threshold for generating signals
            lookback: Number of periods to look back
            min_events: Minimum number of events needed
        """
        super().__init__("Hawkes Process")
        self.lookback_period = lookback
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        self.intensity_threshold = intensity_threshold
        self.lookback = lookback
        self.min_events = min_events
        
        # Event tracking
        self.up_events: List[int] = []      # Times of upward moves
        self.down_events: List[int] = []    # Times of downward moves
        self.current_time = 0
        
        # Price tracking for event detection
        self.price_history: List[float] = []
        self.return_threshold = 0.001  # 0.1% move = event
        
    def calculate_intensity(self, event_times: List[int], current_time: int) -> float:
        """
        Calculate Hawkes intensity at current time.
        
        λ(t) = μ + Σ α * exp(-β * (t - tᵢ))
        
        Args:
            event_times: List of past event times
            current_time: Current time step
            
        Returns:
            Current intensity value
        """
        intensity = self.mu
        
        for t_i in event_times:
            if t_i < current_time:
                time_diff = current_time - t_i
                intensity += self.alpha * np.exp(-self.beta * time_diff)
                
        return intensity
    
    def detect_events(self, prices: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Detect up and down events from price movements.
        
        An event occurs when the return exceeds a threshold.
        
        Args:
            prices: Array of historical prices
            
        Returns:
            Tuple of (up_event_times, down_event_times)
        """
        up_events = []
        down_events = []
        
        if len(prices) < 2:
            return up_events, down_events
            
        returns = np.diff(prices) / prices[:-1]
        
        for i, ret in enumerate(returns):
            if ret > self.return_threshold:
                up_events.append(i)
            elif ret < -self.return_threshold:
                down_events.append(i)
                
        return up_events, down_events
    
    def calculate_branching_ratio(self) -> float:
        """
        Calculate the branching ratio α/β.
        
        If α/β < 1, the process is stable (subcritical)
        If α/β ≥ 1, the process explodes (supercritical)
        
        Higher branching ratio = more clustering
        """
        return self.alpha / self.beta if self.beta > 0 else float('inf')
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate trading signals based on Hawkes process intensity.
        
        High up_intensity → bullish momentum cascade → BUY
        High down_intensity → bearish momentum cascade → SELL
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals: 1=BUY, -1=SELL, 0=HOLD
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        self.current_time += 1
        
        for symbol, price_array in prices.items():
            if len(price_array) < self.lookback:
                signals[symbol] = 0
                continue
            
            # Get recent prices
            recent_prices = price_array[-self.lookback:]
            
            # Detect events
            up_events, down_events = self.detect_events(recent_prices)
            
            if len(up_events) < self.min_events and len(down_events) < self.min_events:
                signals[symbol] = 0
                continue
            
            # Calculate intensities
            current_t = len(recent_prices)
            up_intensity = self.calculate_intensity(up_events, current_t)
            down_intensity = self.calculate_intensity(down_events, current_t)
            
            # Normalize by baseline
            up_excess = up_intensity - self.mu
            down_excess = down_intensity - self.mu
            
            # Generate signals based on intensity differential
            intensity_diff = up_excess - down_excess
            
            if intensity_diff > self.intensity_threshold:
                # Bullish momentum cascade
                signals[symbol] = 1
            elif intensity_diff < -self.intensity_threshold:
                # Bearish momentum cascade
                signals[symbol] = -1
            else:
                signals[symbol] = 0
                
        return signals


class HawkesWithMemoryStrategy(BaseStrategy):
    """
    Enhanced Hawkes Process with adaptive memory.
    
    Uses exponentially weighted event history and adapts
    parameters based on recent market behavior.
    """
    
    def __init__(self,
                 base_mu: float = 0.05,
                 base_alpha: float = 0.4,
                 base_beta: float = 0.8,
                 memory_length: int = 100,
                 adaptation_rate: float = 0.1,
                 signal_threshold: float = 0.2):
        """
        Initialize adaptive Hawkes strategy.
        
        Args:
            base_mu: Base intensity
            base_alpha: Base excitation
            base_beta: Base decay
            memory_length: Length of memory buffer
            adaptation_rate: How fast parameters adapt
            signal_threshold: Threshold for signals
        """
        super().__init__("Hawkes Adaptive Memory")
        self.lookback_period = memory_length
        self.base_mu = base_mu
        self.base_alpha = base_alpha
        self.base_beta = base_beta
        self.memory_length = memory_length
        self.adaptation_rate = adaptation_rate
        self.signal_threshold = signal_threshold
        
        # Adaptive parameters per symbol
        self.params: Dict[str, Dict[str, float]] = {}
        self.event_memory: Dict[str, List[Tuple[int, int]]] = {}  # (time, direction)
        self.time_step: Dict[str, int] = {}
        
    def _init_symbol(self, symbol: str):
        """Initialize tracking for a new symbol."""
        if symbol not in self.params:
            self.params[symbol] = {
                'mu': self.base_mu,
                'alpha': self.base_alpha,
                'beta': self.base_beta
            }
            self.event_memory[symbol] = []
            self.time_step[symbol] = 0
    
    def _update_events(self, symbol: str, price_array: np.ndarray):
        """Update event memory with new price data."""
        if len(price_array) < 2:
            return
            
        # Calculate latest return
        ret = (price_array[-1] - price_array[-2]) / price_array[-2]
        self.time_step[symbol] += 1
        
        # Detect significant moves
        volatility = np.std(np.diff(price_array[-20:]) / price_array[-20:-1]) if len(price_array) >= 20 else 0.01
        threshold = 1.5 * volatility
        
        if ret > threshold:
            self.event_memory[symbol].append((self.time_step[symbol], 1))
        elif ret < -threshold:
            self.event_memory[symbol].append((self.time_step[symbol], -1))
            
        # Trim memory
        if len(self.event_memory[symbol]) > self.memory_length:
            self.event_memory[symbol] = self.event_memory[symbol][-self.memory_length:]
    
    def _calculate_adaptive_intensity(self, symbol: str, direction: int) -> float:
        """
        Calculate intensity for a specific direction.
        
        Args:
            symbol: Asset symbol
            direction: 1 for up, -1 for down
            
        Returns:
            Current intensity for that direction
        """
        params = self.params[symbol]
        events = self.event_memory[symbol]
        current_t = self.time_step[symbol]
        
        intensity = params['mu']
        
        for event_time, event_dir in events:
            if event_dir == direction and event_time < current_t:
                time_diff = current_t - event_time
                intensity += params['alpha'] * np.exp(-params['beta'] * time_diff)
                
        return intensity
    
    def _adapt_parameters(self, symbol: str, prediction_error: float):
        """Adapt Hawkes parameters based on prediction error."""
        # Simple gradient-based adaptation
        params = self.params[symbol]
        
        # Adapt mu based on baseline event rate
        events = self.event_memory[symbol]
        if len(events) > 10:
            recent_rate = len([e for e in events[-20:] if e[0] > self.time_step[symbol] - 20]) / 20
            params['mu'] += self.adaptation_rate * (recent_rate - params['mu'])
            params['mu'] = max(0.01, min(0.5, params['mu']))
        
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals using adaptive Hawkes process.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            self._init_symbol(symbol)
            
            if len(price_array) < 30:
                signals[symbol] = 0
                continue
                
            # Update event memory
            self._update_events(symbol, price_array)
            
            # Calculate directional intensities
            up_intensity = self._calculate_adaptive_intensity(symbol, 1)
            down_intensity = self._calculate_adaptive_intensity(symbol, -1)
            
            # Net intensity differential
            intensity_diff = up_intensity - down_intensity
            
            # Generate signal
            if intensity_diff > self.signal_threshold:
                signals[symbol] = 1
            elif intensity_diff < -self.signal_threshold:
                signals[symbol] = -1
            else:
                signals[symbol] = 0
                
            # Adapt parameters
            self._adapt_parameters(symbol, 0)  # Placeholder for prediction error
            
        return signals
