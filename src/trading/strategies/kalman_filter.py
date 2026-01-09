"""
Kalman Filter Trading Strategy

The Kalman Filter is an optimal state estimator that extracts the true
underlying signal (price trend) from noisy observations. It's a recursive
Bayesian filter that predicts and updates state estimates.

State Space Model:
- State equation: x_t = F * x_{t-1} + w_t  (hidden state evolution)
- Observation equation: z_t = H * x_t + v_t  (observed price)

Where:
- x_t is the hidden state (true price/trend)
- z_t is the observed price
- F is the state transition matrix
- H is the observation matrix
- w_t ~ N(0, Q) is process noise
- v_t ~ N(0, R) is measurement noise

The Kalman Filter provides:
1. Optimal estimate of true price (noise removal)
2. Trend/velocity estimation
3. Prediction with confidence intervals
"""

import numpy as np
from typing import Dict, Optional, Tuple
from .base_strategy import BaseStrategy


class KalmanFilterStrategy(BaseStrategy):
    """
    Kalman Filter-based trading strategy.
    
    Uses a constant velocity model where the state includes
    both price and price velocity (trend).
    
    Trading logic:
    - Buy when filtered price velocity is positive
    - Sell when filtered price velocity is negative
    - Uses prediction error for signal confidence
    """
    
    def __init__(self,
                 process_noise: float = 0.01,
                 measurement_noise: float = 0.1,
                 velocity_threshold: float = 0.0005,
                 lookback: int = 20,
                 use_prediction_error: bool = True):
        """
        Initialize Kalman Filter strategy.
        
        Args:
            process_noise: Q - uncertainty in the model
            measurement_noise: R - uncertainty in measurements
            velocity_threshold: Minimum velocity for signal
            lookback: Periods for initialization
            use_prediction_error: Use prediction error for confidence
        """
        super().__init__("Kalman Filter")
        self.lookback_period = lookback
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.velocity_threshold = velocity_threshold
        self.lookback = lookback
        self.use_prediction_error = use_prediction_error
        
        # Kalman state per symbol
        self.kalman_state: Dict[str, Dict] = {}
        
    def _init_kalman(self, symbol: str, initial_price: float):
        """
        Initialize Kalman filter state for a symbol.
        
        State vector: [price, velocity]
        """
        # State transition matrix (constant velocity model)
        # [price_new] = [1  1] [price_old]
        # [vel_new]   = [0  1] [vel_old]
        F = np.array([[1, 1],
                      [0, 1]])
        
        # Observation matrix (we only observe price)
        H = np.array([[1, 0]])
        
        # Process noise covariance
        Q = np.array([[self.process_noise, 0],
                      [0, self.process_noise]])
        
        # Measurement noise covariance
        R = np.array([[self.measurement_noise]])
        
        # Initial state estimate [price, 0 velocity]
        x = np.array([[initial_price],
                      [0]])
        
        # Initial covariance (high uncertainty)
        P = np.array([[1, 0],
                      [0, 1]])
        
        self.kalman_state[symbol] = {
            'F': F, 'H': H, 'Q': Q, 'R': R,
            'x': x, 'P': P,
            'prediction_errors': []
        }
    
    def _kalman_predict(self, state: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Kalman prediction step.
        
        x_pred = F * x
        P_pred = F * P * F' + Q
        
        Args:
            state: Kalman state dictionary
            
        Returns:
            Predicted state and covariance
        """
        F, Q, x, P = state['F'], state['Q'], state['x'], state['P']
        
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        
        return x_pred, P_pred
    
    def _kalman_update(self, state: Dict, 
                       x_pred: np.ndarray, 
                       P_pred: np.ndarray,
                       measurement: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Kalman update step.
        
        K = P_pred * H' * (H * P_pred * H' + R)^-1
        x_new = x_pred + K * (z - H * x_pred)
        P_new = (I - K * H) * P_pred
        
        Args:
            state: Kalman state dictionary
            x_pred: Predicted state
            P_pred: Predicted covariance
            measurement: Observed price
            
        Returns:
            Updated state, covariance, and innovation
        """
        H, R = state['H'], state['R']
        z = np.array([[measurement]])
        
        # Innovation (measurement residual)
        y = z - H @ x_pred
        
        # Innovation covariance
        S = H @ P_pred @ H.T + R
        
        # Kalman gain
        K = P_pred @ H.T @ np.linalg.inv(S)
        
        # Updated state
        x_new = x_pred + K @ y
        
        # Updated covariance
        I = np.eye(len(x_pred))
        P_new = (I - K @ H) @ P_pred
        
        return x_new, P_new, float(y[0, 0])
    
    def _filter_price(self, symbol: str, price: float) -> Tuple[float, float, float]:
        """
        Apply Kalman filter to new price observation.
        
        Args:
            symbol: Asset symbol
            price: Observed price
            
        Returns:
            Tuple of (filtered_price, velocity, innovation)
        """
        if symbol not in self.kalman_state:
            self._init_kalman(symbol, price)
            return price, 0.0, 0.0
            
        state = self.kalman_state[symbol]
        
        # Predict
        x_pred, P_pred = self._kalman_predict(state)
        
        # Update
        x_new, P_new, innovation = self._kalman_update(state, x_pred, P_pred, price)
        
        # Store updated state
        state['x'] = x_new
        state['P'] = P_new
        state['prediction_errors'].append(abs(innovation))
        
        # Keep only recent errors
        if len(state['prediction_errors']) > self.lookback:
            state['prediction_errors'] = state['prediction_errors'][-self.lookback:]
        
        filtered_price = float(x_new[0, 0])
        velocity = float(x_new[1, 0])
        
        return filtered_price, velocity, innovation
    
    def get_confidence(self, symbol: str) -> float:
        """
        Get signal confidence based on prediction errors.
        
        Lower prediction errors = higher confidence
        """
        if symbol not in self.kalman_state:
            return 0.5
            
        errors = self.kalman_state[symbol]['prediction_errors']
        if len(errors) < 5:
            return 0.5
            
        # Normalize by recent average
        recent_error = np.mean(errors[-5:])
        avg_error = np.mean(errors)
        
        # High confidence if recent errors are lower than average
        confidence = 1 - min(1, recent_error / (avg_error + 0.001))
        
        return confidence
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate trading signals based on Kalman-filtered velocity.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            if len(price_array) < self.lookback:
                signals[symbol] = 0
                continue
            
            # Process all prices to build up Kalman state
            # (In production, you'd do this incrementally)
            if symbol not in self.kalman_state:
                for price in price_array[:-1]:
                    self._filter_price(symbol, price)
            
            # Filter current price
            current_price = price_array[-1]
            filtered_price, velocity, innovation = self._filter_price(symbol, current_price)
            
            # Get confidence
            confidence = self.get_confidence(symbol)
            
            # Adjust threshold by confidence
            threshold = self.velocity_threshold * (2 - confidence)
            
            # Generate signal based on velocity
            if velocity > threshold:
                signals[symbol] = 1  # Positive trend
            elif velocity < -threshold:
                signals[symbol] = -1  # Negative trend
            else:
                signals[symbol] = 0
                
        return signals


class KalmanTrendStrategy(BaseStrategy):
    """
    Enhanced Kalman Filter with trend detection.
    
    Uses a second-order model with acceleration to detect
    trend changes earlier.
    """
    
    def __init__(self,
                 process_noise: float = 0.005,
                 measurement_noise: float = 0.1,
                 acceleration_threshold: float = 0.0001,
                 trend_confirmation: int = 3):
        """
        Initialize Kalman Trend strategy.
        
        Args:
            process_noise: Model uncertainty
            measurement_noise: Observation uncertainty
            acceleration_threshold: Min acceleration for signal
            trend_confirmation: Periods to confirm trend
        """
        super().__init__("Kalman Trend")
        self.lookback_period = 30
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.acceleration_threshold = acceleration_threshold
        self.trend_confirmation = trend_confirmation
        
        self.state: Dict[str, Dict] = {}
        
    def _init_state(self, symbol: str, price: float):
        """Initialize state for a symbol with position, velocity, acceleration."""
        # State: [position, velocity, acceleration]
        # F models constant acceleration
        dt = 1
        F = np.array([
            [1, dt, 0.5*dt**2],
            [0, 1, dt],
            [0, 0, 1]
        ])
        
        H = np.array([[1, 0, 0]])
        
        Q = np.eye(3) * self.process_noise
        Q[2, 2] *= 0.1  # Acceleration changes slowly
        
        R = np.array([[self.measurement_noise]])
        
        x = np.array([[price], [0], [0]])
        P = np.eye(3)
        
        self.state[symbol] = {
            'F': F, 'H': H, 'Q': Q, 'R': R, 'x': x, 'P': P,
            'velocity_history': []
        }
    
    def _filter(self, symbol: str, price: float) -> Tuple[float, float, float]:
        """
        Apply Kalman filter, return position, velocity, acceleration.
        """
        if symbol not in self.state:
            self._init_state(symbol, price)
            return price, 0, 0
            
        s = self.state[symbol]
        
        # Predict
        x_pred = s['F'] @ s['x']
        P_pred = s['F'] @ s['P'] @ s['F'].T + s['Q']
        
        # Update
        z = np.array([[price]])
        y = z - s['H'] @ x_pred
        S = s['H'] @ P_pred @ s['H'].T + s['R']
        K = P_pred @ s['H'].T @ np.linalg.inv(S)
        
        s['x'] = x_pred + K @ y
        s['P'] = (np.eye(3) - K @ s['H']) @ P_pred
        
        pos = float(s['x'][0, 0])
        vel = float(s['x'][1, 0])
        acc = float(s['x'][2, 0])
        
        s['velocity_history'].append(vel)
        if len(s['velocity_history']) > 50:
            s['velocity_history'] = s['velocity_history'][-50:]
            
        return pos, vel, acc
    
    def _is_trend_confirmed(self, symbol: str, direction: int) -> bool:
        """Check if trend is confirmed over recent periods."""
        if symbol not in self.state:
            return False
            
        vel_hist = self.state[symbol]['velocity_history']
        if len(vel_hist) < self.trend_confirmation:
            return False
            
        recent = vel_hist[-self.trend_confirmation:]
        
        if direction > 0:
            return all(v > 0 for v in recent)
        else:
            return all(v < 0 for v in recent)
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals based on Kalman trend analysis.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            if len(price_array) < 20:
                signals[symbol] = 0
                continue
            
            # Initialize filter if needed
            if symbol not in self.state:
                for p in price_array[:-1]:
                    self._filter(symbol, p)
            
            # Filter current price
            pos, vel, acc = self._filter(symbol, price_array[-1])
            
            # Signal based on acceleration and confirmed trend
            if acc > self.acceleration_threshold and self._is_trend_confirmed(symbol, 1):
                signals[symbol] = 1
            elif acc < -self.acceleration_threshold and self._is_trend_confirmed(symbol, -1):
                signals[symbol] = -1
            elif vel > 0.001:  # Fallback to velocity
                signals[symbol] = 1
            elif vel < -0.001:
                signals[symbol] = -1
            else:
                signals[symbol] = 0
                
        return signals


class KalmanPairsTradingStrategy(BaseStrategy):
    """
    Kalman Filter for pairs trading.
    
    Uses Kalman filter to estimate the dynamic hedge ratio
    between two cointegrated assets, trading the spread.
    """
    
    def __init__(self,
                 pair: Tuple[str, str] = ("ASSET1", "ASSET2"),
                 observation_noise: float = 0.001,
                 transition_noise: float = 0.0001,
                 entry_threshold: float = 2.0,
                 exit_threshold: float = 0.5):
        """
        Initialize Kalman Pairs Trading strategy.
        
        Args:
            pair: Tuple of two asset symbols
            observation_noise: Measurement noise
            transition_noise: State transition noise
            entry_threshold: Z-score for entry
            exit_threshold: Z-score for exit
        """
        super().__init__("Kalman Pairs")
        self.lookback_period = 50
        self.pair = pair
        self.obs_noise = observation_noise
        self.trans_noise = transition_noise
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        
        # Kalman state for hedge ratio estimation
        self.beta = 1.0  # Hedge ratio
        self.P = 1.0     # Error covariance
        self.spread_history: list = []
        
        # Position tracking
        self.in_position = False
        self.position_direction = 0
        
    def _update_hedge_ratio(self, y: float, x: float):
        """
        Update hedge ratio using Kalman filter.
        
        Models: y = beta * x + epsilon
        Beta evolves: beta_t = beta_{t-1} + w_t
        
        Args:
            y: Dependent asset price
            x: Independent asset price
        """
        # Predict
        beta_pred = self.beta
        P_pred = self.P + self.trans_noise
        
        # Update
        innovation = y - beta_pred * x
        S = x * P_pred * x + self.obs_noise
        K = P_pred * x / S
        
        self.beta = beta_pred + K * innovation
        self.P = (1 - K * x) * P_pred
        
    def _calculate_spread(self, y: float, x: float) -> float:
        """Calculate spread using current hedge ratio."""
        return y - self.beta * x
        
    def _get_zscore(self) -> float:
        """Calculate z-score of spread."""
        if len(self.spread_history) < 20:
            return 0
            
        recent = self.spread_history[-20:]
        mean = np.mean(recent)
        std = np.std(recent) + 0.0001
        
        return (self.spread_history[-1] - mean) / std
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate pairs trading signals.
        
        Args:
            market_data: DataFrame or Dict with both assets
            
        Returns:
            Signals for both assets
        """
        prices = self.to_price_dict(market_data)
        signals = {sym: 0 for sym in prices.keys()}
        
        asset1, asset2 = self.pair
        
        if asset1 not in prices or asset2 not in prices:
            return signals
            
        prices1 = prices[asset1]
        prices2 = prices[asset2]
        
        if len(prices1) < 30 or len(prices2) < 30:
            return signals
            
        # Update hedge ratio
        y, x = prices1[-1], prices2[-1]
        self._update_hedge_ratio(y, x)
        
        # Calculate spread
        spread = self._calculate_spread(y, x)
        self.spread_history.append(spread)
        
        if len(self.spread_history) > 100:
            self.spread_history = self.spread_history[-100:]
            
        # Get z-score
        zscore = self._get_zscore()
        
        # Trading logic
        if not self.in_position:
            if zscore > self.entry_threshold:
                # Spread too high, short y, long x
                signals[asset1] = -1
                signals[asset2] = 1
                self.in_position = True
                self.position_direction = -1
            elif zscore < -self.entry_threshold:
                # Spread too low, long y, short x
                signals[asset1] = 1
                signals[asset2] = -1
                self.in_position = True
                self.position_direction = 1
        else:
            # Check for exit
            if abs(zscore) < self.exit_threshold:
                # Close positions
                signals[asset1] = -self.position_direction
                signals[asset2] = self.position_direction
                self.in_position = False
                self.position_direction = 0
                
        return signals
