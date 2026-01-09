"""
Hidden Markov Model (HMM) Trading Strategy

Hidden Markov Models are statistical models where the system is assumed
to follow a Markov process with unobservable (hidden) states. The HMM
is perfect for detecting market regimes (bull, bear, sideways).

Model Components:
- Hidden States: Market regimes (Bull, Bear, Sideways)
- Observations: Returns or volatility
- Transition Matrix A: P(state_t | state_{t-1})
- Emission Matrix B: P(observation | state)
- Initial Distribution π: P(initial state)

Uses:
- Regime Detection: Identify current market state
- Regime Prediction: Predict state transitions
- Risk Management: Adjust position sizes by regime
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .base_strategy import BaseStrategy


class HMMRegimeStrategy(BaseStrategy):
    """
    Hidden Markov Model for regime detection and trading.
    
    Implements a 3-state HMM:
    - State 0: Bear market (negative returns)
    - State 1: Sideways market (low volatility, near-zero returns)
    - State 2: Bull market (positive returns)
    
    Uses the Viterbi algorithm for most likely state sequence
    and Forward algorithm for current state probability.
    """
    
    def __init__(self,
                 n_states: int = 3,
                 lookback: int = 50,
                 training_window: int = 200,
                 confidence_threshold: float = 0.6):
        """
        Initialize HMM Regime strategy.
        
        Args:
            n_states: Number of hidden states (default 3)
            lookback: Recent observations for inference
            training_window: Data for parameter estimation
            confidence_threshold: Min probability for signal
        """
        super().__init__("HMM Regime")
        self.lookback_period = training_window
        self.n_states = n_states
        self.lookback = lookback
        self.training_window = training_window
        self.confidence_threshold = confidence_threshold
        
        # HMM parameters per symbol
        self.hmm_params: Dict[str, Dict] = {}
        
        # State names for clarity
        self.state_names = {0: 'Bear', 1: 'Sideways', 2: 'Bull'}
        
    def _init_hmm_params(self, symbol: str):
        """
        Initialize HMM parameters with reasonable priors.
        
        These will be updated via Baum-Welch algorithm or
        set heuristically based on observed data.
        """
        n = self.n_states
        
        # Transition matrix (states tend to persist)
        # High diagonal = regime persistence
        A = np.array([
            [0.8, 0.15, 0.05],   # Bear -> Bear/Sideways/Bull
            [0.1, 0.8, 0.1],    # Sideways -> Bear/Sideways/Bull
            [0.05, 0.15, 0.8]   # Bull -> Bear/Sideways/Bull
        ])
        
        # Initial state distribution
        pi = np.array([0.2, 0.5, 0.3])  # Prior: likely sideways
        
        # Emission parameters (returns are Gaussian)
        # Mean and std for each state
        emission_means = np.array([-0.02, 0.0, 0.02])  # Bear/Sideways/Bull
        emission_stds = np.array([0.03, 0.01, 0.025])  # High vol in bear
        
        self.hmm_params[symbol] = {
            'A': A,
            'pi': pi,
            'means': emission_means,
            'stds': emission_stds,
            'prev_state': None,
            'state_history': []
        }
    
    def _estimate_parameters(self, symbol: str, returns: np.ndarray):
        """
        Estimate HMM parameters from data using simple heuristics.
        
        In production, you'd use Baum-Welch (EM algorithm).
        Here we use a simplified approach based on return distribution.
        
        Args:
            symbol: Asset symbol
            returns: Array of historical returns
        """
        if symbol not in self.hmm_params:
            self._init_hmm_params(symbol)
            
        params = self.hmm_params[symbol]
        
        # Estimate emission parameters from return distribution
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        
        # Heuristic means based on overall statistics
        params['means'] = np.array([
            mean_ret - 1.5 * std_ret,  # Bear
            mean_ret,                   # Sideways
            mean_ret + 1.5 * std_ret   # Bull
        ])
        
        # Heuristic stds
        params['stds'] = np.array([
            std_ret * 1.5,  # Bear (high vol)
            std_ret * 0.5,  # Sideways (low vol)
            std_ret * 1.2   # Bull (moderate vol)
        ])
    
    def _gaussian_emission(self, x: float, mean: float, std: float) -> float:
        """
        Calculate Gaussian emission probability.
        
        P(x | state) = N(x; mean, std)
        """
        if std <= 0:
            std = 0.001
        return (1 / (std * np.sqrt(2 * np.pi))) * \
               np.exp(-0.5 * ((x - mean) / std) ** 2)
    
    def _forward_algorithm(self, 
                           observations: np.ndarray, 
                           params: Dict) -> np.ndarray:
        """
        Forward algorithm to compute state probabilities.
        
        α_t(j) = P(O_1,...,O_t, S_t=j | λ)
        
        Args:
            observations: Array of observed returns
            params: HMM parameters
            
        Returns:
            Array of state probabilities at final time
        """
        A = params['A']
        pi = params['pi']
        means = params['means']
        stds = params['stds']
        n_states = self.n_states
        T = len(observations)
        
        # Forward variables
        alpha = np.zeros((T, n_states))
        
        # Initialization
        for s in range(n_states):
            alpha[0, s] = pi[s] * self._gaussian_emission(
                observations[0], means[s], stds[s]
            )
        
        # Normalize to prevent underflow
        alpha[0] = alpha[0] / (np.sum(alpha[0]) + 1e-10)
        
        # Recursion
        for t in range(1, T):
            for j in range(n_states):
                # Sum over previous states
                alpha[t, j] = 0
                for i in range(n_states):
                    alpha[t, j] += alpha[t-1, i] * A[i, j]
                alpha[t, j] *= self._gaussian_emission(
                    observations[t], means[j], stds[j]
                )
            
            # Normalize
            alpha[t] = alpha[t] / (np.sum(alpha[t]) + 1e-10)
        
        return alpha[-1]  # Final state probabilities
    
    def _viterbi(self, 
                 observations: np.ndarray, 
                 params: Dict) -> List[int]:
        """
        Viterbi algorithm for most likely state sequence.
        
        Args:
            observations: Array of observed returns
            params: HMM parameters
            
        Returns:
            List of most likely states
        """
        A = params['A']
        pi = params['pi']
        means = params['means']
        stds = params['stds']
        n_states = self.n_states
        T = len(observations)
        
        # Use log probabilities for numerical stability
        log_A = np.log(A + 1e-10)
        log_pi = np.log(pi + 1e-10)
        
        # Viterbi variables
        V = np.zeros((T, n_states))
        backpointer = np.zeros((T, n_states), dtype=int)
        
        # Initialization
        for s in range(n_states):
            V[0, s] = log_pi[s] + np.log(
                self._gaussian_emission(observations[0], means[s], stds[s]) + 1e-10
            )
        
        # Recursion
        for t in range(1, T):
            for j in range(n_states):
                probs = V[t-1] + log_A[:, j]
                backpointer[t, j] = np.argmax(probs)
                V[t, j] = np.max(probs) + np.log(
                    self._gaussian_emission(observations[t], means[j], stds[j]) + 1e-10
                )
        
        # Backtrack
        states = [0] * T
        states[T-1] = np.argmax(V[T-1])
        
        for t in range(T-2, -1, -1):
            states[t] = backpointer[t+1, states[t+1]]
        
        return states
    
    def _get_current_regime(self, symbol: str, 
                           returns: np.ndarray) -> Tuple[int, float]:
        """
        Determine current market regime.
        
        Args:
            symbol: Asset symbol
            returns: Recent returns
            
        Returns:
            Tuple of (regime_index, confidence)
        """
        if symbol not in self.hmm_params:
            self._init_hmm_params(symbol)
            
        params = self.hmm_params[symbol]
        
        # Get state probabilities using forward algorithm
        state_probs = self._forward_algorithm(returns, params)
        
        # Most likely current state
        current_state = np.argmax(state_probs)
        confidence = state_probs[current_state]
        
        return current_state, confidence
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate trading signals based on HMM regime detection.
        
        - Bull regime: BUY
        - Bear regime: SELL
        - Sideways: HOLD
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            if len(price_array) < self.training_window:
                signals[symbol] = 0
                continue
            
            # Calculate returns
            returns = np.diff(price_array) / price_array[:-1]
            
            # Estimate parameters from historical data
            if symbol not in self.hmm_params or len(self.hmm_params[symbol].get('state_history', [])) < 10:
                self._estimate_parameters(symbol, returns[-self.training_window:])
            
            # Get current regime
            recent_returns = returns[-self.lookback:]
            regime, confidence = self._get_current_regime(symbol, recent_returns)
            
            # Track state history
            self.hmm_params[symbol]['state_history'].append(regime)
            
            # Generate signal based on regime
            if confidence < self.confidence_threshold:
                signals[symbol] = 0
            elif regime == 2:  # Bull
                signals[symbol] = 1
            elif regime == 0:  # Bear
                signals[symbol] = -1
            else:  # Sideways
                signals[symbol] = 0
                
        return signals


class HMMVolatilityStrategy(BaseStrategy):
    """
    HMM for volatility regime detection.
    
    Instead of bull/bear/sideways based on returns,
    this detects high/medium/low volatility regimes
    for position sizing and risk management.
    """
    
    def __init__(self,
                 n_vol_states: int = 3,
                 lookback: int = 30,
                 high_vol_scale: float = 0.5,
                 low_vol_scale: float = 1.5):
        """
        Initialize HMM Volatility strategy.
        
        Args:
            n_vol_states: Number of volatility states
            lookback: Window for volatility calculation
            high_vol_scale: Position scale in high vol
            low_vol_scale: Position scale in low vol
        """
        super().__init__("HMM Volatility")
        self.lookback_period = lookback + 20
        self.n_states = n_vol_states
        self.lookback = lookback
        self.high_vol_scale = high_vol_scale
        self.low_vol_scale = low_vol_scale
        
        self.params: Dict[str, Dict] = {}
        
    def _init_params(self, symbol: str):
        """Initialize volatility HMM parameters."""
        # Transition matrix (volatility is sticky)
        A = np.array([
            [0.7, 0.25, 0.05],  # Low -> Low/Med/High
            [0.15, 0.7, 0.15],  # Med -> Low/Med/High
            [0.1, 0.3, 0.6]    # High -> Low/Med/High (can spike down)
        ])
        
        pi = np.array([0.3, 0.5, 0.2])
        
        # Volatility levels (will be calibrated)
        vol_means = np.array([0.01, 0.02, 0.04])  # Low/Med/High
        vol_stds = np.array([0.005, 0.008, 0.015])
        
        self.params[symbol] = {
            'A': A, 'pi': pi,
            'means': vol_means, 'stds': vol_stds,
            'current_vol_regime': 1,  # Start medium
            'trend_bias': 0  # From price trend
        }
    
    def _calculate_realized_vol(self, returns: np.ndarray, window: int = 20) -> float:
        """Calculate realized volatility."""
        if len(returns) < window:
            return np.std(returns)
        return np.std(returns[-window:])
    
    def _detect_vol_regime(self, symbol: str, vol: float) -> int:
        """Detect current volatility regime using simple classification."""
        params = self.params[symbol]
        means = params['means']
        
        # Simple distance-based classification
        distances = np.abs(means - vol)
        return np.argmin(distances)
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals incorporating volatility regime.
        
        Uses momentum for direction, volatility regime for sizing.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals (magnitude indicates confidence)
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            if len(price_array) < self.lookback + 10:
                signals[symbol] = 0
                continue
            
            if symbol not in self.params:
                self._init_params(symbol)
            
            # Calculate returns
            returns = np.diff(price_array) / price_array[:-1]
            
            # Calibrate volatility levels
            long_vol = np.std(returns)
            self.params[symbol]['means'] = np.array([
                long_vol * 0.5,  # Low vol
                long_vol,        # Med vol
                long_vol * 2     # High vol
            ])
            
            # Current realized vol
            current_vol = self._calculate_realized_vol(returns)
            vol_regime = self._detect_vol_regime(symbol, current_vol)
            self.params[symbol]['current_vol_regime'] = vol_regime
            
            # Simple momentum for direction
            short_ma = np.mean(price_array[-10:])
            long_ma = np.mean(price_array[-30:])
            
            # Determine direction
            if short_ma > long_ma * 1.01:
                direction = 1
            elif short_ma < long_ma * 0.99:
                direction = -1
            else:
                direction = 0
            
            # Adjust for volatility regime
            # High vol = reduce exposure, Low vol = increase exposure
            if vol_regime == 0:  # Low vol
                signals[symbol] = direction  # Full signal
            elif vol_regime == 1:  # Medium vol
                signals[symbol] = direction  # Normal
            else:  # High vol
                signals[symbol] = 0  # Sit out high volatility
                
        return signals


class GaussianHMMStrategy(BaseStrategy):
    """
    Gaussian HMM with full covariance estimation.
    
    More sophisticated HMM that models both returns and volatility
    jointly using multivariate Gaussian emissions.
    """
    
    def __init__(self,
                 n_states: int = 3,
                 lookback: int = 60,
                 min_samples: int = 100):
        """
        Initialize Gaussian HMM strategy.
        
        Args:
            n_states: Number of hidden states
            lookback: Observation window
            min_samples: Minimum data for estimation
        """
        super().__init__("Gaussian HMM")
        self.lookback_period = min_samples
        self.n_states = n_states
        self.lookback = lookback
        self.min_samples = min_samples
        
        self.state_params: Dict[str, Dict] = {}
        
    def _estimate_regime_params(self, returns: np.ndarray) -> Dict:
        """
        Estimate regime parameters using simple clustering.
        
        In production, you'd use sklearn's GaussianHMM or hmmlearn.
        """
        # Compute rolling volatility as second feature
        vol_window = 10
        rolling_vol = np.array([
            np.std(returns[max(0, i-vol_window):i+1]) 
            for i in range(len(returns))
        ])
        
        # Stack features: [return, volatility]
        features = np.column_stack([returns, rolling_vol])
        
        # Simple k-means-like clustering for regime detection
        # Sort by volatility and split into n_states
        vol_sorted_idx = np.argsort(rolling_vol)
        n = len(returns)
        splits = np.array_split(vol_sorted_idx, self.n_states)
        
        means = []
        covs = []
        
        for split in splits:
            cluster_data = features[split]
            means.append(np.mean(cluster_data, axis=0))
            covs.append(np.cov(cluster_data.T) + np.eye(2) * 0.0001)
        
        return {
            'means': np.array(means),
            'covs': np.array(covs),
            'transition': np.ones((self.n_states, self.n_states)) / self.n_states
        }
    
    def _classify_state(self, ret: float, vol: float, params: Dict) -> int:
        """Classify current observation into a state."""
        means = params['means']
        
        # Simple Euclidean distance in feature space
        obs = np.array([ret, vol])
        distances = [np.linalg.norm(obs - m) for m in means]
        
        return np.argmin(distances)
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals using Gaussian HMM regime classification.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {}
        
        for symbol, price_array in prices.items():
            if len(price_array) < self.min_samples:
                signals[symbol] = 0
                continue
            
            # Calculate returns
            returns = np.diff(price_array) / price_array[:-1]
            
            # Estimate or update parameters
            if symbol not in self.state_params:
                self.state_params[symbol] = self._estimate_regime_params(
                    returns[-self.min_samples:]
                )
            
            # Current observation
            current_ret = returns[-1]
            current_vol = np.std(returns[-10:])
            
            # Classify current regime
            params = self.state_params[symbol]
            regime = self._classify_state(current_ret, current_vol, params)
            
            # Signal based on regime characteristics
            # States are sorted by volatility, so:
            # - State 0: Low vol (trend follow)
            # - State 1: Medium vol (momentum)
            # - State 2: High vol (risk-off)
            
            momentum = np.mean(returns[-5:])
            
            if regime == 0:  # Low vol - follow small trends
                if momentum > 0.001:
                    signals[symbol] = 1
                elif momentum < -0.001:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0
            elif regime == 1:  # Medium vol - momentum
                if momentum > 0.002:
                    signals[symbol] = 1
                elif momentum < -0.002:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0
            else:  # High vol - risk off
                signals[symbol] = 0
                
        return signals
