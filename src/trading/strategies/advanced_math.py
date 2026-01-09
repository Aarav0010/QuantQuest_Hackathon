"""
Advanced Mathematical Trading Strategies

This module implements sophisticated quantitative strategies based on
stochastic calculus, statistical physics, and mathematical finance theory.

Strategies included:
1. Ornstein-Uhlenbeck Mean Reversion
2. Hurst Exponent Trend Detection
3. Fractional Brownian Motion Analysis
4. Statistical Arbitrage with Cointegration
5. Entropy-Based Market Analysis
6. Jump-Diffusion Detection
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from .base_strategy import BaseStrategy


class OrnsteinUhlenbeckStrategy(BaseStrategy):
    """
    Ornstein-Uhlenbeck Mean Reversion Strategy.
    
    The OU process is the canonical mean-reverting process:
    dX_t = θ(μ - X_t)dt + σdW_t
    
    Where:
    - θ (theta): Speed of mean reversion
    - μ (mu): Long-term mean
    - σ (sigma): Volatility
    
    Half-life of mean reversion: ln(2) / θ
    
    Trading Logic:
    - Price significantly below mean → BUY
    - Price significantly above mean → SELL
    - Use half-life to size positions
    """
    
    def __init__(self,
                 lookback: int = 60,
                 entry_zscore: float = 1.5,
                 exit_zscore: float = 0.5,
                 min_half_life: int = 5,
                 max_half_life: int = 50):
        """
        Initialize OU strategy.
        
        Args:
            lookback: Window for parameter estimation
            entry_zscore: Z-score threshold for entry
            exit_zscore: Z-score threshold for exit
            min_half_life: Minimum acceptable half-life
            max_half_life: Maximum acceptable half-life
        """
        super().__init__("Ornstein-Uhlenbeck")
        self.lookback_period = lookback
        self.lookback = lookback
        self.entry_zscore = entry_zscore
        self.exit_zscore = exit_zscore
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        
        # Tracking
        self.ou_params: Dict[str, Dict] = {}
        self.positions: Dict[str, int] = {}
        
    def estimate_ou_parameters(self, prices: np.ndarray) -> Dict:
        """
        Estimate OU process parameters using OLS regression.
        
        From the discrete approximation:
        X_{t+1} - X_t = θ(μ - X_t) + ε_t
        
        Regress ΔX on X to get θ and μ.
        
        Args:
            prices: Array of log prices
            
        Returns:
            Dictionary with theta, mu, sigma, half_life
        """
        if len(prices) < 20:
            return {'theta': 0, 'mu': prices[-1], 'sigma': 0.01, 'half_life': float('inf')}
        
        # Use log prices for OU
        log_prices = np.log(prices)
        
        # Compute changes
        delta_x = np.diff(log_prices)
        x_lag = log_prices[:-1]
        
        # OLS: ΔX = a + b*X + ε
        # where b = -θ and a = θμ
        n = len(delta_x)
        X = np.column_stack([np.ones(n), x_lag])
        
        try:
            # Normal equation: β = (X'X)^(-1) X'y
            beta = np.linalg.lstsq(X, delta_x, rcond=None)[0]
            a, b = beta
            
            # Extract OU parameters
            theta = -b
            if theta > 0:
                mu = a / theta
            else:
                mu = np.mean(log_prices)
                theta = 0.01  # Default small value
            
            # Estimate sigma from residuals
            residuals = delta_x - (a + b * x_lag)
            sigma = np.std(residuals) * np.sqrt(252)  # Annualized
            
            # Half-life of mean reversion
            if theta > 0:
                half_life = np.log(2) / theta
            else:
                half_life = float('inf')
                
        except:
            theta = 0.01
            mu = np.mean(log_prices)
            sigma = np.std(np.diff(log_prices)) * np.sqrt(252)
            half_life = float('inf')
        
        return {
            'theta': theta,
            'mu': mu,
            'sigma': sigma,
            'half_life': half_life
        }
    
    def calculate_zscore(self, price: float, mu: float, sigma: float) -> float:
        """
        Calculate z-score of current price relative to equilibrium.
        
        Args:
            price: Current log price
            mu: Equilibrium log price
            sigma: Volatility
            
        Returns:
            Z-score
        """
        if sigma <= 0:
            sigma = 0.001
        return (np.log(price) - mu) / sigma
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate mean reversion signals based on OU model.
        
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
            
            # Initialize position tracking
            if symbol not in self.positions:
                self.positions[symbol] = 0
            
            # Estimate OU parameters
            params = self.estimate_ou_parameters(price_array[-self.lookback:])
            self.ou_params[symbol] = params
            
            # Check if mean reversion is strong enough
            half_life = params['half_life']
            if half_life < self.min_half_life or half_life > self.max_half_life:
                signals[symbol] = 0
                continue
            
            # Calculate current z-score
            current_price = price_array[-1]
            zscore = self.calculate_zscore(
                current_price, 
                params['mu'], 
                params['sigma'] / np.sqrt(252)  # Daily sigma
            )
            
            # Generate signals
            if self.positions[symbol] == 0:
                # Not in position - look for entry
                if zscore < -self.entry_zscore:
                    signals[symbol] = 1  # Price below mean → buy
                    self.positions[symbol] = 1
                elif zscore > self.entry_zscore:
                    signals[symbol] = -1  # Price above mean → sell
                    self.positions[symbol] = -1
                else:
                    signals[symbol] = 0
            else:
                # In position - look for exit
                if abs(zscore) < self.exit_zscore:
                    signals[symbol] = -self.positions[symbol]  # Close position
                    self.positions[symbol] = 0
                else:
                    signals[symbol] = 0
                    
        return signals


class HurstExponentStrategy(BaseStrategy):
    """
    Hurst Exponent Trend/Mean-Reversion Classifier.
    
    The Hurst exponent H measures the long-term memory of a time series:
    - H = 0.5: Random walk (no predictability)
    - H > 0.5: Trending (persistence)
    - H < 0.5: Mean-reverting (anti-persistence)
    
    Uses R/S analysis or DFA for estimation.
    
    Trading Logic:
    - H > 0.5: Use momentum/trend-following
    - H < 0.5: Use mean-reversion
    - H ≈ 0.5: Don't trade (unpredictable)
    """
    
    def __init__(self,
                 lookback: int = 100,
                 trend_threshold: float = 0.55,
                 mr_threshold: float = 0.45,
                 momentum_period: int = 20,
                 mr_period: int = 20):
        """
        Initialize Hurst strategy.
        
        Args:
            lookback: Window for Hurst calculation
            trend_threshold: H above this = trending
            mr_threshold: H below this = mean-reverting
            momentum_period: Period for momentum signal
            mr_period: Period for mean reversion signal
        """
        super().__init__("Hurst Exponent")
        self.lookback_period = lookback
        self.lookback = lookback
        self.trend_threshold = trend_threshold
        self.mr_threshold = mr_threshold
        self.momentum_period = momentum_period
        self.mr_period = mr_period
        
        self.hurst_history: Dict[str, List[float]] = {}
        
    def calculate_hurst_rs(self, prices: np.ndarray) -> float:
        """
        Calculate Hurst exponent using R/S (Rescaled Range) analysis.
        
        The R/S statistic scales as n^H where H is the Hurst exponent.
        
        Args:
            prices: Price array
            
        Returns:
            Hurst exponent estimate
        """
        if len(prices) < 20:
            return 0.5
        
        returns = np.diff(np.log(prices))
        n = len(returns)
        
        # Different time scales
        scales = []
        rs_values = []
        
        for scale in [8, 16, 32, 64]:
            if scale > n:
                continue
                
            num_segments = n // scale
            rs_scale = []
            
            for i in range(num_segments):
                segment = returns[i * scale:(i + 1) * scale]
                
                # Mean-adjusted cumulative sum
                mean_seg = np.mean(segment)
                cumsum = np.cumsum(segment - mean_seg)
                
                # Range
                R = np.max(cumsum) - np.min(cumsum)
                
                # Standard deviation
                S = np.std(segment, ddof=1) + 1e-10
                
                rs_scale.append(R / S)
            
            if rs_scale:
                scales.append(np.log(scale))
                rs_values.append(np.log(np.mean(rs_scale)))
        
        if len(scales) < 2:
            return 0.5
        
        # Linear regression to get Hurst exponent
        try:
            slope, _ = np.polyfit(scales, rs_values, 1)
            hurst = max(0, min(1, slope))  # Bound between 0 and 1
        except:
            hurst = 0.5
            
        return hurst
    
    def calculate_hurst_dfa(self, prices: np.ndarray) -> float:
        """
        Calculate Hurst exponent using Detrended Fluctuation Analysis.
        
        DFA is more robust to non-stationarity.
        
        Args:
            prices: Price array
            
        Returns:
            Hurst exponent estimate
        """
        if len(prices) < 50:
            return 0.5
        
        returns = np.diff(np.log(prices))
        n = len(returns)
        
        # Cumulative sum (profile)
        y = np.cumsum(returns - np.mean(returns))
        
        scales = []
        flucts = []
        
        for scale in [8, 16, 32, 64]:
            if scale > n // 4:
                continue
                
            num_segments = n // scale
            F2 = []
            
            for i in range(num_segments):
                segment = y[i * scale:(i + 1) * scale]
                
                # Linear detrend
                x = np.arange(scale)
                coef = np.polyfit(x, segment, 1)
                trend = np.polyval(coef, x)
                
                # Fluctuation
                F2.append(np.mean((segment - trend) ** 2))
            
            if F2:
                scales.append(np.log(scale))
                flucts.append(np.log(np.sqrt(np.mean(F2)) + 1e-10))
        
        if len(scales) < 2:
            return 0.5
        
        try:
            slope, _ = np.polyfit(scales, flucts, 1)
            hurst = max(0, min(1, slope))
        except:
            hurst = 0.5
            
        return hurst
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals based on Hurst exponent regime.
        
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
            
            # Initialize history
            if symbol not in self.hurst_history:
                self.hurst_history[symbol] = []
            
            # Calculate Hurst exponent
            hurst = self.calculate_hurst_rs(price_array[-self.lookback:])
            self.hurst_history[symbol].append(hurst)
            
            # Keep history bounded
            if len(self.hurst_history[symbol]) > 50:
                self.hurst_history[symbol] = self.hurst_history[symbol][-50:]
            
            # Use smoothed Hurst for stability
            if len(self.hurst_history[symbol]) >= 5:
                smoothed_hurst = np.mean(self.hurst_history[symbol][-5:])
            else:
                smoothed_hurst = hurst
            
            # Determine regime and generate signal
            if smoothed_hurst > self.trend_threshold:
                # Trending market - use momentum
                momentum = (price_array[-1] / price_array[-self.momentum_period] - 1)
                if momentum > 0.01:
                    signals[symbol] = 1
                elif momentum < -0.01:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0
                    
            elif smoothed_hurst < self.mr_threshold:
                # Mean-reverting market - fade moves
                mean_price = np.mean(price_array[-self.mr_period:])
                current = price_array[-1]
                deviation = (current - mean_price) / mean_price
                
                if deviation < -0.02:
                    signals[symbol] = 1  # Below mean, buy
                elif deviation > 0.02:
                    signals[symbol] = -1  # Above mean, sell
                else:
                    signals[symbol] = 0
            else:
                # Random walk - no edge
                signals[symbol] = 0
                
        return signals


class EntropyStrategy(BaseStrategy):
    """
    Entropy-Based Market Regime Strategy.
    
    Uses Shannon entropy to measure market uncertainty/disorder.
    High entropy = uncertain, random market
    Low entropy = ordered, predictable market
    
    Also uses Approximate Entropy (ApEn) for complexity measurement.
    """
    
    def __init__(self,
                 lookback: int = 50,
                 n_bins: int = 10,
                 low_entropy_threshold: float = 0.3,
                 high_entropy_threshold: float = 0.7):
        """
        Initialize Entropy strategy.
        
        Args:
            lookback: Window for entropy calculation
            n_bins: Number of bins for discretization
            low_entropy_threshold: Below this = ordered market
            high_entropy_threshold: Above this = chaotic market
        """
        super().__init__("Entropy")
        self.lookback_period = lookback
        self.lookback = lookback
        self.n_bins = n_bins
        self.low_entropy_threshold = low_entropy_threshold
        self.high_entropy_threshold = high_entropy_threshold
        
    def calculate_shannon_entropy(self, returns: np.ndarray) -> float:
        """
        Calculate normalized Shannon entropy of return distribution.
        
        H = -Σ p(x) * log(p(x))
        Normalized: H / log(n_bins)
        
        Args:
            returns: Array of returns
            
        Returns:
            Normalized entropy [0, 1]
        """
        if len(returns) < 10:
            return 0.5
        
        # Discretize returns into bins
        hist, _ = np.histogram(returns, bins=self.n_bins)
        
        # Probabilities
        probs = hist / (len(returns) + 1e-10)
        probs = probs[probs > 0]  # Remove zeros
        
        # Shannon entropy
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        
        # Normalize by maximum entropy
        max_entropy = np.log2(self.n_bins)
        normalized = entropy / max_entropy if max_entropy > 0 else 0.5
        
        return normalized
    
    def calculate_approx_entropy(self, data: np.ndarray, m: int = 2, r: float = 0.2) -> float:
        """
        Calculate Approximate Entropy (ApEn).
        
        Measures unpredictability of fluctuations.
        
        Args:
            data: Time series data
            m: Embedding dimension
            r: Tolerance (fraction of std)
            
        Returns:
            Approximate entropy
        """
        n = len(data)
        if n < m + 1:
            return 0
        
        r = r * np.std(data)
        
        def _phi(m):
            # Create embedded vectors
            patterns = np.array([data[i:i+m] for i in range(n - m + 1)])
            C = []
            
            for i in range(len(patterns)):
                # Count similar patterns
                count = 0
                for j in range(len(patterns)):
                    if np.max(np.abs(patterns[i] - patterns[j])) <= r:
                        count += 1
                C.append(count / len(patterns))
            
            return np.mean(np.log(np.array(C) + 1e-10))
        
        return _phi(m) - _phi(m + 1)
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals based on market entropy.
        
        Low entropy → predictable → trade confidently
        High entropy → chaotic → reduce exposure
        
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
            
            # Calculate returns
            returns = np.diff(price_array[-self.lookback:]) / price_array[-self.lookback:-1]
            
            # Calculate entropy
            entropy = self.calculate_shannon_entropy(returns)
            
            # Determine market regime
            if entropy < self.low_entropy_threshold:
                # Low entropy - ordered market, trade with trend
                momentum = np.mean(returns[-10:])
                if momentum > 0.001:
                    signals[symbol] = 1
                elif momentum < -0.001:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0
                    
            elif entropy > self.high_entropy_threshold:
                # High entropy - chaotic, don't trade
                signals[symbol] = 0
            else:
                # Medium entropy - cautious trading
                short_ma = np.mean(price_array[-10:])
                long_ma = np.mean(price_array[-30:])
                
                if short_ma > long_ma * 1.02:
                    signals[symbol] = 1
                elif short_ma < long_ma * 0.98:
                    signals[symbol] = -1
                else:
                    signals[symbol] = 0
                    
        return signals


class JumpDiffusionStrategy(BaseStrategy):
    """
    Jump-Diffusion Detection Strategy.
    
    Based on Merton's Jump-Diffusion model:
    dS/S = μdt + σdW + JdN
    
    Where N is a Poisson process with intensity λ and J is jump size.
    
    Detects abnormal price moves (jumps) and trades accordingly.
    """
    
    def __init__(self,
                 lookback: int = 50,
                 jump_threshold: float = 3.0,
                 fade_jumps: bool = True,
                 momentum_after_jump: int = 5):
        """
        Initialize Jump-Diffusion strategy.
        
        Args:
            lookback: Window for volatility estimation
            jump_threshold: Std devs for jump detection
            fade_jumps: Whether to fade (mean revert) jumps
            momentum_after_jump: Periods to track post-jump
        """
        super().__init__("Jump Diffusion")
        self.lookback_period = lookback
        self.lookback = lookback
        self.jump_threshold = jump_threshold
        self.fade_jumps = fade_jumps
        self.momentum_after_jump = momentum_after_jump
        
        self.recent_jumps: Dict[str, List[Tuple[int, float]]] = {}
        self.time_step: Dict[str, int] = {}
        
    def detect_jump(self, returns: np.ndarray) -> Tuple[bool, float]:
        """
        Detect if the latest return is a jump.
        
        Uses robust volatility estimation (median absolute deviation).
        
        Args:
            returns: Array of returns
            
        Returns:
            Tuple of (is_jump, jump_zscore)
        """
        if len(returns) < 10:
            return False, 0
        
        latest_return = returns[-1]
        historical = returns[:-1]
        
        # Robust volatility estimate using MAD
        median = np.median(historical)
        mad = np.median(np.abs(historical - median))
        robust_std = 1.4826 * mad  # Scale factor for normal distribution
        
        if robust_std < 0.0001:
            robust_std = np.std(historical)
        
        # Z-score relative to robust volatility
        zscore = (latest_return - np.mean(historical)) / (robust_std + 1e-10)
        
        is_jump = abs(zscore) > self.jump_threshold
        
        return is_jump, zscore
    
    def estimate_jump_intensity(self, symbol: str) -> float:
        """
        Estimate Poisson jump intensity λ.
        
        λ = number of jumps / time period
        """
        if symbol not in self.recent_jumps:
            return 0
            
        jumps = self.recent_jumps[symbol]
        current_t = self.time_step.get(symbol, 0)
        
        # Count recent jumps
        recent = [j for j in jumps if current_t - j[0] < self.lookback]
        
        return len(recent) / self.lookback
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate signals based on jump detection.
        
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
            
            # Initialize tracking
            if symbol not in self.recent_jumps:
                self.recent_jumps[symbol] = []
                self.time_step[symbol] = 0
            
            self.time_step[symbol] += 1
            
            # Calculate returns
            returns = np.diff(price_array) / price_array[:-1]
            
            # Detect jump
            is_jump, zscore = self.detect_jump(returns[-self.lookback:])
            
            if is_jump:
                self.recent_jumps[symbol].append(
                    (self.time_step[symbol], zscore)
                )
                
                # Keep only recent jumps
                if len(self.recent_jumps[symbol]) > 20:
                    self.recent_jumps[symbol] = self.recent_jumps[symbol][-20:]
            
            # Generate signal
            if is_jump:
                if self.fade_jumps:
                    # Fade the jump (expect mean reversion)
                    signals[symbol] = -1 if zscore > 0 else 1
                else:
                    # Follow the jump (momentum)
                    signals[symbol] = 1 if zscore > 0 else -1
            else:
                # Check for post-jump momentum
                recent_jumps = [j for j in self.recent_jumps[symbol] 
                               if self.time_step[symbol] - j[0] <= self.momentum_after_jump]
                
                if recent_jumps:
                    # Recently had a jump - cautious
                    avg_jump_dir = np.mean([j[1] for j in recent_jumps])
                    if self.fade_jumps:
                        signals[symbol] = -1 if avg_jump_dir > 0 else 1
                    else:
                        signals[symbol] = 0  # Wait for things to settle
                else:
                    signals[symbol] = 0
                    
        return signals


class StatArbStrategy(BaseStrategy):
    """
    Statistical Arbitrage with Cointegration.
    
    Implements Engle-Granger cointegration testing and trading
    for pairs of potentially cointegrated assets.
    
    If two assets are cointegrated, their spread is stationary
    and mean-reverting, creating trading opportunities.
    """
    
    def __init__(self,
                 lookback: int = 100,
                 entry_zscore: float = 2.0,
                 exit_zscore: float = 0.5,
                 coint_threshold: float = 0.05):
        """
        Initialize StatArb strategy.
        
        Args:
            lookback: Window for cointegration testing
            entry_zscore: Z-score for entry
            exit_zscore: Z-score for exit
            coint_threshold: P-value threshold for cointegration
        """
        super().__init__("Statistical Arbitrage")
        self.lookback_period = lookback
        self.lookback = lookback
        self.entry_zscore = entry_zscore
        self.exit_zscore = exit_zscore
        self.coint_threshold = coint_threshold
        
        self.hedge_ratios: Dict[Tuple[str, str], float] = {}
        self.spread_stats: Dict[Tuple[str, str], Dict] = {}
        self.positions: Dict[str, int] = {}
        
    def test_cointegration(self, y: np.ndarray, x: np.ndarray) -> Tuple[bool, float, float]:
        """
        Test for cointegration using simplified ADF test.
        
        Engle-Granger: If residuals of regression y = βx + ε are stationary,
        then y and x are cointegrated.
        
        Args:
            y: Dependent variable prices
            x: Independent variable prices
            
        Returns:
            Tuple of (is_cointegrated, hedge_ratio, adf_stat)
        """
        if len(y) != len(x) or len(y) < 30:
            return False, 1.0, 0
        
        # OLS regression to get hedge ratio
        X = np.column_stack([np.ones(len(x)), x])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            hedge_ratio = beta[1]
            
            # Calculate residuals (spread)
            residuals = y - hedge_ratio * x - beta[0]
            
            # Simplified ADF test (check for stationarity)
            # Test regression: Δresid = α + β*resid(-1) + ε
            delta_resid = np.diff(residuals)
            resid_lag = residuals[:-1]
            
            X_adf = np.column_stack([np.ones(len(resid_lag)), resid_lag])
            beta_adf = np.linalg.lstsq(X_adf, delta_resid, rcond=None)[0]
            
            # ADF statistic
            adf_stat = beta_adf[1] / (np.std(delta_resid) / np.sqrt(len(delta_resid)))
            
            # Critical values (approximate): -2.86 at 5%
            is_coint = adf_stat < -2.86
            
        except:
            return False, 1.0, 0
        
        return is_coint, hedge_ratio, adf_stat
    
    def generate_signals(self, market_data) -> Dict[str, int]:
        """
        Generate pairs trading signals for cointegrated assets.
        
        Args:
            market_data: DataFrame or Dict of asset prices
            
        Returns:
            Dictionary of signals
        """
        prices = self.to_price_dict(market_data)
        signals = {symbol: 0 for symbol in prices.keys()}
        symbols = list(prices.keys())
        
        if len(symbols) < 2:
            return signals
        
        # Test pairs for cointegration
        for i, sym1 in enumerate(symbols):
            for sym2 in symbols[i+1:]:
                if len(prices[sym1]) < self.lookback or len(prices[sym2]) < self.lookback:
                    continue
                    
                y = prices[sym1][-self.lookback:]
                x = prices[sym2][-self.lookback:]
                
                is_coint, hedge_ratio, _ = self.test_cointegration(y, x)
                
                if not is_coint:
                    continue
                    
                pair = (sym1, sym2)
                self.hedge_ratios[pair] = hedge_ratio
                
                # Calculate spread
                spread = prices[sym1][-1] - hedge_ratio * prices[sym2][-1]
                
                # Spread statistics
                historical_spread = y - hedge_ratio * x
                mean_spread = np.mean(historical_spread)
                std_spread = np.std(historical_spread)
                
                self.spread_stats[pair] = {'mean': mean_spread, 'std': std_spread}
                
                # Z-score
                zscore = (spread - mean_spread) / (std_spread + 1e-10)
                
                # Generate signals
                pos_key = f"{sym1}_{sym2}"
                if pos_key not in self.positions:
                    self.positions[pos_key] = 0
                
                if self.positions[pos_key] == 0:
                    if zscore > self.entry_zscore:
                        # Spread too high: short y, long x
                        signals[sym1] = -1
                        signals[sym2] = 1
                        self.positions[pos_key] = -1
                    elif zscore < -self.entry_zscore:
                        # Spread too low: long y, short x
                        signals[sym1] = 1
                        signals[sym2] = -1
                        self.positions[pos_key] = 1
                else:
                    if abs(zscore) < self.exit_zscore:
                        # Exit position
                        signals[sym1] = -self.positions[pos_key]
                        signals[sym2] = self.positions[pos_key]
                        self.positions[pos_key] = 0
        
        return signals
