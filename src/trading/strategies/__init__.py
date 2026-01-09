"""Trading strategy modules"""

from .base_strategy import BaseStrategy
from .moving_average import MovingAverageStrategy
from .momentum import MomentumStrategy, MeanReversionStrategy
from .rsi_strategy import RSIStrategy
from .bollinger_bands import BollingerBandsStrategy
from .breakout import BreakoutStrategy
from .dual_momentum import DualMomentumStrategy, AdaptiveMomentumStrategy
from .macd_strategy import MACDStrategy

# Advanced Mathematical Strategies
from .hawkes_process import HawkesProcessStrategy, HawkesWithMemoryStrategy
from .ichimoku import IchimokuCloudStrategy, IchimokuMomentumStrategy
from .kalman_filter import KalmanFilterStrategy, KalmanTrendStrategy, KalmanPairsTradingStrategy
from .hmm_strategy import HMMRegimeStrategy, HMMVolatilityStrategy, GaussianHMMStrategy
from .advanced_math import (
    OrnsteinUhlenbeckStrategy,
    HurstExponentStrategy,
    EntropyStrategy,
    JumpDiffusionStrategy,
    StatArbStrategy,
)

__all__ = [
    # Base
    "BaseStrategy",
    # Classic Strategies
    "MovingAverageStrategy",
    "MomentumStrategy",
    "MeanReversionStrategy",
    "RSIStrategy",
    "BollingerBandsStrategy",
    "BreakoutStrategy",
    "DualMomentumStrategy",
    "AdaptiveMomentumStrategy",
    "MACDStrategy",
    # Advanced Mathematical Strategies
    "HawkesProcessStrategy",
    "HawkesWithMemoryStrategy",
    "IchimokuCloudStrategy",
    "IchimokuMomentumStrategy",
    "KalmanFilterStrategy",
    "KalmanTrendStrategy",
    "KalmanPairsTradingStrategy",
    "HMMRegimeStrategy",
    "HMMVolatilityStrategy",
    "GaussianHMMStrategy",
    "OrnsteinUhlenbeckStrategy",
    "HurstExponentStrategy",
    "EntropyStrategy",
    "JumpDiffusionStrategy",
    "StatArbStrategy",
]
