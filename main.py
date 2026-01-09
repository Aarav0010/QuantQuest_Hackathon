"""
QuantQuest Trading Platform - Main Application

A comprehensive simulated trading platform demonstrating:
1. Synthetic market data generation (Random Walk, Jump Diffusion, GARCH)
2. Strategy execution engine with multiple trading strategies
3. Real-time P&L tracking (Realized + Unrealized)
4. Portfolio exposure monitoring
"""

import sys
from datetime import datetime

from src.market_data.data_generator import MarketDataGenerator
from src.trading.trading_engine import TradingEngine
from src.trading.strategies.moving_average import MovingAverageStrategy
from src.trading.strategies.momentum import MomentumStrategy, MeanReversionStrategy
from src.trading.strategies.rsi_strategy import RSIStrategy
from src.trading.strategies.bollinger_bands import BollingerBandsStrategy
from src.trading.strategies.breakout import BreakoutStrategy
from src.trading.strategies.dual_momentum import DualMomentumStrategy, AdaptiveMomentumStrategy
from src.trading.strategies.macd_strategy import MACDStrategy
# Advanced Mathematical Strategies
from src.trading.strategies.hawkes_process import HawkesProcessStrategy, HawkesWithMemoryStrategy
from src.trading.strategies.ichimoku import IchimokuCloudStrategy, IchimokuMomentumStrategy
from src.trading.strategies.kalman_filter import KalmanFilterStrategy, KalmanTrendStrategy
from src.trading.strategies.hmm_strategy import HMMRegimeStrategy, HMMVolatilityStrategy, GaussianHMMStrategy
from src.trading.strategies.advanced_math import (
    OrnsteinUhlenbeckStrategy,
    HurstExponentStrategy,
    EntropyStrategy,
    JumpDiffusionStrategy,
    StatArbStrategy,
)
from src.portfolio.portfolio_manager import PortfolioManager


def print_banner():
    """Print application banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                                                                              ║
    ║     ██████╗ ██╗   ██╗ █████╗ ███╗   ██╗████████╗ ██████╗ ██╗   ██╗███████╗  ║
    ║    ██╔═══██╗██║   ██║██╔══██╗████╗  ██║╚══██╔══╝██╔═══██╗██║   ██║██╔════╝  ║
    ║    ██║   ██║██║   ██║███████║██╔██╗ ██║   ██║   ██║   ██║██║   ██║█████╗    ║
    ║    ██║▄▄ ██║██║   ██║██╔══██║██║╚██╗██║   ██║   ██║▄▄ ██║██║   ██║██╔══╝    ║
    ║    ╚██████╔╝╚██████╔╝██║  ██║██║ ╚████║   ██║   ╚██████╔╝╚██████╔╝███████╗  ║
    ║     ╚══▀▀═╝  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═╝    ╚══▀▀═╝  ╚═════╝ ╚══════╝  ║
    ║                                                                              ║
    ║                    ALGORITHMIC TRADING SIMULATION PLATFORM                   ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_section(title: str, width: int = 80):
    """Print a section header."""
    print(f"\n{'═'*width}")
    print(f"{title:^{width}}")
    print(f"{'═'*width}\n")


def run_simulation(strategy_name: str = "moving_average", verbose: bool = True):
    """
    Run a complete trading simulation.
    
    Args:
        strategy_name: Name of strategy to use
        verbose: Print detailed output
    """
    print_banner()
    
    # Configuration
    INITIAL_CAPITAL = 100000
    SYMBOLS = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    SIMULATION_DAYS = 252  # 1 year of trading
    
    print_section("SIMULATION CONFIGURATION")
    print(f"  {'Initial Capital:':<25} ${INITIAL_CAPITAL:>15,.2f}")
    print(f"  {'Trading Assets:':<25} {', '.join(SYMBOLS)}")
    print(f"  {'Simulation Period:':<25} {SIMULATION_DAYS} days (~1 year)")
    print(f"  {'Strategy:':<25} {strategy_name.replace('_', ' ').title()}")
    
    # Step 1: Generate Market Data
    print_section("STEP 1: MARKET DATA GENERATION")
    print("  Generating synthetic market data using:")
    print("    • Geometric Brownian Motion (Random Walk)")
    print("    • GARCH-like Volatility Clustering")
    print("    • Jump Diffusion for realistic price gaps")
    print()
    
    data_generator = MarketDataGenerator(
        symbols=SYMBOLS,
        drift=0.0002,      # Slight upward drift (5% annual)
        volatility=0.02,   # 2% daily volatility (~32% annual)
        seed=42            # For reproducibility
    )
    
    market_data = data_generator.generate_historical_data(
        days=SIMULATION_DAYS,
        include_jumps=True,
        volatility_clustering=True
    )
    
    print(f"  ✓ Generated {len(market_data):,} data points")
    print(f"  ✓ Date Range: {market_data['timestamp'].min().strftime('%Y-%m-%d')} to "
          f"{market_data['timestamp'].max().strftime('%Y-%m-%d')}")
    
    # Show sample prices
    print("\n  Sample Initial Prices:")
    first_day = market_data[market_data['timestamp'] == market_data['timestamp'].min()]
    for _, row in first_day.iterrows():
        print(f"    {row['symbol']}: ${row['close']:.2f}")
    
    # Step 2: Initialize Portfolio
    print_section("STEP 2: PORTFOLIO INITIALIZATION")
    portfolio = PortfolioManager(initial_capital=INITIAL_CAPITAL)
    print(f"  ✓ Portfolio created with ${INITIAL_CAPITAL:,.2f} initial capital")
    print(f"  ✓ Ready to track:")
    print(f"      • Realized P&L (from closed trades)")
    print(f"      • Unrealized P&L (open positions)")
    print(f"      • Portfolio exposure (per asset and total)")
    
    # Step 3: Select and Initialize Strategy
    print_section("STEP 3: STRATEGY SELECTION")
    
    if strategy_name == "moving_average":
        strategy = MovingAverageStrategy(short_window=20, long_window=50)
        print("  Strategy: Moving Average Crossover")
        print("    • Buy when 20-day MA crosses above 50-day MA (Golden Cross)")
        print("    • Sell when 20-day MA crosses below 50-day MA (Death Cross)")
        print(f"    • Lookback period: {strategy.lookback_period} days")
    
    elif strategy_name == "momentum":
        strategy = MomentumStrategy(lookback_period=20, threshold=0.02)
        print("  Strategy: Momentum Trading")
        print("    • Buy when price momentum exceeds +2% over 20 days")
        print("    • Sell when price momentum falls below -2%")
        print(f"    • Lookback period: {strategy.lookback_period} days")
    
    elif strategy_name == "mean_reversion":
        strategy = MeanReversionStrategy(lookback_period=20, std_threshold=2.0)
        print("  Strategy: Mean Reversion")
        print("    • Buy when price falls 2σ below 20-day mean")
        print("    • Sell when price rises 2σ above 20-day mean")
        print(f"    • Lookback period: {strategy.lookback_period} days")
    
    elif strategy_name == "rsi":
        strategy = RSIStrategy(rsi_period=14, oversold_threshold=30, overbought_threshold=70)
        print("  Strategy: RSI Mean Reversion")
        print("    • Buy when RSI < 30 (oversold)")
        print("    • Sell when RSI > 70 (overbought)")
        print(f"    • RSI Period: {strategy.rsi_period} days")
    
    elif strategy_name == "bollinger":
        strategy = BollingerBandsStrategy(period=20, num_std=2.0)
        print("  Strategy: Bollinger Bands")
        print("    • Buy when price touches lower band (oversold)")
        print("    • Sell when price touches upper band (overbought)")
        print(f"    • Period: {strategy.period}, Bands: ±{strategy.num_std}σ")
    
    elif strategy_name == "breakout":
        strategy = BreakoutStrategy(lookback_period=20, atr_period=14, atr_multiplier=0.5)
        print("  Strategy: Breakout with ATR")
        print("    • Buy on breakout above 20-day high")
        print("    • Sell on breakdown below 20-day low")
        print(f"    • ATR confirmation: {strategy.atr_multiplier}x ATR buffer")
    
    elif strategy_name == "dual_momentum":
        strategy = DualMomentumStrategy(momentum_period=20, top_n=2)
        print("  Strategy: Dual Momentum")
        print("    • Combines absolute + relative momentum")
        print("    • Holds top 2 assets with positive momentum")
        print(f"    • Lookback period: {strategy.momentum_period} days")
    
    elif strategy_name == "macd":
        strategy = MACDStrategy(fast_period=12, slow_period=26, signal_period=9)
        print("  Strategy: MACD Crossover")
        print("    • Buy when MACD crosses above Signal line")
        print("    • Sell when MACD crosses below Signal line")
        print(f"    • Settings: {strategy.fast_period}/{strategy.slow_period}/{strategy.signal_period}")
    
    elif strategy_name == "adaptive":
        strategy = AdaptiveMomentumStrategy(base_period=20, min_period=5, max_period=50)
        print("  Strategy: Adaptive Momentum")
        print("    • Adjusts lookback based on volatility")
        print("    • Faster in high vol, slower in low vol")
        print(f"    • Range: {strategy.min_period}-{strategy.max_period} days")
    
    # === ADVANCED MATHEMATICAL STRATEGIES ===
    elif strategy_name == "hawkes":
        strategy = HawkesProcessStrategy(mu=0.1, alpha=0.5, beta=1.0, intensity_threshold=0.3)
        print("  Strategy: Hawkes Process")
        print("    • Self-exciting point process for momentum cascades")
        print("    • Detects clustering of market events")
        print(f"    • Branching ratio: {strategy.alpha/strategy.beta:.2f}")
    
    elif strategy_name == "hawkes_memory":
        strategy = HawkesWithMemoryStrategy(base_mu=0.05, base_alpha=0.4, base_beta=0.8)
        print("  Strategy: Hawkes with Adaptive Memory")
        print("    • Enhanced Hawkes with parameter adaptation")
        print("    • Learns from recent market behavior")
    
    elif strategy_name == "ichimoku":
        strategy = IchimokuCloudStrategy(tenkan_period=9, kijun_period=26, senkou_b_period=52)
        print("  Strategy: Ichimoku Cloud (一目均衡表)")
        print("    • Complete Japanese technical analysis system")
        print("    • Tenkan-sen, Kijun-sen, Senkou Spans, Chikou")
        print("    • Cloud = Support/Resistance zones")
    
    elif strategy_name == "ichimoku_momentum":
        strategy = IchimokuMomentumStrategy(tenkan_period=9, kijun_period=26)
        print("  Strategy: Ichimoku + Momentum")
        print("    • Ichimoku signals with momentum confirmation")
        print("    • Stronger signals with dual confirmation")
    
    elif strategy_name == "kalman":
        strategy = KalmanFilterStrategy(process_noise=0.01, measurement_noise=0.1)
        print("  Strategy: Kalman Filter")
        print("    • Optimal state estimation from noisy prices")
        print("    • Extracts true trend from noise")
        print("    • Trades on filtered velocity")
    
    elif strategy_name == "kalman_trend":
        strategy = KalmanTrendStrategy(process_noise=0.005, measurement_noise=0.1)
        print("  Strategy: Kalman Trend")
        print("    • Second-order Kalman with acceleration")
        print("    • Detects trend changes earlier")
    
    elif strategy_name == "hmm":
        strategy = HMMRegimeStrategy(n_states=3, lookback=50)
        print("  Strategy: Hidden Markov Model (HMM)")
        print("    • Detects market regimes: Bull/Bear/Sideways")
        print("    • Uses Viterbi/Forward algorithms")
        print("    • Trades based on regime probabilities")
    
    elif strategy_name == "hmm_volatility":
        strategy = HMMVolatilityStrategy(n_vol_states=3, lookback=30)
        print("  Strategy: HMM Volatility Regime")
        print("    • Detects volatility regimes: Low/Med/High")
        print("    • Adjusts exposure based on vol state")
    
    elif strategy_name == "gaussian_hmm":
        strategy = GaussianHMMStrategy(n_states=3, lookback=60)
        print("  Strategy: Gaussian HMM")
        print("    • Full covariance Gaussian emissions")
        print("    • Models returns + volatility jointly")
    
    elif strategy_name == "ornstein_uhlenbeck" or strategy_name == "ou":
        strategy = OrnsteinUhlenbeckStrategy(lookback=60, entry_zscore=1.5, exit_zscore=0.5)
        print("  Strategy: Ornstein-Uhlenbeck Mean Reversion")
        print("    • Canonical mean-reverting process")
        print("    • dX = θ(μ - X)dt + σdW")
        print("    • Trades based on half-life and z-score")
    
    elif strategy_name == "hurst":
        strategy = HurstExponentStrategy(lookback=100, trend_threshold=0.55, mr_threshold=0.45)
        print("  Strategy: Hurst Exponent")
        print("    • Measures market memory/persistence")
        print("    • H > 0.5: Trending → Momentum")
        print("    • H < 0.5: Mean-reverting → Fade moves")
    
    elif strategy_name == "entropy":
        strategy = EntropyStrategy(lookback=50, n_bins=10)
        print("  Strategy: Entropy-Based")
        print("    • Measures market disorder/uncertainty")
        print("    • Low entropy → predictable → trade")
        print("    • High entropy → chaotic → sit out")
    
    elif strategy_name == "jump_diffusion" or strategy_name == "jump":
        strategy = JumpDiffusionStrategy(lookback=50, jump_threshold=3.0, fade_jumps=True)
        print("  Strategy: Jump Diffusion Detection")
        print("    • Detects abnormal price moves (jumps)")
        print("    • Based on Merton's Jump-Diffusion model")
        print(f"    • {'Fading' if strategy.fade_jumps else 'Following'} jumps")
    
    elif strategy_name == "statarb":
        strategy = StatArbStrategy(lookback=100, entry_zscore=2.0, exit_zscore=0.5)
        print("  Strategy: Statistical Arbitrage")
        print("    • Cointegration-based pairs trading")
        print("    • Engle-Granger testing for spreads")
        print("    • Trades mean-reverting spreads")
    
    else:
        print(f"  Unknown strategy: {strategy_name}, using Moving Average")
        strategy = MovingAverageStrategy(short_window=20, long_window=50)
    
    # Step 4: Initialize Trading Engine
    print_section("STEP 4: TRADING ENGINE")
    engine = TradingEngine(
        portfolio=portfolio,
        strategy=strategy,
        commission=0.001,          # 0.1% commission per trade
        position_size_pct=0.2,     # Max 20% of capital per position
        max_positions=5            # Max 5 concurrent positions
    )
    
    print(f"  ✓ Trading engine initialized")
    print(f"  ✓ Commission rate: 0.1%")
    print(f"  ✓ Position sizing: 20% max per trade")
    print(f"  ✓ Max concurrent positions: 5")
    
    # Step 5: Run Simulation
    print_section("STEP 5: RUNNING SIMULATION")
    print("  Processing market data and executing trades...\n")
    
    metrics = engine.run(market_data, verbose=verbose, print_interval=50)
    
    # Step 6: Final Results
    print_section("SIMULATION COMPLETE")
    
    # Get trade history
    trade_history = engine.get_trade_history()
    if not trade_history.empty:
        print("  Recent Trade Activity:")
        print("  " + "-"*70)
        recent = trade_history.tail(5)
        for _, trade in recent.iterrows():
            action = "BUY " if trade['side'] == 'buy' else "SELL"
            print(f"    {action} {trade['quantity']:>4} {trade['symbol']:<5} @ ${trade['price']:>8.2f}")
    
    return metrics


def run_strategy_comparison():
    """Run and compare multiple strategies on the same market data."""
    print_banner()
    print_section("STRATEGY COMPARISON MODE")
    
    print("  Comparing different trading strategies on identical market conditions")
    print("  This demonstrates how strategy selection impacts performance.\n")
    
    strategies = [
        # Classic Strategies
        ("Moving Average", MovingAverageStrategy(short_window=20, long_window=50)),
        ("Momentum", MomentumStrategy(lookback_period=20, threshold=0.02)),
        ("Mean Reversion", MeanReversionStrategy(lookback_period=20, std_threshold=2.0)),
        ("RSI", RSIStrategy(rsi_period=14, oversold_threshold=30, overbought_threshold=70)),
        ("Bollinger Bands", BollingerBandsStrategy(period=20, num_std=2.0)),
        ("MACD", MACDStrategy(fast_period=12, slow_period=26, signal_period=9)),
        # Advanced Mathematical Strategies
        ("Hawkes Process", HawkesProcessStrategy(mu=0.1, alpha=0.5, beta=1.0)),
        ("Ichimoku Cloud", IchimokuCloudStrategy()),
        ("Kalman Filter", KalmanFilterStrategy(process_noise=0.01, measurement_noise=0.1)),
        ("HMM Regime", HMMRegimeStrategy(n_states=3, lookback=50)),
        ("Ornstein-Uhlenbeck", OrnsteinUhlenbeckStrategy(lookback=60, entry_zscore=1.5)),
        ("Hurst Exponent", HurstExponentStrategy(lookback=100)),
        ("Entropy", EntropyStrategy(lookback=50)),
        ("Jump Diffusion", JumpDiffusionStrategy(lookback=50, fade_jumps=True)),
    ]

    INITIAL_CAPITAL = 100000
    SYMBOLS = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    SIMULATION_DAYS = 252

    # Generate market data once (same for all strategies)
    print("  Generating market data...")
    data_generator = MarketDataGenerator(
        symbols=SYMBOLS,
        drift=0.0002,
        volatility=0.02,
        seed=42
    )
    market_data = data_generator.generate_historical_data(
        days=SIMULATION_DAYS,
        include_jumps=True,
        volatility_clustering=True
    )
    print(f"  ✓ Generated {len(market_data):,} data points\n")
    
    results = []
    
    for strategy_name, strategy in strategies:
        print(f"\n  Testing: {strategy_name}")
        print("  " + "-"*50)
        
        # Create fresh portfolio for each strategy
        portfolio = PortfolioManager(initial_capital=INITIAL_CAPITAL)
        
        # Create trading engine
        engine = TradingEngine(
            portfolio=portfolio,
            strategy=strategy,
            commission=0.001,
            position_size_pct=0.2,
            max_positions=5
        )
        
        # Run simulation (quiet mode)
        metrics = engine.run(market_data, verbose=False)
        
        # Store results
        results.append({
            'strategy': strategy_name,
            'final_value': metrics['final_value'],
            'total_return': metrics['total_return'],
            'sharpe_ratio': metrics['sharpe_ratio'],
            'max_drawdown': metrics['max_drawdown'],
            'num_trades': metrics['num_trades'],
            'win_rate': metrics.get('win_rate', 0),
            'profit_factor': metrics.get('profit_factor', 0)
        })
        
        # Quick summary
        print(f"    Final Value:   ${metrics['final_value']:>12,.2f}")
        print(f"    Total Return:  {metrics['total_return']*100:>+12.2f}%")
        print(f"    Sharpe Ratio:  {metrics['sharpe_ratio']:>12.2f}")
        print(f"    Max Drawdown:  {metrics['max_drawdown']*100:>12.2f}%")
        print(f"    Trades:        {metrics['num_trades']:>12}")
    
    # Print comparison table
    print_section("STRATEGY COMPARISON RESULTS")
    
    # Sort by total return
    results.sort(key=lambda x: x['total_return'], reverse=True)
    
    # Header
    print(f"  {'Strategy':<18} {'Return':>10} {'Sharpe':>10} {'Drawdown':>12} {'Win Rate':>10} {'Trades':>8}")
    print("  " + "-"*70)
    
    for i, result in enumerate(results):
        rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        print(
            f"  {rank}{result['strategy']:<16} "
            f"{result['total_return']*100:>+9.2f}% "
            f"{result['sharpe_ratio']:>10.2f} "
            f"{result['max_drawdown']*100:>11.2f}% "
            f"{result['win_rate']*100:>9.1f}% "
            f"{result['num_trades']:>8}"
        )
    
    print("\n  Winner: " + results[0]['strategy'])
    print(f"  Best Return: {results[0]['total_return']*100:+.2f}%")
    print()


def run_streaming_demo():
    """Demonstrate real-time streaming data capabilities."""
    print_banner()
    print_section("STREAMING DATA DEMONSTRATION")
    
    print("  This demo shows the platform's streaming data capabilities.")
    print("  Market data is generated tick-by-tick in real-time.\n")
    
    SYMBOLS = ['AAPL', 'GOOGL', 'MSFT']
    NUM_TICKS = 500
    
    # Create data generator
    data_generator = MarketDataGenerator(
        symbols=SYMBOLS,
        drift=0.0001,
        volatility=0.015,
        seed=None  # Random for variety
    )
    
    # Create portfolio and engine
    portfolio = PortfolioManager(initial_capital=50000)
    strategy = MovingAverageStrategy(short_window=10, long_window=30)
    engine = TradingEngine(
        portfolio=portfolio,
        strategy=strategy,
        commission=0.001
    )
    
    print(f"  Streaming {NUM_TICKS} ticks of market data...")
    print("  " + "-"*50)
    
    # Track prices for display
    tick_count = 0
    price_history = {s: [] for s in SYMBOLS}
    
    for prices in data_generator.stream_prices(num_ticks=NUM_TICKS):
        tick_count += 1
        
        # Track prices
        for symbol, price in prices.items():
            price_history[symbol].append(price)
        
        # Update portfolio
        portfolio.update_prices(prices)
        
        # Show periodic updates
        if tick_count % 100 == 0:
            print(f"\n  Tick {tick_count}:")
            for symbol in SYMBOLS:
                current = prices[symbol]
                start = price_history[symbol][0]
                change = ((current - start) / start) * 100
                print(f"    {symbol}: ${current:.2f} ({change:+.2f}%)")
            
            print(f"    Portfolio: ${portfolio.get_total_value():,.2f}")
    
    print("\n  " + "-"*50)
    print(f"  ✓ Processed {NUM_TICKS} streaming ticks")
    print(f"  ✓ Final Portfolio Value: ${portfolio.get_total_value():,.2f}")


def show_features():
    """Display platform features and capabilities."""
    print_banner()
    print_section("PLATFORM FEATURES")
    
    features = """
    MARKET DATA GENERATION
    ══════════════════════
    • Geometric Brownian Motion (Random Walk)
    • Jump Diffusion (Merton Model) for sudden price moves
    • GARCH-like Volatility Clustering
    • Correlated multi-asset simulation
    • Real-time streaming data generation
    • Configurable drift, volatility, and jump parameters

    TRADING ENGINE
    ══════════════
    • 23+ Trading Strategies (Classic + Advanced)
    • Market order execution with realistic commission
    • Position sizing controls (% of capital, max positions)
    • Real-time signal processing
    • Order history and trade logging

    CLASSIC STRATEGIES
    ══════════════════
    • Moving Average Crossover (Golden/Death Cross)
    • Momentum Trading (Rate of Change)
    • Mean Reversion (Z-Score Based)
    • RSI (Relative Strength Index)
    • Bollinger Bands (Volatility)
    • Breakout (ATR Confirmation)
    • Dual Momentum (Absolute + Relative)
    • MACD (Moving Average Convergence Divergence)
    • Adaptive Momentum (Volatility-Adjusted)

    ADVANCED MATHEMATICAL STRATEGIES
    ════════════════════════════════
    • Hawkes Process (Self-Exciting Point Process)
      - Models momentum cascades and event clustering
      - λ(t) = μ + Σ α·exp(-β·(t - tᵢ))
    
    • Ichimoku Cloud (一目均衡表)
      - Complete Japanese technical analysis
      - Tenkan, Kijun, Senkou Spans, Chikou
    
    • Kalman Filter (State-Space Model)
      - Optimal price estimation from noisy observations
      - Trend/velocity extraction
    
    • Hidden Markov Model (HMM)
      - Regime detection: Bull/Bear/Sideways
      - Viterbi and Forward algorithms
      - Volatility regime classification
    
    • Ornstein-Uhlenbeck Process
      - Canonical mean-reverting diffusion
      - dX = θ(μ - X)dt + σdW
      - Half-life based position sizing
    
    • Hurst Exponent (R/S Analysis)
      - H > 0.5: Trending (use momentum)
      - H < 0.5: Mean-reverting (fade moves)
      - H = 0.5: Random walk (no edge)
    
    • Shannon Entropy
      - Measures market disorder/uncertainty
      - Low entropy = predictable market
    
    • Jump Diffusion Detection
      - Identifies abnormal price moves
      - Based on Merton's model
    
    • Statistical Arbitrage
      - Cointegration testing (Engle-Granger)
      - Pairs trading with dynamic hedge ratios
    • Win Rate & Profit Factor
    • Trade Statistics
    """
    print(features)


def main():
    """Main entry point with interactive menu."""
    while True:
        print("\n" + "="*70)
        print("  QUANTQUEST TRADING PLATFORM - ADVANCED MATHEMATICAL STRATEGIES")
        print("="*70)
        print("\n  ═══ CLASSIC STRATEGIES ═══")
        print("    1.  Moving Average Crossover")
        print("    2.  Momentum Trading")
        print("    3.  Mean Reversion")
        print("    4.  RSI Mean Reversion")
        print("    5.  Bollinger Bands")
        print("    6.  Breakout (ATR)")
        print("    7.  Dual Momentum")
        print("    8.  MACD Crossover")
        print("    9.  Adaptive Momentum")
        print("\n  ═══ ADVANCED MATHEMATICAL ═══")
        print("    10. Hawkes Process (Self-Exciting)")
        print("    11. Hawkes with Adaptive Memory")
        print("    12. Ichimoku Cloud (一目均衡表)")
        print("    13. Ichimoku + Momentum")
        print("    14. Kalman Filter (State Space)")
        print("    15. Kalman Trend (Acceleration)")
        print("    16. HMM Regime Detection")
        print("    17. HMM Volatility Regime")
        print("    18. Gaussian HMM")
        print("    19. Ornstein-Uhlenbeck (OU)")
        print("    20. Hurst Exponent")
        print("    21. Entropy-Based")
        print("    22. Jump Diffusion")
        print("    23. Statistical Arbitrage")
        print("\n  ═══ UTILITIES ═══")
        print("    30. Compare ALL Strategies")
        print("    31. Streaming Data Demo")
        print("    32. View Platform Features")
        print("    0.  Exit\n")
        
        choice = input("  Enter choice: ").strip()
        
        if choice == "1":
            run_simulation("moving_average")
        elif choice == "2":
            run_simulation("momentum")
        elif choice == "3":
            run_simulation("mean_reversion")
        elif choice == "4":
            run_simulation("rsi")
        elif choice == "5":
            run_simulation("bollinger")
        elif choice == "6":
            run_simulation("breakout")
        elif choice == "7":
            run_simulation("dual_momentum")
        elif choice == "8":
            run_simulation("macd")
        elif choice == "9":
            run_simulation("adaptive")
        elif choice == "10":
            run_simulation("hawkes")
        elif choice == "11":
            run_simulation("hawkes_memory")
        elif choice == "12":
            run_simulation("ichimoku")
        elif choice == "13":
            run_simulation("ichimoku_momentum")
        elif choice == "14":
            run_simulation("kalman")
        elif choice == "15":
            run_simulation("kalman_trend")
        elif choice == "16":
            run_simulation("hmm")
        elif choice == "17":
            run_simulation("hmm_volatility")
        elif choice == "18":
            run_simulation("gaussian_hmm")
        elif choice == "19":
            run_simulation("ornstein_uhlenbeck")
        elif choice == "20":
            run_simulation("hurst")
        elif choice == "21":
            run_simulation("entropy")
        elif choice == "22":
            run_simulation("jump_diffusion")
        elif choice == "23":
            run_simulation("statarb")
        elif choice == "30":
            run_strategy_comparison()
        elif choice == "31":
            run_streaming_demo()
        elif choice == "32":
            show_features()
        elif choice == "0":
            print("\n  Thank you for using QuantQuest!\n")
            sys.exit(0)
        else:
            print("\n  Invalid choice. Please try again.")
        
        input("\n  Press Enter to continue...")


if __name__ == "__main__":
    # Run with command line argument or interactive menu
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg == "compare":
            run_strategy_comparison()
        elif arg == "stream":
            run_streaming_demo()
        elif arg == "features":
            show_features()
        # Classic strategies
        elif arg in ["ma", "moving_average"]:
            run_simulation("moving_average")
        elif arg == "momentum":
            run_simulation("momentum")
        elif arg in ["mr", "mean_reversion"]:
            run_simulation("mean_reversion")
        elif arg == "rsi":
            run_simulation("rsi")
        elif arg == "bollinger":
            run_simulation("bollinger")
        elif arg == "breakout":
            run_simulation("breakout")
        elif arg in ["dual", "dual_momentum"]:
            run_simulation("dual_momentum")
        elif arg == "macd":
            run_simulation("macd")
        elif arg == "adaptive":
            run_simulation("adaptive")
        # Advanced Mathematical Strategies
        elif arg == "hawkes":
            run_simulation("hawkes")
        elif arg == "hawkes_memory":
            run_simulation("hawkes_memory")
        elif arg == "ichimoku":
            run_simulation("ichimoku")
        elif arg == "ichimoku_momentum":
            run_simulation("ichimoku_momentum")
        elif arg == "kalman":
            run_simulation("kalman")
        elif arg == "kalman_trend":
            run_simulation("kalman_trend")
        elif arg == "hmm":
            run_simulation("hmm")
        elif arg == "hmm_volatility":
            run_simulation("hmm_volatility")
        elif arg == "gaussian_hmm":
            run_simulation("gaussian_hmm")
        elif arg in ["ou", "ornstein_uhlenbeck"]:
            run_simulation("ornstein_uhlenbeck")
        elif arg == "hurst":
            run_simulation("hurst")
        elif arg == "entropy":
            run_simulation("entropy")
        elif arg in ["jump", "jump_diffusion"]:
            run_simulation("jump_diffusion")
        elif arg == "statarb":
            run_simulation("statarb")
        else:
            print(f"Unknown argument: {arg}")
            print("\nUsage: python main.py [strategy]")
            print("\nClassic: ma, momentum, mr, rsi, bollinger, breakout, dual, macd, adaptive")
            print("Advanced: hawkes, ichimoku, kalman, hmm, ou, hurst, entropy, jump, statarb")
            print("Utils: compare, stream, features")
    else:
        main()
