"""
Advanced trading strategies example.
Shows strategy framework, backtesting, and live trading patterns.
"""
import asyncio
from decimal import Decimal
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from dataclasses import dataclass
import random

from base.models import (
    Symbol, Order, OrderSide, OrderType, TimeInForce, AssetClass, Bar, Quote
)
from base.broker import BrokerConfig, create_market_order, create_limit_order
from paper.simulator import PaperTradingSimulator, SimulatorConfig


# ============================================================
# Strategy Framework
# ============================================================

@dataclass
class Signal:
    """Trading signal."""
    symbol: Symbol
    side: OrderSide
    strength: float  # 0.0 to 1.0
    timestamp: datetime
    metadata: Dict = None


class BaseStrategy:
    """Base class for trading strategies."""
    
    def __init__(self, name: str, symbols: List[Symbol]):
        self.name = name
        self.symbols = symbols
        self.position_targets: Dict[str, Decimal] = {}
    
    async def on_bar(self, bar: Bar) -> List[Signal]:
        """Process new bar data. Override in subclass."""
        return []
    
    async def on_quote(self, quote: Quote) -> List[Signal]:
        """Process new quote data. Override in subclass."""
        return []
    
    def get_target_position(self, symbol: Symbol) -> Decimal:
        """Get target position for symbol."""
        return self.position_targets.get(str(symbol), Decimal("0"))


class MovingAverageCrossover(BaseStrategy):
    """Simple moving average crossover strategy."""
    
    def __init__(self, symbols: List[Symbol], fast_period: int = 10, slow_period: int = 30):
        super().__init__("MA_Crossover", symbols)
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.price_history: Dict[str, List[Decimal]] = {str(s): [] for s in symbols}
    
    async def on_bar(self, bar: Bar) -> List[Signal]:
        sym_key = str(bar.symbol)
        self.price_history[sym_key].append(bar.close)
        
        # Keep only needed history
        max_len = max(self.fast_period, self.slow_period)
        if len(self.price_history[sym_key]) > max_len:
            self.price_history[sym_key] = self.price_history[sym_key][-max_len:]
        
        signals = []
        if len(self.price_history[sym_key]) >= self.slow_period:
            prices = self.price_history[sym_key]
            fast_ma = sum(prices[-self.fast_period:]) / self.fast_period
            slow_ma = sum(prices[-self.slow_period:]) / self.slow_period
            
            prev_fast = sum(prices[-self.fast_period-1:-1]) / self.fast_period
            prev_slow = sum(prices[-self.slow_period-1:-1]) / self.slow_period
            
            # Crossover detection
            if prev_fast <= prev_slow and fast_ma > slow_ma:
                signals.append(Signal(
                    symbol=bar.symbol,
                    side=OrderSide.BUY,
                    strength=0.8,
                    timestamp=bar.timestamp,
                    metadata={"fast_ma": float(fast_ma), "slow_ma": float(slow_ma)}
                ))
            elif prev_fast >= prev_slow and fast_ma < slow_ma:
                signals.append(Signal(
                    symbol=bar.symbol,
                    side=OrderSide.SELL,
                    strength=0.8,
                    timestamp=bar.timestamp,
                    metadata={"fast_ma": float(fast_ma), "slow_ma": float(slow_ma)}
                ))
        
        return signals


class MeanReversionStrategy(BaseStrategy):
    """Mean reversion using Bollinger Bands."""
    
    def __init__(self, symbols: List[Symbol], period: int = 20, num_std: float = 2.0):
        super().__init__("MeanReversion", symbols)
        self.period = period
        self.num_std = num_std
        self.price_history: Dict[str, List[Decimal]] = {str(s): [] for s in symbols}
    
    async def on_bar(self, bar: Bar) -> List[Signal]:
        sym_key = str(bar.symbol)
        self.price_history[sym_key].append(bar.close)
        
        if len(self.price_history[sym_key]) > self.period:
            self.price_history[sym_key] = self.price_history[sym_key][-self.period:]
        
        signals = []
        if len(self.price_history[sym_key]) >= self.period:
            prices = self.price_history[sym_key]
            mean = sum(prices) / len(prices)
            variance = sum((p - mean) ** 2 for p in prices) / len(prices)
            std = variance ** 0.5
            
            upper = mean + self.num_std * std
            lower = mean - self.num_std * std
            current = prices[-1]
            
            if current <= lower:
                signals.append(Signal(
                    symbol=bar.symbol,
                    side=OrderSide.BUY,
                    strength=0.7,
                    timestamp=bar.timestamp,
                    metadata={"price": float(current), "lower": float(lower), "mean": float(mean)}
                ))
            elif current >= upper:
                signals.append(Signal(
                    symbol=bar.symbol,
                    side=OrderSide.SELL,
                    strength=0.7,
                    timestamp=bar.timestamp,
                    metadata={"price": float(current), "upper": float(upper), "mean": float(mean)}
                ))
        
        return signals


# ============================================================
# Portfolio Manager
# ============================================================

class PortfolioManager:
    """Manages portfolio execution and risk."""
    
    def __init__(self, simulator: PaperTradingSimulator, max_position_pct: float = 0.2):
        self.simulator = simulator
        self.max_position_pct = Decimal(str(max_position_pct))
        self.strategies: List[BaseStrategy] = []
    
    def add_strategy(self, strategy: BaseStrategy):
        self.strategies.append(strategy)
    
    async def process_signals(self, signals: List[Signal]):
        """Convert signals to orders with risk checks."""
        account = await self.simulator.get_account()
        positions = await self.simulator.get_positions()
        current_positions = {str(p.symbol): p for p in positions}
        
        for signal in signals:
            sym_key = str(signal.symbol)
            current_pos = current_positions.get(sym_key)
            current_qty = current_pos.quantity if current_pos else Decimal("0")
            
            # Calculate target position based on signal strength
            max_position_value = account.equity * self.max_position_pct
            # Estimate price (would use real quote in production)
            estimated_price = Decimal("100")  # Placeholder
            max_qty = (max_position_value / estimated_price).quantize(Decimal("1"))
            
            target_qty = (max_qty * Decimal(str(signal.strength))).quantize(Decimal("1"))
            
            if signal.side == OrderSide.SELL:
                target_qty = -target_qty
            
            # Calculate order quantity
            order_qty = target_qty - current_qty
            
            if abs(order_qty) > 0:
                side = OrderSide.BUY if order_qty > 0 else OrderSide.SELL
                order = create_market_order(signal.symbol, side, abs(order_qty))
                
                print(f"  Executing: {side.value} {abs(order_qty)} {signal.symbol} "
                      f"(signal: {signal.side.value}, strength: {signal.strength:.2f})")
                
                result = await self.simulator.place_order(order)
                if result.status.value == "filled":
                    print(f"    Filled: {result.filled_quantity} @ ${result.avg_fill_price}")


# ============================================================
# Backtesting Engine
# ============================================================

class BacktestEngine:
    """Simple backtesting engine using historical bars."""
    
    def __init__(self, simulator: PaperTradingSimulator, strategy: BaseStrategy):
        self.simulator = simulator
        self.strategy = strategy
        self.portfolio_manager = PortfolioManager(simulator)
        self.portfolio_manager.add_strategy(strategy)
        self.equity_curve = []
        self.trades = []
    
    async def run(self, historical_bars: Dict[str, List[Bar]]):
        """Run backtest on historical data."""
        print(f"Running backtest for {self.strategy.name}...")
        
        # Align all symbols to same timestamps
        all_timestamps = set()
        for bars in historical_bars.values():
            for bar in bars:
                all_timestamps.add(bar.timestamp)
        
        sorted_times = sorted(all_timestamps)
        
        for timestamp in sorted_times:
            # Create bars for this timestamp
            for symbol, bars in historical_bars.items():
                bar = next((b for b in bars if b.timestamp == timestamp), None)
                if bar:
                    signals = await self.strategy.on_bar(bar)
                    if signals:
                        await self.portfolio_manager.process_signals(signals)
            
            # Record equity
            account = await self.simulator.get_account()
            self.equity_curve.append({
                'timestamp': timestamp,
                'equity': float(account.equity),
                'cash': float(account.cash)
            })
        
        return self.calculate_metrics()
    
    def calculate_metrics(self) -> Dict:
        """Calculate backtest performance metrics."""
        if len(self.equity_curve) < 2:
            return {}
        
        equity_values = [e['equity'] for e in self.equity_curve]
        returns = [(equity_values[i] - equity_values[i-1]) / equity_values[i-1] 
                   for i in range(1, len(equity_values))]
        
        total_return = (equity_values[-1] - equity_values[0]) / equity_values[0]
        sharpe = (sum(returns) / len(returns)) / (max(1e-8, (sum(r**2 for r in returns)/len(returns))**0.5)) * (252**0.5)
        
        # Max drawdown
        peak = equity_values[0]
        max_dd = 0
        for eq in equity_values:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'final_equity': equity_values[-1],
            'num_periods': len(equity_values)
        }


# ============================================================
# Example Strategies in Action
# ============================================================

async def run_ma_crossover_example():
    """Run MA crossover strategy example."""
    print("=" * 60)
    print("MOVING AVERAGE CROSSOVER STRATEGY")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=100000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    await simulator.connect()
    
    try:
        # Create symbols
        symbols = [
            Symbol.from_stock("AAPL", "NASDAQ"),
            Symbol.from_stock("MSFT", "NASDAQ"),
        ]
        
        # Create strategy
        strategy = MovingAverageCrossover(symbols, fast_period=5, slow_period=15)
        portfolio = PortfolioManager(simulator)
        portfolio.add_strategy(strategy)
        
        # Generate synthetic trending data
        print("Generating synthetic price data with trend...")
        base_price = {"AAPL": 150.0, "MSFT": 300.0}
        
        for day in range(50):
            for sym in symbols:
                sym_key = str(sym)
                # Create trending price with noise
                trend = day * 0.5  # Upward trend
                noise = random.uniform(-2, 2)
                price = base_price[sym_key] + trend + noise
                
                bar = Bar(
                    symbol=sym,
                    timestamp=datetime.now(timezone.utc) + timedelta(days=day),
                    open=Decimal(str(price - 0.5)),
                    high=Decimal(str(price + 1)),
                    low=Decimal(str(price - 1)),
                    close=Decimal(str(price)),
                    volume=Decimal("1000000")
                )
                
                await simulator.update_bar(bar)
            
            # Let strategy process (in real usage, this happens via callbacks)
            # Here we manually trigger for demo
            for sym in symbols:
                # Get latest bar from simulator cache
                pass
        
        # Simulate strategy signals manually for demo
        print("\nSimulating strategy signals...")
        # In real usage, this would be event-driven via callbacks
        
        # Check final account
        account = await simulator.get_account()
        print(f"\nFinal Account: Equity=${account.equity}, Cash=${account.cash}")
        
        positions = await simulator.get_positions()
        for pos in positions:
            print(f"  {pos.symbol}: {pos.quantity} shares")
        
    finally:
        await simulator.disconnect()


async def run_mean_reversion_example():
    """Run mean reversion strategy example."""
    print("\n" + "=" * 60)
    print("MEAN REVERSION STRATEGY")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=50000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    await simulator.connect()
    
    try:
        symbols = [Symbol.from_stock("AAPL", "NASDAQ")]
        strategy = MeanReversionStrategy(symbols, period=10, num_std=1.5)
        portfolio = PortfolioManager(simulator)
        portfolio.add_strategy(strategy)
        
        # Generate mean-reverting price series
        print("Generating mean-reverting price data...")
        mean_price = 150.0
        
        for i in range(30):
            # Mean reverting process
            deviation = random.uniform(-10, 10)
            price = mean_price + deviation * 0.8 ** (i % 5)  # Reverting
            
            bar = Bar(
                symbol=symbols[0],
                timestamp=datetime.now(timezone.utc) + timedelta(hours=i),
                open=Decimal(str(price - 0.2)),
                high=Decimal(str(price + 0.5)),
                low=Decimal(str(price - 0.5)),
                close=Decimal(str(price)),
                volume=Decimal("500000")
            )
            
            await simulator.update_bar(bar)
            
            # Manually check strategy
            signals = await strategy.on_bar(bar)
            if signals:
                for sig in signals:
                    print(f"  Signal: {sig.side.value} {sym_key} @ ${price:.2f} "
                          f"(strength: {sig.strength:.2f})")
        
        account = await simulator.get_account()
        print(f"\nFinal Account: Equity=${account.equity}")
        
    finally:
        await simulator.disconnect()


async def run_multi_strategy_portfolio():
    """Run multiple strategies on a portfolio."""
    print("\n" + "=" * 60)
    print("MULTI-STRATEGY PORTFOLIO")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=200000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    await simulator.connect()
    
    try:
        # Different symbols for different strategies
        tech_symbols = [Symbol.from_stock(s, "NASDAQ") for s in ["AAPL", "MSFT", "GOOGL"]]
        crypto_symbols = [
            Symbol.from_crypto("BTC", "USD", "BINANCE"),
            Symbol.from_crypto("ETH", "USD", "BINANCE"),
        ]
        all_symbols = tech_symbols + crypto_symbols
        
        # Create strategies
        ma_strategy = MovingAverageCrossover(tech_symbols, fast_period=5, slow_period=15)
        mr_strategy = MeanReversionStrategy(crypto_symbols, period=10, num_std=2.0)
        
        portfolio = PortfolioManager(simulator, max_position_pct=0.15)
        portfolio.add_strategy(ma_strategy)
        portfolio.add_strategy(mr_strategy)
        
        print("Running multi-strategy simulation...")
        
        # Simulate 20 days
        for day in range(20):
            # Tech stocks: trending
            for sym in tech_symbols:
                price = 100 + day * 2 + random.uniform(-3, 3)
                bar = Bar(
                    symbol=sym,
                    timestamp=datetime.now(timezone.utc) + timedelta(days=day),
                    open=Decimal(str(price - 1)),
                    high=Decimal(str(price + 2)),
                    low=Decimal(str(price - 2)),
                    close=Decimal(str(price)),
                    volume=Decimal("1000000")
                )
                await simulator.update_bar(bar)
            
            # Crypto: mean reverting
            for sym in crypto_symbols:
                base = 30000 if str(sym) == "BTC/USD" else 2000
                deviation = random.uniform(-500, 500)
                price = base + deviation
                bar = Bar(
                    symbol=sym,
                    timestamp=datetime.now(timezone.utc) + timedelta(days=day),
                    open=Decimal(str(price - 50)),
                    high=Decimal(str(price + 100)),
                    low=Decimal(str(price - 100)),
                    close=Decimal(str(price)),
                    volume=Decimal("5000")
                )
                await simulator.update_bar(bar)
            
            print(f"\nDay {day + 1}:")
            
            # Process strategies (normally event-driven)
            for sym in all_symbols:
                # In real system, callbacks would fire automatically
                pass
        
        # Final results
        account = await simulator.get_account()
        print(f"\nFinal Portfolio: Equity=${account.equity}")
        
        positions = await simulator.get_positions()
        print(f"\nFinal Positions:")
        for pos in positions:
            print(f"  {pos.symbol}: {pos.quantity} @ ${pos.avg_entry_price} = ${pos.market_value}")
        
        stats = simulator.get_performance_stats()
        print(f"\nPerformance:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        
    finally:
        await simulator.disconnect()


async def run_backtest_example():
    """Run backtest example."""
    print("\n" + "=" * 60)
    print("BACKTEST EXAMPLE")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=100000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    await simulator.connect()
    
    try:
        symbols = [Symbol.from_stock("AAPL", "NASDAQ")]
        strategy = MovingAverageCrossover(symbols, fast_period=5, slow_period=15)
        
        engine = BacktestEngine(simulator, strategy)
        
        # Generate historical data
        historical_bars = {str(symbols[0]): []}
        price = 150.0
        for i in range(100):
            # Add trend + noise
            price += random.uniform(-2, 3)  # Slight upward bias
            bar = Bar(
                symbol=symbols[0],
                timestamp=datetime.now(timezone.utc) + timedelta(days=i),
                open=Decimal(str(price - 1)),
                high=Decimal(str(price + 2)),
                low=Decimal(str(price - 2)),
                close=Decimal(str(price)),
                volume=Decimal("1000000")
            )
            historical_bars[str(symbols[0])].append(bar)
        
        # Run backtest
        metrics = await engine.run(historical_bars)
        
        print(f"\nBacktest Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        
    finally:
        await simulator.disconnect()


async def main():
    await run_ma_crossover_example()
    await run_mean_reversion_example()
    await run_multi_strategy_portfolio()
    await run_backtest_example()
    print("\n" + "=" * 60)
    print("ALL STRATEGY EXAMPLES COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())