"""
Basic trading example using the unified broker interface.
Shows how to connect to a broker, place orders, and manage positions.
"""
import asyncio
from decimal import Decimal

from base.models import (
    Symbol, Order, OrderSide, OrderType, TimeInForce, AssetClass
)
from base.broker import BrokerConfig, create_market_order, create_limit_order
from paper.simulator import PaperTradingSimulator, SimulatorConfig


async def basic_paper_trading():
    """Run basic paper trading simulation."""
    print("=" * 60)
    print("BASIC PAPER TRADING EXAMPLE")
    print("=" * 60)
    
    # Configure simulator
    sim_config = SimulatorConfig(
        starting_cash=100000,
        commission_per_share=Decimal("0.005"),
        base_slippage_bps=5,
        fill_model="realistic"
    )
    
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    
    await simulator.connect()
    
    try:
        # Create symbols
        aapl = Symbol.from_stock("AAPL", "NASDAQ")
        btc_usd = Symbol.from_crypto("BTC", "USD", "BINANCE")
        
        # Check account
        account = await simulator.get_account()
        print(f"\nInitial Account:")
        print(f"  Equity: ${account.equity}")
        print(f"  Cash: ${account.cash}")
        print(f"  Buying Power: ${account.buying_power}")
        
        # Place a market buy order
        print(f"\nPlacing market buy order for 100 AAPL...")
        order = create_market_order(aapl, OrderSide.BUY, Decimal("100"))
        filled_order = await simulator.place_order(order)
        print(f"  Order ID: {filled_order.id}")
        print(f"  Status: {filled_order.status}")
        print(f"  Filled: {filled_order.filled_quantity} @ ${filled_order.avg_fill_price}")
        
        # Place a limit sell order
        print(f"\nPlacing limit sell order for 50 AAPL @ $155...")
        limit_order = create_limit_order(aapl, OrderSide.SELL, Decimal("50"), Decimal("155"))
        filled_limit = await simulator.place_order(limit_order)
        print(f"  Order ID: {filled_limit.id}")
        print(f"  Status: {filled_limit.status}")
        
        # Check positions
        positions = await simulator.get_positions()
        print(f"\nCurrent Positions:")
        for pos in positions:
            print(f"  {pos.symbol}: {pos.quantity} shares @ ${pos.avg_entry_price}")
            print(f"    Market Value: ${pos.market_value}")
            print(f"    Unrealized P&L: ${pos.unrealized_pnl}")
        
        # Check account after trades
        account = await simulator.get_account()
        print(f"\nAccount After Trades:")
        print(f"  Equity: ${account.equity}")
        print(f"  Cash: ${account.cash}")
        
        # Get order history
        orders = await simulator.get_orders()
        print(f"\nOrder History ({len(orders)} orders):")
        for o in orders[-5:]:
            print(f"  {o.symbol} {o.side.value} {o.quantity} @ {o.order_type.value} -> {o.status.value}")
        
    finally:
        await simulator.disconnect()


async def market_data_streaming():
    """Example of streaming market data."""
    print("\n" + "=" * 60)
    print("MARKET DATA STREAMING EXAMPLE")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=50000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    
    await simulator.connect()
    
    try:
        aapl = Symbol.from_stock("AAPL", "NASDAQ")
        
        # Define callbacks
        async def on_quote(quote):
            print(f"QUOTE {quote.symbol}: bid=${quote.bid_price} ask=${quote.ask_price} "
                  f"spread=${quote.spread} mid=${quote.mid_price}")
        
        async def on_bar(bar):
            print(f"BAR {bar.symbol}: O={bar.open} H={bar.high} L={bar.low} C={bar.close} V={bar.volume}")
        
        async def on_trade(trade):
            print(f"TRADE {trade.symbol}: {trade.side.value} {trade.quantity} @ ${trade.price}")
        
        # Subscribe to market data
        await simulator.subscribe_quotes([aapl], on_quote)
        await simulator.subscribe_bars([aapl], "1Min", on_bar)
        await simulator.subscribe_trades([aapl], on_trade)
        
        # Simulate some market data updates
        from base.models import Quote, Bar
        from datetime import datetime, timezone
        
        for i in range(5):
            # Update quote
            quote = Quote(
                symbol=aapl,
                timestamp=datetime.now(timezone.utc),
                bid_price=Decimal("150.00") + Decimal(str(i * 0.01)),
                bid_size=Decimal("100"),
                ask_price=Decimal("150.02") + Decimal(str(i * 0.01)),
                ask_size=Decimal("100")
            )
            await simulator.update_market_data(quote)
            
            # Update bar
            bar = Bar(
                symbol=aapl,
                timestamp=datetime.now(timezone.utc),
                open=Decimal("150.00"),
                high=Decimal("150.05"),
                low=Decimal("149.95"),
                close=Decimal("150.02"),
                volume=Decimal("10000")
            )
            await simulator.update_bar(bar)
            
            await asyncio.sleep(0.1)
        
        print("\nMarket data streaming complete.")
        
    finally:
        await simulator.disconnect()


async def risk_management_example():
    """Example showing risk management features."""
    print("\n" + "=" * 60)
    print("RISK MANAGEMENT EXAMPLE")
    print("=" * 60)
    
    # Simulator with tight risk limits
    sim_config = SimulatorConfig(
        starting_cash=10000,
        max_position_size_pct=Decimal("0.10"),  # Max 10% per position
        max_daily_loss_pct=Decimal("0.02"),       # Max 2% daily loss
        max_leverage=Decimal("1.5")               # 1.5x leverage
    )
    
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    
    await simulator.connect()
    
    try:
        aapl = Symbol.from_stock("AAPL", "NASDAQ")
        msft = Symbol.from_stock("MSFT", "NASDAQ")
        
        # Try to place large order (should be rejected by risk limits)
        print("Attempting to buy 1000 AAPL (exceeds position limit)...")
        large_order = create_market_order(aapl, OrderSide.BUY, Decimal("1000"))
        result = await simulator.place_order(large_order)
        print(f"  Result: {result.status.value}")
        
        # Place smaller order within limits
        print("\nPlacing smaller order within limits...")
        small_order = create_market_order(aapl, OrderSide.BUY, Decimal("50"))
        result = await simulator.place_order(small_order)
        print(f"  Result: {result.status.value}, Filled: {result.filled_quantity}")
        
        # Check risk metrics
        account = await simulator.get_account()
        print(f"\nAccount: Equity=${account.equity}, Buying Power=${account.buying_power}")
        
        # Get performance stats
        stats = simulator.get_performance_stats()
        print(f"\nPerformance Stats:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        
    finally:
        await simulator.disconnect()


async def multi_symbol_portfolio():
    """Example managing a multi-symbol portfolio."""
    print("\n" + "=" * 60)
    print("MULTI-SYMBOL PORTFOLIO EXAMPLE")
    print("=" * 60)
    
    sim_config = SimulatorConfig(starting_cash=100000)
    broker_config = BrokerConfig(paper_trading=True)
    simulator = PaperTradingSimulator(broker_config, sim_config)
    
    await simulator.connect()
    
    try:
        # Create portfolio symbols
        symbols = {
            "AAPL": Symbol.from_stock("AAPL", "NASDAQ"),
            "MSFT": Symbol.from_stock("MSFT", "NASDAQ"),
            "GOOGL": Symbol.from_stock("GOOGL", "NASDAQ"),
            "BTC": Symbol.from_crypto("BTC", "USD", "BINANCE"),
            "ETH": Symbol.from_crypto("ETH", "USD", "BINANCE"),
        }
        
        # Build portfolio
        allocations = {
            "AAPL": 100,
            "MSFT": 50,
            "GOOGL": 30,
            "BTC": 2,
            "ETH": 10,
        }
        
        print("Building portfolio...")
        for symbol_name, qty in allocations.items():
            order = create_market_order(symbols[symbol_name], OrderSide.BUY, Decimal(str(qty)))
            result = await simulator.place_order(order)
            print(f"  {symbol_name}: {result.filled_quantity} shares @ ${result.avg_fill_price}")
        
        # Show portfolio
        positions = await simulator.get_positions()
        print(f"\nPortfolio ({len(positions)} positions):")
        total_value = Decimal("0")
        for pos in positions:
            print(f"  {pos.symbol}: {pos.quantity} @ ${pos.avg_entry_price} "
                  f"= ${pos.market_value} (P&L: ${pos.unrealized_pnl})")
            total_value += pos.market_value or Decimal("0")
        
        account = await simulator.get_account()
        print(f"\nTotal Portfolio Value: ${total_value}")
        print(f"Account Equity: ${account.equity}")
        print(f"Cash: ${account.cash}")
        
        # Rebalance: sell some AAPL, buy more MSFT
        print("\nRebalancing...")
        sell_order = create_market_order(symbols["AAPL"], OrderSide.SELL, Decimal("30"))
        await simulator.place_order(sell_order)
        
        buy_order = create_market_order(symbols["MSFT"], OrderSide.BUY, Decimal("30"))
        await simulator.place_order(buy_order)
        
        # Final portfolio
        positions = await simulator.get_positions()
        print(f"\nAfter Rebalance:")
        for pos in positions:
            print(f"  {pos.symbol}: {pos.quantity} shares")
        
    finally:
        await simulator.disconnect()


async def main():
    await basic_paper_trading()
    await market_data_streaming()
    await risk_management_example()
    await multi_symbol_portfolio()
    print("\n" + "=" * 60)
    print("ALL EXAMPLES COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())