"""
Paper Trading Simulator.
Can be used standalone or as a wrapper around any broker for simulated execution.
Supports: Slippage, commission, latency simulation, partial fills, rejection simulation.
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Optional, List, Dict, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import random
import uuid
from collections import defaultdict

from ..base.broker import BrokerBase, BrokerConfig, OrderCallback, TradeCallback, QuoteCallback, BarCallback, AccountCallback
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class FillModel(str, Enum):
    """Order fill simulation models."""
    PERFECT = "perfect"           # Fill immediately at requested price
    MARKET_SLIPPAGE = "slippage"  # Add random slippage
    VOLUME_WEIGHTED = "vwap"      # Fill based on available volume
    PARTIAL = "partial"           # Simulate partial fills
    REALISTIC = "realistic"       # Combine slippage, partial fills, latency


@dataclass
class SimulatorConfig:
    """Configuration for paper trading simulator."""
    # Fill simulation
    fill_model: FillModel = FillModel.REALISTIC
    base_slippage_bps: int = 5           # Base slippage in basis points
    max_slippage_bps: int = 50           # Max slippage for market orders
    partial_fill_probability: float = 0.1
    min_fill_ratio: float = 0.1          # Minimum fill ratio for partial fills
    rejection_probability: float = 0.001 # Probability of random rejection

    # Commission
    commission_per_share: Decimal = Decimal("0.005")
    commission_min: Decimal = Decimal("1.00")
    commission_max_pct: Decimal = Decimal("0.01")  # Max 1% of trade value
    commission_per_contract: Decimal = Decimal("0.65")  # For options/futures

    # Latency simulation (milliseconds)
    base_latency_ms: int = 50
    max_latency_ms: int = 500
    latency_jitter_ms: int = 100

    # Margin & leverage
    initial_margin_req: Decimal = Decimal("0.50")  # 50% for stocks
    maintenance_margin_req: Decimal = Decimal("0.25")
    pattern_day_trader_equity_min: Decimal = Decimal("25000")

    # Market hours enforcement
    enforce_market_hours: bool = True
    extended_hours: bool = False

    # Starting capital
    starting_cash: Decimal = Decimal("100000")
    currency: str = "USD"

    # Risk limits
    max_position_size_pct: Decimal = Decimal("0.20")  # Max 20% per position
    max_daily_loss_pct: Decimal = Decimal("0.05")     # Max 5% daily loss
    max_leverage: Decimal = Decimal("2.0")            # Reg-T margin


class PaperTradingSimulator(BrokerBase):
    """
    Standalone paper trading simulator with realistic execution modeling.
    Can also wrap a real broker for simulated execution before going live.
    """

    def __init__(self, config: BrokerConfig, simulator_config: Optional[SimulatorConfig] = None,
                 wrapped_broker: Optional[BrokerBase] = None):
        super().__init__(config)
        self.sim_config = simulator_config or SimulatorConfig()
        self._wrapped_broker = wrapped_broker
        self._use_wrapped = wrapped_broker is not None

        # Internal state
        self._account: Optional[Account] = None
        self._positions: Dict[str, Position] = {}
        self._orders: Dict[str, Order] = {}
        self._order_history: List[Order] = []
        self._trade_history: List[Trade] = []
        self._daily_pnl: Decimal = Decimal("0")
        self._day_start_equity: Decimal = Decimal("0")
        self._market_data: Dict[str, Quote] = {}
        self._bars_cache: Dict[str, List[Bar]] = {}

        # Market data subscriptions
        self._quote_subscribers: Dict[str, List[QuoteCallback]] = defaultdict(list)
        self._bar_subscribers: Dict[str, List[BarCallback]] = defaultdict(list)
        self._trade_subscribers: List[TradeCallback] = []
        self._order_subscribers: List[OrderCallback] = []
        self._account_subscribers: List[AccountCallback] = []

        # Background tasks
        self._fill_task: Optional[asyncio.Task] = None
        self._running = False

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Initialize simulator."""
        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.connect()

        # Initialize account
        self._account = Account(
            id=f"paper_{uuid.uuid4().hex[:8]}",
            equity=self.sim_config.starting_cash,
            cash=self.sim_config.starting_cash,
            buying_power=self.sim_config.starting_cash * self.sim_config.max_leverage,
            portfolio_value=self.sim_config.starting_cash,
            currency=self.sim_config.currency,
            updated_at=datetime.now(timezone.utc)
        )
        self._day_start_equity = self.sim_config.starting_cash

        self._running = True
        self._fill_task = asyncio.create_task(self._fill_loop())
        self._connected = True

    async def disconnect(self) -> None:
        self._running = False
        if self._fill_task:
            self._fill_task.cancel()
            try:
                await self._fill_task
            except asyncio.CancelledError:
                pass

        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.disconnect()

        self._connected = False

    async def health_check(self) -> bool:
        return self._running

    # ==================== Fill Simulation Loop ====================

    async def _fill_loop(self) -> None:
        """Background task to simulate order fills."""
        while self._running:
            try:
                await self._process_pending_orders()
                await asyncio.sleep(0.1)  # Check every 100ms
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1)

    async def _process_pending_orders(self) -> None:
        """Process all pending orders for potential fills."""
        current_time = datetime.now(timezone.utc)

        for order in list(self._orders.values()):
            if not order.is_active:
                continue

            # Simulate latency
            if order.submitted_at:
                latency = self.sim_config.base_latency_ms + random.randint(0, self.sim_config.latency_jitter_ms)
                if (current_time - order.submitted_at).total_seconds() * 1000 < latency:
                    continue

            # Get current market price
            quote = self._market_data.get(str(order.symbol))
            if not quote:
                # Try wrapped broker
                if self._use_wrapped and self._wrapped_broker:
                    try:
                        quote = await self._wrapped_broker.get_latest_quote(order.symbol)
                        self._market_data[str(order.symbol)] = quote
                    except Exception:
                        continue
                else:
                    continue

            # Check if order can fill
            fill_price = await self._calculate_fill_price(order, quote)
            if fill_price is None:
                continue

            # Simulate fill
            await self._execute_fill(order, fill_price, current_time)

    async def _calculate_fill_price(self, order: Order, quote: Quote) -> Optional[Decimal]:
        """Calculate fill price based on fill model."""
        mid = quote.mid_price
        spread = quote.spread

        if order.order_type == OrderType.MARKET:
            if self.sim_config.fill_model == FillModel.PERFECT:
                return mid
            elif self.sim_config.fill_model in (FillModel.MARKET_SLIPPAGE, FillModel.REALISTIC):
                # Add slippage
                slippage_bps = random.randint(
                    self.sim_config.base_slippage_bps,
                    self.sim_config.max_slippage_bps
                )
                slippage = mid * Decimal(str(slippage_bps)) / Decimal("10000")
                if order.side == OrderSide.BUY:
                    return mid + slippage
                else:
                    return mid - slippage

        elif order.order_type == OrderType.LIMIT:
            if order.side == OrderSide.BUY and order.limit_price >= quote.ask_price:
                return min(order.limit_price, quote.ask_price)
            elif order.side == OrderSide.SELL and order.limit_price <= quote.bid_price:
                return max(order.limit_price, quote.bid_price)
            return None

        elif order.order_type in (OrderType.STOP, OrderType.STOP_LIMIT):
            # Stop orders trigger when price crosses stop price
            triggered = False
            if order.side == OrderSide.BUY and quote.ask_price >= order.stop_price:
                triggered = True
            elif order.side == OrderSide.SELL and quote.bid_price <= order.stop_price:
                triggered = True

            if not triggered:
                return None

            if order.order_type == OrderType.STOP:
                # Market order after trigger
                return await self._calculate_fill_price(
                    Order(order_type=OrderType.MARKET, side=order.side, symbol=order.symbol, quantity=order.quantity),
                    quote
                )
            else:
                # Stop-limit
                if order.side == OrderSide.BUY and order.limit_price >= quote.ask_price:
                    return min(order.limit_price, quote.ask_price)
                elif order.side == OrderSide.SELL and order.limit_price <= quote.bid_price:
                    return max(order.limit_price, quote.bid_price)
                return None

        return None

    async def _execute_fill(self, order: Order, fill_price: Decimal, fill_time: datetime) -> None:
        """Execute a fill (full or partial)."""
        # Determine fill quantity
        fill_qty = order.remaining_quantity

        if self.sim_config.fill_model in (FillModel.PARTIAL, FillModel.REALISTIC):
            if random.random() < self.sim_config.partial_fill_probability:
                # Partial fill
                min_fill = max(1, int(order.remaining_quantity * self.sim_config.min_fill_ratio))
                max_fill = int(order.remaining_quantity)
                fill_qty = Decimal(str(random.randint(min_fill, max_fill)))

        # Check buying power / margin
        if not await self._check_margin(order, fill_qty, fill_price):
            order.status = OrderStatus.REJECTED
            await self._emit_order_update(order)
            return

        # Random rejection
        if random.random() < self.sim_config.rejection_probability:
            order.status = OrderStatus.REJECTED
            await self._emit_order_update(order)
            return

        # Calculate commission
        commission = self._calculate_commission(order, fill_qty, fill_price)

        # Update order
        order.filled_quantity += fill_qty
        order.avg_fill_price = (
            (order.avg_fill_price * (order.filled_quantity - fill_qty) + fill_price * fill_qty)
            / order.filled_quantity
        ) if order.avg_fill_price else fill_price

        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
            order.filled_at = fill_time
        else:
            order.status = OrderStatus.PARTIAL

        # Create trade record
        trade = Trade(
            id=str(uuid.uuid4())[:8],
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=fill_price,
            timestamp=fill_time,
            commission=commission,
            platform_trade_id=f"paper_{trade.id}",
            platform_raw={"simulated": True}
        )

        # Update position
        await self._update_position(trade)

        # Update account
        await self._update_account(trade, commission)

        # Record trade
        self._trade_history.append(trade)

        # Emit events
        await self._emit_order_update(order)
        await self._emit_trade(trade)
        await self._emit_account(self._account)

    async def _check_margin(self, order: Order, fill_qty: Decimal, fill_price: Decimal) -> bool:
        """Check if order passes margin requirements."""
        if not self._account:
            return False

        notional = fill_qty * fill_price
        commission = self._calculate_commission(order, fill_qty, fill_price)
        total_cost = notional + commission

        if order.side == OrderSide.BUY:
            # Check buying power
            if total_cost > self._account.buying_power:
                return False

            # Check position size limit
            current_pos = self._positions.get(str(order.symbol))
            if current_pos:
                new_notional = abs(current_pos.quantity + fill_qty) * fill_price
            else:
                new_notional = notional

            max_position = self._account.equity * self.sim_config.max_position_size_pct
            if new_notional > max_position:
                return False

        # Check daily loss limit
        if self._daily_pnl < -self._day_start_equity * self.sim_config.max_daily_loss_pct:
            return False

        return True

    def _calculate_commission(self, order: Order, fill_qty: Decimal, fill_price: Decimal) -> Decimal:
        """Calculate commission for a fill."""
        notional = fill_qty * fill_price

        if order.symbol.asset_class in (AssetClass.OPTIONS, AssetClass.FUTURES):
            commission = fill_qty * self.sim_config.commission_per_contract
        else:
            commission = fill_qty * self.sim_config.commission_per_share

        commission = max(commission, self.sim_config.commission_min)
        commission = min(commission, notional * self.sim_config.commission_max_pct)

        return commission.quantize(Decimal("0.01"))

    async def _update_position(self, trade: Trade) -> None:
        """Update position after a fill."""
        symbol_key = str(trade.symbol)
        pos = self._positions.get(symbol_key)

        qty_change = trade.quantity if trade.side == OrderSide.BUY else -trade.quantity

        if pos:
            # Update existing position
            total_qty = pos.quantity + qty_change
            if total_qty == 0:
                # Position closed
                pos.realized_pnl += (trade.price - pos.avg_entry_price) * qty_change if pos.avg_entry_price else Decimal("0")
                del self._positions[symbol_key]
            else:
                # Update average entry price
                if (pos.quantity > 0 and qty_change > 0) or (pos.quantity < 0 and qty_change < 0):
                    # Adding to position
                    pos.avg_entry_price = (
                        (pos.avg_entry_price * abs(pos.quantity) + trade.price * abs(qty_change))
                        / abs(total_qty)
                    ) if pos.avg_entry_price else trade.price
                pos.quantity = total_qty
                pos.updated_at = trade.timestamp
        else:
            # New position
            pos = Position(
                symbol=trade.symbol,
                quantity=qty_change,
                avg_entry_price=trade.price,
                updated_at=trade.timestamp
            )
            self._positions[symbol_key] = pos

        # Update market value
        if symbol_key in self._positions:
            quote = self._market_data.get(symbol_key)
            if quote:
                self._positions[symbol_key].current_price = quote.mid_price
                self._positions[symbol_key].market_value = (
                    self._positions[symbol_key].quantity * quote.mid_price
                )

    async def _update_account(self, trade: Trade, commission: Decimal) -> None:
        """Update account after a fill."""
        if not self._account:
            return

        notional = trade.quantity * trade.price
        total_cost = notional + commission

        if trade.side == OrderSide.BUY:
            self._account.cash -= total_cost
        else:
            self._account.cash += notional - commission

        # Recalculate equity
        positions_value = sum(
            abs(p.quantity) * (p.current_price or p.avg_entry_price or Decimal("0"))
            for p in self._positions.values()
        )
        self._account.equity = self._account.cash + positions_value
        self._account.portfolio_value = self._account.equity
        self._account.buying_power = (self._account.equity * self.sim_config.max_leverage) - positions_value
        self._account.updated_at = trade.timestamp

        # Update daily P&L
        self._daily_pnl = self._account.equity - self._day_start_equity

    # ==================== Market Data Updates ====================

    async def update_market_data(self, quote: Quote) -> None:
        """Update market data (call from external feed or wrapped broker)."""
        self._market_data[str(quote.symbol)] = quote

        # Update position mark-to-market
        symbol_key = str(quote.symbol)
        if symbol_key in self._positions:
            pos = self._positions[symbol_key]
            pos.current_price = quote.mid_price
            pos.market_value = pos.quantity * quote.mid_price
            if pos.avg_entry_price:
                pos.unrealized_pnl = (quote.mid_price - pos.avg_entry_price) * pos.quantity

        # Emit to subscribers
        for cb in self._quote_subscribers.get(symbol_key, []):
            try:
                await cb(quote)
            except Exception:
                pass

    async def update_bar(self, bar: Bar) -> None:
        """Update bar data."""
        symbol_key = str(bar.symbol)
        if symbol_key not in self._bars_cache:
            self._bars_cache[symbol_key] = []
        self._bars_cache[symbol_key].append(bar)

        # Keep last 1000 bars
        if len(self._bars_cache[symbol_key]) > 1000:
            self._bars_cache[symbol_key] = self._bars_cache[symbol_key][-1000:]

        # Create quote from bar close for fill simulation
        quote = Quote(
            symbol=bar.symbol,
            timestamp=bar.timestamp,
            bid_price=bar.close,
            bid_size=Decimal("0"),
            ask_price=bar.close,
            ask_size=Decimal("0")
        )
        await self.update_market_data(quote)

        # Emit to subscribers
        for cb in self._bar_subscribers.get(symbol_key, []):
            try:
                await cb(bar)
            except Exception:
                pass

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_account()
        return self._account

    async def get_positions(self) -> List[Position]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_positions()
        return list(self._positions.values())

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_position(symbol)
        return self._positions.get(str(symbol))

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.place_order(order)

        # Validate order
        if order.quantity <= 0:
            order.status = OrderStatus.REJECTED
            return order

        # Set timestamps
        order.submitted_at = datetime.now(timezone.utc)
        order.status = OrderStatus.SUBMITTED

        # Store order
        self._orders[order.id] = order
        self._order_history.append(order)

        # Emit order update
        await self._emit_order_update(order)

        return order

    async def cancel_order(self, order_id: str) -> bool:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.cancel_order(order_id)

        order = self._orders.get(order_id)
        if order and order.is_active:
            order.status = OrderStatus.CANCELLED
            order.cancelled_at = datetime.now(timezone.utc)
            await self._emit_order_update(order)
            return True
        return False

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.cancel_all_orders(symbol)

        count = 0
        for order in self._orders.values():
            if order.is_active and (symbol is None or order.symbol == symbol):
                order.status = OrderStatus.CANCELLED
                order.cancelled_at = datetime.now(timezone.utc)
                await self._emit_order_update(order)
                count += 1
        return count

    async def get_order(self, order_id: str) -> Optional[Order]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_order(order_id)
        return self._orders.get(order_id)

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_orders(status, symbol, limit)

        orders = list(self._orders.values())
        if status:
            orders = [o for o in orders if o.status == status]
        if symbol:
            orders = [o for o in orders if o.symbol == symbol]
        return orders[-limit:]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.replace_order(order_id, new_order)

        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        if self._use_wrapped and self._wrapped_broker:
            quote = await self._wrapped_broker.get_latest_quote(symbol)
            await self.update_market_data(quote)
            return quote

        quote = self._market_data.get(str(symbol))
        if not quote:
            # Create dummy quote
            quote = Quote(
                symbol=symbol,
                timestamp=datetime.now(timezone.utc),
                bid_price=Decimal("100"),
                bid_size=Decimal("100"),
                ask_price=Decimal("100.01"),
                ask_size=Decimal("100")
            )
        return quote

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1Min") -> Bar:
        if self._use_wrapped and self._wrapped_broker:
            bar = await self._wrapped_broker.get_latest_bar(symbol, timeframe)
            await self.update_bar(bar)
            return bar

        # Return synthetic bar
        quote = await self.get_latest_quote(symbol)
        return Bar(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            open=quote.mid_price,
            high=quote.mid_price,
            low=quote.mid_price,
            close=quote.mid_price,
            volume=Decimal("1000")
        )

    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_bars(symbol, timeframe, start, end, limit)

        # Return cached bars or synthetic
        symbol_key = str(symbol)
        bars = self._bars_cache.get(symbol_key, [])

        filtered = [b for b in bars if b.timestamp >= start]
        if end:
            filtered = [b for b in filtered if b.timestamp <= end]
        if limit:
            filtered = filtered[-limit:]

        return filtered

    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        return []

    # ==================== Streaming ====================

    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        for symbol in symbols:
            self._quote_subscribers[str(symbol)].append(callback)

        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.subscribe_quotes(symbols, callback)

    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        for symbol in symbols:
            self._bar_subscribers[str(symbol)].append(callback)

        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.subscribe_bars(symbols, timeframe, callback)

    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        self._trade_subscribers.append(callback)
        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.subscribe_trades(symbols, callback)

    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        for symbol in symbols:
            self._quote_subscribers[str(symbol)].clear()
        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.unsubscribe_quotes(symbols)

    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        for symbol in symbols:
            self._bar_subscribers[str(symbol)].clear()
        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.unsubscribe_bars(symbols)

    async def unsubscribe_all(self) -> None:
        self._quote_subscribers.clear()
        self._bar_subscribers.clear()
        self._trade_subscribers.clear()
        if self._use_wrapped and self._wrapped_broker:
            await self._wrapped_broker.unsubscribe_all()

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.search_symbols(query, asset_class)
        return []

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_symbol_info(symbol)
        return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.is_market_open(symbol)
        return True  # Simulator always open

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        if self._use_wrapped and self._wrapped_broker:
            return await self._wrapped_broker.get_trading_hours(symbol)
        return {"is_open": True, "timezone": "UTC", "market_type": "paper_24_7"}

    # ==================== Callback Registration ====================

    def on_order_update(self, callback: OrderCallback) -> None:
        self._order_subscribers.append(callback)
        if self._use_wrapped and self._wrapped_broker:
            self._wrapped_broker.on_order_update(callback)

    def on_trade(self, callback: TradeCallback) -> None:
        self._trade_subscribers.append(callback)
        if self._use_wrapped and self._wrapped_broker:
            self._wrapped_broker.on_trade(callback)

    def on_quote(self, callback: QuoteCallback) -> None:
        # Global quote subscriber
        pass

    def on_bar(self, callback: BarCallback) -> None:
        pass

    def on_account_update(self, callback: AccountCallback) -> None:
        self._account_subscribers.append(callback)
        if self._use_wrapped and self._wrapped_broker:
            self._wrapped_broker.on_account_update(callback)

    async def _emit_order_update(self, order: Order) -> None:
        for cb in self._order_subscribers:
            try:
                await cb(order)
            except Exception:
                pass

    async def _emit_trade(self, trade: Trade) -> None:
        for cb in self._trade_subscribers:
            try:
                await cb(trade)
            except Exception:
                pass

    async def _emit_account(self, account: Account) -> None:
        for cb in self._account_subscribers:
            try:
                await cb(account)
            except Exception:
                pass

    # ==================== Utilities ====================

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if not self._account:
            return {}

        total_trades = len(self._trade_history)
        winning_trades = sum(1 for t in self._trade_history if t.price > 0)  # Simplified
        gross_profit = sum(
            (t.price * t.quantity) for t in self._trade_history if t.side == OrderSide.SELL
        )
        gross_loss = sum(
            (t.price * t.quantity) for t in self._trade_history if t.side == OrderSide.BUY
        )

        return {
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": total_trades - winning_trades,
            "win_rate": winning_trades / total_trades if total_trades > 0 else 0,
            "gross_profit": str(gross_profit),
            "gross_loss": str(gross_loss),
            "net_pnl": str(gross_profit - gross_loss),
            "total_commission": str(sum(t.commission for t in self._trade_history)),
            "current_equity": str(self._account.equity),
            "daily_pnl": str(self._daily_pnl),
            "max_drawdown": "0",  # Would need equity curve
        }

    def reset(self) -> None:
        """Reset simulator to initial state."""
        self._positions.clear()
        self._orders.clear()
        self._order_history.clear()
        self._trade_history.clear()
        self._daily_pnl = Decimal("0")
        self._day_start_equity = self.sim_config.starting_cash
        self._account = Account(
            id=self._account.id if self._account else f"paper_{uuid.uuid4().hex[:8]}",
            equity=self.sim_config.starting_cash,
            cash=self.sim_config.starting_cash,
            buying_power=self.sim_config.starting_cash * self.sim_config.max_leverage,
            portfolio_value=self.sim_config.starting_cash,
            currency=self.sim_config.currency,
            updated_at=datetime.now(timezone.utc)
        )