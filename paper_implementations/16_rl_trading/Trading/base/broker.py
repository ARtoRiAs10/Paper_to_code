"""
Abstract base class for all broker/platform implementations.
Defines the unified interface for live and paper trading.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional, List, Dict, Any, AsyncIterator, Callable, Awaitable
import asyncio

from .models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


@dataclass
class BrokerConfig:
    """Configuration for broker connection."""
    api_key: str = ""
    api_secret: str = ""
    base_url: str = ""
    paper_trading: bool = True
    sandbox: bool = False
    extra: Dict[str, Any] = None

    def __post_init__(self):
        if self.extra is None:
            self.extra = {}


class BrokerError(Exception):
    """Base exception for broker errors."""
    pass


class OrderError(BrokerError):
    """Order-related errors."""
    pass


class ConnectionError(BrokerError):
    """Connection-related errors."""
    pass


class AuthenticationError(BrokerError):
    """Authentication errors."""
    pass


class RateLimitError(BrokerError):
    """Rate limit exceeded."""
    pass


# Type aliases for callbacks
OrderCallback = Callable[[Order], Awaitable[None]]
TradeCallback = Callable[[Trade], Awaitable[None]]
QuoteCallback = Callable[[Quote], Awaitable[None]]
BarCallback = Callable[[Bar], Awaitable[None]]
AccountCallback = Callable[[Account], Awaitable[None]]


class BrokerBase(ABC):
    """
    Abstract base class for all broker implementations.
    
    All methods are async to support both sync and async platforms uniformly.
    Paper trading implementations should inherit from this and simulate behavior.
    """

    def __init__(self, config: BrokerConfig):
        self.config = config
        self._connected = False
        self._callbacks = {
            "order": [],
            "trade": [],
            "quote": [],
            "bar": [],
            "account": [],
        }
        self._market_data_subscriptions: Dict[str, asyncio.Task] = {}

    # ==================== Connection Management ====================

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the broker."""
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to the broker."""
        pass

    @property
    def is_connected(self) -> bool:
        return self._connected

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if connection is healthy."""
        pass

    # ==================== Account & Portfolio ====================

    @abstractmethod
    async def get_account(self) -> Account:
        """Get current account information."""
        pass

    @abstractmethod
    async def get_positions(self) -> List[Position]:
        """Get all open positions."""
        pass

    @abstractmethod
    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        """Get position for a specific symbol."""
        pass

    # ==================== Order Management ====================

    @abstractmethod
    async def place_order(self, order: Order) -> Order:
        """
        Submit an order to the broker.
        Returns the order with updated status and platform_order_id.
        """
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order by ID. Returns True if cancellation successful."""
        pass

    @abstractmethod
    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        """Cancel all open orders. Optionally filter by symbol. Returns count cancelled."""
        pass

    @abstractmethod
    async def get_order(self, order_id: str) -> Optional[Order]:
        """Get order status by ID."""
        pass

    @abstractmethod
    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        """Get orders with optional filters."""
        pass

    @abstractmethod
    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        """Replace an existing order (cancel + new)."""
        pass

    # ==================== Market Data ====================

    @abstractmethod
    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        """Get latest quote for a symbol."""
        pass

    @abstractmethod
    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1Min") -> Bar:
        """Get latest bar for a symbol."""
        pass

    @abstractmethod
    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        """Get historical bars."""
        pass

    @abstractmethod
    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        """Get historical quotes."""
        pass

    # ==================== Streaming / WebSocket ====================

    @abstractmethod
    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        """Subscribe to real-time quotes."""
        pass

    @abstractmethod
    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        """Subscribe to real-time bars."""
        pass

    @abstractmethod
    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        """Subscribe to real-time trades."""
        pass

    @abstractmethod
    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        """Unsubscribe from quotes."""
        pass

    @abstractmethod
    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        """Unsubscribe from bars."""
        pass

    @abstractmethod
    async def unsubscribe_all(self) -> None:
        """Unsubscribe from all market data."""
        pass

    # ==================== Callback Registration ====================

    def on_order_update(self, callback: OrderCallback) -> None:
        """Register callback for order updates."""
        self._callbacks["order"].append(callback)

    def on_trade(self, callback: TradeCallback) -> None:
        """Register callback for trade executions."""
        self._callbacks["trade"].append(callback)

    def on_quote(self, callback: QuoteCallback) -> None:
        """Register callback for quote updates."""
        self._callbacks["quote"].append(callback)

    def on_bar(self, callback: BarCallback) -> None:
        """Register callback for bar updates."""
        self._callbacks["bar"].append(callback)

    def on_account_update(self, callback: AccountCallback) -> None:
        """Register callback for account updates."""
        self._callbacks["account"].append(callback)

    async def _emit_order_update(self, order: Order) -> None:
        for cb in self._callbacks["order"]:
            try:
                await cb(order)
            except Exception:
                pass  # Log in production

    async def _emit_trade(self, trade: Trade) -> None:
        for cb in self._callbacks["trade"]:
            try:
                await cb(trade)
            except Exception:
                pass

    async def _emit_quote(self, quote: Quote) -> None:
        for cb in self._callbacks["quote"]:
            try:
                await cb(quote)
            except Exception:
                pass

    async def _emit_bar(self, bar: Bar) -> None:
        for cb in self._callbacks["bar"]:
            try:
                await cb(bar)
            except Exception:
                pass

    async def _emit_account(self, account: Account) -> None:
        for cb in self._callbacks["account"]:
            try:
                await cb(account)
            except Exception:
                pass

    # ==================== Symbol Management ====================

    @abstractmethod
    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        """Search for tradable symbols."""
        pass

    @abstractmethod
    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        """Get detailed symbol information (lot size, tick size, hours, etc.)."""
        pass

    @abstractmethod
    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        """Check if market is open (optionally for specific symbol)."""
        pass

    @abstractmethod
    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        """Get trading hours for a symbol."""
        pass

    # ==================== Utilities ====================

    def get_platform_name(self) -> str:
        """Return platform identifier (e.g., 'alpaca', 'binance', 'ibkr')."""
        return self.__class__.__name__.lower().replace("broker", "")

    async def __aenter__(self) -> "BrokerBase":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.disconnect()


# ==================== Helper Functions ====================

def create_order(
    symbol: Symbol,
    side: OrderSide,
    quantity: Decimal,
    order_type: OrderType = OrderType.MARKET,
    limit_price: Optional[Decimal] = None,
    stop_price: Optional[Decimal] = None,
    time_in_force: TimeInForce = TimeInForce.DAY,
    client_order_id: Optional[str] = None,
    **kwargs
) -> Order:
    """Factory function to create orders with validation."""
    if order_type == OrderType.LIMIT and limit_price is None:
        raise ValueError("Limit price required for LIMIT orders")
    if order_type in (OrderType.STOP, OrderType.STOP_LIMIT) and stop_price is None:
        raise ValueError("Stop price required for STOP orders")
    if order_type == OrderType.STOP_LIMIT and limit_price is None:
        raise ValueError("Limit price required for STOP_LIMIT orders")

    return Order(
        symbol=symbol,
        side=side,
        order_type=order_type,
        quantity=quantity,
        limit_price=limit_price,
        stop_price=stop_price,
        time_in_force=time_in_force,
        client_order_id=client_order_id,
        **kwargs
    )


def create_market_order(symbol: Symbol, side: OrderSide, quantity: Decimal, **kwargs) -> Order:
    return create_order(symbol, side, quantity, OrderType.MARKET, **kwargs)


def create_limit_order(symbol: Symbol, side: OrderSide, quantity: Decimal, limit_price: Decimal, **kwargs) -> Order:
    return create_order(symbol, side, quantity, OrderType.LIMIT, limit_price=limit_price, **kwargs)


def create_stop_order(symbol: Symbol, side: OrderSide, quantity: Decimal, stop_price: Decimal, **kwargs) -> Order:
    return create_order(symbol, side, quantity, OrderType.STOP, stop_price=stop_price, **kwargs)


def create_stop_limit_order(
    symbol: Symbol,
    side: OrderSide,
    quantity: Decimal,
    stop_price: Decimal,
    limit_price: Decimal,
    **kwargs
) -> Order:
    return create_order(symbol, side, quantity, OrderType.STOP_LIMIT, stop_price=stop_price, limit_price=limit_price, **kwargs)