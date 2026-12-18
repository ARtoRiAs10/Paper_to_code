"""
Core data models for the unified trading interface.
All platform implementations use these standardized models.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional, Dict, Any, List
import uuid


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(str, Enum):
    DAY = "day"
    GTC = "gtc"          # Good Till Cancelled
    IOC = "ioc"          # Immediate Or Cancel
    FOK = "fok"          # Fill Or Kill
    GTD = "gtd"          # Good Till Date


class AssetClass(str, Enum):
    EQUITY = "equity"
    CRYPTO = "crypto"
    FOREX = "forex"
    FUTURES = "futures"
    OPTIONS = "options"
    CRYPTO_FUTURES = "crypto_futures"


@dataclass
class Symbol:
    """Unified symbol representation across platforms."""
    symbol: str                    # e.g., "AAPL", "BTC/USD", "ESU23"
    asset_class: AssetClass
    exchange: str                  # e.g., "NASDAQ", "BINANCE", "CME"
    base_currency: Optional[str] = None   # For crypto/forex: "BTC"
    quote_currency: Optional[str] = None  # For crypto/forex: "USD"
    contract_expiry: Optional[datetime] = None  # For futures/options
    strike_price: Optional[Decimal] = None      # For options
    option_type: Optional[str] = None           # "call" or "put"
    platform_symbol: Dict[str, str] = field(default_factory=dict)  # Platform-specific mappings

    def __str__(self) -> str:
        return self.symbol

    @classmethod
    def from_stock(cls, symbol: str, exchange: str = "NASDAQ") -> Symbol:
        return cls(symbol=symbol.upper(), asset_class=AssetClass.EQUITY, exchange=exchange)

    @classmethod
    def from_crypto(cls, base: str, quote: str = "USD", exchange: str = "BINANCE") -> Symbol:
        sym = f"{base.upper()}/{quote.upper()}"
        return cls(
            symbol=sym,
            asset_class=AssetClass.CRYPTO,
            exchange=exchange,
            base_currency=base.upper(),
            quote_currency=quote.upper()
        )

    @classmethod
    def from_future(cls, root: str, expiry: datetime, exchange: str = "CME") -> Symbol:
        sym = f"{root.upper()}{expiry.strftime('%y%m')}"
        return cls(
            symbol=sym,
            asset_class=AssetClass.FUTURES,
            exchange=exchange,
            contract_expiry=expiry
        )


@dataclass
class Order:
    """Unified order representation."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    client_order_id: Optional[str] = None
    symbol: Symbol = None
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: Decimal = Decimal("0")
    limit_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    trail_price: Optional[Decimal] = None
    trail_percent: Optional[Decimal] = None
    time_in_force: TimeInForce = TimeInForce.DAY
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: Decimal = Decimal("0")
    avg_fill_price: Optional[Decimal] = None
    submitted_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    cancelled_at: Optional[datetime] = None
    platform_order_id: Optional[str] = None
    platform_raw: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.client_order_id is None:
            self.client_order_id = f"cli_{self.id}"

    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL)

    @property
    def remaining_quantity(self) -> Decimal:
        return self.quantity - self.filled_quantity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "client_order_id": self.client_order_id,
            "symbol": str(self.symbol) if self.symbol else None,
            "side": self.side.value,
            "type": self.order_type.value,
            "quantity": str(self.quantity),
            "limit_price": str(self.limit_price) if self.limit_price else None,
            "stop_price": str(self.stop_price) if self.stop_price else None,
            "status": self.status.value,
            "filled_qty": str(self.filled_quantity),
            "avg_fill_price": str(self.avg_fill_price) if self.avg_fill_price else None,
        }


@dataclass
class Position:
    """Unified position representation."""
    symbol: Symbol
    quantity: Decimal = Decimal("0")           # Positive = long, Negative = short
    avg_entry_price: Optional[Decimal] = None
    market_value: Optional[Decimal] = None
    unrealized_pnl: Optional[Decimal] = None
    realized_pnl: Decimal = Decimal("0")
    current_price: Optional[Decimal] = None
    platform_position_id: Optional[str] = None
    platform_raw: Dict[str, Any] = field(default_factory=dict)
    updated_at: Optional[datetime] = None

    @property
    def side(self) -> str:
        if self.quantity > 0:
            return "long"
        elif self.quantity < 0:
            return "short"
        return "flat"

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": str(self.symbol),
            "quantity": str(self.quantity),
            "side": self.side,
            "avg_entry": str(self.avg_entry_price) if self.avg_entry_price else None,
            "market_value": str(self.market_value) if self.market_value else None,
            "unrealized_pnl": str(self.unrealized_pnl) if self.unrealized_pnl else None,
            "realized_pnl": str(self.realized_pnl),
            "current_price": str(self.current_price) if self.current_price else None,
        }


@dataclass
class Account:
    """Unified account representation."""
    id: str
    equity: Decimal
    cash: Decimal
    buying_power: Decimal
    portfolio_value: Decimal
    day_trade_count: int = 0
    pattern_day_trader: bool = False
    currency: str = "USD"
    platform_account_id: Optional[str] = None
    platform_raw: Dict[str, Any] = field(default_factory=dict)
    updated_at: Optional[datetime] = None

    @property
    def available_funds(self) -> Decimal:
        return self.cash

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "equity": str(self.equity),
            "cash": str(self.cash),
            "buying_power": str(self.buying_power),
            "portfolio_value": str(self.portfolio_value),
            "day_trade_count": self.day_trade_count,
            "pattern_day_trader": self.pattern_day_trader,
            "currency": self.currency,
        }


@dataclass
class Bar:
    """Unified bar/candle representation."""
    symbol: Symbol
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    vwap: Optional[Decimal] = None
    trade_count: Optional[int] = None
    platform_raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": str(self.symbol),
            "timestamp": self.timestamp.isoformat(),
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "vwap": str(self.vwap) if self.vwap else None,
        }


@dataclass
class Quote:
    """Unified quote representation."""
    symbol: Symbol
    timestamp: datetime
    bid_price: Decimal
    bid_size: Decimal
    ask_price: Decimal
    ask_size: Decimal
    platform_raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def mid_price(self) -> Decimal:
        return (self.bid_price + self.ask_price) / 2

    @property
    def spread(self) -> Decimal:
        return self.ask_price - self.bid_price

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": str(self.symbol),
            "timestamp": self.timestamp.isoformat(),
            "bid": str(self.bid_price),
            "bid_size": str(self.bid_size),
            "ask": str(self.ask_price),
            "ask_size": str(self.ask_size),
            "mid": str(self.mid_price),
            "spread": str(self.spread),
        }


@dataclass
class Trade:
    """Unified trade/execution representation."""
    id: str
    order_id: str
    symbol: Symbol
    side: OrderSide
    quantity: Decimal
    price: Decimal
    timestamp: datetime
    commission: Decimal = Decimal("0")
    platform_trade_id: Optional[str] = None
    platform_raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "order_id": self.order_id,
            "symbol": str(self.symbol),
            "side": self.side.value,
            "quantity": str(self.quantity),
            "price": str(self.price),
            "timestamp": self.timestamp.isoformat(),
            "commission": str(self.commission),
        }