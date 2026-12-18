"""
Kraken broker implementation.
Supports: Spot crypto trading, Futures (via separate API)
Modes: Paper trading (simulated), Live trading
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any
import asyncio
import hashlib
import hmac
import base64
import time
import urllib.parse

import aiohttp
import krakenex

from ..base.broker import (
    BrokerBase, BrokerConfig, BrokerError, OrderError, ConnectionError,
    AuthenticationError, RateLimitError, OrderCallback, TradeCallback,
    QuoteCallback, BarCallback, AccountCallback
)
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class KrakenBroker(BrokerBase):
    """Kraken broker for spot trading."""

    BASE_URLS = {
        True: "https://api.demo-futures.kraken.com",  # demo/futures testnet
        False: "https://api.kraken.com"  # live spot
    }
    WS_URLS = {
        True: "wss://ws-auth.demo-futures.kraken.com",
        False: "wss://ws.kraken.com"
    }

    SIDE_MAP = {
        OrderSide.BUY: "buy",
        OrderSide.SELL: "sell",
    }
    SIDE_MAP_REV = {v: k for k, v in SIDE_MAP.items()}

    TYPE_MAP = {
        OrderType.MARKET: "market",
        OrderType.LIMIT: "limit",
        OrderType.STOP: "stop-loss",
        OrderType.STOP_LIMIT: "take-profit",
    }
    TYPE_MAP_REV = {v: k for k, v in TYPE_MAP.items()}

    TIF_MAP = {
        TimeInForce.GTC: "GTC",
        TimeInForce.IOC: "IOC",
        TimeInForce.FOK: "FOK",
        TimeInForce.DAY: "GTC",
    }

    STATUS_MAP = {
        "pending": OrderStatus.PENDING,
        "open": OrderStatus.SUBMITTED,
        "closed": OrderStatus.FILLED,
        "canceled": OrderStatus.CANCELLED,
        "expired": OrderStatus.EXPIRED,
    }

    # Kraken symbol mapping (XBT = BTC, XDG = DOGE, etc.)
    KRAKEN_ASSET_MAP = {
        "BTC": "XBT",
        "DOGE": "XDG",
        "DOT": "DOT",
    }

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self._api: Optional[krakenex.API] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._ws_session: Optional[aiohttp.ClientSession] = None
        self._ws_connected = False
        self._asset_pairs: Dict[str, Any] = {}

    def _normalize_asset(self, asset: str) -> str:
        """Normalize asset name for Kraken."""
        return self.KRAKEN_ASSET_MAP.get(asset.upper(), asset.upper())

    def _denormalize_asset(self, asset: str) -> str:
        """Denormalize asset name from Kraken."""
        reverse_map = {v: k for k, v in self.KRAKEN_ASSET_MAP.items()}
        return reverse_map.get(asset, asset)

    def _symbol_to_kraken(self, symbol: Symbol) -> str:
        """Convert unified symbol to Kraken format (e.g., XBTUSD)."""
        if symbol.asset_class == AssetClass.CRYPTO:
            base = self._normalize_asset(symbol.base_currency)
            quote = self._normalize_asset(symbol.quote_currency)
            return f"{base}{quote}"
        return symbol.symbol

    def _kraken_to_symbol(self, kraken_symbol: str) -> Symbol:
        """Convert Kraken symbol to unified format."""
        # Kraken symbols are like XXBTZUSD, XETHZUSD
        # This is simplified - in production use asset pairs info
        if kraken_symbol.startswith("X") and "Z" in kraken_symbol:
            parts = kraken_symbol.split("Z")
            base = self._denormalize_asset(parts[0][1:])  # Remove leading X
            quote = self._denormalize_asset(parts[1])
            return Symbol.from_crypto(base, quote, "KRAKEN")
        return Symbol(symbol=kraken_symbol, asset_class=AssetClass.CRYPTO, exchange="KRAKEN")

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Initialize Kraken API client."""
        self._api = krakenex.API(
            key=self.config.api_key,
            secret=self.config.api_secret
        )

        # Load asset pairs for symbol mapping
        try:
            pairs = self._api.query_public("AssetPairs")
            if pairs.get("error"):
                raise BrokerError(f"Failed to load asset pairs: {pairs['error']}")
            self._asset_pairs = pairs["result"]
        except Exception as e:
            pass  # Continue without pairs

        # Test connection
        try:
            balance = self._api.query_private("Balance")
            if balance.get("error"):
                raise AuthenticationError(f"Kraken auth failed: {balance['error']}")
            self._connected = True
        except Exception as e:
            raise ConnectionError(f"Kraken connection failed: {e}")

    async def disconnect(self) -> None:
        await self.unsubscribe_all()
        self._api = None
        if self._session:
            await self._session.close()
        if self._ws_session:
            await self._ws_session.close()
        self._connected = False

    async def health_check(self) -> bool:
        try:
            if self._api:
                self._api.query_public("Time")
                return True
        except Exception:
            pass
        return False

    # ==================== Helpers ====================

    def _convert_order(self, order_id: str, order_data: dict) -> Order:
        """Convert Kraken order to unified Order."""
        descr = order_data.get("descr", {})
        symbol = self._kraken_to_symbol(descr.get("pair", ""))

        return Order(
            id=order_id,
            client_order_id=order_data.get("userref"),
            symbol=symbol,
            side=self.SIDE_MAP_REV.get(descr.get("type"), OrderSide.BUY),
            order_type=self.TYPE_MAP_REV.get(descr.get("ordertype"), OrderType.MARKET),
            quantity=Decimal(str(descr.get("volume", "0"))),
            limit_price=Decimal(str(descr.get("price", "0"))) if descr.get("price") else None,
            stop_price=Decimal(str(descr.get("price2", "0"))) if descr.get("price2") else None,
            time_in_force=TimeInForce.GTC,
            status=self.STATUS_MAP.get(order_data.get("status"), OrderStatus.PENDING),
            filled_quantity=Decimal(str(order_data.get("vol_exec", "0"))),
            avg_fill_price=Decimal(str(order_data.get("price", "0"))) if order_data.get("price") else None,
            submitted_at=datetime.fromtimestamp(float(order_data.get("opentm", 0)), tz=timezone.utc) if order_data.get("opentm") else None,
            filled_at=datetime.fromtimestamp(float(order_data.get("closetm", 0)), tz=timezone.utc) if order_data.get("closetm") else None,
            platform_order_id=order_id,
            platform_raw=order_data
        )

    def _convert_balance(self, balances: dict) -> Account:
        """Convert Kraken balances to Account."""
        total_usd = Decimal("0")
        cash_usd = Decimal("0")

        for asset, amount_str in balances.items():
            amount = Decimal(amount_str)
            if amount > 0:
                asset_norm = self._denormalize_asset(asset)
                if asset_norm in ("USD", "USDT", "USDC", "EUR"):
                    total_usd += amount
                    cash_usd += amount
                else:
                    total_usd += amount  # Placeholder

        return Account(
            id="kraken_account",
            equity=total_usd,
            cash=cash_usd,
            buying_power=cash_usd,
            portfolio_value=total_usd,
            currency="USD",
            platform_account_id="kraken_account",
            platform_raw={"balances": balances},
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_position(self, asset: str, amount: Decimal) -> Position:
        """Convert balance to position."""
        asset_norm = self._denormalize_asset(asset)
        symbol = Symbol.from_crypto(asset_norm, "USD", "KRAKEN")
        return Position(
            symbol=symbol,
            quantity=amount,
            platform_raw={"asset": asset, "amount": str(amount)},
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_ohlc(self, ohlc_data: list, symbol: Symbol) -> Bar:
        """Convert Kraken OHLC to Bar."""
        return Bar(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(int(ohlc_data[0]), tz=timezone.utc),
            open=Decimal(str(ohlc_data[1])),
            high=Decimal(str(ohlc_data[2])),
            low=Decimal(str(ohlc_data[3])),
            close=Decimal(str(ohlc_data[4])),
            volume=Decimal(str(ohlc_data[6])),
            vwap=Decimal(str(ohlc_data[5])) if ohlc_data[5] else None,
            platform_raw={"ohlc": ohlc_data}
        )

    def _convert_ticker(self, ticker_data: dict, symbol: Symbol) -> Quote:
        """Convert Kraken ticker to Quote."""
        return Quote(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            bid_price=Decimal(str(ticker_data["b"][0])),
            bid_size=Decimal(str(ticker_data["b"][1])),
            ask_price=Decimal(str(ticker_data["a"][0])),
            ask_size=Decimal(str(ticker_data["a"][1])),
            platform_raw=ticker_data
        )

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        balance = self._api.query_private("Balance")
        if balance.get("error"):
            raise BrokerError(f"Balance query failed: {balance['error']}")
        return self._convert_balance(balance["result"])

    async def get_positions(self) -> List[Position]:
        balance = self._api.query_private("Balance")
        if balance.get("error"):
            return []
        positions = []
        for asset, amount_str in balance["result"].items():
            amount = Decimal(amount_str)
            if amount > 0:
                positions.append(self._convert_position(asset, amount))
        return positions

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        balance = self._api.query_private("Balance")
        if balance.get("error"):
            return None
        asset = self._normalize_asset(symbol.base_currency)
        if asset in balance["result"]:
            amount = Decimal(balance["result"][asset])
            if amount > 0:
                return self._convert_position(asset, amount)
        return None

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        kraken_symbol = self._symbol_to_kraken(order.symbol)

        params = {
            "pair": kraken_symbol,
            "type": self.SIDE_MAP[order.side],
            "ordertype": self.TYPE_MAP.get(order.order_type, "market"),
            "volume": str(order.quantity),
        }

        if order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT):
            params["price"] = str(order.limit_price)
        if order.order_type in (OrderType.STOP, OrderType.STOP_LIMIT):
            params["price2"] = str(order.stop_price)

        if order.time_in_force != TimeInForce.GTC:
            params["timeinforce"] = self.TIF_MAP.get(order.time_in_force, "GTC")

        if order.client_order_id:
            params["userref"] = order.client_order_id

        result = self._api.query_private("AddOrder", params)
        if result.get("error"):
            raise OrderError(f"Kraken order failed: {result['error']}")

        order_ids = result["result"].get("txid", [])
        if order_ids:
            order_id = order_ids[0]
            # Query order details
            order_info = self._api.query_private("QueryOrders", {"txid": order_id})
            if order_info.get("result"):
                return self._convert_order(order_id, order_info["result"][order_id])

        # Return basic order if query fails
        return Order(
            id=order_ids[0] if order_ids else "unknown",
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            platform_order_id=order_ids[0] if order_ids else None,
            platform_raw=result
        )

    async def cancel_order(self, order_id: str) -> bool:
        result = self._api.query_private("CancelOrder", {"txid": order_id})
        if result.get("error"):
            return False
        return result["result"].get("count", 0) > 0

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        # Get open orders
        open_orders = self._api.query_private("OpenOrders")
        if open_orders.get("error"):
            return 0

        count = 0
        for order_id, order_data in open_orders["result"].get("open", {}).items():
            if symbol:
                pair = order_data["descr"]["pair"]
                if pair != self._symbol_to_kraken(symbol):
                    continue
            if await self.cancel_order(order_id):
                count += 1
        return count

    async def get_order(self, order_id: str) -> Optional[Order]:
        result = self._api.query_private("QueryOrders", {"txid": order_id})
        if result.get("error") or not result["result"]:
            return None
        return self._convert_order(order_id, result["result"][order_id])

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        # Get closed orders
        result = self._api.query_private("ClosedOrders", {"trades": "true"})
        if result.get("error"):
            return []

        orders = []
        for order_id, order_data in result["result"].get("closed", {}).items():
            order = self._convert_order(order_id, order_data)
            if symbol and order.symbol != symbol:
                continue
            if status and order.status != status:
                continue
            orders.append(order)

        return orders[:limit]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        kraken_symbol = self._symbol_to_kraken(symbol)
        result = self._api.query_public("Ticker", {"pair": kraken_symbol})
        if result.get("error"):
            raise BrokerError(f"Ticker query failed: {result['error']}")

        ticker_data = list(result["result"].values())[0]
        return self._convert_ticker(ticker_data, symbol)

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1") -> Bar:
        bars = await self.get_bars(symbol, timeframe, datetime.now(timezone.utc), limit=1)
        return bars[0] if bars else None

    def _timeframe_to_interval(self, timeframe: str) -> int:
        """Convert timeframe to Kraken interval (minutes)."""
        tf_map = {
            "1m": 1, "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "4h": 240, "1d": 1440, "1w": 10080, "1M": 21600,
        }
        return tf_map.get(timeframe, 1)

    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        kraken_symbol = self._symbol_to_kraken(symbol)
        interval = self._timeframe_to_interval(timeframe)

        params = {
            "pair": kraken_symbol,
            "interval": interval,
            "since": int(start.timestamp()),
        }

        result = self._api.query_public("OHLC", params)
        if result.get("error"):
            raise BrokerError(f"OHLC query failed: {result['error']}")

        ohlc_data = list(result["result"].values())[0]
        bars = [self._convert_ohlc(d, symbol) for d in ohlc_data]

        if end:
            bars = [b for b in bars if b.timestamp <= end]
        if limit:
            bars = bars[-limit:]

        return bars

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
        # Kraken WS v2 supports ticker subscription
        # Simplified implementation
        pass

    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        pass

    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        pass

    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        pass

    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        pass

    async def unsubscribe_all(self) -> None:
        pass

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        if not self._asset_pairs:
            pairs = self._api.query_public("AssetPairs")
            if not pairs.get("error"):
                self._asset_pairs = pairs["result"]

        results = []
        query_lower = query.lower()
        for pair_name, pair_data in self._asset_pairs.items():
            if pair_data.get("status") == "online" and query_lower in pair_name.lower():
                base = pair_data.get("base", "")
                quote = pair_data.get("quote", "")
                results.append(Symbol.from_crypto(
                    self._denormalize_asset(base),
                    self._denormalize_asset(quote),
                    "KRAKEN"
                ))
        return results[:50]

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        return True

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        return {"is_open": True, "timezone": "UTC", "market_type": "crypto_24_7"}