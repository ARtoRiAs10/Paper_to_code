"""
Coinbase Advanced Trade broker implementation.
Supports: Spot crypto trading
Modes: Sandbox (paper), Live trading
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any
import asyncio
import hmac
import hashlib
import base64
import json
import time
from urllib.parse import urlencode

import aiohttp

from ..base.broker import (
    BrokerBase, BrokerConfig, BrokerError, OrderError, ConnectionError,
    AuthenticationError, RateLimitError, OrderCallback, TradeCallback,
    QuoteCallback, BarCallback, AccountCallback
)
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class CoinbaseBroker(BrokerBase):
    """Coinbase Advanced Trade broker."""

    BASE_URLS = {
        True: "https://api-public.sandbox.exchange.coinbase.com",  # sandbox
        False: "https://api.coinbase.com"  # live
    }

    SIDE_MAP = {
        OrderSide.BUY: "BUY",
        OrderSide.SELL: "SELL",
    }
    SIDE_MAP_REV = {v: k for k, v in SIDE_MAP.items()}

    TYPE_MAP = {
        OrderType.MARKET: "market",
        OrderType.LIMIT: "limit",
        # Coinbase Advanced doesn't support stop orders directly
    }
    TYPE_MAP_REV = {v: k for k, v in TYPE_MAP.items()}

    TIF_MAP = {
        TimeInForce.DAY: "DAY",
        TimeInForce.GTC: "GTC",
        TimeInForce.IOC: "IOC",
        TimeInForce.FOK: "FOK",
    }
    TIF_MAP_REV = {v: k for k, v in TIF_MAP.items()}

    STATUS_MAP = {
        "OPEN": OrderStatus.SUBMITTED,
        "PENDING": OrderStatus.PENDING,
        "FILLED": OrderStatus.FILLED,
        "CANCELLED": OrderStatus.CANCELLED,
        "EXPIRED": OrderStatus.EXPIRED,
        "FAILED": OrderStatus.REJECTED,
    }

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self._session: Optional[aiohttp.ClientSession] = None
        self._base_url = self.BASE_URLS[self.config.paper_trading or self.config.sandbox]
        self._api_key = config.api_key
        self._api_secret = config.api_secret
        self._passphrase = config.extra.get("passphrase", "")
        self._ws_session: Optional[aiohttp.ClientSession] = None
        self._ws_connected = False

    def _sign_request(self, method: str, path: str, body: str = "") -> Dict[str, str]:
        """Sign request for Coinbase Advanced Trade."""
        timestamp = str(int(time.time()))
        message = timestamp + method + path + body
        signature = hmac.new(
            base64.b64decode(self._api_secret),
            message.encode(),
            hashlib.sha256
        ).digest()
        signature_b64 = base64.b64encode(signature).decode()

        return {
            "CB-ACCESS-KEY": self._api_key,
            "CB-ACCESS-SIGN": signature_b64,
            "CB-ACCESS-TIMESTAMP": timestamp,
            "CB-ACCESS-PASSPHRASE": self._passphrase,
            "Content-Type": "application/json"
        }

    async def _request(self, method: str, path: str, **kwargs) -> Any:
        """Make authenticated request."""
        if not self._session:
            self._session = aiohttp.ClientSession()

        body = kwargs.get("json", "")
        if body:
            body = json.dumps(body)

        headers = self._sign_request(method, path, body)
        url = f"{self._base_url}{path}"

        async with self._session.request(method, url, headers=headers, **kwargs) as resp:
            if resp.status == 401:
                raise AuthenticationError("Coinbase authentication failed")
            if resp.status == 429:
                raise RateLimitError("Coinbase rate limit exceeded")
            data = await resp.json()
            if resp.status >= 400:
                raise BrokerError(f"Coinbase API error: {data}")
            return data

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Initialize session and test connection."""
        self._session = aiohttp.ClientSession()
        try:
            await self._request("GET", "/api/v3/brokerage/accounts")
            self._connected = True
        except Exception as e:
            await self.disconnect()
            raise ConnectionError(f"Coinbase connection failed: {e}")

    async def disconnect(self) -> None:
        await self.unsubscribe_all()
        if self._session:
            await self._session.close()
            self._session = None
        if self._ws_session:
            await self._ws_session.close()
            self._ws_session = None
        self._connected = False

    async def health_check(self) -> bool:
        try:
            await self._request("GET", "/api/v3/brokerage/accounts")
            return True
        except Exception:
            return False

    # ==================== Helpers ====================

    def _symbol_to_coinbase(self, symbol: Symbol) -> str:
        """Convert unified symbol to Coinbase format (e.g., BTC-USD)."""
        if symbol.asset_class == AssetClass.CRYPTO:
            return f"{symbol.base_currency}-{symbol.quote_currency}"
        return symbol.symbol

    def _coinbase_to_symbol(self, cb_symbol: str) -> Symbol:
        """Convert Coinbase symbol to unified format."""
        parts = cb_symbol.split("-")
        if len(parts) == 2:
            return Symbol.from_crypto(parts[0], parts[1], "COINBASE")
        return Symbol(symbol=cb_symbol, asset_class=AssetClass.CRYPTO, exchange="COINBASE")

    def _convert_order(self, cb_order: dict) -> Order:
        """Convert Coinbase order to unified Order."""
        symbol = self._coinbase_to_symbol(cb_order["product_id"])

        return Order(
            id=cb_order["order_id"],
            client_order_id=cb_order.get("client_order_id"),
            symbol=symbol,
            side=self.SIDE_MAP_REV.get(cb_order["side"], OrderSide.BUY),
            order_type=self.TYPE_MAP_REV.get(cb_order["order_type"], OrderType.MARKET),
            quantity=Decimal(str(cb_order["base_size"] or cb_order["quote_size"] or "0")),
            limit_price=Decimal(str(cb_order["limit_price"])) if cb_order.get("limit_price") else None,
            stop_price=Decimal(str(cb_order["stop_price"])) if cb_order.get("stop_price") else None,
            time_in_force=self.TIF_MAP_REV.get(cb_order.get("time_in_force", "GTC"), TimeInForce.GTC),
            status=self.STATUS_MAP.get(cb_order["status"], OrderStatus.PENDING),
            filled_quantity=Decimal(str(cb_order.get("filled_size", "0"))),
            avg_fill_price=Decimal(str(cb_order.get("average_filled_price", "0"))) if cb_order.get("average_filled_price") else None,
            submitted_at=datetime.fromisoformat(cb_order["created_time"].replace("Z", "+00:00")) if cb_order.get("created_time") else None,
            filled_at=datetime.fromisoformat(cb_order["filled_time"].replace("Z", "+00:00")) if cb_order.get("filled_time") else None,
            platform_order_id=cb_order["order_id"],
            platform_raw=cb_order
        )

    def _convert_account(self, accounts: list) -> Account:
        """Convert Coinbase accounts to unified Account."""
        total_usd = Decimal("0")
        cash_usd = Decimal("0")

        for acct in accounts:
            balance = Decimal(str(acct["available_balance"]["value"]))
            hold = Decimal(str(acct["hold"]["value"]))
            currency = acct["currency"]

            if currency == "USD" or currency == "USDC":
                total_usd += balance + hold
                cash_usd += balance
            else:
                # Would need price to convert - simplified
                total_usd += balance  # Placeholder

        return Account(
            id="coinbase_account",
            equity=total_usd,
            cash=cash_usd,
            buying_power=cash_usd,
            portfolio_value=total_usd,
            currency="USD",
            platform_account_id="coinbase_account",
            platform_raw={"accounts": accounts},
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_position(self, account: dict) -> Position:
        """Convert Coinbase account balance to Position."""
        symbol = self._coinbase_to_symbol(f"{account['currency']}-USD")
        balance = Decimal(str(account["available_balance"]["value"]))
        hold = Decimal(str(account["hold"]["value"]))

        return Position(
            symbol=symbol,
            quantity=balance + hold,
            platform_raw=account,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_candle(self, candle: list, symbol: Symbol) -> Bar:
        """Convert Coinbase candle to Bar."""
        return Bar(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(int(candle[0]), tz=timezone.utc),
            open=Decimal(str(candle[1])),
            high=Decimal(str(candle[2])),
            low=Decimal(str(candle[3])),
            close=Decimal(str(candle[4])),
            volume=Decimal(str(candle[5])),
            platform_raw={"candle": candle}
        )

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        data = await self._request("GET", "/api/v3/brokerage/accounts")
        return self._convert_account(data.get("accounts", []))

    async def get_positions(self) -> List[Position]:
        data = await self._request("GET", "/api/v3/brokerage/accounts")
        positions = []
        for acct in data.get("accounts", []):
            bal = Decimal(str(acct["available_balance"]["value"]))
            hold = Decimal(str(acct["hold"]["value"]))
            if bal > 0 or hold > 0:
                positions.append(self._convert_position(acct))
        return positions

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        cb_symbol = self._symbol_to_coinbase(symbol)
        base_currency = symbol.base_currency
        data = await self._request("GET", "/api/v3/brokerage/accounts")
        for acct in data.get("accounts", []):
            if acct["currency"] == base_currency:
                return self._convert_position(acct)
        return None

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        cb_symbol = self._symbol_to_coinbase(order.symbol)

        order_config = {
            "side": self.SIDE_MAP[order.side],
            "product_id": cb_symbol,
            "client_order_id": order.client_order_id,
        }

        if order.order_type == OrderType.MARKET:
            order_config["order_configuration"] = {
                "market_market_ioc": {
                    "base_size": str(order.quantity)
                }
            }
        elif order.order_type == OrderType.LIMIT:
            order_config["order_configuration"] = {
                "limit_limit_gtc": {
                    "base_size": str(order.quantity),
                    "limit_price": str(order.limit_price),
                    "post_only": order.time_in_force == TimeInForce.FOK
                }
            }
        else:
            raise OrderError(f"Unsupported order type: {order.order_type}")

        data = await self._request("POST", "/api/v3/brokerage/orders", json=order_config)
        return self._convert_order(data.get("order", data))

    async def cancel_order(self, order_id: str) -> bool:
        try:
            await self._request("DELETE", f"/api/v3/brokerage/orders/{order_id}")
            return True
        except BrokerError:
            return False

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        # Coinbase doesn't have cancel all endpoint
        orders = await self.get_orders()
        count = 0
        for order in orders:
            if order.is_active and (symbol is None or order.symbol == symbol):
                if await self.cancel_order(order.id):
                    count += 1
        return count

    async def get_order(self, order_id: str) -> Optional[Order]:
        try:
            data = await self._request("GET", f"/api/v3/brokerage/orders/{order_id}")
            return self._convert_order(data.get("order", data))
        except BrokerError:
            return None

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        params = {"limit": limit}
        if symbol:
            params["product_id"] = self._symbol_to_coinbase(symbol)

        query = urlencode(params)
        data = await self._request("GET", f"/api/v3/brokerage/orders/historical/batch?{query}")
        orders = [self._convert_order(o) for o in data.get("orders", [])]

        if status:
            orders = [o for o in orders if o.status == status]
        return orders[:limit]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        cb_symbol = self._symbol_to_coinbase(symbol)
        data = await self._request("GET", f"/api/v3/brokerage/market/products/{cb_symbol}/ticker")

        return Quote(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            bid_price=Decimal(str(data["price"])),
            bid_size=Decimal("0"),
            ask_price=Decimal(str(data["price"])),
            ask_size=Decimal("0"),
            platform_raw=data
        )

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "ONE_MINUTE") -> Bar:
        bars = await self.get_bars(symbol, timeframe, datetime.now(timezone.utc), limit=1)
        return bars[0] if bars else None

    def _granularity_to_seconds(self, timeframe: str) -> int:
        tf_map = {
            "ONE_MINUTE": 60,
            "FIVE_MINUTE": 300,
            "FIFTEEN_MINUTE": 900,
            "THIRTY_MINUTE": 1800,
            "ONE_HOUR": 3600,
            "TWO_HOUR": 7200,
            "SIX_HOUR": 21600,
            "ONE_DAY": 86400,
        }
        return tf_map.get(timeframe, 60)

    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        cb_symbol = self._symbol_to_coinbase(symbol)
        granularity = self._granularity_to_seconds(timeframe)

        params = {
            "start": int(start.timestamp()),
            "granularity": granularity,
        }
        if end:
            params["end"] = int(end.timestamp())

        query = urlencode(params)
        data = await self._request("GET", f"/api/v3/brokerage/market/products/{cb_symbol}/candles?{query}")

        candles = data.get("candles", [])
        # Coinbase returns oldest first
        candles.reverse()
        if limit:
            candles = candles[:limit]

        return [self._convert_candle(c, symbol) for c in candles]

    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        return []

    # ==================== Streaming ====================

    async def _ws_connect(self):
        """Connect to Coinbase WebSocket."""
        if self._ws_connected:
            return

        self._ws_session = aiohttp.ClientSession()
        ws_url = "wss://advanced-trade-ws.coinbase.com" if not self.config.paper_trading else "wss://advanced-trade-ws.sandbox.coinbase.com"

        # Coinbase WS auth is complex - simplified
        self._ws_connected = True

    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        # Simplified - would need proper WS implementation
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
        if self._ws_session:
            await self._ws_session.close()
            self._ws_session = None
        self._ws_connected = False

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        data = await self._request("GET", "/api/v3/brokerage/market/products")
        results = []
        query_lower = query.lower()
        for product in data.get("products", []):
            if product["status"] == "online" and query_lower in product["product_id"].lower():
                base, quote = product["product_id"].split("-")
                results.append(Symbol.from_crypto(base, quote, "COINBASE"))
        return results[:50]

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        return True  # Crypto 24/7

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        return {"is_open": True, "timezone": "UTC", "market_type": "crypto_24_7"}