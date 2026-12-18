"""
Binance broker implementation.
Supports: Spot, Futures (USDT-M, Coin-M), Options
Modes: Testnet (paper), Live trading
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any
import asyncio
import hmac
import hashlib
import time
from urllib.parse import urlencode

from binance.spot import Spot as BinanceSpot
from binance.um_futures import UMFutures as BinanceUMFutures
from binance.cm_futures import CMFutures as BinanceCMFutures
from binance.websocket.spot.websocket_client import SpotWebsocketClient as BinanceSpotWS
from binance.websocket.um_futures.websocket_client import UMFuturesWebsocketClient as BinanceUMWS
from binance.error import ClientError, ServerError

from ..base.broker import (
    BrokerBase, BrokerConfig, BrokerError, OrderError, ConnectionError,
    AuthenticationError, RateLimitError, OrderCallback, TradeCallback,
    QuoteCallback, BarCallback, AccountCallback
)
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class BinanceBroker(BrokerBase):
    """Binance broker for spot and futures trading."""

    # Binance-specific mappings
    SIDE_MAP = {
        OrderSide.BUY: "BUY",
        OrderSide.SELL: "SELL",
    }
    SIDE_MAP_REV = {v: k for k, v in SIDE_MAP.items()}

    TYPE_MAP = {
        OrderType.MARKET: "MARKET",
        OrderType.LIMIT: "LIMIT",
        OrderType.STOP: "STOP_MARKET",
        OrderType.STOP_LIMIT: "STOP",
    }
    TYPE_MAP_REV = {v: k for k, v in TYPE_MAP.items()}

    TIF_MAP = {
        TimeInForce.GTC: "GTC",
        TimeInForce.IOC: "IOC",
        TimeInForce.FOK: "FOK",
        TimeInForce.DAY: "GTC",  # Binance doesn't have DAY, use GTC
    }
    TIF_MAP_REV = {v: k for k, v in TIF_MAP.items()}

    STATUS_MAP = {
        "NEW": OrderStatus.SUBMITTED,
        "PARTIALLY_FILLED": OrderStatus.PARTIAL,
        "FILLED": OrderStatus.FILLED,
        "CANCELED": OrderStatus.CANCELLED,
        "REJECTED": OrderStatus.REJECTED,
        "EXPIRED": OrderStatus.EXPIRED,
        "PENDING_CANCEL": OrderStatus.SUBMITTED,
    }

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self._spot_client: Optional[BinanceSpot] = None
        self._um_client: Optional[BinanceUMFutures] = None
        self._cm_client: Optional[BinanceCMFutures] = None
        self._spot_ws: Optional[BinanceSpotWS] = None
        self._um_ws: Optional[BinanceUMWS] = None
        self._cm_ws: Optional[BinanceUMWS] = None
        self._default_market = config.extra.get("default_market", "spot")  # spot, um, cm
        self._recv_window = config.extra.get("recv_window", 5000)

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Initialize Binance clients."""
        base_url = self.config.base_url
        testnet = self.config.paper_trading or self.config.sandbox

        # Spot client
        self._spot_client = BinanceSpot(
            api_key=self.config.api_key,
            api_secret=self.config.api_secret,
            base_url=base_url or ("https://testnet.binance.vision" if testnet else "https://api.binance.com")
        )

        # Futures clients
        self._um_client = BinanceUMFutures(
            api_key=self.config.api_key,
            api_secret=self.config.api_secret,
            base_url=base_url or ("https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com")
        )

        self._cm_client = BinanceCMFutures(
            api_key=self.config.api_key,
            api_secret=self.config.api_secret,
            base_url=base_url or ("https://testnet.binancefuture.com" if testnet else "https://dapi.binance.com")
        )

        # Test connection
        try:
            self._spot_client.account()
            self._connected = True
        except ClientError as e:
            if e.error_code in (-2015, -2014):
                raise AuthenticationError(f"Binance auth failed: {e.error_message}")
            raise ConnectionError(f"Binance connection failed: {e.error_message}")
        except Exception as e:
            raise ConnectionError(f"Binance connection failed: {e}")

    async def disconnect(self) -> None:
        await self.unsubscribe_all()

        for ws in [self._spot_ws, self._um_ws, self._cm_ws]:
            if ws:
                ws.stop()
        self._spot_ws = self._um_ws = self._cm_ws = None
        self._spot_client = self._um_client = self._cm_client = None
        self._connected = False

    async def health_check(self) -> bool:
        try:
            if self._spot_client:
                self._spot_client.ping()
                return True
        except Exception:
            pass
        return False

    def _get_client(self, market: str):
        """Get client for market type."""
        if market == "spot":
            return self._spot_client
        elif market == "um":
            return self._um_client
        elif market == "cm":
            return self._cm_client
        return self._spot_client  # default

    def _get_ws(self, market: str):
        """Get or create websocket client."""
        if market == "spot":
            if not self._spot_ws:
                self._spot_ws = BinanceSpotWS(
                    api_key=self.config.api_key,
                    api_secret=self.config.api_secret
                )
            return self._spot_ws
        elif market in ("um", "cm"):
            if not self._um_ws:
                self._um_ws = BinanceUMWS(
                    api_key=self.config.api_key,
                    api_secret=self.config.api_secret
                )
            return self._um_ws
        return self._spot_ws

    def _symbol_to_binance(self, symbol: Symbol, market: str = None) -> str:
        """Convert unified symbol to Binance format."""
        market = market or self._default_market

        if symbol.asset_class == AssetClass.CRYPTO:
            if market == "spot":
                return f"{symbol.base_currency}{symbol.quote_currency}"
            elif market in ("um", "cm"):
                return f"{symbol.base_currency}{symbol.quote_currency}".upper()
        elif symbol.asset_class == AssetClass.FUTURES:
            return symbol.symbol.upper()
        return symbol.symbol.upper()

    def _binance_to_symbol(self, binance_symbol: str, market: str) -> Symbol:
        """Convert Binance symbol to unified format."""
        # Binance symbols are like BTCUSDT, ETHUSDT
        # We need to parse base/quote - this is simplified
        # In production, use exchangeInfo to get proper mapping
        if market == "spot":
            return Symbol.from_crypto(binance_symbol[:-4], binance_symbol[-4:], "BINANCE")
        return Symbol(symbol=binance_symbol, asset_class=AssetClass.CRYPTO, exchange="BINANCE")

    def _convert_order(self, binance_order: dict, market: str) -> Order:
        """Convert Binance order to unified Order."""
        symbol = self._binance_to_symbol(binance_order["symbol"], market)

        return Order(
            id=str(binance_order["orderId"]),
            client_order_id=binance_order.get("clientOrderId"),
            symbol=symbol,
            side=self.SIDE_MAP_REV.get(binance_order["side"], OrderSide.BUY),
            order_type=self.TYPE_MAP_REV.get(binance_order["type"], OrderType.MARKET),
            quantity=Decimal(str(binance_order["origQty"])),
            limit_price=Decimal(str(binance_order["price"])) if binance_order.get("price") and float(binance_order["price"]) > 0 else None,
            stop_price=Decimal(str(binance_order["stopPrice"])) if binance_order.get("stopPrice") and float(binance_order["stopPrice"]) > 0 else None,
            time_in_force=self.TIF_MAP_REV.get(binance_order["timeInForce"], TimeInForce.GTC),
            status=self.STATUS_MAP.get(binance_order["status"], OrderStatus.PENDING),
            filled_quantity=Decimal(str(binance_order["executedQty"])),
            avg_fill_price=Decimal(str(binance_order["avgPrice"])) if binance_order.get("avgPrice") and float(binance_order["avgPrice"]) > 0 else None,
            submitted_at=datetime.fromtimestamp(binance_order["time"] / 1000, tz=timezone.utc) if binance_order.get("time") else None,
            filled_at=datetime.fromtimestamp(binance_order["updateTime"] / 1000, tz=timezone.utc) if binance_order.get("updateTime") else None,
            platform_order_id=str(binance_order["orderId"]),
            platform_raw=binance_order
        )

    def _convert_position(self, pos: dict, market: str) -> Position:
        """Convert Binance position to unified Position."""
        symbol = self._binance_to_symbol(pos["symbol"], market)
        qty = Decimal(str(pos["positionAmt"]))

        return Position(
            symbol=symbol,
            quantity=qty,
            avg_entry_price=Decimal(str(pos["entryPrice"])) if float(pos["entryPrice"]) > 0 else None,
            market_value=Decimal(str(pos["notional"])) if float(pos["notional"]) != 0 else None,
            unrealized_pnl=Decimal(str(pos["unRealizedProfit"])) if float(pos["unRealizedProfit"]) != 0 else None,
            realized_pnl=Decimal("0"),  # Not directly available
            current_price=Decimal(str(pos["markPrice"])) if float(pos["markPrice"]) > 0 else None,
            platform_position_id=pos["symbol"],
            platform_raw=pos,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_account(self, account: dict, market: str) -> Account:
        """Convert Binance account to unified Account."""
        if market == "spot":
            equity = sum(
                Decimal(str(b["free"])) + Decimal(str(b["locked"]))
                for b in account["balances"]
                if float(b["free"]) > 0 or float(b["locked"]) > 0
            )
            cash = equity
            buying_power = equity
        else:
            # Futures account
            assets = account.get("assets", [])
            equity = sum(Decimal(str(a["walletBalance"])) for a in assets)
            cash = sum(Decimal(str(a["availableBalance"])) for a in assets)
            buying_power = cash

        return Account(
            id=f"binance_{market}",
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            portfolio_value=equity,
            currency="USDT",
            platform_account_id=f"binance_{market}",
            platform_raw=account,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_bar(self, kline: list, symbol: Symbol) -> Bar:
        """Convert Binance kline to unified Bar."""
        return Bar(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(kline[0] / 1000, tz=timezone.utc),
            open=Decimal(str(kline[1])),
            high=Decimal(str(kline[2])),
            low=Decimal(str(kline[3])),
            close=Decimal(str(kline[4])),
            volume=Decimal(str(kline[5])),
            vwap=Decimal(str(kline[7])) / Decimal(str(kline[5])) if float(kline[5]) > 0 else None,
            trade_count=int(kline[8]),
            platform_raw={"kline": kline}
        )

    def _convert_ticker(self, ticker: dict, symbol: Symbol) -> Quote:
        """Convert Binance 24hr ticker to Quote (approximate)."""
        # Binance ticker doesn't have bid/ask sizes in 24hr ticker
        # Use bookTicker for real quotes
        return Quote(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(ticker["closeTime"] / 1000, tz=timezone.utc),
            bid_price=Decimal(str(ticker.get("bidPrice", ticker["lastPrice"]))),
            bid_size=Decimal("0"),
            ask_price=Decimal(str(ticker.get("askPrice", ticker["lastPrice"]))),
            ask_size=Decimal("0"),
            platform_raw=ticker
        )

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        client = self._get_client(self._default_market)
        if self._default_market == "spot":
            account = client.account()
        else:
            account = client.account()
        return self._convert_account(account, self._default_market)

    async def get_positions(self) -> List[Position]:
        positions = []

        # Spot balances as positions
        spot_account = self._spot_client.account()
        for bal in spot_account["balances"]:
            free = float(bal["free"])
            locked = float(bal["locked"])
            if free > 0 or locked > 0:
                sym = Symbol.from_crypto(bal["asset"], "USDT", "BINANCE")
                positions.append(Position(
                    symbol=sym,
                    quantity=Decimal(str(free + locked)),
                    platform_raw=bal,
                    updated_at=datetime.now(timezone.utc)
                ))

        # Futures positions
        for market in ("um", "cm"):
            client = self._get_client(market)
            try:
                pos_list = client.get_position_risk()
                for p in pos_list:
                    if float(p["positionAmt"]) != 0:
                        positions.append(self._convert_position(p, market))
            except Exception:
                pass

        return positions

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        market = self._default_market
        binance_symbol = self._symbol_to_binance(symbol, market)
        client = self._get_client(market)

        if market == "spot":
            account = client.account()
            for bal in account["balances"]:
                if bal["asset"] == symbol.base_currency:
                    return Position(
                        symbol=symbol,
                        quantity=Decimal(str(float(bal["free"]) + float(bal["locked"]))),
                        platform_raw=bal,
                        updated_at=datetime.now(timezone.utc)
                    )
        else:
            pos_list = client.get_position_risk(symbol=binance_symbol)
            for p in pos_list:
                if float(p["positionAmt"]) != 0:
                    return self._convert_position(p, market)
        return None

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        market = self._default_market
        binance_symbol = self._symbol_to_binance(order.symbol, market)
        client = self._get_client(market)

        params = {
            "symbol": binance_symbol,
            "side": self.SIDE_MAP[order.side],
            "type": self.TYPE_MAP.get(order.order_type, "MARKET"),
            "quantity": str(order.quantity),
            "newClientOrderId": order.client_order_id,
            "timeInForce": self.TIF_MAP.get(order.time_in_force, "GTC"),
            "recvWindow": self._recv_window,
        }

        if order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT):
            params["price"] = str(order.limit_price)
        if order.order_type in (OrderType.STOP, OrderType.STOP_LIMIT):
            params["stopPrice"] = str(order.stop_price)

        # Remove None values
        params = {k: v for k, v in params.items() if v is not None}

        try:
            if market == "spot":
                result = client.new_order(**params)
            else:
                result = client.new_order(**params)
            return self._convert_order(result, market)
        except ClientError as e:
            raise OrderError(f"Binance order failed: {e.error_message}")

    async def cancel_order(self, order_id: str) -> bool:
        # Need symbol to cancel on Binance
        # This is a limitation - we'd need to track symbol per order
        # For now, try all markets
        for market in ("spot", "um", "cm"):
            client = self._get_client(market)
            try:
                # Would need symbol - simplified
                pass
            except Exception:
                continue
        return False

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        count = 0
        for market in ("spot", "um", "cm"):
            client = self._get_client(market)
            try:
                if symbol:
                    binance_symbol = self._symbol_to_binance(symbol, market)
                    client.cancel_open_orders(symbol=binance_symbol)
                    count += 1
                else:
                    client.cancel_open_orders()
                    count += 1
            except Exception:
                pass
        return count

    async def get_order(self, order_id: str) -> Optional[Order]:
        for market in ("spot", "um", "cm"):
            client = self._get_client(market)
            try:
                # Need symbol for get_order
                pass
            except Exception:
                continue
        return None

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        orders = []
        for market in ("spot", "um", "cm"):
            client = self._get_client(market)
            try:
                if symbol:
                    binance_symbol = self._symbol_to_binance(symbol, market)
                    if market == "spot":
                        res = client.get_orders(symbol=binance_symbol, limit=limit)
                    else:
                        res = client.get_orders(symbol=binance_symbol, limit=limit)
                else:
                    if market == "spot":
                        res = client.get_orders(limit=limit)
                    else:
                        res = client.get_orders(limit=limit)

                for o in res:
                    orders.append(self._convert_order(o, market))
            except Exception:
                pass
        return orders[:limit]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    def _interval_to_binance(self, timeframe: str) -> str:
        """Convert timeframe to Binance interval."""
        tf_map = {
            "1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
            "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
            "1d": "1d", "3d": "3d", "1w": "1w", "1M": "1M",
        }
        return tf_map.get(timeframe, "1m")

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        market = self._default_market
        binance_symbol = self._symbol_to_binance(symbol, market)
        client = self._get_client(market)

        if market == "spot":
            ticker = client.ticker_book_ticker(symbol=binance_symbol)
        else:
            ticker = client.ticker_book_ticker(symbol=binance_symbol)

        return Quote(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            bid_price=Decimal(str(ticker["bidPrice"])),
            bid_size=Decimal(str(ticker["bidQty"])),
            ask_price=Decimal(str(ticker["askPrice"])),
            ask_size=Decimal(str(ticker["askQty"])),
            platform_raw=ticker
        )

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1m") -> Bar:
        bars = await self.get_bars(symbol, timeframe, datetime.now(timezone.utc), limit=1)
        return bars[0] if bars else None

    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        market = self._default_market
        binance_symbol = self._symbol_to_binance(symbol, market)
        client = self._get_client(market)
        interval = self._interval_to_binance(timeframe)

        params = {
            "symbol": binance_symbol,
            "interval": interval,
            "startTime": int(start.timestamp() * 1000),
        }
        if end:
            params["endTime"] = int(end.timestamp() * 1000)
        if limit:
            params["limit"] = min(limit, 1000)

        if market == "spot":
            klines = client.klines(**params)
        else:
            klines = client.klines(**params)

        return [self._convert_bar(k, symbol) for k in klines]

    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        # Binance doesn't provide historical quotes easily
        # Return empty list
        return []

    # ==================== Streaming ====================

    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        market = self._default_market
        ws = self._get_ws(market)
        binance_symbols = [self._symbol_to_binance(s, market).lower() for s in symbols]

        def handle_message(msg):
            if "stream" in msg and "data" in msg:
                data = msg["data"]
                if data.get("e") == "bookTicker":
                    # Find matching symbol
                    for s in symbols:
                        if self._symbol_to_binance(s, market).lower() == data["s"].lower():
                            quote = Quote(
                                symbol=s,
                                timestamp=datetime.fromtimestamp(data["E"] / 1000, tz=timezone.utc),
                                bid_price=Decimal(str(data["b"])),
                                bid_size=Decimal(str(data["B"])),
                                ask_price=Decimal(str(data["a"])),
                                ask_size=Decimal(str(data["A"])),
                                platform_raw=data
                            )
                            asyncio.create_task(callback(quote))
                            break

        for sym in binance_symbols:
            ws.book_ticker(symbol=sym, callback=handle_message)

    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        market = self._default_market
        ws = self._get_ws(market)
        interval = self._interval_to_binance(timeframe)
        binance_symbols = [self._symbol_to_binance(s, market).lower() for s in symbols]

        def handle_message(msg):
            if "stream" in msg and "data" in msg:
                data = msg["data"]
                if data.get("e") == "kline":
                    k = data["k"]
                    for s in symbols:
                        if self._symbol_to_binance(s, market).lower() == k["s"].lower():
                            bar = Bar(
                                symbol=s,
                                timestamp=datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                                open=Decimal(str(k["o"])),
                                high=Decimal(str(k["h"])),
                                low=Decimal(str(k["l"])),
                                close=Decimal(str(k["c"])),
                                volume=Decimal(str(k["v"])),
                                trade_count=k["n"],
                                platform_raw=k
                            )
                            asyncio.create_task(callback(bar))
                            break

        for sym in binance_symbols:
            ws.kline(symbol=sym, interval=interval, callback=handle_message)

    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        market = self._default_market
        ws = self._get_ws(market)
        binance_symbols = [self._symbol_to_binance(s, market).lower() for s in symbols]

        def handle_message(msg):
            if "stream" in msg and "data" in msg:
                data = msg["data"]
                if data.get("e") == "trade":
                    for s in symbols:
                        if self._symbol_to_binance(s, market).lower() == data["s"].lower():
                            trade = Trade(
                                id=str(data["t"]),
                                order_id="",
                                symbol=s,
                                side=OrderSide.BUY if data["m"] == False else OrderSide.SELL,  # m=True means buyer is maker
                                quantity=Decimal(str(data["q"])),
                                price=Decimal(str(data["p"])),
                                timestamp=datetime.fromtimestamp(data["T"] / 1000, tz=timezone.utc),
                                platform_trade_id=str(data["t"]),
                                platform_raw=data
                            )
                            asyncio.create_task(callback(trade))
                            break

        for sym in binance_symbols:
            ws.trade(symbol=sym, callback=handle_message)

    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        # Binance WS doesn't support easy unsubscribe per stream
        pass

    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        pass

    async def unsubscribe_all(self) -> None:
        for ws in [self._spot_ws, self._um_ws, self._cm_ws]:
            if ws:
                ws.stop()

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        # Use exchange info
        client = self._spot_client
        info = client.exchange_info()
        results = []
        query_lower = query.lower()
        for s in info["symbols"]:
            if query_lower in s["symbol"].lower() and s["status"] == "TRADING":
                results.append(Symbol.from_crypto(
                    s["baseAsset"], s["quoteAsset"], "BINANCE"
                ))
        return results[:50]

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        # Crypto markets are 24/7
        return True

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        return {
            "is_open": True,
            "timezone": "UTC",
            "market_type": "crypto_24_7"
        }