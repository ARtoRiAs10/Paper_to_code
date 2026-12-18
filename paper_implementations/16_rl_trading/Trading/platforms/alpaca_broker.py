"""
Alpaca Markets broker implementation.
Supports: US Equities, Crypto (via Alpaca Crypto)
Modes: Paper trading (default), Live trading
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any
import asyncio

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest, StopOrderRequest, StopLimitOrderRequest,
    GetOrdersRequest, GetAssetsRequest
)
from alpaca.trading.enums import (
    OrderSide as AlpacaOrderSide, OrderType as AlpacaOrderType,
    TimeInForce as AlpacaTimeInForce, OrderStatus as AlpacaOrderStatus,
    AssetClass as AlpacaAssetClass
)
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest, StockQuotesRequest, CryptoQuotesRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.live import StockDataStream, CryptoDataStream
from alpaca.common.exceptions import APIError

from ..base.broker import (
    BrokerBase, BrokerConfig, BrokerError, OrderError, ConnectionError,
    AuthenticationError, RateLimitError, OrderCallback, TradeCallback,
    QuoteCallback, BarCallback, AccountCallback
)
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class AlpacaBroker(BrokerBase):
    """Alpaca Markets broker for US equities and crypto."""

    # Mapping dictionaries
    SIDE_MAP = {
        OrderSide.BUY: AlpacaOrderSide.BUY,
        OrderSide.SELL: AlpacaOrderSide.SELL,
    }
    SIDE_MAP_REV = {v: k for k, v in SIDE_MAP.items()}

    TYPE_MAP = {
        OrderType.MARKET: AlpacaOrderType.MARKET,
        OrderType.LIMIT: AlpacaOrderType.LIMIT,
        OrderType.STOP: AlpacaOrderType.STOP,
        OrderType.STOP_LIMIT: AlpacaOrderType.STOP_LIMIT,
    }
    TYPE_MAP_REV = {v: k for k, v in TYPE_MAP.items()}

    TIF_MAP = {
        TimeInForce.DAY: AlpacaTimeInForce.DAY,
        TimeInForce.GTC: AlpacaTimeInForce.GTC,
        TimeInForce.IOC: AlpacaTimeInForce.IOC,
        TimeInForce.FOK: AlpacaTimeInForce.FOK,
    }
    TIF_MAP_REV = {v: k for k, v in TIF_MAP.items()}

    STATUS_MAP = {
        AlpacaOrderStatus.NEW: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.PARTIALLY_FILLED: OrderStatus.PARTIAL,
        AlpacaOrderStatus.FILLED: OrderStatus.FILLED,
        AlpacaOrderStatus.DONE_FOR_DAY: OrderStatus.EXPIRED,
        AlpacaOrderStatus.CANCELED: OrderStatus.CANCELLED,
        AlpacaOrderStatus.EXPIRED: OrderStatus.EXPIRED,
        AlpacaOrderStatus.REPLACED: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.PENDING_CANCEL: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.PENDING_REPLACE: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.ACCEPTED: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.PENDING_NEW: OrderStatus.PENDING,
        AlpacaOrderStatus.ACCEPTED_FOR_BIDDING: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.STOPPED: OrderStatus.SUBMITTED,
        AlpacaOrderStatus.REJECTED: OrderStatus.REJECTED,
        AlpacaOrderStatus.SUSPENDED: OrderStatus.REJECTED,
        AlpacaOrderStatus.CALCULATED: OrderStatus.SUBMITTED,
    }

    ASSET_CLASS_MAP = {
        AlpacaAssetClass.US_EQUITY: AssetClass.EQUITY,
        AlpacaAssetClass.CRYPTO: AssetClass.CRYPTO,
    }

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self._trading_client: Optional[TradingClient] = None
        self._stock_data_client: Optional[StockHistoricalDataClient] = None
        self._crypto_data_client: Optional[CryptoHistoricalDataClient] = None
        self._stock_stream: Optional[StockDataStream] = None
        self._crypto_stream: Optional[CryptoDataStream] = None
        self._account_id = config.extra.get("account_id", "alpaca_account")

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Initialize Alpaca clients."""
        try:
            base_url = self.config.base_url or (
                "https://paper-api.alpaca.markets" if self.config.paper_trading
                else "https://api.alpaca.markets"
            )

            self._trading_client = TradingClient(
                api_key=self.config.api_key,
                secret_key=self.config.api_secret,
                paper=self.config.paper_trading,
                url_override=base_url
            )

            # Data clients (no paper/live distinction for data)
            self._stock_data_client = StockHistoricalDataClient(
                api_key=self.config.api_key,
                secret_key=self.config.api_secret
            )
            self._crypto_data_client = CryptoHistoricalDataClient(
                api_key=self.config.api_key,
                secret_key=self.config.api_secret
            )

            # Test connection
            account = self._trading_client.get_account()
            self._account_id = account.id
            self._connected = True

        except APIError as e:
            if "unauthorized" in str(e).lower() or "authentication" in str(e).lower():
                raise AuthenticationError(f"Alpaca auth failed: {e}")
            raise ConnectionError(f"Alpaca connection failed: {e}")
        except Exception as e:
            raise ConnectionError(f"Alpaca connection failed: {e}")

    async def disconnect(self) -> None:
        """Close connections and streams."""
        await self.unsubscribe_all()

        if self._stock_stream:
            await self._stock_stream.close()
            self._stock_stream = None
        if self._crypto_stream:
            await self._crypto_stream.close()
            self._crypto_stream = None

        self._trading_client = None
        self._stock_data_client = None
        self._crypto_data_client = None
        self._connected = False

    async def health_check(self) -> bool:
        try:
            if not self._trading_client:
                return False
            self._trading_client.get_account()
            return True
        except Exception:
            return False

    # ==================== Helpers ====================

    def _symbol_to_alpaca(self, symbol: Symbol) -> str:
        """Convert unified symbol to Alpaca format."""
        if symbol.asset_class == AssetClass.CRYPTO:
            # Alpaca crypto format: "BTC/USD"
            return f"{symbol.base_currency}/{symbol.quote_currency}"
        return symbol.symbol

    def _alpaca_to_symbol(self, alpaca_symbol: str, asset_class: AlpacaAssetClass) -> Symbol:
        """Convert Alpaca symbol to unified format."""
        if asset_class == AlpacaAssetClass.CRYPTO:
            base, quote = alpaca_symbol.split("/")
            return Symbol.from_crypto(base, quote, "ALPACA")
        return Symbol.from_stock(alpaca_symbol, "ALPACA")

    def _convert_order(self, alpaca_order) -> Order:
        """Convert Alpaca order to unified Order."""
        symbol = self._alpaca_to_symbol(alpaca_order.symbol, alpaca_order.asset_class)

        order = Order(
            id=str(alpaca_order.id),
            client_order_id=alpaca_order.client_order_id,
            symbol=symbol,
            side=self.SIDE_MAP_REV.get(alpaca_order.side, OrderSide.BUY),
            order_type=self.TYPE_MAP_REV.get(alpaca_order.order_type, OrderType.MARKET),
            quantity=Decimal(str(alpaca_order.qty)),
            limit_price=Decimal(str(alpaca_order.limit_price)) if alpaca_order.limit_price else None,
            stop_price=Decimal(str(alpaca_order.stop_price)) if alpaca_order.stop_price else None,
            time_in_force=self.TIF_MAP_REV.get(alpaca_order.time_in_force, TimeInForce.DAY),
            status=self.STATUS_MAP.get(alpaca_order.status, OrderStatus.PENDING),
            filled_quantity=Decimal(str(alpaca_order.filled_qty or 0)),
            avg_fill_price=Decimal(str(alpaca_order.filled_avg_price)) if alpaca_order.filled_avg_price else None,
            submitted_at=alpaca_order.submitted_at,
            filled_at=alpaca_order.filled_at,
            cancelled_at=alpaca_order.canceled_at,
            platform_order_id=str(alpaca_order.id),
            platform_raw=alpaca_order.__dict__
        )
        return order

    def _convert_position(self, alpaca_pos) -> Position:
        """Convert Alpaca position to unified Position."""
        symbol = self._alpaca_to_symbol(alpaca_pos.symbol, alpaca_pos.asset_class)
        qty = Decimal(str(alpaca_pos.qty))
        if alpaca_pos.side.value == "short":
            qty = -qty

        return Position(
            symbol=symbol,
            quantity=qty,
            avg_entry_price=Decimal(str(alpaca_pos.avg_entry_price)) if alpaca_pos.avg_entry_price else None,
            market_value=Decimal(str(alpaca_pos.market_value)) if alpaca_pos.market_value else None,
            unrealized_pnl=Decimal(str(alpaca_pos.unrealized_pl)) if alpaca_pos.unrealized_pl else None,
            realized_pnl=Decimal(str(alpaca_pos.realized_pl)) if alpaca_pos.realized_pl else Decimal("0"),
            current_price=Decimal(str(alpaca_pos.current_price)) if alpaca_pos.current_price else None,
            platform_position_id=str(alpaca_pos.asset_id),
            platform_raw=alpaca_pos.__dict__,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_account(self, alpaca_acct) -> Account:
        """Convert Alpaca account to unified Account."""
        return Account(
            id=str(alpaca_acct.id),
            equity=Decimal(str(alpaca_acct.equity)),
            cash=Decimal(str(alpaca_acct.cash)),
            buying_power=Decimal(str(alpaca_acct.buying_power)),
            portfolio_value=Decimal(str(alpaca_acct.portfolio_value)),
            day_trade_count=int(alpaca_acct.daytrade_count or 0),
            pattern_day_trader=alpaca_acct.pattern_day_trader,
            currency=alpaca_acct.currency or "USD",
            platform_account_id=str(alpaca_acct.id),
            platform_raw=alpaca_acct.__dict__,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_bar(self, bar, symbol: Symbol) -> Bar:
        """Convert Alpaca bar to unified Bar."""
        return Bar(
            symbol=symbol,
            timestamp=bar.timestamp,
            open=Decimal(str(bar.open)),
            high=Decimal(str(bar.high)),
            low=Decimal(str(bar.low)),
            close=Decimal(str(bar.close)),
            volume=Decimal(str(bar.volume)),
            vwap=Decimal(str(bar.vwap)) if bar.vwap else None,
            trade_count=bar.trade_count,
            platform_raw=bar.__dict__
        )

    def _convert_quote(self, quote, symbol: Symbol) -> Quote:
        """Convert Alpaca quote to unified Quote."""
        return Quote(
            symbol=symbol,
            timestamp=quote.timestamp,
            bid_price=Decimal(str(quote.bid_price)),
            bid_size=Decimal(str(quote.bid_size)),
            ask_price=Decimal(str(quote.ask_price)),
            ask_size=Decimal(str(quote.ask_size)),
            platform_raw=quote.__dict__
        )

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        acct = self._trading_client.get_account()
        return self._convert_account(acct)

    async def get_positions(self) -> List[Position]:
        positions = self._trading_client.get_all_positions()
        return [self._convert_position(p) for p in positions]

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        try:
            alpaca_symbol = self._symbol_to_alpaca(symbol)
            pos = self._trading_client.get_open_position(alpaca_symbol)
            return self._convert_position(pos)
        except APIError as e:
            if "404" in str(e) or "not found" in str(e).lower():
                return None
            raise

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        alpaca_symbol = self._symbol_to_alpaca(order.symbol)

        # Build request based on order type
        if order.order_type == OrderType.MARKET:
            req = MarketOrderRequest(
                symbol=alpaca_symbol,
                qty=float(order.quantity),
                side=self.SIDE_MAP[order.side],
                time_in_force=self.TIF_MAP[order.time_in_force],
                client_order_id=order.client_order_id
            )
        elif order.order_type == OrderType.LIMIT:
            req = LimitOrderRequest(
                symbol=alpaca_symbol,
                qty=float(order.quantity),
                side=self.SIDE_MAP[order.side],
                time_in_force=self.TIF_MAP[order.time_in_force],
                limit_price=float(order.limit_price),
                client_order_id=order.client_order_id
            )
        elif order.order_type == OrderType.STOP:
            req = StopOrderRequest(
                symbol=alpaca_symbol,
                qty=float(order.quantity),
                side=self.SIDE_MAP[order.side],
                time_in_force=self.TIF_MAP[order.time_in_force],
                stop_price=float(order.stop_price),
                client_order_id=order.client_order_id
            )
        elif order.order_type == OrderType.STOP_LIMIT:
            req = StopLimitOrderRequest(
                symbol=alpaca_symbol,
                qty=float(order.quantity),
                side=self.SIDE_MAP[order.side],
                time_in_force=self.TIF_MAP[order.time_in_force],
                stop_price=float(order.stop_price),
                limit_price=float(order.limit_price),
                client_order_id=order.client_order_id
            )
        else:
            raise OrderError(f"Unsupported order type: {order.order_type}")

        try:
            alpaca_order = self._trading_client.submit_order(req)
            return self._convert_order(alpaca_order)
        except APIError as e:
            raise OrderError(f"Alpaca order failed: {e}")

    async def cancel_order(self, order_id: str) -> bool:
        try:
            self._trading_client.cancel_order_by_id(order_id)
            return True
        except APIError as e:
            if "404" in str(e) or "not found" in str(e).lower():
                return False
            raise OrderError(f"Cancel failed: {e}")

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        try:
            if symbol:
                alpaca_symbol = self._symbol_to_alpaca(symbol)
                # Alpaca doesn't support cancel by symbol directly, need to filter
                orders = self._trading_client.get_orders(
                    GetOrdersRequest(status=AlpacaOrderStatus.OPEN, symbols=[alpaca_symbol])
                )
            else:
                orders = self._trading_client.get_orders(
                    GetOrdersRequest(status=AlpacaOrderStatus.OPEN)
                )

            count = 0
            for o in orders:
                try:
                    self._trading_client.cancel_order_by_id(str(o.id))
                    count += 1
                except Exception:
                    pass
            return count
        except APIError as e:
            raise OrderError(f"Cancel all failed: {e}")

    async def get_order(self, order_id: str) -> Optional[Order]:
        try:
            alpaca_order = self._trading_client.get_order_by_id(order_id)
            return self._convert_order(alpaca_order)
        except APIError as e:
            if "404" in str(e) or "not found" in str(e).lower():
                return None
            raise

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        alpaca_status = None
        if status:
            # Reverse map
            for k, v in self.STATUS_MAP.items():
                if v == status:
                    alpaca_status = k
                    break

        alpaca_symbols = None
        if symbol:
            alpaca_symbols = [self._symbol_to_alpaca(symbol)]

        req = GetOrdersRequest(
            status=alpaca_status,
            symbols=alpaca_symbols,
            limit=limit,
            nested=True
        )
        orders = self._trading_client.get_orders(req)
        return [self._convert_order(o) for o in orders]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        # Alpaca doesn't have native replace, do cancel + new
        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    def _get_timeframe(self, timeframe: str) -> TimeFrame:
        """Convert timeframe string to Alpaca TimeFrame."""
        tf_map = {
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "30Min": TimeFrame(30, TimeFrameUnit.Minute),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
            "1Week": TimeFrame(1, TimeFrameUnit.Week),
            "1Month": TimeFrame(1, TimeFrameUnit.Month),
        }
        return tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Minute))

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        alpaca_symbol = self._symbol_to_alpaca(symbol)

        if symbol.asset_class == AssetClass.CRYPTO:
            req = CryptoQuotesRequest(symbol_or_symbols=alpaca_symbol)
            quotes = self._crypto_data_client.get_crypto_latest_quote(req)
        else:
            req = StockQuotesRequest(symbol_or_symbols=alpaca_symbol)
            quotes = self._stock_data_client.get_stock_latest_quote(req)

        quote_data = quotes[alpaca_symbol]
        return self._convert_quote(quote_data, symbol)

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1Min") -> Bar:
        alpaca_symbol = self._symbol_to_alpaca(symbol)
        tf = self._get_timeframe(timeframe)

        if symbol.asset_class == AssetClass.CRYPTO:
            req = CryptoBarsRequest(symbol_or_symbols=alpaca_symbol, timeframe=tf, limit=1)
            bars = self._crypto_data_client.get_crypto_bars(req)
        else:
            req = StockBarsRequest(symbol_or_symbols=alpaca_symbol, timeframe=tf, limit=1)
            bars = self._stock_data_client.get_stock_bars(req)

        bar_data = bars[alpaca_symbol][0]
        return self._convert_bar(bar_data, symbol)

    async def get_bars(
        self,
        symbol: Symbol,
        timeframe: str,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Bar]:
        alpaca_symbol = self._symbol_to_alpaca(symbol)
        tf = self._get_timeframe(timeframe)

        if symbol.asset_class == AssetClass.CRYPTO:
            req = CryptoBarsRequest(
                symbol_or_symbols=alpaca_symbol,
                timeframe=tf,
                start=start,
                end=end,
                limit=limit
            )
            bars = self._crypto_data_client.get_crypto_bars(req)
        else:
            req = StockBarsRequest(
                symbol_or_symbols=alpaca_symbol,
                timeframe=tf,
                start=start,
                end=end,
                limit=limit
            )
            bars = self._stock_data_client.get_stock_bars(req)

        bar_list = bars.get(alpaca_symbol, [])
        return [self._convert_bar(b, symbol) for b in bar_list]

    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        # Alpaca historical quotes limited; using bars as fallback
        alpaca_symbol = self._symbol_to_alpaca(symbol)

        if symbol.asset_class == AssetClass.CRYPTO:
            req = CryptoQuotesRequest(
                symbol_or_symbols=alpaca_symbol,
                start=start,
                end=end,
                limit=limit
            )
            quotes = self._crypto_data_client.get_crypto_quotes(req)
        else:
            req = StockQuotesRequest(
                symbol_or_symbols=alpaca_symbol,
                start=start,
                end=end,
                limit=limit
            )
            quotes = self._stock_data_client.get_stock_quotes(req)

        quote_list = quotes.get(alpaca_symbol, [])
        return [self._convert_quote(q, symbol) for q in quote_list]

    # ==================== Streaming ====================

    def _get_stream(self, asset_class: AssetClass):
        """Get or create data stream for asset class."""
        if asset_class == AssetClass.CRYPTO:
            if not self._crypto_stream:
                self._crypto_stream = CryptoDataStream(
                    api_key=self.config.api_key,
                    secret_key=self.config.api_secret
                )
            return self._crypto_stream
        else:
            if not self._stock_stream:
                self._stock_stream = StockDataStream(
                    api_key=self.config.api_key,
                    secret_key=self.config.api_secret
                )
            return self._stock_stream

    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        # Group by asset class
        crypto_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.CRYPTO]
        stock_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.EQUITY]

        async def quote_handler(q):
            # Convert and emit
            symbol = None
            for s in symbols:
                if self._symbol_to_alpaca(s) == q.symbol:
                    symbol = s
                    break
            if symbol:
                unified = self._convert_quote(q, symbol)
                await callback(unified)

        if crypto_symbols:
            stream = self._get_stream(AssetClass.CRYPTO)
            stream.subscribe_quotes(quote_handler, *crypto_symbols)

        if stock_symbols:
            stream = self._get_stream(AssetClass.EQUITY)
            stream.subscribe_quotes(quote_handler, *stock_symbols)

        # Start stream if not running
        for s in [self._crypto_stream, self._stock_stream]:
            if s and not s._running:
                asyncio.create_task(s._run_forever())

    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        crypto_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.CRYPTO]
        stock_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.EQUITY]

        async def bar_handler(b):
            symbol = None
            for s in symbols:
                if self._symbol_to_alpaca(s) == b.symbol:
                    symbol = s
                    break
            if symbol:
                unified = self._convert_bar(b, symbol)
                await callback(unified)

        if crypto_symbols:
            stream = self._get_stream(AssetClass.CRYPTO)
            stream.subscribe_bars(bar_handler, *crypto_symbols)

        if stock_symbols:
            stream = self._get_stream(AssetClass.EQUITY)
            stream.subscribe_bars(bar_handler, *stock_symbols)

        for s in [self._crypto_stream, self._stock_stream]:
            if s and not s._running:
                asyncio.create_task(s._run_forever())

    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        crypto_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.CRYPTO]
        stock_symbols = [self._symbol_to_alpaca(s) for s in symbols if s.asset_class == AssetClass.EQUITY]

        async def trade_handler(t):
            symbol = None
            for s in symbols:
                if self._symbol_to_alpaca(s) == t.symbol:
                    symbol = s
                    break
            if symbol:
                trade = Trade(
                    id=str(t.id),
                    order_id="",  # Not available in trade stream
                    symbol=symbol,
                    side=OrderSide.BUY if t.side == "buy" else OrderSide.SELL,
                    quantity=Decimal(str(t.size)),
                    price=Decimal(str(t.price)),
                    timestamp=t.timestamp,
                    platform_trade_id=str(t.id),
                    platform_raw=t.__dict__
                )
                await callback(trade)

        if crypto_symbols:
            stream = self._get_stream(AssetClass.CRYPTO)
            stream.subscribe_trades(trade_handler, *crypto_symbols)

        if stock_symbols:
            stream = self._get_stream(AssetClass.EQUITY)
            stream.subscribe_trades(trade_handler, *stock_symbols)

        for s in [self._crypto_stream, self._stock_stream]:
            if s and not s._running:
                asyncio.create_task(s._run_forever())

    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        for s in [self._crypto_stream, self._stock_stream]:
            if s:
                for sym in symbols:
                    s.unsubscribe_quotes(self._symbol_to_alpaca(sym))

    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        for s in [self._crypto_stream, self._stock_stream]:
            if s:
                for sym in symbols:
                    s.unsubscribe_bars(self._symbol_to_alpaca(sym))

    async def unsubscribe_all(self) -> None:
        for s in [self._crypto_stream, self._stock_stream]:
            if s:
                s.unsubscribe_all()

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        # Alpaca doesn't have a search API, use get_assets with filter
        req = GetAssetsRequest(
            asset_class=AlpacaAssetClass.CRYPTO if asset_class == AssetClass.CRYPTO else AlpacaAssetClass.US_EQUITY
        )
        assets = self._trading_client.get_all_assets(req)

        results = []
        query_lower = query.lower()
        for a in assets:
            if query_lower in a.symbol.lower() or query_lower in a.name.lower():
                results.append(self._alpaca_to_symbol(a.symbol, a.asset_class))
        return results[:50]

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        alpaca_symbol = self._symbol_to_alpaca(symbol)
        try:
            asset = self._trading_client.get_asset(alpaca_symbol)
            # Enhance symbol with asset info
            symbol.platform_symbol["alpaca"] = alpaca_symbol
            return symbol
        except APIError:
            return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        clock = self._trading_client.get_clock()
        return clock.is_open

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        clock = self._trading_client.get_clock()
        return {
            "is_open": clock.is_open,
            "next_open": clock.next_open,
            "next_close": clock.next_close,
            "timezone": "America/New_York"
        }