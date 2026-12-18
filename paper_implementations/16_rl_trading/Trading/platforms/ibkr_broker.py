"""
Interactive Brokers (IBKR) broker implementation.
Supports: Stocks, Options, Futures, Forex, Bonds, CFDs
Modes: Paper trading (port 7497), Live trading (port 7496/4001)
Requires: IB Gateway or TWS running
"""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional, List, Dict, Any
import asyncio

from ib_insync import (
    IB, Stock, Option, Future, Forex, CFD, Bond,
    MarketOrder, LimitOrder, StopOrder, StopLimitOrder,
    Order as IBOrder, Trade as IBTrade, Position as IBPosition,
    AccountValue, Contract, BarData, Ticker,
    util
)

from ..base.broker import (
    BrokerBase, BrokerConfig, BrokerError, OrderError, ConnectionError,
    AuthenticationError, RateLimitError, OrderCallback, TradeCallback,
    QuoteCallback, BarCallback, AccountCallback
)
from ..base.models import (
    Order, Position, Account, Symbol, Bar, Quote, Trade,
    OrderSide, OrderType, OrderStatus, TimeInForce, AssetClass
)


class IBKRBroker(BrokerBase):
    """Interactive Brokers broker using ib_insync."""

    # Contract type mapping
    CONTRACT_MAP = {
        AssetClass.EQUITY: Stock,
        AssetClass.OPTIONS: Option,
        AssetClass.FUTURES: Future,
        AssetClass.FOREX: Forex,
        AssetClass.CRYPTO: lambda s, e: Contract(symbol=s, secType="CRYPTO", exchange=e, currency="USD"),
    }

    SIDE_MAP = {
        OrderSide.BUY: "BUY",
        OrderSide.SELL: "SELL",
    }
    SIDE_MAP_REV = {v: k for k, v in SIDE_MAP.items()}

    TYPE_MAP = {
        OrderType.MARKET: MarketOrder,
        OrderType.LIMIT: LimitOrder,
        OrderType.STOP: StopOrder,
        OrderType.STOP_LIMIT: StopLimitOrder,
    }

    TIF_MAP = {
        TimeInForce.DAY: "DAY",
        TimeInForce.GTC: "GTC",
        TimeInForce.IOC: "IOC",
        TimeInForce.FOK: "FOK",
        TimeInForce.GTD: "GTD",
    }
    TIF_MAP_REV = {v: k for k, v in TIF_MAP.items()}

    STATUS_MAP = {
        "PendingSubmit": OrderStatus.PENDING,
        "PendingCancel": OrderStatus.SUBMITTED,
        "PreSubmitted": OrderStatus.SUBMITTED,
        "Submitted": OrderStatus.SUBMITTED,
        "ApiPending": OrderStatus.SUBMITTED,
        "Inactive": OrderStatus.PENDING,
        "Filled": OrderStatus.FILLED,
        "Cancelled": OrderStatus.CANCELLED,
        "ApiCancelled": OrderStatus.CANCELLED,
    }

    def __init__(self, config: BrokerConfig):
        super().__init__(config)
        self._ib: Optional[IB] = None
        self._host = config.extra.get("host", "127.0.0.1")
        self._port = config.extra.get("port", 7497 if config.paper_trading else 7496)
        self._client_id = config.extra.get("client_id", 1)
        self._readonly = config.extra.get("readonly", False)
        self._account_code = config.extra.get("account", "")

        # Event handlers
        self._order_filled_handles = []
        self._pending_tickers: Dict[int, asyncio.Future] = {}

    # ==================== Connection ====================

    async def connect(self) -> None:
        """Connect to IB Gateway/TWS."""
        self._ib = IB()

        # Set up event handlers
        self._ib.orderStatusEvent += self._on_order_status
        self._ib.execDetailsEvent += self._on_execution
        self._ib.positionEvent += self._on_position
        self._ib.accountValueEvent += self._on_account_value

        try:
            await self._ib.connectAsync(
                host=self._host,
                port=self._port,
                clientId=self._client_id,
                readonly=self._readonly
            )

            # Get managed accounts
            accounts = self._ib.managedAccounts()
            if accounts:
                self._account_code = accounts[0]

            self._connected = True

            # Request market data type (1=live, 2=frozen, 3=delayed, 4=delayed-frozen)
            self._ib.reqMarketDataType(1 if not self.config.paper_trading else 3)

        except Exception as e:
            raise ConnectionError(f"IBKR connection failed: {e}")

    async def disconnect(self) -> None:
        await self.unsubscribe_all()

        if self._ib and self._ib.isConnected():
            self._ib.disconnect()
        self._ib = None
        self._connected = False

    async def health_check(self) -> bool:
        return self._ib and self._ib.isConnected()

    # ==================== Event Handlers ====================

    def _on_order_status(self, trade: IBTrade):
        """Handle order status updates."""
        asyncio.create_task(self._emit_order_update(self._convert_trade_to_order(trade)))

    def _on_execution(self, trade: IBTrade, fill):
        """Handle execution/fill events."""
        execution = fill.execution
        symbol = self._contract_to_symbol(trade.contract)
        trade_obj = Trade(
            id=str(execution.execId),
            order_id=str(trade.order.orderId),
            symbol=symbol,
            side=OrderSide.BUY if execution.side == "BOT" else OrderSide.SELL,
            quantity=Decimal(str(execution.shares)),
            price=Decimal(str(execution.price)),
            timestamp=execution.time,
            commission=Decimal(str(execution.commission)) if execution.commission else Decimal("0"),
            platform_trade_id=str(execution.execId),
            platform_raw={"execution": execution.__dict__, "trade": trade.__dict__}
        )
        asyncio.create_task(self._emit_trade(trade_obj))

    def _on_position(self, position: IBPosition):
        """Handle position updates."""
        # Could emit position update event
        pass

    def _on_account_value(self, value: AccountValue):
        """Handle account value updates."""
        # Could emit account update event
        pass

    # ==================== Helpers ====================

    def _symbol_to_contract(self, symbol: Symbol) -> Contract:
        """Convert unified symbol to IB contract."""
        contract_class = self.CONTRACT_MAP.get(symbol.asset_class, Stock)

        if symbol.asset_class == AssetClass.EQUITY:
            return Stock(symbol.symbol, exchange=symbol.exchange or "SMART", currency="USD")
        elif symbol.asset_class == AssetClass.FUTURES:
            return Future(
                symbol=symbol.symbol,
                lastTradeDateOrContractMonth=symbol.contract_expiry.strftime("%Y%m") if symbol.contract_expiry else "",
                exchange=symbol.exchange or "CME",
                currency="USD"
            )
        elif symbol.asset_class == AssetClass.OPTIONS:
            return Option(
                symbol=symbol.symbol,
                lastTradeDateOrContractMonth=symbol.contract_expiry.strftime("%Y%m") if symbol.contract_expiry else "",
                strike=float(symbol.strike_price) if symbol.strike_price else 0,
                right=symbol.option_type.upper()[0] if symbol.option_type else "C",
                exchange=symbol.exchange or "SMART",
                currency="USD"
            )
        elif symbol.asset_class == AssetClass.FOREX:
            return Forex(pair=symbol.symbol.replace("/", ""))
        elif symbol.asset_class == AssetClass.CRYPTO:
            return Contract(
                symbol=symbol.base_currency or symbol.symbol,
                secType="CRYPTO",
                exchange=symbol.exchange or "PAXOS",
                currency=symbol.quote_currency or "USD"
            )
        return Stock(symbol.symbol, exchange="SMART", currency="USD")

    def _contract_to_symbol(self, contract: Contract) -> Symbol:
        """Convert IB contract to unified Symbol."""
        if contract.secType == "STK":
            return Symbol.from_stock(contract.symbol, contract.exchange)
        elif contract.secType == "FUT":
            return Symbol.from_future(contract.symbol, contract.lastTradeDateOrContractMonth, contract.exchange)
        elif contract.secType == "OPT":
            return Symbol(
                symbol=contract.symbol,
                asset_class=AssetClass.OPTIONS,
                exchange=contract.exchange,
                contract_expiry=datetime.strptime(contract.lastTradeDateOrContractMonth, "%Y%m") if contract.lastTradeDateOrContractMonth else None,
                strike_price=Decimal(str(contract.strike)),
                option_type="call" if contract.right == "C" else "put"
            )
        elif contract.secType == "CASH":
            return Symbol.from_crypto(contract.symbol[:3], contract.symbol[3:], contract.exchange)
        elif contract.secType == "CRYPTO":
            return Symbol.from_crypto(contract.symbol, contract.currency, contract.exchange)
        return Symbol(symbol=contract.symbol, asset_class=AssetClass.EQUITY, exchange=contract.exchange)

    def _convert_trade_to_order(self, trade: IBTrade) -> Order:
        """Convert IB trade to unified Order."""
        contract = trade.contract
        order = trade.order
        status = trade.orderStatus

        symbol = self._contract_to_symbol(contract)

        return Order(
            id=str(order.orderId),
            client_order_id=getattr(order, 'clientId', None),
            symbol=symbol,
            side=OrderSide.BUY if order.action == "BUY" else OrderSide.SELL,
            order_type=self._ib_order_type_to_enum(order),
            quantity=Decimal(str(order.totalQuantity)),
            limit_price=Decimal(str(order.lmtPrice)) if order.lmtPrice else None,
            stop_price=Decimal(str(order.auxPrice)) if order.auxPrice else None,
            time_in_force=self.TIF_MAP_REV.get(order.tif, TimeInForce.DAY),
            status=self.STATUS_MAP.get(status.status, OrderStatus.PENDING),
            filled_quantity=Decimal(str(status.filled)),
            avg_fill_price=Decimal(str(status.avgFillPrice)) if status.avgFillPrice else None,
            platform_order_id=str(order.orderId),
            platform_raw={"order": order.__dict__, "status": status.__dict__}
        )

    def _ib_order_type_to_enum(self, order: IBOrder) -> OrderType:
        """Convert IB order type to unified enum."""
        if isinstance(order, MarketOrder):
            return OrderType.MARKET
        elif isinstance(order, LimitOrder):
            return OrderType.LIMIT
        elif isinstance(order, StopOrder):
            return OrderType.STOP
        elif isinstance(order, StopLimitOrder):
            return OrderType.STOP_LIMIT
        return OrderType.MARKET

    def _convert_position(self, pos: IBPosition) -> Position:
        """Convert IB position to unified Position."""
        symbol = self._contract_to_symbol(pos.contract)
        qty = Decimal(str(pos.position))

        return Position(
            symbol=symbol,
            quantity=qty,
            avg_entry_price=Decimal(str(pos.avgCost)) if pos.avgCost else None,
            market_value=Decimal(str(pos.marketValue)) if pos.marketValue else None,
            unrealized_pnl=Decimal(str(pos.unrealizedPNL)) if pos.unrealizedPNL else None,
            realized_pnl=Decimal("0"),
            current_price=Decimal(str(pos.marketPrice)) if pos.marketPrice else None,
            platform_position_id=f"{pos.account}_{pos.contract.conId}",
            platform_raw=pos.__dict__,
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_account(self) -> Account:
        """Get account summary."""
        if not self._account_code:
            accounts = self._ib.managedAccounts()
            if accounts:
                self._account_code = accounts[0]

        values = self._ib.accountValues(self._account_code)
        value_dict = {v.tag: Decimal(str(v.value)) for v in values}

        return Account(
            id=self._account_code or "ibkr_account",
            equity=value_dict.get("NetLiquidation", Decimal("0")),
            cash=value_dict.get("TotalCashValue", Decimal("0")),
            buying_power=value_dict.get("BuyingPower", Decimal("0")),
            portfolio_value=value_dict.get("NetLiquidation", Decimal("0")),
            day_trade_count=int(value_dict.get("DayTradesRemaining", 0)),
            pattern_day_trader=value_dict.get("PatternDayTrader", 0) == 1,
            currency="USD",
            platform_account_id=self._account_code,
            platform_raw={v.tag: v.value for v in values},
            updated_at=datetime.now(timezone.utc)
        )

    def _convert_bar(self, bar: BarData, symbol: Symbol) -> Bar:
        """Convert IB bar to unified Bar."""
        return Bar(
            symbol=symbol,
            timestamp=bar.time,
            open=Decimal(str(bar.open_)),
            high=Decimal(str(bar.high)),
            low=Decimal(str(bar.low)),
            close=Decimal(str(bar.close)),
            volume=Decimal(str(bar.volume)),
            vwap=Decimal(str(bar.wap)) if bar.wap else None,
            trade_count=bar.barCount,
            platform_raw=bar.__dict__
        )

    def _convert_ticker(self, ticker: Ticker, symbol: Symbol) -> Quote:
        """Convert IB ticker to unified Quote."""
        return Quote(
            symbol=symbol,
            timestamp=ticker.time or datetime.now(timezone.utc),
            bid_price=Decimal(str(ticker.bid)) if ticker.bid else Decimal("0"),
            bid_size=Decimal(str(ticker.bidSize)) if ticker.bidSize else Decimal("0"),
            ask_price=Decimal(str(ticker.ask)) if ticker.ask else Decimal("0"),
            ask_size=Decimal(str(ticker.askSize)) if ticker.askSize else Decimal("0"),
            platform_raw={"bid": ticker.bid, "ask": ticker.ask, "last": ticker.last}
        )

    # ==================== Account & Portfolio ====================

    async def get_account(self) -> Account:
        # Request account summary
        self._ib.reqAccountSummary(self._account_code, "All")
        await asyncio.sleep(0.5)  # Wait for async events
        return self._convert_account()

    async def get_positions(self) -> List[Position]:
        positions = self._ib.positions()
        return [self._convert_position(p) for p in positions]

    async def get_position(self, symbol: Symbol) -> Optional[Position]:
        positions = await self.get_positions()
        for p in positions:
            if p.symbol.symbol == symbol.symbol:
                return p
        return None

    # ==================== Order Management ====================

    async def place_order(self, order: Order) -> Order:
        contract = self._symbol_to_contract(order.symbol)

        # Create IB order
        if order.order_type == OrderType.MARKET:
            ib_order = MarketOrder(
                action=self.SIDE_MAP[order.side],
                totalQuantity=float(order.quantity),
                tif=self.TIF_MAP.get(order.time_in_force, "DAY")
            )
        elif order.order_type == OrderType.LIMIT:
            ib_order = LimitOrder(
                action=self.SIDE_MAP[order.side],
                totalQuantity=float(order.quantity),
                lmtPrice=float(order.limit_price),
                tif=self.TIF_MAP.get(order.time_in_force, "DAY")
            )
        elif order.order_type == OrderType.STOP:
            ib_order = StopOrder(
                action=self.SIDE_MAP[order.side],
                totalQuantity=float(order.quantity),
                stopPrice=float(order.stop_price),
                tif=self.TIF_MAP.get(order.time_in_force, "DAY")
            )
        elif order.order_type == OrderType.STOP_LIMIT:
            ib_order = StopLimitOrder(
                action=self.SIDE_MAP[order.side],
                totalQuantity=float(order.quantity),
                lmtPrice=float(order.limit_price),
                stopPrice=float(order.stop_price),
                tif=self.TIF_MAP.get(order.time_in_force, "DAY")
            )
        else:
            raise OrderError(f"Unsupported order type: {order.order_type}")

        # Set client order ID
        if order.client_order_id:
            ib_order.clientId = hash(order.client_order_id) % 2147483647

        # Place order
        trade = self._ib.placeOrder(contract, ib_order)

        # Wait for order to be acknowledged
        await asyncio.sleep(0.1)

        return self._convert_trade_to_order(trade)

    async def cancel_order(self, order_id: str) -> bool:
        # Find trade by order ID
        trades = self._ib.trades()
        for trade in trades:
            if str(trade.order.orderId) == order_id:
                self._ib.cancelOrder(trade.order)
                return True
        return False

    async def cancel_all_orders(self, symbol: Optional[Symbol] = None) -> int:
        count = 0
        trades = self._ib.trades()
        for trade in trades:
            if trade.isActive():
                if symbol is None or trade.contract.symbol == symbol.symbol:
                    self._ib.cancelOrder(trade.order)
                    count += 1
        return count

    async def get_order(self, order_id: str) -> Optional[Order]:
        trades = self._ib.trades()
        for trade in trades:
            if str(trade.order.orderId) == order_id:
                return self._convert_trade_to_order(trade)
        return None

    async def get_orders(
        self,
        status: Optional[OrderStatus] = None,
        symbol: Optional[Symbol] = None,
        limit: int = 100
    ) -> List[Order]:
        trades = self._ib.trades()
        orders = []
        for trade in trades:
            if symbol and trade.contract.symbol != symbol.symbol:
                continue
            order = self._convert_trade_to_order(trade)
            if status and order.status != status:
                continue
            orders.append(order)
        return orders[:limit]

    async def replace_order(self, order_id: str, new_order: Order) -> Order:
        # IB doesn't support modify directly, cancel and replace
        await self.cancel_order(order_id)
        return await self.place_order(new_order)

    # ==================== Market Data ====================

    async def get_latest_quote(self, symbol: Symbol) -> Quote:
        contract = self._symbol_to_contract(symbol)
        ticker = self._ib.reqMktData(contract, "", False, False)
        await asyncio.sleep(0.5)  # Wait for data
        self._ib.cancelMktData(contract)
        return self._convert_ticker(ticker, symbol)

    async def get_latest_bar(self, symbol: Symbol, timeframe: str = "1 min") -> Bar:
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
        contract = self._symbol_to_contract(symbol)

        # Convert timeframe to IB format
        tf_map = {
            "1 min": "1 min", "5 mins": "5 mins", "15 mins": "15 mins",
            "30 mins": "30 mins", "1 hour": "1 hour", "1 day": "1 day",
        }
        ib_timeframe = tf_map.get(timeframe, "1 min")

        end_time = end or datetime.now(timezone.utc)
        duration = int((end_time - start).total_seconds() / 60)
        duration_str = f"{duration} S" if duration < 3600 else f"{duration // 60} H"

        bars = self._ib.reqHistoricalData(
            contract,
            endDateTime=end_time,
            durationStr=duration_str,
            barSizeSetting=ib_timeframe,
            whatToShow="TRADES",
            useRTH=True,
            formatDate=1
        )

        return [self._convert_bar(b, symbol) for b in bars]

    async def get_quotes(
        self,
        symbol: Symbol,
        start: datetime,
        end: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[Quote]:
        # IB doesn't provide historical quotes easily
        return []

    # ==================== Streaming ====================

    async def subscribe_quotes(self, symbols: List[Symbol], callback: QuoteCallback) -> None:
        for symbol in symbols:
            contract = self._symbol_to_contract(symbol)
            ticker = self._ib.reqMktData(contract, "", False, False)

            async def emit_updates(t=ticker, s=symbol):
                while self._connected:
                    await asyncio.sleep(1)
                    if t.bid and t.ask:
                        await callback(self._convert_ticker(t, s))

            asyncio.create_task(emit_updates())

    async def subscribe_bars(self, symbols: List[Symbol], timeframe: str, callback: BarCallback) -> None:
        tf_map = {
            "1 min": "1 min", "5 mins": "5 mins", "15 mins": "15 mins",
            "30 mins": "30 mins", "1 hour": "1 hour", "1 day": "1 day",
        }
        ib_timeframe = tf_map.get(timeframe, "1 min")

        for symbol in symbols:
            contract = self._symbol_to_contract(symbol)

            # Real-time bars (5-second bars only in IB)
            if ib_timeframe == "5 secs" or timeframe == "5s":
                bars = self._ib.reqRealTimeBars(contract, 5, "TRADES", False)

                async def emit_bars(b=bars, s=symbol):
                    async for bar in b:
                        if not self._connected:
                            break
                        await callback(self._convert_bar(bar, s))

                asyncio.create_task(emit_bars())

    async def subscribe_trades(self, symbols: List[Symbol], callback: TradeCallback) -> None:
        # Trade executions come via execDetailsEvent
        pass

    async def unsubscribe_quotes(self, symbols: List[Symbol]) -> None:
        for symbol in symbols:
            contract = self._symbol_to_contract(symbol)
            self._ib.cancelMktData(contract)

    async def unsubscribe_bars(self, symbols: List[Symbol]) -> None:
        for symbol in symbols:
            contract = self._symbol_to_contract(symbol)
            self._ib.cancelRealTimeBars(contract)

    async def unsubscribe_all(self) -> None:
        self._ib.cancelAllMktData()
        self._ib.cancelAllRealTimeBars()

    # ==================== Symbol Management ====================

    async def search_symbols(self, query: str, asset_class: Optional[AssetClass] = None) -> List[Symbol]:
        # IB doesn't have a symbol search API
        # Would need to use contract details or external source
        return []

    async def get_symbol_info(self, symbol: Symbol) -> Symbol:
        contract = self._symbol_to_contract(symbol)
        details = self._ib.reqContractDetails(contract)
        if details:
            d = details[0]
            symbol.platform_symbol["ibkr"] = d.contract.conId
            # Add more info from contract details
        return symbol

    async def is_market_open(self, symbol: Optional[Symbol] = None) -> bool:
        # Check trading hours for specific contract or general market
        if symbol:
            contract = self._symbol_to_contract(symbol)
            details = self._ib.reqContractDetails(contract)
            if details:
                # Parse trading hours
                return True
        return True  # Simplified

    async def get_trading_hours(self, symbol: Symbol) -> Dict[str, Any]:
        contract = self._symbol_to_contract(symbol)
        details = self._ib.reqContractDetails(contract)
        if details:
            return {
                "trading_hours": details[0].tradingHours,
                "liquid_hours": details[0].liquidHours,
                "timezone": details[0].timeZoneId
            }
        return {}