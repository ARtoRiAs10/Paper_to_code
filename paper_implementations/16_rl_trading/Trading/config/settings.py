"""
Configuration management for trading platforms.
Supports: Environment variables, YAML config files, programmatic config.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path
import os
import yaml
from dotenv import load_dotenv

from ..base.broker import BrokerConfig
from ..base.models import AssetClass


@dataclass
class PlatformConfig:
    """Configuration for a single trading platform."""
    name: str
    enabled: bool = True
    paper_trading: bool = True
    api_key: str = ""
    api_secret: str = ""
    base_url: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_broker_config(self) -> BrokerConfig:
        return BrokerConfig(
            api_key=self.api_key,
            api_secret=self.api_secret,
            base_url=self.base_url,
            paper_trading=self.paper_trading,
            sandbox=self.paper_trading,
            extra=self.extra
        )


@dataclass
class RiskConfig:
    """Risk management configuration."""
    max_position_size_pct: float = 0.20
    max_daily_loss_pct: float = 0.05
    max_leverage: float = 2.0
    max_open_orders: int = 100
    max_orders_per_second: int = 10
    forbidden_symbols: List[str] = field(default_factory=list)
    allowed_asset_classes: List[AssetClass] = field(default_factory=lambda: list(AssetClass))


@dataclass
class TradingConfig:
    """Main trading configuration."""
    # Platform configurations
    platforms: Dict[str, PlatformConfig] = field(default_factory=dict)

    # Default platform for orders
    default_platform: str = "paper"

    # Risk management
    risk: RiskConfig = field(default_factory=RiskConfig)

    # Paper trading simulator settings
    paper_trading: Dict[str, Any] = field(default_factory=dict)

    # Data feed settings
    data_feed: Dict[str, Any] = field(default_factory=dict)

    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def from_env(cls, prefix: str = "TRADING_") -> "TradingConfig":
        """Load configuration from environment variables."""
        load_dotenv()

        config = cls()

        # Platform configs from env
        platform_names = os.getenv(f"{prefix}PLATFORMS", "paper,alpaca,binance,ibkr,coinbase,kraken").split(",")

        for name in platform_names:
            name = name.strip().lower()
            if not name:
                continue

            platform = PlatformConfig(
                name=name,
                enabled=os.getenv(f"{prefix}{name.upper()}_ENABLED", "true").lower() == "true",
                paper_trading=os.getenv(f"{prefix}{name.upper()}_PAPER", "true").lower() == "true",
                api_key=os.getenv(f"{prefix}{name.upper()}_API_KEY", ""),
                api_secret=os.getenv(f"{prefix}{name.upper()}_API_SECRET", ""),
                base_url=os.getenv(f"{prefix}{name.upper()}_BASE_URL", ""),
                extra={
                    "account_id": os.getenv(f"{prefix}{name.upper()}_ACCOUNT_ID", ""),
                    "passphrase": os.getenv(f"{prefix}{name.upper()}_PASSPHRASE", ""),
                    "host": os.getenv(f"{prefix}{name.upper()}_HOST", "127.0.0.1"),
                    "port": int(os.getenv(f"{prefix}{name.upper()}_PORT", "7497")),
                    "client_id": int(os.getenv(f"{prefix}{name.upper()}_CLIENT_ID", "1")),
                    "default_market": os.getenv(f"{prefix}{name.upper()}_MARKET", "spot"),
                }
            )
            config.platforms[name] = platform

        # Default platform
        config.default_platform = os.getenv(f"{prefix}DEFAULT_PLATFORM", "paper")

        # Risk config
        config.risk = RiskConfig(
            max_position_size_pct=float(os.getenv(f"{prefix}RISK_MAX_POSITION_PCT", "0.20")),
            max_daily_loss_pct=float(os.getenv(f"{prefix}RISK_MAX_DAILY_LOSS_PCT", "0.05")),
            max_leverage=float(os.getenv(f"{prefix}RISK_MAX_LEVERAGE", "2.0")),
            max_open_orders=int(os.getenv(f"{prefix}RISK_MAX_OPEN_ORDERS", "100")),
        )

        # Paper trading config
        config.paper_trading = {
            "starting_cash": float(os.getenv(f"{prefix}PAPER_STARTING_CASH", "100000")),
            "commission_per_share": float(os.getenv(f"{prefix}PAPER_COMMISSION_PER_SHARE", "0.005")),
            "slippage_bps": int(os.getenv(f"{prefix}PAPER_SLIPPAGE_BPS", "5")),
        }

        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TradingConfig":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)

        config = cls()

        # Platforms
        for name, pdata in data.get("platforms", {}).items():
            config.platforms[name] = PlatformConfig(name=name, **pdata)

        config.default_platform = data.get("default_platform", "paper")

        # Risk
        if "risk" in data:
            config.risk = RiskConfig(**data["risk"])

        # Paper trading
        config.paper_trading = data.get("paper_trading", {})

        # Data feed
        config.data_feed = data.get("data_feed", {})

        # Logging
        config.log_level = data.get("log_level", "INFO")
        config.log_file = data.get("log_file")

        return config

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        data = {
            "platforms": {
                name: {
                    "enabled": p.enabled,
                    "paper_trading": p.paper_trading,
                    "api_key": p.api_key,
                    "api_secret": p.api_secret,
                    "base_url": p.base_url,
                    "extra": p.extra,
                }
                for name, p in self.platforms.items()
            },
            "default_platform": self.default_platform,
            "risk": {
                "max_position_size_pct": self.risk.max_position_size_pct,
                "max_daily_loss_pct": self.risk.max_daily_loss_pct,
                "max_leverage": self.risk.max_leverage,
                "max_open_orders": self.risk.max_open_orders,
                "max_orders_per_second": self.risk.max_orders_per_second,
                "forbidden_symbols": self.risk.forbidden_symbols,
                "allowed_asset_classes": [ac.value for ac in self.risk.allowed_asset_classes],
            },
            "paper_trading": self.paper_trading,
            "data_feed": self.data_feed,
            "log_level": self.log_level,
            "log_file": self.log_file,
        }
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)

    def get_broker_config(self, platform: str = None) -> BrokerConfig:
        """Get BrokerConfig for a platform."""
        platform = platform or self.default_platform
        if platform not in self.platforms:
            raise ValueError(f"Platform '{platform}' not configured")
        return self.platforms[platform].to_broker_config()

    def validate(self) -> List[str]:
        """Validate configuration, return list of errors."""
        errors = []

        if self.default_platform not in self.platforms:
            errors.append(f"Default platform '{self.default_platform}' not in configured platforms")

        for name, platform in self.platforms.items():
            if platform.enabled:
                if not platform.api_key and name != "paper":
                    errors.append(f"Platform '{name}' missing API key")
                if not platform.api_secret and name != "paper":
                    errors.append(f"Platform '{name}' missing API secret")

        if self.risk.max_position_size_pct <= 0 or self.risk.max_position_size_pct > 1:
            errors.append("max_position_size_pct must be between 0 and 1")

        if self.risk.max_daily_loss_pct <= 0 or self.risk.max_daily_loss_pct > 1:
            errors.append("max_daily_loss_pct must be between 0 and 1")

        return errors


# Default configuration template
DEFAULT_CONFIG_YAML = """
platforms:
  paper:
    enabled: true
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra:
      starting_cash: 100000
      commission_per_share: 0.005
      slippage_bps: 5

  alpaca:
    enabled: false
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra:
      account_id: ""

  binance:
    enabled: false
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra:
      default_market: "spot"  # spot, um, cm

  ibkr:
    enabled: false
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra:
      host: "127.0.0.1"
      port: 7497
      client_id: 1
      readonly: false
      account: ""

  coinbase:
    enabled: false
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra:
      passphrase: ""

  kraken:
    enabled: false
    paper_trading: true
    api_key: ""
    api_secret: ""
    base_url: ""
    extra: {}

default_platform: "paper"

risk:
  max_position_size_pct: 0.20
  max_daily_loss_pct: 0.05
  max_leverage: 2.0
  max_open_orders: 100
  max_orders_per_second: 10
  forbidden_symbols: []
  allowed_asset_classes: ["equity", "crypto", "futures", "forex", "options"]

paper_trading:
  starting_cash: 100000
  commission_per_share: 0.005
  commission_min: 1.0
  commission_max_pct: 0.01
  base_slippage_bps: 5
  max_slippage_bps: 50
  partial_fill_probability: 0.1
  rejection_probability: 0.001

data_feed:
  primary: "alpaca"
  fallback: ["binance", "coinbase"]
  cache_ttl_seconds: 60

log_level: "INFO"
log_file: "trading.log"
"""


def create_default_config(path: str | Path = "trading_config.yaml") -> TradingConfig:
    """Create a default configuration file."""
    config = TradingConfig.from_yaml(Path(__file__).parent / "default_config.yaml" if False else None)
    # Write template
    with open(path, 'w') as f:
        f.write(DEFAULT_CONFIG_YAML)
    return TradingConfig.from_yaml(path)