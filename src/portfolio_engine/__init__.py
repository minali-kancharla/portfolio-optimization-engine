"""Portfolio optimization and risk analysis."""

from importlib.metadata import version

from portfolio_engine.config import Config

__version__ = version("portfolio-engine")
__all__ = ["Config", "__version__"]