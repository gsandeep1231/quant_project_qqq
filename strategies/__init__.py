"""Strategy discovery, registry, and management."""

import importlib
import inspect
import logging
import pkgutil
from pathlib import Path
from typing import Type

from strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class StrategyRegistry:
    """Central registry for all available strategies."""

    def __init__(self):
        self._registry: dict[str, Type[BaseStrategy]] = {}

    def register(self, cls: Type[BaseStrategy]) -> None:
        if not issubclass(cls, BaseStrategy) or cls is BaseStrategy:
            raise TypeError(f"{cls} must be a BaseStrategy subclass")
        self._registry[cls.name] = cls
        logger.debug(f"Registered strategy: {cls.name}")

    def get(self, name: str) -> Type[BaseStrategy]:
        if name not in self._registry:
            raise KeyError(f"Strategy '{name}' not found. Available: {self.list_names()}")
        return self._registry[name]

    def list_names(self) -> list[str]:
        return sorted(self._registry.keys())

    def list_all(self) -> dict[str, Type[BaseStrategy]]:
        return dict(self._registry)

    def info(self) -> list[dict]:
        result = []
        for name in self.list_names():
            cls = self._registry[name]
            result.append({
                "name": cls.name,
                "description": cls.description,
                "params": cls.param_schema(),
            })
        return result

    def __len__(self) -> int:
        return len(self._registry)

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __iter__(self):
        return iter(self._registry.items())


# ── Module-level singleton ────────────────────────────────────────────────

_registry = StrategyRegistry()


def _auto_discover() -> None:
    """Scan strategies/ package for all BaseStrategy subclasses."""
    package_dir = Path(__file__).parent
    for _, module_name, _ in pkgutil.iter_modules([str(package_dir)]):
        if module_name == "base":
            continue
        try:
            module = importlib.import_module(f"strategies.{module_name}")
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, BaseStrategy) and obj is not BaseStrategy:
                    if obj.name not in _registry:
                        _registry.register(obj)
        except Exception as e:
            logger.warning(f"Failed to import strategies.{module_name}: {e}")


def get_registry() -> StrategyRegistry:
    """Return the global strategy registry, auto-discovering on first call."""
    if len(_registry) == 0:
        _auto_discover()
    return _registry


def discover_strategies() -> dict[str, Type[BaseStrategy]]:
    """Auto-discover and return all strategies. Backward-compatible."""
    reg = get_registry()
    logger.info(f"Discovered {len(reg)} strategies: {reg.list_names()}")
    return reg.list_all()
