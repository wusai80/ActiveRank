"""Preflight guards plus conservative accounting, including failed requests."""
from dataclasses import dataclass, field
import math


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Ledger:
    limit_usd: float
    events: list[dict] = field(default_factory=list)
    spent_usd_upper: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.limit_usd) or self.limit_usd <= 0:
            raise ValueError("budget must be finite and positive")

    def check(self, upper_usd: float, reserve_usd: float = 0.0):
        if any(not math.isfinite(x) or x < 0 for x in (upper_usd, reserve_usd)):
            raise ValueError("invalid cost bound")
        if self.spent_usd_upper + upper_usd + reserve_usd > self.limit_usd + 1e-12:
            raise BudgetExceeded("operation would consume reserved answer budget or exceed total budget")

    def record(self, event: dict):
        cost = event.get("cost_usd_upper", 0.0)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid cost")
        self.spent_usd_upper += cost
        self.events.append(event)
