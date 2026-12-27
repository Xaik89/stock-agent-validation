from __future__ import annotations

import math

from pydantic import BaseModel, Field


class CostModel(BaseModel):
    transaction_bps: float = Field(default=1.0, ge=0)
    slippage_bps: float = Field(default=1.0, ge=0)
    # Square-root market-impact coefficient. impact_rate = impact_coef * sqrt(participation),
    # where participation = traded notional / average daily dollar volume. impact_coef is the
    # added cost rate a trade pays when it equals one full day's volume (participation = 1).
    # 0.0 disables impact, leaving the flat linear model unchanged.
    impact_coef: float = Field(default=0.0, ge=0)

    @property
    def total_bps(self) -> float:
        return self.transaction_bps + self.slippage_bps

    @property
    def total_rate(self) -> float:
        return self.total_bps / 10_000.0

    def impact_rate(self, participation: float) -> float:
        if self.impact_coef <= 0.0 or participation <= 0.0:
            return 0.0
        return self.impact_coef * math.sqrt(participation)

    def cost_for_notional(self, notional: float, participation: float = 0.0) -> float:
        return abs(notional) * (self.total_rate + self.impact_rate(participation))
