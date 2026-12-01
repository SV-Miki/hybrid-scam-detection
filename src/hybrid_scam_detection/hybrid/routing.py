"""Правила маршрутизации и проверка их воздействия на метки."""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from hybrid_scam_detection.ml.metrics import DECISION_THRESHOLD

Family = Literal["symmetric", "non_scam_only", "scam_only"]
FAMILIES: tuple[Family, ...] = ("symmetric", "non_scam_only", "scam_only")
BUDGETS = (0.05, 0.10, 0.20)
THRESHOLDS = tuple(step / 100 for step in range(10, 91, 5))
MISSING_LABEL = -1


def _eligible(scores: NDArray[np.float64], family: Family) -> NDArray[np.bool_]:
    """Оставляет нужную сторону границы Scam."""
    if family == "non_scam_only":
        return scores < DECISION_THRESHOLD
    if family == "scam_only":
        return scores >= DECISION_THRESHOLD
    return np.ones(scores.shape, dtype=bool)


@dataclass(frozen=True)
class Route:
    """Зона и точная граница по расстоянию до порога ML."""

    family: Family
    budget: float
    distance: float

    @property
    def lower(self) -> float:
        """Нижняя граница для отчёта."""
        return DECISION_THRESHOLD - (self.distance if self.family != "scam_only" else 0)

    @property
    def upper(self) -> float:
        """Верхняя граница для отчёта."""
        return DECISION_THRESHOLD + (
            self.distance if self.family != "non_scam_only" else 0
        )

    @property
    def name(self) -> str:
        """Устойчивое имя стратегии для отчёта."""
        return f"{self.family}_{self.budget:.0%}".replace("%", "pct")

    def mask(self, scores: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Сохраняет всю группу равенства на внешней границе."""
        distance = np.abs(scores - DECISION_THRESHOLD)
        return _eligible(scores, self.family) & (distance <= self.distance)


def fit_route(scores: NDArray[np.float64], family: Family, budget: float) -> Route:
    """Воспроизводит край зоны по порядковой статистике оценок Validation."""
    count = ceil(len(scores) * budget)
    distance = np.sort(np.abs(scores[_eligible(scores, family)] - DECISION_THRESHOLD))
    if not 0 < count <= len(distance):
        raise ValueError("На выбранной стороне недостаточно оценок для бюджета.")
    return Route(family, budget, float(distance[count - 1]))


@dataclass(frozen=True)
class RoutingResult:
    """Метки и маски одного прогона по сохранённым ответам."""

    labels: NDArray[np.int_]
    zone: NDArray[np.bool_]
    potential_calls: NDArray[np.bool_]
    used: NDArray[np.bool_]

    def counts(self, ml: NDArray[np.int_]) -> dict[str, int | float | None]:
        """Сводит объём зоны, доступность и изменения решений."""
        calls = int(self.potential_calls.sum())
        routed = int(self.zone.sum())
        used = int(self.used.sum())
        total = self.zone.size
        return {
            "routed": routed,
            "routed_fraction": routed / total if total else None,
            "context_skips": routed - calls,
            "potential_calls": calls,
            "potential_call_fraction": calls / total if total else None,
            "available_successes": used,
            "success_over_potential_calls": used / calls if calls else None,
            "fallback": routed - used,
            "fallback_after_guard": calls - used,
            "changed_labels": int(np.count_nonzero(self.labels != ml)),
        }


def replay_route(
    route: Route,
    scores: NDArray[np.float64],
    llm: NDArray[np.int_],
    blocked: NDArray[np.bool_],
) -> RoutingResult:
    """Подставляет сохранённую метку LLM только для допустимых вызовов."""
    zone = route.mask(scores)
    calls = zone & ~blocked
    used = calls & (llm != MISSING_LABEL)
    ml = (scores >= DECISION_THRESHOLD).astype(int)
    return RoutingResult(np.where(used, llm, ml), zone, calls, used)


def error_changes(
    targets: NDArray[np.int_], baseline: NDArray[np.int_], labels: NDArray[np.int_]
) -> dict[str, int]:
    """Сравнивает решения на одних и тех же объектах по типу ошибки."""
    before = baseline != targets
    after = labels != targets
    fixed = before & ~after
    new = ~before & after
    return {
        "fixed": int(fixed.sum()),
        "fixed_fp": int((fixed & (targets == 0)).sum()),
        "fixed_fn": int((fixed & (targets == 1)).sum()),
        "new": int(new.sum()),
        "new_fp": int((new & (targets == 0)).sum()),
        "new_fn": int((new & (targets == 1)).sum()),
        "error_change": int(new.sum() - fixed.sum()),
    }
