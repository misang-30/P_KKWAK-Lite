"""Shared route result; no training dependencies."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PlanResult:
    success: bool
    score: float
    path: list[tuple[int, int]]
    actions: list[int]
    event: str
