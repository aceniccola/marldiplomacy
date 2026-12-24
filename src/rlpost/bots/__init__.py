"""Benchmark bots package."""

from rlpost.bots.bots import (
    BOT_REGISTRY,
    BaseBot,
    HeuristicSupportBot,
    IndependentGreedyBot,
    JointOnePlySearchBot,
    RandomLegalBot,
    evaluate_board,
    make_bot,
)

__all__ = [
    "BOT_REGISTRY",
    "BaseBot",
    "HeuristicSupportBot",
    "IndependentGreedyBot",
    "JointOnePlySearchBot",
    "RandomLegalBot",
    "evaluate_board",
    "make_bot",
]
