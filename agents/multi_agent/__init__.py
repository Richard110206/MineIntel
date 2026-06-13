"""
Multi-agent research assistant system for MineIntel.

Provides a discussion-based multi-agent architecture where specialist agents
collaborate to produce comprehensive mining-domain research reports.
"""

from agents.multi_agent.message_board import MessageBoard
from agents.multi_agent.base_specialist import SpecialistAgent
from agents.multi_agent.orchestrator import MultiAgentOrchestrator

__all__ = [
    "MessageBoard",
    "SpecialistAgent",
    "MultiAgentOrchestrator",
]
