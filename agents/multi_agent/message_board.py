"""
Shared Message Board for multi-agent discussion.

Provides a blackboard-style communication mechanism where agents
post their results and review each other's outputs during discussion rounds.
"""

from typing import List, Dict, Optional


class MessageBoard:
    """
    Shared message board for multi-agent discussion.

    Agents post their analysis results and review comments here.
    Messages are organized by discussion rounds for structured collaboration.

    Attributes:
        messages: List of all messages in chronological order
        max_rounds: Maximum discussion rounds allowed

    Example:
        >>> board = MessageBoard()
        >>> board.post("domain_analyst", "CV in mining has 3 scenarios...", round_num=0)
        >>> board.post("mining_app_searcher", "Found 5 papers from 煤炭学报...", round_num=0)
        >>> context = board.get_discussion_prompt("mining_app_searcher", since_round=0)
    """

    def __init__(self, max_rounds: int = 2):
        self.messages: List[Dict] = []
        self.max_rounds = max_rounds

    def post(self, agent_name: str, content: str, round_num: int) -> None:
        """Post a message from an agent to the board."""
        self.messages.append({
            "role": agent_name,
            "content": content,
            "round": round_num,
        })

    def get_discussion_prompt(
        self,
        for_agent: str,
        since_round: int = 0,
        include_all: bool = True,
    ) -> str:
        """
        Build a prompt string from the discussion board for a specific agent.

        Args:
            for_agent: The name of the agent that will receive this context
            since_round: Only include messages from this round onward
            include_all: Whether to include messages from all agents (True)
                         or only from other agents (False)

        Returns:
            Formatted discussion history string
        """
        relevant = [
            m for m in self.messages
            if m["round"] >= since_round
            and (include_all or m["role"] != for_agent)
        ]

        if not relevant:
            return "（暂无其他专家的分析结果）"

        lines = [f"以下是各位专家的分析结果和讨论内容：\n"]
        current_round = -1
        for msg in relevant:
            if msg["round"] != current_round:
                if msg["round"] == 0:
                    lines.append(f"--- 初始分析（第0轮）---")
                else:
                    lines.append(f"--- 讨论第{msg['round']}轮 ---")
                current_round = msg["round"]

            agent_label = self._agent_label(msg["role"])
            lines.append(f"\n【{agent_label}】：\n{msg['content']}\n")

        return "\n".join(lines)

    def get_full_context(self) -> str:
        """Get the complete discussion context for the synthesizer."""
        return self.get_discussion_prompt(for_agent="synthesizer", since_round=0, include_all=True)

    def get_agent_messages(self, agent_name: str) -> List[Dict]:
        """Get all messages from a specific agent."""
        return [m for m in self.messages if m["role"] == agent_name]

    def get_round_messages(self, round_num: int) -> List[Dict]:
        """Get all messages from a specific round."""
        return [m for m in self.messages if m["round"] == round_num]

    def latest_round(self) -> int:
        """Get the latest round number."""
        if not self.messages:
            return -1
        return max(m["round"] for m in self.messages)

    def clear(self) -> None:
        """Clear all messages."""
        self.messages = []

    @staticmethod
    def _agent_label(role: str) -> str:
        """Map agent role names to human-readable Chinese labels."""
        labels = {
            "domain_analyst": "场景分析专家",
            "mining_app_searcher": "矿井应用研究专家",
            "frontier_tech_searcher": "行业前沿技术专家",
            "synthesizer": "综合报告专家",
            "coordinator": "主控协调员",
        }
        return labels.get(role, role)
