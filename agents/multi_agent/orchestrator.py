"""
Multi-Agent Orchestrator for MineIntel research assistant.

Coordinates specialist agents through a discussion-based workflow:
1. Parse user intent and decompose into sub-tasks
2. Dispatch sub-tasks to specialist agents in parallel
3. Facilitate discussion rounds between agents
4. Trigger synthesis of final report
"""

import os
import json
import asyncio
import nest_asyncio
from datetime import datetime
from typing import Dict, Any, Optional, Callable, List

from openai import OpenAI
from core.base import BaseAgent
from core.schema import AgentRequest, AgentResponse
from core.logger import get_logger

from agents.multi_agent.message_board import MessageBoard
from agents.multi_agent.base_specialist import SpecialistAgent
from agents.multi_agent.domain_analyst import DomainAnalyst
from agents.multi_agent.mining_app_searcher import MiningAppSearcher
from agents.multi_agent.frontier_tech_searcher import FrontierTechSearcher
from agents.multi_agent.synthesizer import Synthesizer

StatusCallback = Callable[[str, str], None]


class MultiAgentOrchestrator(BaseAgent):
    """
    Multi-agent orchestrator for mining-domain research assistance.

    Manages the full research workflow:
    - Understands user intent and decomposes research tasks
    - Dispatches work to specialist agents (domain analyst, mining app researcher, frontier tech researcher)
    - Facilitates discussion rounds where agents review each other's work
    - Triggers the synthesizer to produce the final report

    Attributes:
        domain_analyst: Specialist for mining domain scenario analysis
        mining_app_searcher: Specialist for mining application research papers
        frontier_tech_searcher: Specialist for frontier technology papers and GitHub repos
        synthesizer: Specialist for report synthesis
        max_discussion_rounds: Maximum discussion rounds (default: 2)
        model_name: LLM model for task planning
        status_callback: Optional callback for UI status updates

    Example:
        >>> orchestrator = MultiAgentOrchestrator(
        ...     name="MineIntel",
        ...     server_config_path="config/config.yaml",
        ... )
        >>> response = orchestrator.inference(
        ...     AgentRequest(prompt="计算机视觉在矿井中的应用")
        ... )
        >>> # Or with a different discipline:
        >>> response = orchestrator.inference(
        ...     AgentRequest(prompt="变频调速技术在矿井提升机中的应用",
        ...                   metadata={"discipline": "电气工程及其自动化"})
        ... )
        >>> print(response.answer)
    """

    def __init__(
        self,
        name: str = "MineIntel",
        server_config_path: str = "config/config.yaml",
        model_name: str = "deepseek-chat",
        max_tool_call: int = 20,
        max_discussion_rounds: int = 2,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        status_callback: Optional[StatusCallback] = None,
        # Accepted from cli.py but ignored — orchestrator uses per-agent prompts
        system_prompt: str = "",
    ):
        super().__init__(name=name)

        self.server_config_path = server_config_path
        self.model_name = model_name
        self.max_discussion_rounds = max_discussion_rounds
        self.status_callback = status_callback
        self.logger = get_logger(__name__, "orchestrator")

        # Setup LLM client for task planning
        resolved_base_url = base_url or os.environ.get("BASE_URL")
        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=resolved_api_key, base_url=resolved_base_url)

        # Create specialist agents
        self.domain_analyst = DomainAnalyst(
            server_config_path=server_config_path,
            model_name=model_name,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            status_callback=self._make_agent_status_callback("场景分析专家"),
        )
        self.mining_app_searcher = MiningAppSearcher(
            server_config_path=server_config_path,
            model_name=model_name,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            status_callback=self._make_agent_status_callback("矿井应用研究"),
        )
        self.frontier_tech_searcher = FrontierTechSearcher(
            server_config_path=server_config_path,
            model_name=model_name,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            status_callback=self._make_agent_status_callback("行业前沿技术"),
        )
        self.synthesizer = Synthesizer(
            server_config_path=server_config_path,
            model_name=model_name,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            status_callback=self._make_agent_status_callback("综合报告"),
        )

        self.logger.info(f"Orchestrator '{name}' initialized with {max_discussion_rounds} discussion rounds")

    def _make_agent_status_callback(self, agent_label: str) -> Optional[Callable]:
        """Create a status callback that prefixes messages with agent label."""
        if not self.status_callback:
            return None

        def callback(status_type: str, message: str):
            self.status_callback(status_type, f"[{agent_label}] {message}")

        return callback

    def _notify_status(self, status_type: str, message: str) -> None:
        """Notify status via callback."""
        if self.status_callback:
            self.status_callback(status_type, message)

    def _plan_tasks(self, user_prompt: str, discipline: str = "计算机技术") -> Dict[str, str]:
        """
        Use LLM to decompose user query into sub-tasks for each specialist.

        Returns:
            Dict with keys: "domain", "mining_app", "frontier_tech"
        """
        planning_prompt = (
            f"你是一个科研任务规划器。用户提出了一个关于{discipline}在矿井/矿业中应用的问题。\n"
            "请将用户的问题拆解为三个子任务，分别交给以下三个专家执行：\n\n"
            "1. **场景分析专家**需要：明确的技术方向和矿井场景，以便分析应用场景和特殊难点\n"
            "2. **矿井应用研究专家**需要：明确的搜索关键词，以便搜索该技术在矿井场景下的应用研究论文\n"
            "3. **行业前沿技术专家**需要：明确的搜索关键词，以便搜索该技术的国际前沿论文和开源代码仓库\n\n"
            f"用户问题：{user_prompt}\n\n"
            "请严格按以下 JSON 格式输出（不要输出其他内容）：\n"
            '{"domain": "给场景分析专家的任务描述", '
            '"mining_app": "给矿井应用研究专家的任务描述，包含具体搜索关键词", '
            '"frontier_tech": "给行业前沿技术专家的任务描述，包含具体搜索关键词"}'
        )

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": planning_prompt}],
            )
            content = completion.choices[0].message.content.strip()

            # Extract JSON from response
            # Handle potential markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            task_plan = json.loads(content)
            self.logger.info(f"Task plan: {list(task_plan.keys())}")
            return task_plan

        except Exception as e:
            self.logger.warning(f"Task planning failed, using fallback: {e}")
            # Fallback: use the user prompt directly for all agents
            return {
                "domain": f"请分析以下技术在矿井/矿业场景中的应用和特殊难点：{user_prompt}",
                "mining_app": f"请搜索与以下主题相关的矿业领域应用研究论文（煤炭学报等中文核心期刊）：{user_prompt}",
                "frontier_tech": f"请搜索与以下主题相关的国际前沿论文和开源代码仓库：{user_prompt}",
            }

    async def _facilitate_discussion(
        self,
        board: MessageBoard,
        round_num: int,
    ) -> bool:
        """
        Facilitate one round of discussion between specialist agents.

        Each agent reviews the others' results and provides feedback.

        Args:
            board: The shared message board with initial results
            round_num: Current discussion round number (1-based)

        Returns:
            True if discussion should continue, False if converged
        """
        self._notify_status(
            "processing",
            f"讨论第 {round_num} 轮：专家们正在互审分析结果..."
        )

        # Each specialist reviews and comments on others' work
        specialists = [
            (self.domain_analyst, self.domain_analyst.role_name),
            (self.mining_app_searcher, self.mining_app_searcher.role_name),
            (self.frontier_tech_searcher, self.frontier_tech_searcher.role_name),
        ]

        discussion_prompt_suffix = (
            f"\n这是第 {round_num} 轮讨论。"
            "请简要点评其他专家的结果，指出不足之处或补充遗漏的关键信息。"
            "如果认为讨论已经充分，可以说'讨论已充分，无需继续'。"
            "回复控制在 200 字以内。"
        )

        contributions = []

        async def _run_discuss(agent, role_name):
            # discuss() calls inference() which has its own sync asyncio.run,
            # so we must run it in a separate thread to avoid nested event loop issues
            comment = await asyncio.to_thread(
                agent.discuss, board, round_num, discussion_prompt_suffix
            )
            return role_name, comment

        discuss_tasks = [
            _run_discuss(agent, role_name)
            for agent, role_name in specialists
        ]
        discuss_results = await asyncio.gather(*discuss_tasks, return_exceptions=True)

        for i, item in enumerate(discuss_results):
            agent, role_name = specialists[i]
            if isinstance(item, Exception):
                self.logger.error(f"Discussion error from {role_name}: {item}")
                board.post(
                    role_name,
                    f"（{role_name} 讨论发言失败：{str(item)}）",
                    round_num,
                )
                continue

            role_name, comment = item
            board.post(role_name, comment, round_num)
            contributions.append(comment)

            # Emit discussion detail to UI
            label = MessageBoard._agent_label(role_name)
            comment_summary = comment[:300].replace("\n", " ")
            self._notify_status(
                "discussion_detail",
                f"DISCUSSION_DETAIL|{label}|{comment_summary}"
            )

        # Check for convergence
        all_converged = any("无需继续" in c or "讨论已充分" in c for c in contributions)
        if all_converged:
            self.logger.info(f"Discussion converged at round {round_num}")
            return False

        return True

    def inference(self, request: AgentRequest) -> AgentResponse:
        """
        Execute the full multi-agent research workflow.

        Workflow:
        1. Plan: Decompose user query into sub-tasks
        2. Research: Execute specialist agents in parallel
        3. Discuss: Facilitate discussion rounds
        4. Synthesize: Generate final report

        Args:
            request: AgentRequest with user's research query

        Returns:
            AgentResponse with the final research report
        """
        user_prompt = request.prompt
        discipline = request.metadata.get("discipline", "计算机技术")

        try:
            try:
                loop = asyncio.get_running_loop()
                nest_asyncio.apply()
                return loop.run_until_complete(
                    self._run_workflow(user_prompt, discipline)
                )
            except RuntimeError:
                return asyncio.run(
                    self._run_workflow(user_prompt, discipline)
                )
        except Exception as e:
            error_text = str(e)
            self.logger.error(f"Orchestrator inference failed: {e}", exc_info=True)
            self._notify_status("error", f"分析过程出错：{error_text}")
            return AgentResponse(
                status="failed",
                answer=f"科研分析过程出错：{error_text}",
                metadata={"error": error_text, "error_type": type(e).__name__},
            )

    async def _run_agent_research(
        self, agent: SpecialistAgent, prompt: str, role_name: str, label: str
    ) -> tuple:
        """
        Run a single specialist agent's research phase asynchronously.
        Returns (role_name, label, result_or_exception).
        """
        try:
            result = await agent._process_query_async_scoped(
                user_message=prompt,
                max_iterations=agent.max_tool_call,
            )
            # Build AgentResponse from the raw dict result
            response_metadata = {
                "role": role_name,
                "iterations_used": result.get("iterations", 0),
                "tools_called": result.get("tools_called", []),
            }
            if hasattr(agent, "_tools_detailed"):
                response_metadata["tool_calls"] = agent._tools_detailed

            return (role_name, label, AgentResponse(
                status="success",
                answer=result.get("answer", ""),
                metadata=response_metadata,
            ))
        except Exception as e:
            return (role_name, label, e)

    async def _run_workflow(self, user_prompt: str, discipline: str) -> AgentResponse:
        """
        Execute the full multi-agent workflow in an async context,
        enabling parallel execution of specialist agents.
        """
        metadata = {"agents_used": [], "discussion_rounds": 0, "discipline": discipline}
        tools_called = []

        # ========== Phase 1: Task Planning ==========
        self._notify_status("processing", "正在分析问题并拆解任务...")
        task_plan = self._plan_tasks(user_prompt, discipline)
        metadata["task_plan"] = list(task_plan.keys())

        # ========== Phase 2: Parallel Research ==========
        self._print_divider("研究阶段（并行执行）")

        board = MessageBoard(max_rounds=self.max_discussion_rounds)

        agent_tasks = [
            (self.domain_analyst, "domain_analyst", "domain", "场景分析专家"),
            (self.mining_app_searcher, "mining_app_searcher", "mining_app", "矿井应用研究专家"),
            (self.frontier_tech_searcher, "frontier_tech_searcher", "frontier_tech", "行业前沿技术专家"),
        ]

        self._notify_status("processing", "正在并行执行 3 个专家...")
        for _, _, task_key, label in agent_tasks:
            self._notify_status("info", f"  {label}: {task_plan.get(task_key, '')[:60]}...")

        # Launch all agents concurrently
        coroutines = [
            self._run_agent_research(agent, task_plan[task_key], role_name, label)
            for agent, role_name, task_key, label in agent_tasks
        ]
        results = await asyncio.gather(*coroutines)

        # Process results
        for role_name, label, result in results:
            if isinstance(result, Exception):
                self._notify_status("error", f"  [{label}] 失败：{str(result)[:100]}")
                self.logger.error(f"Agent {role_name} failed: {result}")
                board.post(role_name, f"（{label} 执行失败：{str(result)}）", round_num=0)
            elif result.status == "success":
                tool_names = result.metadata.get("tools_called", [])
                tools_called.extend(tool_names)

                summary = result.answer[:300].replace("\n", " ")
                self._notify_status(
                    "agent_detail",
                    f"AGENT_DETAIL|{label}|{json.dumps(tool_names, ensure_ascii=False)}|{summary}"
                )
                board.post(role_name, result.answer, round_num=0)
            else:
                self._notify_status("error", f"  [{label}] 失败：{result.answer[:100]}")
                board.post(role_name, f"（执行失败：{result.answer[:200]}）", round_num=0)

        # ========== Phase 3: Discussion (parallel within each round) ==========
        self._notify_status("processing", "正在启动专家讨论式协作...")
        self._print_divider("讨论式协作阶段")

        discussion_continues = True
        for round_num in range(1, self.max_discussion_rounds + 1):
            self._notify_status("info", f"  === 讨论第 {round_num} 轮 ===")
            discussion_continues = await self._facilitate_discussion(board, round_num)

            metadata["discussion_rounds"] = round_num
            if not discussion_continues:
                self._notify_status("info", f"  讨论已收敛，结束讨论")
                break

        # ========== Phase 4: Synthesis (via synthesizer agent with tool access) ==========
        self._print_divider("综合报告生成阶段")
        self._notify_status("processing", "综合报告专家正在生成最终分析报告...")

        full_context = board.get_full_context()
        synthesis_prompt = (
            f"以下是各位专家的分析结果和讨论内容，请据此生成最终的科研分析报告。\n\n"
            f"用户专业方向：{discipline}\n"
            f"用户原始问题：{user_prompt}\n\n"
            f"{full_context}"
        )

        all_tool_details = []
        try:
            # Use synthesizer's async method so it can call search_semantic_local
            # for faculty matching
            synthesis_result = await self.synthesizer._process_query_async_scoped(
                user_message=synthesis_prompt,
                max_iterations=self.synthesizer.max_tool_call,
            )
            final_answer = synthesis_result.get("answer", "")
            final_status = "success"

            # Collect synthesizer tool details
            if hasattr(self.synthesizer, "_tools_detailed"):
                all_tool_details.extend(self.synthesizer._tools_detailed)
        except Exception as e:
            self.logger.error(f"Synthesis failed: {e}")
            # Fallback: return raw board content
            final_answer = (
                f"（综合报告生成失败，以下为各专家的原始分析结果）\n\n"
                f"{full_context}"
            )
            final_status = "partial"

        # Collect detailed tool info from research agents
        for agent in [self.domain_analyst, self.mining_app_searcher, self.frontier_tech_searcher]:
            if hasattr(agent, "_tools_detailed"):
                all_tool_details.extend(agent._tools_detailed)
        if all_tool_details:
            metadata["tool_calls"] = all_tool_details

        self._notify_status("clear", "")

        # Save result to md file
        self._save_result_to_md(user_prompt, final_answer, board)

        return AgentResponse(
            status=final_status,
            answer=final_answer,
            metadata=metadata,
        )

    def _print_divider(self, title: str) -> None:
        """Print a visual divider for multi-agent workflow stages."""
        self._notify_status("info", "")
        self._notify_status("info", f"  ━━ {title} ━━")
        self._notify_status("info", "")

    def _save_result_to_md(
        self, user_prompt: str, report: str, board: MessageBoard
    ) -> None:
        """Save the final research report and interaction log to a markdown file."""
        try:
            result_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "result",
            )
            os.makedirs(result_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Sanitize filename: keep only alphanumeric and Chinese chars
            safe_topic = "".join(
                c for c in user_prompt[:30]
                if c.isalnum() or c in "_ \u4e00-\u9fff"
            ).strip().replace(" ", "_")
            filename = f"{timestamp}_{safe_topic}.md"
            filepath = os.path.join(result_dir, filename)

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(f"# {user_prompt} — 科研分析报告\n\n")
                f.write(f"> 由矿小智多智能体科研助手生成\n")
                f.write(f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("---\n\n")

                # Write interaction log
                f.write("## 多智能体交互记录\n\n")
                for msg in board.messages:
                    role_label = MessageBoard._agent_label(msg["role"])
                    round_label = f"（第{msg['round']}轮）" if msg["round"] > 0 else "（初始分析）"
                    f.write(f"### 【{role_label}】{round_label}\n\n")
                    f.write(f"{msg['content']}\n\n")

                f.write("---\n\n")
                # Write final report
                f.write(report)

            self._notify_status("info", f"  报告已保存：{filepath}")
            self.logger.info(f"Report saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Failed to save report: {e}")
