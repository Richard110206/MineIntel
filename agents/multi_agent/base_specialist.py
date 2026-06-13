"""
Base class for specialist agents in the multi-agent research system.

Specialist agents inherit MCP tool-calling capabilities from MCPBaseAgent
but are scoped to specific tools via allowed_servers.
"""

import os
import asyncio
import nest_asyncio
from typing import Dict, Any, Optional, Callable, List
from openai import OpenAI

from agents.mcp_agent import MCPBaseAgent
from agents.multi_agent.message_board import MessageBoard
from core.schema import AgentRequest, AgentResponse
from core.logger import get_logger

StatusCallback = Callable[[str, str], None]


class SpecialistAgent(MCPBaseAgent):
    """
    Specialist agent base class for multi-agent research system.

    Inherits tool-calling capabilities from MCPBaseAgent and adds:
    - Tool scoping via allowed_servers
    - Discussion participation via discuss() method
    - Structured result extraction

    Attributes:
        allowed_servers: List of MCP server names this agent can use
        role_name: Short identifier used in message board (e.g., "domain_analyst")

    Example:
        >>> agent = SpecialistAgent(
        ...     name="场景分析专家",
        ...     role_name="domain_analyst",
        ...     system_prompt="你是场景分析专家...",
        ...     allowed_servers=["search_file", "search_web", "base_toolkit"],
        ...     server_config_path="config/config.yaml",
        ... )
    """

    def __init__(
        self,
        name: str,
        role_name: str,
        system_prompt: str,
        allowed_servers: List[str],
        server_config_path: str = "config/config.yaml",
        model_name: str = "deepseek-chat",
        max_tool_call: int = 8,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        status_callback: Optional[StatusCallback] = None,
    ):
        super().__init__(
            name=name,
            model_name=model_name,
            system_prompt=system_prompt,
            server_config_path=server_config_path,
            max_tool_call=max_tool_call,
            base_url=base_url,
            api_key=api_key,
            status_callback=status_callback,
        )
        self.role_name = role_name
        self.allowed_servers = allowed_servers
        self.logger = get_logger(__name__, role_name)

    def _filter_tools(self, tools: Dict) -> Dict:
        """
        Filter available tools to only include those from allowed servers.

        Args:
            tools: Full tool dictionary from MCPBase discovery

        Returns:
            Filtered tool dictionary
        """
        filtered = {}
        for tool_key, tool_info in tools.items():
            server_name = tool_key.split(":")[0] if ":" in tool_key else ""
            if server_name in self.allowed_servers:
                filtered[tool_key] = tool_info
        return filtered

    @staticmethod
    def _clean_messages_for_api(messages: list) -> list:
        """
        Strip all non-essential fields from messages for DeepSeek API compatibility.
        Only keeps: role, content, tool_calls (with id/type/function.name/function.arguments),
        tool_call_id, name.
        """
        cleaned = []
        for msg in messages:
            m = {"role": msg.get("role")}
            content = msg.get("content")
            # DeepSeek 400: content must be a string or omitted entirely, not None
            if content is not None:
                m["content"] = content
            elif msg.get("role") == "assistant" and "tool_calls" in msg:
                # DeepSeek requires content="" (empty string) when tool_calls are present
                m["content"] = ""
            if "tool_calls" in msg:
                m["tool_calls"] = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    m["tool_calls"].append({
                        "id": tc.get("id"),
                        "type": tc.get("type", "function"),
                        "function": {
                            "name": fn.get("name"),
                            "arguments": fn.get("arguments"),
                        },
                    })
            if "tool_call_id" in msg:
                m["tool_call_id"] = msg["tool_call_id"]
            if "name" in msg:
                m["name"] = msg["name"]
            cleaned.append(m)
        return cleaned

    async def _process_query_async_scoped(
        self, user_message: str, max_iterations: int
    ) -> Dict[str, Any]:
        """
        Process query with scoped tool access (only allowed_servers).

        Overrides the parent's _process_query_async to filter tools.
        Ensures MCP connections are properly closed after processing
        to free ports for the next specialist agent.
        """
        # Discover all tools
        tools = await self.mcp_base.list_tools()

        # Filter to allowed servers only
        scoped_tools = self._filter_tools(tools)
        self.logger.info(
            f"Scoped tools for {self.role_name}: "
            f"{len(scoped_tools)} (from servers: {self.allowed_servers})"
        )

        if not scoped_tools:
            self.logger.warning(
                f"No tools available for {self.role_name} "
                f"with allowed_servers={self.allowed_servers}"
            )

        self.tools_store = scoped_tools

        # Build tool name mapping (same as parent)
        self.tool_name_mapping = {}
        seen_names = {}
        for tool_key in scoped_tools:
            llm_name = tool_key.replace(":", "__")
            if llm_name in seen_names:
                llm_name = f"{llm_name}_{seen_names[llm_name]}"
                seen_names[llm_name] += 1
            else:
                seen_names[llm_name] = 1
            self.tool_name_mapping[llm_name] = tool_key

        # Format tools for LLM
        available_tools = [
            {
                "type": "function",
                "function": {
                    "name": llm_name,
                    "description": tool.get("description"),
                    "parameters": tool.get("input_schema"),
                },
            }
            for llm_name, tool in [
                (name, scoped_tools[key])
                for name, key in self.tool_name_mapping.items()
            ]
        ]

        # Add user message to memory
        self.memory.add({"role": "user", "content": user_message})

        tools_called = []
        final_answer = ""

        try:
            for round_count in range(max_iterations):
                messages = self.memory.get_view("chat_messages")
                messages = self._clean_messages_for_api(messages)

                # Don't send empty tools list — DeepSeek rejects it with 400
                api_kwargs = {
                    "model": self.model_name,
                    "messages": messages,
                }
                if available_tools:
                    api_kwargs["tools"] = available_tools

                # Retry LLM call up to 2 times on 400 errors (message format issues)
                completion = None
                for llm_retry in range(3):
                    try:
                        completion = self.client.chat.completions.create(**api_kwargs)
                        break
                    except Exception as api_err:
                        error_str = str(api_err)
                        if "400" in error_str and llm_retry < 2:
                            self.logger.warning(
                                f"LLM API 400 error (attempt {llm_retry + 1}/3): {error_str}"
                            )
                            # Log the messages that caused the 400 for debugging
                            self._log_message_structure(messages)
                            # Strip the last assistant message that may have caused the issue
                            self._strip_last_assistant_message()
                            messages = self.memory.get_view("chat_messages")
                            messages = self._clean_messages_for_api(messages)
                            continue
                        # Log final failure for debugging
                        self.logger.error(f"LLM API error (final): {error_str}")
                        self._log_message_structure(messages)
                        raise

                tool_call_lists = completion.choices[0].message.tool_calls
                has_tool_calls = (
                    tool_call_lists is not None and len(tool_call_lists) > 0
                )

                if has_tool_calls:
                    # Only keep fields that the API accepts.
                    # DeepSeek returns extra fields like reasoning_content
                    # that cause 400 errors when sent back.
                    raw_msg = completion.choices[0].message.model_dump()
                    clean_msg = {"role": "assistant", "content": raw_msg.get("content") or ""}
                    if "tool_calls" in raw_msg:
                        # Also clean individual tool_call entries to remove
                        # any extra fields DeepSeek may add
                        clean_tc_list = []
                        for tc in raw_msg["tool_calls"]:
                            fn = tc.get("function", {})
                            clean_tc = {
                                "id": tc.get("id"),
                                "type": tc.get("type", "function"),
                                "function": {
                                    "name": fn.get("name"),
                                    "arguments": fn.get("arguments"),
                                },
                            }
                            clean_tc_list.append(clean_tc)
                        clean_msg["tool_calls"] = clean_tc_list
                    self.memory.add(clean_msg)

                    # Use scoped_tools for execution
                    tool_results = await self.mcp_base.execute_tool_calls(
                        tool_call_lists, scoped_tools
                    )

                    # IMPORTANT: Add tool results to memory FIRST, before any
                    # other processing. This ensures tool_call_ids always have
                    # matching tool responses, preventing 400 errors on retry.
                    self.memory.add_many(tool_results["history"])

                    # Handle "denied" errors
                    if tool_results.get("denied_error"):
                        tools_called.extend(tool_results["tools_used"])
                        self.logger.error(
                            f"Permission denied for {self.role_name}: {tool_results['denied_error']}"
                        )
                        # Don't continue tool calling after denial — generate final answer
                        break

                    tools_called.extend(tool_results["tools_used"])

                    if "tools_detailed" in tool_results:
                        if not hasattr(self, "_tools_detailed"):
                            self._tools_detailed = []
                        self._tools_detailed.extend(tool_results["tools_detailed"])

                    continue
                else:
                    final_answer = completion.choices[0].message.content
                    self.memory.add({"role": "assistant", "content": final_answer})
                    return {
                        "answer": final_answer,
                        "iterations": round_count + 1,
                        "tools_called": tools_called,
                        "tokens": {},
                    }

            # Max iterations reached
            self.logger.info(f"Max tool call limit reached: {max_iterations}")
            final_answer = await self._generate_final_response()
            return {
                "answer": final_answer,
                "iterations": max_iterations,
                "tools_called": tools_called,
                "tokens": {},
            }

        except Exception as e:
            if "denied" in str(e).lower():
                raise e
            raise RuntimeError(f"Error during query processing: {e}")

        finally:
            # Always close MCP connections after processing to free ports
            # for the next specialist agent in the orchestrator sequence
            try:
                await self.mcp_base.close_connections()
                self.logger.info(f"MCP connections closed for {self.role_name}")
            except Exception as close_err:
                self.logger.warning(f"Failed to close MCP connections: {close_err}")

    def inference(self, request: AgentRequest) -> AgentResponse:
        """
        Execute inference with scoped tool access.

        Args:
            request: AgentRequest containing prompt

        Returns:
            AgentResponse with the specialist's analysis
        """
        max_iterations = request.metadata.get("max_iterations", self.max_tool_call)

        try:
            try:
                loop = asyncio.get_running_loop()
                nest_asyncio.apply()
                result = loop.run_until_complete(
                    self._process_query_async_scoped(
                        user_message=request.prompt,
                        max_iterations=max_iterations,
                    )
                )
            except RuntimeError:
                result = asyncio.run(
                    self._process_query_async_scoped(
                        user_message=request.prompt,
                        max_iterations=max_iterations,
                    )
                )

            response_metadata = {
                "role": self.role_name,
                "iterations_used": result.get("iterations", 0),
                "tools_called": result.get("tools_called", []),
            }

            if hasattr(self, "_tools_detailed"):
                response_metadata["tool_calls"] = self._tools_detailed
                delattr(self, "_tools_detailed")

            return AgentResponse(
                status="success",
                answer=result.get("answer", ""),
                metadata=response_metadata,
            )

        except Exception as e:
            error_text = str(e)
            return AgentResponse(
                status="failed",
                answer=f"Error in {self.name}: {error_text}",
                metadata={"error": error_text, "error_type": type(e).__name__},
            )

    def discuss(self, board: MessageBoard, round_num: int, prompt_suffix: str = "") -> str:
        """
        Participate in a discussion round by reviewing the message board.

        Reads other agents' messages, then generates a review/comment.

        Args:
            board: The shared message board
            round_num: Current discussion round number
            prompt_suffix: Additional instructions for this round

        Returns:
            This agent's discussion contribution
        """
        # Clear history before each discussion to avoid accumulated messages
        # causing API errors (DeepSeek requires tool_calls to have matching tool responses)
        self.clear_history()

        context = board.get_discussion_prompt(
            for_agent=self.role_name, since_round=0, include_all=True
        )

        discussion_prompt = (
            f"你是矿小智科研助手的【{self.name}】。\n\n"
            f"请审阅以下各位专家的分析结果和讨论内容，结合你自己的专业知识进行评价和补充。\n"
            f"如果有不准确的结论，请指出；如果有遗漏，请补充。\n"
            f"请直接输出你的评审意见，不需要重复其他人的内容。\n\n"
            f"{context}\n"
        )

        if prompt_suffix:
            discussion_prompt += f"\n{prompt_suffix}\n"

        request = AgentRequest(prompt=discussion_prompt, metadata={"max_iterations": 2})
        response = self.inference(request)
        return response.answer

    def clear_history(self) -> None:
        """Clear conversation history, keeping system prompt."""
        if hasattr(self, "memory"):
            self.memory.clear_history()

    def _strip_last_assistant_message(self) -> None:
        """
        Remove the last assistant message (and any following tool messages)
        from memory to recover from API 400 errors caused by malformed messages.
        """
        if not hasattr(self, "memory") or len(self.memory.entries) == 0:
            return

        # Find the last assistant message
        last_assistant_idx = -1
        for i in range(len(self.memory.entries) - 1, -1, -1):
            if self.memory.entries[i].get("role") == "assistant":
                last_assistant_idx = i
                break

        if last_assistant_idx < 0:
            return

        # Also remove any tool messages that follow the assistant message
        cut_idx = last_assistant_idx
        for i in range(last_assistant_idx + 1, len(self.memory.entries)):
            if self.memory.entries[i].get("role") == "tool":
                cut_idx = i + 1
            else:
                break

        stripped = self.memory.entries[last_assistant_idx:cut_idx]
        self.memory.entries = self.memory.entries[:last_assistant_idx] + self.memory.entries[cut_idx:]
        self.logger.info(
            f"Stripped {len(stripped)} messages to recover from API error"
        )

    def _log_message_structure(self, messages: list) -> None:
        """Log the structure of messages being sent to the API for debugging 400 errors."""
        for i, msg in enumerate(messages):
            role = msg.get("role", "?")
            content_len = len(str(msg.get("content", ""))) if msg.get("content") is not None else "None"
            has_tool_calls = "tool_calls" in msg
            has_tool_call_id = "tool_call_id" in msg
            tc_count = len(msg.get("tool_calls", [])) if has_tool_calls else 0
            tc_ids = (
                [tc.get("id", "?") for tc in msg.get("tool_calls", [])]
                if has_tool_calls
                else []
            )
            self.logger.error(
                f"  msg[{i}]: role={role}, content_len={content_len}, "
                f"tool_calls={tc_count}, tool_call_id={has_tool_call_id}, "
                f"tc_ids={tc_ids}"
            )
