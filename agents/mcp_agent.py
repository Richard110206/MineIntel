"""
MCP-based Agent implementation for MineIntel.

This module provides an agent that leverages Model Context Protocol (MCP) tools
to enhance search and retrieval capabilities with multi-step reasoning.
"""

import os
import traceback
import asyncio
import nest_asyncio
import time
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
from openai import OpenAI
from core.base import BaseAgent
from core.schema import AgentRequest, AgentResponse
from tools.mcp_base import MCPBase
from memory.sequential import SequentialMemory
from core.logger import get_logger

# Type alias for status callback function
StatusCallback = Callable[[str, str], None]


class MCPBaseAgent(BaseAgent):
    """
    MCP-enhanced Agent with multi-turn conversation and tool calling capabilities.

    This agent integrates with MCP servers to provide enhanced search and data
    retrieval capabilities. It supports multi-round reasoning with automatic tool
    selection and execution.

    The agent uses:
    - An MCPBase component for all MCP communication operations
    - A SequentialMemory component for conversation history management

    Attributes:
        name: Agent identifier (inherited from BaseAgent)
        model_name: LLM model to use for inference
        system_prompt: System prompt for the LLM
        max_tool_call: Maximum number of tool calls per query
        client: OpenAI-compatible API client
        mcp_base: MCPBase component for tool communication
        memory: SequentialMemory for conversation management
        logger: Logger instance

    Example:
        >>> agent = MCPBaseAgent(
        ...     name="SearchAgent",
        ...     model_name="glm-4.5",
        ...     server_config_path="./config.json"
        ... )
        >>> request = AgentRequest(prompt="Find recent AI papers")
        >>> response = agent.inference(request)
        >>> print(response.answer)
    """

    def __init__(
        self,
        name: str = "MCPBaseAgent",
        model_name: str = "deepseek-chat",
        system_prompt: str = "You are a helpful assistant",
        server_config_path: str = "config/config.yaml",
        max_tool_call: int = 5,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        status_callback: Optional[StatusCallback] = None,
    ):
        """
        Initialize the MCPBaseAgent.

        Args:
            name: Agent identifier
            model_name: LLM model name (default: "glm-4.5")
            system_prompt: System prompt for LLM
            server_config_path: Path to MCP server configuration file
            max_tool_call: Maximum tool calls allowed per query
            base_url: Optional base URL for LLM API (default: from env BASE_URL)
            api_key: Optional API key (default: from env OPENAI_API_KEY)
            status_callback: Optional callback function for status updates

        Raises:
            ValueError: If required configuration is missing
        """
        super().__init__(name=name)

        self.model_name = model_name
        self.system_prompt = system_prompt
        self.max_tool_call = int(max_tool_call)
        self.status_callback = status_callback

        # Initialize memory component
        self.memory = SequentialMemory(system_prompt=system_prompt)

        # Setup result directory
        self.time_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        # Initialize LLM client
        self.base_url = base_url or os.environ.get("BASE_URL")
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "API key not found. Please set OPENAI_API_KEY environment variable."
            )

        self.client: OpenAI = OpenAI(api_key=api_key, base_url=self.base_url)

        # Initialize MCP communication component
        self.mcp_base = MCPBase(config_path=server_config_path)
        self.available_tools = []

        # Setup logger
        self.logger = get_logger(__name__, "agent")
        self.logger.info(f"{self.name} initialized with model: {self.model_name}")

    def _notify_status(self, status_type: str, message: str) -> None:
        """
        Notify status changes to registered callback.

        This method allows the agent to report status updates without directly
        depending on UI modules. The caller can provide different callbacks
        for different environments (CLI, Web, testing, etc.).

        Args:
            status_type: Type of status update (e.g., "processing", "summarizing", "clear")
            message: Status message content
        """
        if self.status_callback:
            self.status_callback(status_type, message)

    @staticmethod
    def _clean_messages_for_api(messages: list) -> list:
        """
        Strip all non-essential fields from messages for DeepSeek API compatibility.
        Only keeps: role, content, tool_calls (deep-cleaned), tool_call_id, name.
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

    def inference(self, request: AgentRequest) -> AgentResponse:
        """
        Execute agent inference with MCP tool enhancement.

        This method processes the user prompt through the LLM with access to
        MCP tools. It handles multi-turn reasoning, tool calling, and response
        generation according to the configured parameters.

        Args:
            request: AgentRequest containing prompt and optional metadata

        Returns:
            AgentResponse with status, generated answer, and execution metadata

        Raises:
            RuntimeError: If inference execution fails
        """
        # Extract configuration from metadata
        max_iterations = request.metadata.get("max_iterations", self.max_tool_call)

        try:
            t_total_start = time.time()
            try:
                loop = asyncio.get_running_loop()
                nest_asyncio.apply()
                result = loop.run_until_complete(
                    self._process_query_async(
                        user_message=request.prompt,
                        max_iterations=max_iterations,
                    )
                )
            except RuntimeError:
                # No running event loop, safe to use asyncio.run
                result = asyncio.run(
                    self._process_query_async(
                        user_message=request.prompt,
                        max_iterations=max_iterations,
                    )
                )

            t_total = time.time() - t_total_start
            self.logger.info(f"[BASE] Total time: {t_total:.2f}s")

            # Build response metadata
            response_metadata = {
                "model_name": self.model_name,
                "iterations_used": result.get("iterations", 0),
                "tools_called": result.get("tools_called", []),
                "tokens_used": result.get("tokens", {}),
            }

            # Add detailed tool call information for web UI
            if hasattr(self, "_tools_detailed"):
                response_metadata["tool_calls"] = self._tools_detailed
                # Clear for next request
                delattr(self, "_tools_detailed")

            return AgentResponse(
                status="success",
                answer=result.get("answer", ""),
                metadata=response_metadata,
            )

        except Exception as e:
            error_text = str(e)
            if "Access Denied" in error_text or "denied" in error_text.lower():
                return AgentResponse(
                    status="failed",
                    answer=error_text,
                    metadata={"error": error_text, "error_type": type(e).__name__},
                )

            self.logger.error(f"Inference failed: {e}", exc_info=True)
            traceback.print_exc()
            return AgentResponse(
                status="failed",
                answer=f"Error during inference: {error_text}",
                metadata={"error": error_text, "error_type": type(e).__name__},
            )

    async def _process_query_async(
        self, user_message: str, max_iterations: int
    ) -> Dict[str, Any]:
        """
        Process user query asynchronously with MCP tool support.

        Args:
            user_message: User input query
            max_iterations: Maximum tool call iterations

        Returns:
            Dictionary containing answer and metadata
        """
        # Discover available tools using MCPBase component
        tools = await self.mcp_base.list_tools()
        self.logger.info(f"Available tools nums: {len(list(tools.keys()))}")
        self.logger.info(f"Available tools: {list(tools.keys())}")
        self.tools_store = tools

        # Build mapping: LLM-visible name -> original tool_key
        # Replace ":" with "__" to comply with DeepSeek name pattern [a-zA-Z0-9_-]+
        self.tool_name_mapping = {}
        seen_names = {}
        for tool_key in tools:
            llm_name = tool_key.replace(":", "__")
            # Handle edge case: if replacement still causes collision
            if llm_name in seen_names:
                llm_name = f"{llm_name}_{seen_names[llm_name]}"
                seen_names[llm_name] += 1
            else:
                seen_names[llm_name] = 1
            self.tool_name_mapping[llm_name] = tool_key

        # Format tools for LLM (OpenAI Format)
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
                (name, tools[key]) for name, key in self.tool_name_mapping.items()
            ]
        ]

        # Add user message to memory
        self.memory.add({"role": "user", "content": user_message})

        tools_called = []
        final_answer = ""

        try:
            for round_count in range(max_iterations):
                self.logger.info(f"Processing round {round_count + 1}/{max_iterations}")

                # Get current messages from memory
                messages = self.memory.get_view("chat_messages")

                # Strip non-essential fields for API compatibility (DeepSeek etc.)
                messages = self._clean_messages_for_api(messages)

                # Get LLM response
                t_llm_start = time.time()
                completion = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, tools=available_tools
                )
                t_llm = time.time() - t_llm_start
                self.logger.info(f"[BASE] LLM call: {t_llm:.2f}s")

                tool_call_lists = completion.choices[0].message.tool_calls
                has_tool_calls = (
                    tool_call_lists is not None and len(tool_call_lists) > 0
                )

                # Check for tool calls
                if has_tool_calls:
                    # Only keep API-compatible fields (DeepSeek adds reasoning_content etc.)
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

                    # Execute tool calls using MCPBase component
                    t_tool_start = time.time()
                    tool_results = await self.mcp_base.execute_tool_calls(
                        tool_call_lists, tools
                    )
                    t_tool = time.time() - t_tool_start
                    self.logger.info(f"[BASE] Tool execution: {t_tool:.2f}s")

                    # IMPORTANT: Add tool results to memory FIRST to ensure
                    # tool_call_ids always have matching tool responses.
                    self.memory.add_many(tool_results["history"])

                    # Handle "denied" errors: tool results are already complete
                    # in history, so we just need to re-raise for UI handling
                    if tool_results.get("denied_error"):
                        tools_called.extend(tool_results["tools_used"])
                        raise Exception(tool_results["denied_error"])

                    tools_called.extend(tool_results["tools_used"])

                    # Store detailed tool information for web UI
                    if "tools_detailed" in tool_results:
                        if not hasattr(self, "_tools_detailed"):
                            self._tools_detailed = []
                        self._tools_detailed.extend(tool_results["tools_detailed"])

                    continue

                else:
                    # LLM completed without tool calls - notify summarizing status

                    self._notify_status("summarizing", "Generating final response...")

                    final_answer = completion.choices[0].message.content
                    self.memory.add({"role": "assistant", "content": final_answer})

                    self._notify_status("clear", "")

                    return {
                        "answer": final_answer,
                        "iterations": round_count + 1,
                        "tools_called": tools_called,
                        "tokens": {},
                    }

            # Max iterations reached
            self.logger.info(f"Max tool call limit reached: {max_iterations}")
            self._notify_status("warning", f"Reached maximum tool call limit ({max_iterations}), generating final response...")
            final_answer = await self._generate_final_response()

            return {
                "answer": final_answer,
                "iterations": max_iterations,
                "tools_called": tools_called,
                "tokens": {},
            }

        except Exception as e:
            error_text = str(e)
            if "Access Denied" in error_text or "denied" in error_text.lower():
                raise e

            error_message = f"Error during query processing: {e}"
            self.logger.error(error_message, exc_info=True)
            raise RuntimeError(error_message)

    async def _generate_final_response(self) -> str:
        """
        Generate final response after max iterations reached.

        Returns:
            Final text response from LLM
        """
        # Notify summarizing status
        self._notify_status("summarizing", "Synthesizing gathered information...")

        self.memory.add(
            {
                "role": "user",
                "content": (
                    "You have reached the maximum tool call limit. "
                    "Please use the information gathered so far to generate your final answer."
                ),
            }
        )

        messages = self.memory.get_view("chat_messages")
        # Strip non-essential fields for API compatibility (DeepSeek etc.)
        messages = self._clean_messages_for_api(messages)
        completion = self.client.chat.completions.create(
            model=self.model_name, messages=messages
        )
        final_content = completion.choices[0].message.content
        self.memory.add({"role": "assistant", "content": final_content})

        self._notify_status("clear", "")

        return final_content

    def export_conversation(self, output_file_path: Optional[str] = None) -> str:
        """
        Export conversation history to JSON file.

        Args:
            output_file_path: Optional custom output path

        Returns:
            Path to the exported file
        """
        if not output_file_path:
            output_file_path = os.path.join(
                self.result_dir, f"{self.time_stamp}_memory.json"
            )

        dir_path, _ = os.path.split(output_file_path)
        os.makedirs(dir_path, exist_ok=True)

        # Export from memory
        memory_data = self.memory.export()
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(memory_data)

        self.logger.info(f"Conversation exported to {output_file_path}")
        return output_file_path

    def append_history(
        self, history_episodes: Optional[List[Dict[str, str]]] = None
    ) -> None:
        """
        Append conversation episodes to memory.

        Args:
            history_episodes: List of history dictionaries with 'role' and 'content'
        """
        self.memory.append_history(history_episodes)

    def clear_history(self) -> None:
        """Clear conversation memory, keeping system prompt."""
        self.memory.clear_history()

    def __repr__(self) -> str:
        """String representation of the agent."""
        return (
            f"{self.__class__.__name__}("
            f"name='{self.name}', "
            f"model='{self.model_name}', "
            f"max_tools={self.max_tool_call}"
            f")"
        )
