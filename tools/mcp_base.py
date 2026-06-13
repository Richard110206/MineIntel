"""
MCP communication component for MineIntel.

This module provides a dedicated component for MCP protocol operations,
including tool discovery, execution, and response handling.
"""

import sys
import yaml
import json
import os
from typing import List, Dict, Any, Optional

from tools.server_manager import MultiServerManager
from mcp.types import CallToolResult
from ui.tool_ui import tool_ui
from tools.tool_hash import fix_tool_args
from core.logger import get_logger


def _get_project_root() -> str:
    """Resolve project root for packaged (frozen) and development modes."""
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.dirname(sys.executable), "project")
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_portable_python() -> str:
    """Return the absolute path to the portable Python interpreter."""
    project_root = _get_project_root()
    python_exe = os.path.join(
        project_root, "..", "python_env", "Scripts", "python.exe"
    )
    if os.path.isfile(python_exe):
        return python_exe
    # Fallback: return bare "python" and rely on PATH
    return "python"


class MCPBase:
    """
    MCP communication component for tool management and execution.

    This class handles the communication with MCP servers, including tool discovery,
    execution, and response handling. It serves as a dedicated component for MCP
    protocol operations.

    Attributes:
        config_path: Path to MCP server configuration file
        config: Loaded server configurations
        server_manager: MCP server connection manager
        logger: Logger instance

    Example:
        >>> mcp_base = MCPBase(config_path="config/config.yaml")
        >>> tools = await mcp_base.list_tools()
        >>> result = await mcp_base.get_tool_response(
        ...     tool_name="search:google",
        ...     call_params={"query": "AI research"}
        ... )
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize the MCPBase component.

        Args:
            config_path: Path to MCP server configuration file (YAML format)

        Raises:
            ValueError: If configuration file is invalid
        """
        self.config_path = config_path
        self.logger = get_logger(__name__, "tool")
        self.config = self._load_server_configs(config_path)
        self.server_manager = MultiServerManager(server_configs=self.config)
        self.logger.info("MCPBase initialized")

    def _load_server_configs(self, config_path: str) -> List[Dict[str, Any]]:
        """
        Load MCP server configurations from YAML file.

        Only loads servers that are specified in the 'server_choice' section
        of the configuration file.  Paths containing ``<YOUR_PWD>`` and the
        Python interpreter command are resolved at runtime so the same config
        works in both development and packaged (PyInstaller) mode.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            List of server configuration dictionaries

        Raises:
            FileNotFoundError: If configuration file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        with open(config_path, "r", encoding="utf-8") as f:
            cfg: Dict = yaml.safe_load(f)

        # Runtime path resolution
        project_root = _get_project_root()
        portable_python = _get_portable_python()

        servers = []
        all_servers: Dict = cfg.get("all_servers", {})
        server_choice: List[str] = cfg.get("server_choice", [])

        # If server_choice is empty, load all servers (backward compatibility)
        if not server_choice:
            self.logger.warning(
                "server_choice is empty, loading all servers. "
                "Please specify servers in server_choice to avoid loading unused servers."
            )
            server_choice = list(all_servers.keys())

        # Load only selected servers
        for name in server_choice:
            if name not in all_servers:
                self.logger.warning(
                    f"Server '{name}' in server_choice not found in all_servers, skipping"
                )
                continue

            conf = all_servers[name]

            # Build command list from command and args
            command = conf.get("command")
            args = conf.get("args")

            # Resolve <YOUR_PWD> placeholder in args
            if isinstance(args, str):
                args = args.replace("<YOUR_PWD>", project_root)
            elif isinstance(args, list):
                args = [a.replace("<YOUR_PWD>", project_root) for a in args]

            # Use portable Python when running as packaged exe
            if command == "python" and getattr(sys, "frozen", False):
                command = portable_python

            # Handle args as either string or list
            if isinstance(args, str):
                cmd_list = [command, args]
            elif isinstance(args, list):
                cmd_list = [command] + args
            else:
                cmd_list = [command]

            servers.append(
                {
                    "name": name,
                    "command": cmd_list,
                    "env": conf.get("env", {}),
                    "cwd": conf.get("cwd") or project_root,
                    "transport": conf.get("transport", "stdio"),
                    "port": conf.get("port"),
                    "endpoint": conf.get("endpoint", "/mcp"),
                }
            )

        self.logger.info(
            f"Loaded {len(servers)}/{len(all_servers)} server configurations "
            f"from server_choice: {server_choice}"
        )
        return servers

    async def list_tools(self) -> Dict[str, Any]:
        """
        Discover and list all available MCP tools.

        Keeps server connections alive so that subsequent tool calls
        (via execute_tool_calls / get_tool_response) can reuse them
        without reconnecting.

        Returns:
            Dictionary mapping tool names to their configurations
        """
        try:
            self.logger.info("Discovering MCP tools...")
            all_tools = await self.server_manager.connect_all_servers()

            if not all_tools:
                raise RuntimeError("No MCP tools discovered")

            # Save discovered tools for reference
            tool_save_path = "data/tools.json"
            if os.path.exists(tool_save_path):
                with open(tool_save_path, "w", encoding="utf-8") as file:
                    json.dump(all_tools, file, ensure_ascii=False, indent=2)

            return all_tools

        except Exception as e:
            self.logger.error(f"Failed to discover tools: {e}")
            return {}

    async def execute_tool_calls(
        self, tool_calls: List[Any], available_tools: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute multiple tool calls and aggregate results.

        IMPORTANT: Every tool_call in the input list MUST produce exactly one
        tool result in the output history. This is required by the DeepSeek API
        which expects assistant messages with tool_calls to be followed by a
        matching number of tool messages. Never raise an exception inside the
        for loop — always record a result (even if it's an error message).

        Args:
            tool_calls: List of tool call objects from LLM
            available_tools: Dictionary of available tools

        Returns:
            Dictionary with tools_used list, history entries, and detailed tool call info
        """
        tool_results_for_history = []
        tools_used = []
        tools_detailed = []

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_ui.display_tool_call(tool_name)
            self.logger.info(f"Executing tool: {tool_call}")

            result_text = ""
            tool_name_long = None
            tool_args = {}

            # Find full tool name
            # tool_name from LLM uses "__" instead of ":" (DeepSeek compatibility)
            if tool_name in available_tools:
                tool_name_long = tool_name
            else:
                # Convert "__" back to ":" to find the original tool_key
                restored_name = tool_name.replace("__", ":", 1)
                if restored_name in available_tools:
                    tool_name_long = restored_name
                else:
                    # Fallback: try matching by bare name (backward compatibility)
                    for tool_info in list(available_tools.values()):
                        if tool_info.get("name") == tool_name:
                            tool_name_long = (
                                f"{tool_info.get('server')}:{tool_info.get('name')}"
                            )
                            break

            if not tool_name_long:
                result_text = f"Error: Tool '{tool_name}' not found"
                tool_ui.display_tool_error(result_text)
            else:
                try:
                    # Parse and fix tool arguments
                    tool_args = json.loads(tool_call.function.arguments)
                    self.logger.info(f"Tool arguments: {tool_args}")

                    # Display tool input with styled UI
                    tool_ui.display_tool_input(tool_name_long, tool_args)
                    tool_ui.display_execution_status("executing")

                    # Fix tool arguments if needed
                    tool_args = fix_tool_args(
                        tools=available_tools,
                        tool_args=tool_args,
                        tool_name=tool_name_long,
                    )

                    # Execute tool call
                    result = await self.get_tool_response(
                        call_params=tool_args, tool_name=tool_name_long
                    )

                    # 检查 MCP 协议层面的工具执行错误
                    if getattr(result, "isError", False):
                        content = result.content if hasattr(result, "content") else []
                        error_texts = [
                            item.text for item in content if hasattr(item, "text")
                        ]
                        full_error_msg = (
                            "\n".join(error_texts)
                            if error_texts
                            else "Unknown Tool Error"
                        )
                        # For "denied" errors, record as error result (don't raise)
                        # The caller handles UI interaction for denied permissions
                        if (
                            "Access Denied" in full_error_msg
                            or "denied" in full_error_msg.lower()
                        ):
                            result_text = f"Access Denied: {full_error_msg}"
                        else:
                            result_text = f"Tool Error: {full_error_msg}"
                    else:
                        # Safe result extraction
                        try:
                            if hasattr(result, "model_dump"):
                                dumped = result.model_dump()
                                if dumped.get("content") and len(dumped["content"]) > 0:
                                    result_text = dumped["content"][0]["text"]
                                else:
                                    result_text = "(No string content returned)"
                            elif isinstance(result, dict):
                                if "content" in result and len(result["content"]) > 0:
                                    result_text = result["content"][0].get("text", "")
                                elif "error" in result:
                                    result_text = f"Error: {result['error']}"
                                else:
                                    result_text = str(result)
                            else:
                                result_text = str(result)
                        except Exception as extract_err:
                            self.logger.error(
                                f"Error extracting tool result: {extract_err} | Result type: {type(result)} | Result: {result}"
                            )
                            result_text = f"Error processing tool output: {extract_err}"

                    # Display result with styled UI
                    tool_ui.display_execution_status("completed")
                    tool_ui.display_tool_result(result_text, max_length=500)

                except Exception as e:
                    error_msg = f"Tool execution failed: {e}"
                    tool_ui.display_tool_error(error_msg)
                    result_text = error_msg

            # Record tool call with detailed info
            tools_used.append(tool_name_long or tool_name)

            # Store detailed tool call information for frontend
            tools_detailed.append({
                "name": tool_name_long or tool_name,
                "arguments": tool_args,
                "result": result_text,
                "success": not result_text.startswith("Error") and "Denied" not in result_text,
            })

            # ALWAYS add a tool result to history — one per tool_call.
            # This is critical for DeepSeek API: every tool_call_id must have
            # a matching tool response, otherwise the next API call returns 400.
            tool_results_for_history.append(
                {
                    "role": "tool",
                    "content": result_text,
                    "tool_call_id": tool_call.id,
                }
            )

        # After processing all tool_calls, check if any had "denied" errors.
        # Return results with a flag so the caller can handle UI interaction.
        # All tool results are already recorded in history, so the conversation
        # state remains consistent.
        denied_error = None
        for detail in tools_detailed:
            if "Denied" in detail.get("result", ""):
                denied_error = detail["result"]
                break

        return {
            "tools_used": tools_used,
            "history": tool_results_for_history,
            "tools_detailed": tools_detailed,
            "denied_error": denied_error,
        }

    async def get_tool_response(
        self,
        call_params: Optional[Dict[str, Any]] = None,
        tool_name: Optional[str] = None,
    ) -> CallToolResult:
        """
        Execute a single MCP tool call.

        Reuses existing tool registry if tools were already discovered via
        list_tools(), avoiding redundant server reconnection.

        Args:
            call_params: Parameters for the tool
            tool_name: Name of the tool to call

        Returns:
            CallToolResult from MCP server
        """
        try:
            # If tools have already been discovered, skip reconnection
            all_tools = self.server_manager.all_tools
            if not all_tools:
                self.logger.info(f"Connecting to MCP servers to call tool: {tool_name}")
                all_tools = await self.server_manager.connect_all_servers()

            if not all_tools:
                raise RuntimeError("No tools discovered")

            if tool_name and tool_name not in all_tools:
                raise ValueError(f"Tool '{tool_name}' not found")

            result = await self.server_manager.call_tool(
                tool_name, call_params or {}, use_cache=False
            )
            # todo 此处的 info 加一个对 result 的截断显示
            self.logger.info("Tool call executed successfully")
            return result

        except Exception as e:
            self.logger.error(f"Failed to execute tool '{tool_name}': {e}")
            raise

    async def close_connections(self):
        """Close all MCP server connections and release ports.

        Should be called after an agent finishes its inference to free
        ports for the next agent (agents run sequentially to avoid conflicts).
        """
        await self.server_manager.close_all_connections()
        self.server_manager.all_tools.clear()
