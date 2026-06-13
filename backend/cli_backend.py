"""
CLI backend implementation for MineIntel.

This module provides the CLI-specific UI implementation that connects
the CLIService to Rich console output.
"""

import re
import json
import logging
from typing import Optional, Tuple, List, Dict
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.style import Style
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.keys import Keys
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style as PromptStyle
from prompt_toolkit.layout import Layout, HSplit, Window, FormattedTextControl, D
from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings as KB
from pathlib import Path

from services.cli_service import CLIService
from core.schema import AgentRequest, AgentResponse
from core.logger import get_logger
from ui.theme import ThemeColors
from ui.status_manager import get_status_manager
from ui.tool_ui import ToolUIManager


class CLIBackend:
    """
    CLI backend that orchestrates the CLI user experience.

    This class connects the service layer with Rich UI components, handling:
    - User input via prompt_toolkit
    - Rich console output rendering
    - Status indicators and loading states
    - Command processing
    - Error display

    Attributes:
        service: The CLIService instance
        console: Rich console for output
        status_manager: Unified status manager for UI updates
        running: Control flag for main loop

    Example:
        >>> backend = CLIBackend(
        ...     agent_type="mcp_base_agent",
        ...     agent_config={"model_name": "deepseek-chat"}
        ... )
        >>> backend.run()
    """

    def __init__(
        self, agent_type: str, agent_config: dict, console: Optional[Console] = None
    ):
        """
        Initialize the CLI backend.

        Args:
            agent_type: Type of agent to create
            agent_config: Configuration for agent creation
            console: Optional Rich console (defaults to new Console())
        """
        self.logger = get_logger(__name__, "cli_backend")
        self.console = console or Console()
        self.running = False
        self.cancel_requested = False  # ESC 取消标志
        self.discipline = "计算机技术"  # default, updated by _prompt_discipline()
        self.competition = "大学生创新创业训练计划（大创）"  # default, updated by _prompt_competition()
        self.future_plan = "升学"  # default, updated by _prompt_future_plan()
        self.grade = "大二"  # default, updated by _prompt_grade()
        self.tech_profile: Dict = {}  # populated by _run_tech_survey()

        # Initialize service
        self.service = CLIService(agent_type, agent_config)

        # Setup UI components
        ToolUIManager.set_console(self.console)
        self.status_manager = get_status_manager(self.console)

        # Register status callback to bridge service -> UI
        self.service.register_status_callback(self._handle_status_update)

        # Setup prompt session
        self._setup_prompt_session()

        # Available commands
        self.commands = [
            "help",
            "quit",
            "exit",
            "clear",
            "export",
            "config",
            "reset",
            "model",
            "max_tools",
        ]
        self.command_completer = WordCompleter(
            self.commands, ignore_case=True, match_middle=True
        )

        self.logger.info("CLI backend initialized")

    def _setup_prompt_session(self):
        """Setup prompt_toolkit session with history and auto-suggestion."""

        history_path = Path.home() / ".mineintel_history"

        # Create custom key bindings
        kb = KeyBindings()

        @kb.add(Keys.Escape)
        def _(event):
            """Handle ESC key to cancel current input."""
            # 使用预先定义的特殊标记来表示取消
            event.app.exit(result="\x03")  # 使用 ETX (End of Text) 字符作为取消标记

        style = PromptStyle.from_dict(
            {
                "prompt": f"fg:{ThemeColors.ACCENT}",
                "input": f"fg:{ThemeColors.FG}",
            }
        )

        self.prompt_session = PromptSession(
            history=FileHistory(str(history_path)),
            auto_suggest=AutoSuggestFromHistory(),
            style=style,
            enable_history_search=True,
            key_bindings=kb,
        )

    def _handle_status_update(self, status_type: str, message: str):
        """
        Handle status updates from the service layer.

        This callback bridges service-level status changes to Rich UI updates.

        Args:
            status_type: Type of status ("processing", "summarizing", "clear", etc.)
            message: Status message
        """
        if status_type == "processing":
            if self.status_manager:
                self.status_manager.set_processing(message)
        elif status_type == "summarizing":
            if self.status_manager:
                self.status_manager.set_summarizing(message)
        elif status_type == "warning":
            # Display warning in a styled panel
            if self.status_manager:
                self.status_manager.clear()
            warning_text = Text(message, style=Style(color=ThemeColors.FG))

            warning_panel = Panel(
                warning_text,
                title="[bold]Warning[/bold]",
                title_align="left",
                border_style=Style(color=ThemeColors.WARNING),
                padding=(0, 1),
            )
            self.console.print(warning_panel)
        elif status_type == "clear":
            if self.status_manager:
                self.status_manager.clear()
        elif status_type == "error":
            if self.status_manager:
                self.status_manager.clear()
            self.console.print(
                Text(f"Error: {message}", style=Style(color=ThemeColors.ERROR))
            )
        elif status_type == "info":
            self.console.print(
                Text(f"Info: {message}", style=Style(color=ThemeColors.INFO))
            )
        elif status_type == "failed":
            if self.status_manager:
                self.status_manager.clear()
        elif status_type == "agent_detail":
            self._display_agent_detail(message)
        elif status_type == "discussion_detail":
            self._display_discussion_detail(message)

    def _display_agent_detail(self, message: str):
        """
        Display agent execution details: tools called and output summary.

        Expected message format: AGENT_DETAIL|{label}|{json_tools}|{summary}
        """
        if self.status_manager:
            self.status_manager.clear()

        parts = message.split("|", 3)
        if len(parts) < 4:
            return

        _, label, tools_json, summary = parts[0], parts[1], parts[2], parts[3]

        content = Text()
        content.append("工具调用:\n", style=Style(color=ThemeColors.ACCENT, bold=True))

        try:
            tools = json.loads(tools_json)
        except (json.JSONDecodeError, TypeError):
            tools = []

        if tools:
            for i, tool in enumerate(tools, 1):
                content.append(f"  {i}. {tool}\n", style=Style(color=ThemeColors.DIM))
        else:
            content.append("  （无工具调用）\n", style=Style(color=ThemeColors.DIM))

        content.append("\n输出摘要:\n", style=Style(color=ThemeColors.ACCENT, bold=True))
        content.append(f"  {summary}", style=Style(color=ThemeColors.FG))
        if len(summary) >= 300:
            content.append("...", style=Style(color=ThemeColors.DIM))

        panel = Panel(
            content,
            title=f"[bold]{label}[/bold]",
            title_align="left",
            border_style=Style(color=ThemeColors.ACCENT),
            padding=(0, 2),
        )
        self.console.print(panel)

    def _display_discussion_detail(self, message: str):
        """
        Display discussion round contribution from an agent.

        Expected message format: DISCUSSION_DETAIL|{label}|{comment_summary}
        """
        if self.status_manager:
            self.status_manager.clear()

        parts = message.split("|", 2)
        if len(parts) < 3:
            return

        _, label, comment = parts[0], parts[1], parts[2]

        content = Text()
        content.append(comment, style=Style(color=ThemeColors.FG))
        if len(comment) >= 300:
            content.append("...", style=Style(color=ThemeColors.DIM))

        panel = Panel(
            content,
            title=f"[bold]{label} 评审意见[/bold]",
            title_align="left",
            border_style=Style(color=ThemeColors.TOOL_ACCENT),
            padding=(0, 2),
        )
        self.console.print(panel)

    def print_banner(self):
        """Display welcome banner."""
        banner_text = Text()
        banner_text.append(
            "MineIntel", style=Style(color=ThemeColors.ACCENT, bold=True)
        )
        banner_text.append(
            " CLI v1.0", style=Style(color=ThemeColors.SECONDARY, bold=True)
        )
        banner_text.append(
            "\nThe boundaries of searching capabilities are the boundaries of agents.",
            style=Style(color=ThemeColors.DIM),
        )
        banner_text.append(
            "\nPowered by MineIntel",
            style=Style(color=ThemeColors.DIM),
        )

        banner = Panel(
            banner_text,
            border_style=Style(color=ThemeColors.PRIMARY),
            padding=(1, 2),
        )

        self.console.print(banner)

        agent_info = self.service.get_agent_info()
        info_text = Text()
        info_text.append("Agent: ", style=Style(color=ThemeColors.DIM))
        info_text.append(
            f"{agent_info['class']} ({agent_info['type']})",
            style=Style(color=ThemeColors.ACCENT),
        )

        self.console.print(info_text)
        self.console.print(
            Text(
                "Type /help for a list of commands", style=Style(color=ThemeColors.DIM)
            )
        )
        self.console.print()

    def print_help(self):
        """Display help information."""
        help_table = Table(
            title="Available Commands",
            border_style=Style(color=ThemeColors.PRIMARY),
            header_style=Style(color=ThemeColors.ACCENT, bold=True),
            padding=(0, 1),
        )

        help_table.add_column("Command", style=Style(color=ThemeColors.FG))
        help_table.add_column("Description", style=Style(color=ThemeColors.DIM))

        commands_info = [
            ("/help", "Show this help message"),
            ("/quit or /exit", "Exit the CLI"),
            ("/clear", "Clear conversation history"),
            ("/export [path]", "Export conversation to JSON file"),
            ("/config", "Show current agent configuration"),
            ("/reset", "Reset agent with new configuration"),
            ("/model <name>", "Change LLM model"),
            ("/max_tools <n>", "Set max tool call iterations"),
        ]

        for cmd, desc in commands_info:
            help_table.add_row(cmd, desc)

        self.console.print(help_table)

    def parse_structured_response(
        self, response_text: str
    ) -> Optional[Tuple[str, str]]:
        """
        Parse structured response with final_response and tool_tracing tags.

        Args:
            response_text: Raw response text from LLM

        Returns:
            Tuple of (final_response, tool_tracing) if both tags found,
            None if parsing fails
        """
        # Try to extract <final_response> tag
        final_response_match = re.search(
            r"<final_response>\s*(.*?)\s*</final_response>", response_text, re.DOTALL
        )

        # Try to extract <tool_tracing> tag
        tool_tracing_match = re.search(
            r"<tool_tracing>\s*(.*?)\s*</tool_tracing>", response_text, re.DOTALL
        )

        # Check if both tags are present
        if final_response_match and tool_tracing_match:
            final_response = final_response_match.group(1).strip()
            tool_tracing = tool_tracing_match.group(1).strip()
            return (final_response, tool_tracing)

        # If tags are not found, return None to indicate fallback needed
        return None

    def display_response(self, response: AgentResponse):
        """
        Display agent response with markdown rendering and metadata.

        Args:
            response: AgentResponse from service
        """
        # Try to parse structured response
        parsed = self.parse_structured_response(response.answer)

        if parsed:
            # Successfully parsed - display in two separate panels
            final_response, tool_tracing = parsed

            # Display final response
            final_response_md = Markdown(
                final_response, style=Style(color=ThemeColors.FG)
            )
            final_response_panel = Panel(
                final_response_md,
                title="[bold]Final Response[/bold]",
                title_align="left",
                border_style=Style(color=ThemeColors.SECONDARY),
                padding=(0, 1),
            )
            self.console.print(final_response_panel)

            # Display tool tracing
            tool_tracing_md = Markdown(tool_tracing, style=Style(color=ThemeColors.FG))
            tool_tracing_panel = Panel(
                tool_tracing_md,
                title="[bold dim]Tool Tracing[/bold dim]",
                title_align="left",
                border_style=Style(color=ThemeColors.PRIMARY),
                padding=(0, 1),
            )
            self.console.print(tool_tracing_panel)
            self.console.print()
        else:
            # Parse failed - fallback to original strategy
            # Create response panel with markdown
            response_md = Markdown(response.answer, style=Style(color=ThemeColors.FG))

            response_panel = Panel(
                response_md,
                title="MineIntel",
                title_align="left",
                border_style=Style(color=ThemeColors.SECONDARY),
                padding=(0, 1),
            )

            self.console.print(response_panel)
            self.console.print()

    def get_user_input(self) -> Optional[str]:
        """
        Get user input with styled prompt.

        Returns:
            User input string, or None if ESC was pressed to cancel current input
        """
        prompt_text = [
            ("class:prompt", "You"),
            ("class:input", " › "),
        ]

        try:
            user_input: str = self.prompt_session.prompt(
                prompt_text,
                completer=(
                    self.command_completer if self._detect_command_start() else None
                ),
            )

            return user_input.strip()

        except KeyboardInterrupt:
            raise

    def _detect_command_start(self) -> bool:
        """Detect if user is typing a command (starts with /)."""
        return False

    def process_command(self, command: str) -> bool:
        """
        Process special CLI commands.

        Args:
            command: Command string (without the '/' prefix)

        Returns:
            True to continue running, False to exit
        """
        cmd_parts = command.strip().split()
        cmd = cmd_parts[0].lower() if cmd_parts else ""

        if cmd in ["quit", "exit"]:
            self.console.print(
                Text(
                    "\nExiting MineIntel CLI. Goodbye!\n",
                    style=Style(color=ThemeColors.ACCENT),
                )
            )
            return False

        elif cmd == "help":
            self.print_help()
            return True

        elif cmd == "clear":
            self.service.clear_agent_history()
            self.console.print(
                Text(
                    "Conversation history cleared.",
                    style=Style(color=ThemeColors.SUCCESS),
                )
            )
            self.console.print()
            return True

        elif cmd == "export":
            output_path = cmd_parts[1] if len(cmd_parts) > 1 else None
            try:
                result_path = self.service.export_conversation(output_path)
                self.console.print(
                    Text(
                        f"Conversation exported to: {result_path}",
                        style=Style(color=ThemeColors.SUCCESS),
                    )
                )
                self.console.print()
            except Exception as e:
                self.console.print(
                    Text(f"Export failed: {e}", style=Style(color=ThemeColors.ERROR))
                )
                self.console.print()
            return True

        elif cmd == "config":
            self._show_config()
            return True

        elif cmd == "model":
            if len(cmd_parts) < 2:
                self.console.print(
                    Text(
                        f"Current model: {self.service.agent.model_name}",
                        style=Style(color=ThemeColors.INFO),
                    )
                )
                return True

            new_model = cmd_parts[1]
            self.service.update_agent_config(model_name=new_model)
            self.console.print(
                Text(
                    f"Model changed to: {new_model}",
                    style=Style(color=ThemeColors.SUCCESS),
                )
            )
            self.console.print()
            return True

        elif cmd == "max_tools":
            if len(cmd_parts) < 2 or not cmd_parts[1].isdigit():
                self.console.print(
                    Text(
                        f"Current max tools: {self.service.agent.max_tool_call}",
                        style=Style(color=ThemeColors.INFO),
                    )
                )
                return True

            new_max = int(cmd_parts[1])
            self.service.update_agent_config(max_tool_call=new_max)
            self.console.print(
                Text(
                    f"Max tools changed to: {new_max}",
                    style=Style(color=ThemeColors.SUCCESS),
                )
            )
            self.console.print()
            return True

        else:
            self.console.print(
                Text(f"Unknown command: /{cmd}", style=Style(color=ThemeColors.ERROR))
            )
            self.console.print(
                Text(
                    "Type /help for available commands",
                    style=Style(color=ThemeColors.DIM),
                )
            )
            self.console.print()
            return True

    def _show_config(self):
        """Display current agent configuration."""
        config_table = Table(
            title="Current Agent Configuration",
            border_style=Style(color=ThemeColors.PRIMARY),
            header_style=Style(color=ThemeColors.ACCENT, bold=True),
            padding=(0, 1),
        )

        config_table.add_column("Setting", style=Style(color=ThemeColors.FG))
        config_table.add_column("Value", style=Style(color=ThemeColors.DIM))

        agent_info = self.service.get_agent_info()
        config_table.add_row("Agent Type", agent_info["type"])
        config_table.add_row("Agent Class", agent_info["class"])
        config_table.add_row("Agent Name", agent_info["name"])

        if hasattr(self.service.agent, "model_name"):
            config_table.add_row("Model", self.service.agent.model_name)
        if hasattr(self.service.agent, "max_tool_call"):
            config_table.add_row("Max Tools", str(self.service.agent.max_tool_call))

        self.console.print(config_table)
        self.console.print()

    def _prompt_discipline(self):
        """
        Prompt user to select their professional discipline.
        Uses arrow keys (↑↓) to navigate and Enter to confirm.
        Only selecting '其他' allows custom text input.
        Sets self.discipline with the user's choice.
        """
        self.console.print(
            Text("请选择你的专业方向：", style=Style(color=ThemeColors.ACCENT))
        )

        options = [
            "计算机技术",
            "电气工程及其自动化",
            "电子信息工程",
            "机械工程",
            "能源与动力工程",
            "其他（自定义输入）",
        ]
        selected_index = [0]

        def get_text():
            lines = []
            for i, opt in enumerate(options):
                if i == selected_index[0]:
                    lines.append(("class:selected", f"  > {opt}\n"))
                else:
                    lines.append(("", f"    {opt}\n"))
            return FormattedText(lines)

        control = FormattedTextControl(get_text)
        window = Window(content=control, height=D(min=1, max=len(options)))

        kb = KB()

        @kb.add("up")
        def _up(event):
            selected_index[0] = (selected_index[0] - 1) % len(options)

        @kb.add("down")
        def _down(event):
            selected_index[0] = (selected_index[0] + 1) % len(options)

        @kb.add("enter")
        def _confirm(event):
            event.app.exit(result=selected_index[0])

        @kb.add("escape")
        def _cancel(event):
            event.app.exit(result=None)

        style = PromptStyle.from_dict({
            "": "#FFFFFF",
            "selected": "#FFFFFF bold",
        })

        app = Application(
            layout=Layout(HSplit([window])),
            key_bindings=kb,
            style=style,
            full_screen=False,
        )

        result = app.run()

        if result is None:
            self.discipline = "计算机技术"
        elif result == len(options) - 1:
            # "其他" selected - ask for custom input
            self.console.print(
                Text(
                    "请输入你的专业方向：",
                    style=Style(color=ThemeColors.ACCENT),
                )
            )
            custom = self.get_user_input()
            if custom and custom.strip():
                self.discipline = custom.strip()
            else:
                self.discipline = "计算机技术"
        else:
            self.discipline = options[result]

        self.console.print()
        self.console.print(
            Text(
                f"当前专业方向：{self.discipline}",
                style=Style(color=ThemeColors.SUCCESS),
            )
        )
        self.console.print()

    def _prompt_competition(self):
        """
        Prompt user to select competition type.
        Uses arrow keys (↑↓) to navigate and Enter to confirm.
        Sets self.competition with the user's choice.
        """
        self.console.print(
            Text("请选择参加的比赛类型：", style=Style(color=ThemeColors.ACCENT))
        )

        options = [
            "大学生创新创业训练计划（大创）",
            '"挑战杯" 全国大学生课外学术科技作品竞赛 / 创业计划竞赛',
            "中国国际大学生创新大赛",
        ]
        selected_index = [0]

        def get_text():
            lines = []
            for i, opt in enumerate(options):
                if i == selected_index[0]:
                    lines.append(("class:selected", f"  > {opt}\n"))
                else:
                    lines.append(("", f"    {opt}\n"))
            return FormattedText(lines)

        control = FormattedTextControl(get_text)
        window = Window(content=control, height=D(min=1, max=len(options)))

        kb = KB()

        @kb.add("up")
        def _up(event):
            selected_index[0] = (selected_index[0] - 1) % len(options)

        @kb.add("down")
        def _down(event):
            selected_index[0] = (selected_index[0] + 1) % len(options)

        @kb.add("enter")
        def _confirm(event):
            event.app.exit(result=selected_index[0])

        @kb.add("escape")
        def _cancel(event):
            event.app.exit(result=None)

        style = PromptStyle.from_dict({
            "": "#FFFFFF",
            "selected": "#FFFFFF bold",
        })

        app = Application(
            layout=Layout(HSplit([window])),
            key_bindings=kb,
            style=style,
            full_screen=False,
        )

        result = app.run()

        if result is not None:
            self.competition = options[result]

        self.console.print()
        self.console.print(
            Text(
                f"当前比赛类型：{self.competition}",
                style=Style(color=ThemeColors.SUCCESS),
            )
        )
        self.console.print()

    def _prompt_future_plan(self):
        """
        Prompt user to select future plan (升学/就业).
        Uses arrow keys (↑↓) to navigate and Enter to confirm.
        Sets self.future_plan with the user's choice.
        """
        self.console.print(
            Text("请选择你的未来规划：", style=Style(color=ThemeColors.ACCENT))
        )

        options = ["升学", "就业"]
        selected_index = [0]

        def get_text():
            lines = []
            for i, opt in enumerate(options):
                if i == selected_index[0]:
                    lines.append(("class:selected", f"  > {opt}\n"))
                else:
                    lines.append(("", f"    {opt}\n"))
            return FormattedText(lines)

        control = FormattedTextControl(get_text)
        window = Window(content=control, height=D(min=1, max=len(options)))

        kb = KB()

        @kb.add("up")
        def _up(event):
            selected_index[0] = (selected_index[0] - 1) % len(options)

        @kb.add("down")
        def _down(event):
            selected_index[0] = (selected_index[0] + 1) % len(options)

        @kb.add("enter")
        def _confirm(event):
            event.app.exit(result=selected_index[0])

        @kb.add("escape")
        def _cancel(event):
            event.app.exit(result=None)

        style = PromptStyle.from_dict({
            "": "#FFFFFF",
            "selected": "#FFFFFF bold",
        })

        app = Application(
            layout=Layout(HSplit([window])),
            key_bindings=kb,
            style=style,
            full_screen=False,
        )

        result = app.run()

        if result is not None:
            self.future_plan = options[result]

        self.console.print()
        self.console.print(
            Text(
                f"当前未来规划：{self.future_plan}",
                style=Style(color=ThemeColors.SUCCESS),
            )
        )
        self.console.print()

    def _prompt_grade(self):
        """
        Prompt user to select their grade level.
        Uses arrow keys (↑↓) to navigate and Enter to confirm.
        Sets self.grade with the user's choice.
        """
        options = ["大一", "大二", "大三", "大四", "研究生及以上"]
        selected = self._prompt_selection("请选择你的年级：", options)
        if selected is not None:
            self.grade = selected

        self.console.print(
            Text(
                f"当前年级：{self.grade}",
                style=Style(color=ThemeColors.SUCCESS),
            )
        )
        self.console.print()

    def _prompt_selection(self, title: str, options: List[str]) -> Optional[str]:
        """
        Generic arrow-key selection prompt.

        Args:
            title: The question/title text to display.
            options: List of option strings to choose from.

        Returns:
            The selected option string, or None if cancelled (Escape).
        """
        self.console.print(
            Text(title, style=Style(color=ThemeColors.ACCENT))
        )

        selected_index = [0]

        def get_text():
            lines = []
            for i, opt in enumerate(options):
                if i == selected_index[0]:
                    lines.append(("class:selected", f"  > {opt}\n"))
                else:
                    lines.append(("", f"    {opt}\n"))
            return FormattedText(lines)

        control = FormattedTextControl(get_text)
        window = Window(content=control, height=D(min=1, max=len(options)))

        kb = KB()

        @kb.add("up")
        def _up(event):
            selected_index[0] = (selected_index[0] - 1) % len(options)

        @kb.add("down")
        def _down(event):
            selected_index[0] = (selected_index[0] + 1) % len(options)

        @kb.add("enter")
        def _confirm(event):
            event.app.exit(result=selected_index[0])

        @kb.add("escape")
        def _cancel(event):
            event.app.exit(result=None)

        style = PromptStyle.from_dict({
            "": "#FFFFFF",
            "selected": "#FFFFFF bold",
        })

        app = Application(
            layout=Layout(HSplit([window])),
            key_bindings=kb,
            style=style,
            full_screen=False,
        )

        result = app.run()

        if result is None:
            return None
        return options[result]

    def _call_llm(self, messages: List[Dict]) -> str:
        """
        Call LLM via the existing agent client and return raw content string.

        Args:
            messages: List of message dicts, e.g.
                      [{"role": "system", "content": "..."},
                       {"role": "user", "content": "..."}]

        Returns:
            The assistant's response content string.
        """
        agent = self.service.agent
        completion = agent.client.chat.completions.create(
            model=agent.model_name,
            messages=messages,
        )
        return completion.choices[0].message.content.strip()

    def _run_tech_survey(self):
        """
        Run a dynamic, multi-round tech-skill survey powered by LLM.

        Uses the user's discipline, competition, and future_plan as context
        to generate relevant questions.  Runs up to 5 rounds until the LLM
        considers the tech profile complete.
        """
        self.console.print()
        self.console.print(
            Panel(
                "正在生成技术栈调查问卷，请稍候...",
                border_style=Style(color=ThemeColors.PRIMARY),
            )
        )

        # ── Build system prompt ──────────────────────────────────────
        system_prompt = f"""你是一个技术栈调查问卷生成器。

用户背景信息：
- 年级：{self.grade}
- 专业方向：{self.discipline}
- 参赛类型：{self.competition}
- 未来规划：{self.future_plan}

请根据用户的专业方向、参赛类型、未来规划和年级，生成技术栈摸底调查问卷。

规则：
1. 每轮生成 3-5 道选择题，每题提供 4 个选项
2. 题目应围绕该专业+竞赛组合的核心技术栈
3. **重要**：根据年级调整题目难度和提问方向：
   - 大一/大二：问基础入门层面的问题，如学过哪些课程、用过哪些工具、对哪些方向感兴趣，避免使用过于专业的术语
   - 大三/大四：可以问具体技术栈掌握程度、项目经验、框架使用情况
   - 研究生及以上：可以深入问研究方向、论文相关技术、高级工具和框架
4. 根据用户的回答决定是否需要追问下一轮
5. 最多进行 5 轮调查
6. 当你认为已经充分了解用户的技术栈时，设置 finished 为 true 并给出 summary

你必须严格按以下 JSON 格式输出（不要输出任何其他内容）：

{{"round": 1, "questions": [{{"id": "q1", "question": "问题文本", "options": ["选项A", "选项B", "选项C", "选项D"]}}, ...], "finished": false}}

当调查结束时输出：
{{"round": N, "questions": [], "finished": true, "summary": "用户技术栈画像摘要"}}"""

        conversation: List[Dict] = [
            {"role": "system", "content": system_prompt},
        ]

        all_answers: List[Dict] = []
        max_rounds = 5
        survey_round = 0

        for _ in range(max_rounds):
            # ── Call LLM ──────────────────────────────────────────
            try:
                raw = self._call_llm(conversation)
            except Exception as e:
                self.console.print(
                    Text(f"问卷生成失败：{e}", style=Style(color=ThemeColors.ERROR))
                )
                return

            # ── Parse JSON (tolerant of markdown fences) ─────────
            text = raw
            fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            if fence_match:
                text = fence_match.group(1).strip()

            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                self.console.print(
                    Text(
                        f"问卷解析失败，原始返回：\n{raw[:200]}",
                        style=Style(color=ThemeColors.ERROR),
                    )
                )
                return

            if data.get("finished", False):
                summary = data.get("summary", "已完成技术栈调查。")
                self.tech_profile["summary"] = summary
                break

            questions = data.get("questions", [])
            if not questions:
                break

            survey_round += 1
            self.console.print()
            self.console.print(
                Text(
                    f"── 第 {survey_round} 轮技术栈调查 ──",
                    style=Style(color=ThemeColors.ACCENT, bold=True),
                )
            )
            self.console.print()

            round_answers: List[Dict] = []
            for q in questions:
                question_text = q.get("question", "")
                options = q.get("options", [])
                if not question_text or not options:
                    continue

                self.console.print(
                    Text(question_text, style=Style(color=ThemeColors.FG))
                )
                answer = self._prompt_selection("", options)
                if answer is None:
                    answer = options[0]
                round_answers.append({
                    "question": question_text,
                    "answer": answer,
                })
                self.console.print(
                    Text(
                        f"  已选：{answer}",
                        style=Style(color=ThemeColors.DIM),
                    )
                )
                self.console.print()

            all_answers.extend(round_answers)

            # ── Feed answers back to LLM ──────────────────────────
            answers_text = "\n".join(
                f"Q: {a['question']}\nA: {a['answer']}" for a in round_answers
            )
            conversation.append({
                "role": "user",
                "content": f"以下是用户第 {survey_round} 轮的回答：\n{answers_text}\n\n请根据回答决定是否需要继续追问，按要求的 JSON 格式回复。",
            })
            conversation.append({
                "role": "assistant",
                "content": raw,
            })

        # ── Generate tech stack capability report ────────────────
        self.console.print()
        self.console.print(
            Panel(
                "正在生成用户技术栈能力报告，请稍候...",
                border_style=Style(color=ThemeColors.PRIMARY),
            )
        )

        answers_summary = "\n".join(
            f"Q: {a['question']}\nA: {a['answer']}" for a in all_answers
        )
        report_prompt = f"""根据以下用户的全部调查回答，生成一份详细的「用户技术栈能力画像报告」。

用户背景：{self.grade} · {self.discipline} · {self.competition} · {self.future_plan}

全部问答记录：
{answers_summary}

请按以下结构生成报告（使用 Markdown 格式）：

## 用户技术栈能力画像

### 基本信息
- 年级 / 专业 / 竞赛类型 / 未来规划

### 已掌握技术
- 列出用户已掌握或正在学习的技术、工具、语言等，分门别类

### 技术能力评估
- 对用户各项技术能力进行简短评估（熟练/了解/未接触）

### 待提升方向
- 根据所选竞赛和未来规划，列出建议重点学习的技术方向

### 推荐学习路径
- 给出一条从当前水平到竞赛/升学目标的简要学习路径建议"""

        try:
            report = self._call_llm([
                {"role": "system", "content": "你是一个技术顾问，擅长根据学生的技术背景生成专业的能力画像报告。"},
                {"role": "user", "content": report_prompt},
            ])
            self.tech_profile["report"] = report
        except Exception as e:
            self.console.print(
                Text(f"报告生成失败：{e}", style=Style(color=ThemeColors.ERROR))
            )
            return

        # ── Show report ───────────────────────────────────────────
        self.console.print()
        self.console.print(
            Text(
                "── 技术栈调查完成 ──",
                style=Style(color=ThemeColors.SUCCESS, bold=True),
            )
        )
        if self.tech_profile.get("report"):
            self.console.print(
                Panel(
                    Markdown(self.tech_profile["report"]),
                    title="用户技术栈能力画像",
                    border_style=Style(color=ThemeColors.SUCCESS),
                )
            )
        self.console.print()

    def _generate_and_prompt_direction(self) -> Optional[str]:
        """
        LLM generates 4 research directions based on user profile,
        then user selects one (or inputs custom direction).
        Returns the selected research direction string, or None on failure.
        """
        self.console.print()
        self.console.print(
            Panel(
                "正在根据你的技术栈画像生成推荐研究方向，请稍候...",
                border_style=Style(color=ThemeColors.PRIMARY),
            )
        )

        report_text = self.tech_profile.get("report", "")

        prompt = f"""根据以下用户的技术栈能力画像，推荐 4 个适合的研究方向。

用户背景：{self.grade} · {self.discipline} · {self.competition} · {self.future_plan}

用户技术栈能力画像：
{report_text}

要求：
1. 推荐的方向要结合用户的技术栈水平、竞赛类型和未来规划
2. 每个方向用简短的一行描述（10-20字），不要太长
3. 输出严格 JSON 格式，不要输出任何其他内容

格式：{{"directions": ["方向1", "方向2", "方向3", "方向4"]}}"""

        try:
            raw = self._call_llm([
                {"role": "system", "content": "你是一个研究方向的推荐专家。"},
                {"role": "user", "content": prompt},
            ])
        except Exception as e:
            self.console.print(
                Text(f"方向生成失败：{e}", style=Style(color=ThemeColors.ERROR))
            )
            return None

        # ── Parse directions ─────────────────────────────────────
        text = raw
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if fence_match:
            text = fence_match.group(1).strip()

        try:
            data = json.loads(text)
            directions = data.get("directions", [])
        except json.JSONDecodeError:
            self.console.print(
                Text(f"方向解析失败，原始返回：\n{raw[:200]}",
                     style=Style(color=ThemeColors.ERROR))
            )
            return None

        if not directions:
            self.console.print(
                Text("未生成有效的研究方向", style=Style(color=ThemeColors.ERROR))
            )
            return None

        # ── Add "其他" option ────────────────────────────────────
        all_options = directions + ["其他（自定义输入）"]

        self.console.print()
        self.console.print(
            Text(
                "── 推荐研究方向 ──",
                style=Style(color=ThemeColors.ACCENT, bold=True),
            )
        )
        self.console.print()

        selected = self._prompt_selection("请选择你感兴趣的研究方向：", all_options)

        if selected is None:
            return None

        if selected == "其他（自定义输入）":
            self.console.print(
                Text(
                    "请输入你想研究的方向：",
                    style=Style(color=ThemeColors.ACCENT),
                )
            )
            custom = self.get_user_input()
            if custom and custom.strip():
                selected = custom.strip()
            else:
                self.console.print(
                    Text("输入为空，将使用第一个推荐方向",
                         style=Style(color=ThemeColors.WARNING))
                )
                selected = directions[0]

        self.console.print()
        self.console.print(
            Text(
                f"当前研究方向：{selected}",
                style=Style(color=ThemeColors.SUCCESS),
            )
        )
        self.console.print()
        return selected

    def run(self):
        """
        Main CLI loop.

        This method runs the interactive REPL until the user exits.
        """
        self.running = True
        self.cancel_requested = False

        # Display banner
        self.print_banner()

        # Prompt for professional discipline
        self._prompt_discipline()

        # Prompt for competition type
        self._prompt_competition()

        # Prompt for future plan
        self._prompt_future_plan()

        # Prompt for grade level
        self._prompt_grade()

        # Dynamic tech survey
        self._run_tech_survey()

        # Generate and select research direction, then trigger initial search
        direction = self._generate_and_prompt_direction()
        if direction:
            self.console.print(
                Panel(
                    direction,
                    title="研究方向",
                    title_align="left",
                    border_style=Style(color=ThemeColors.PRIMARY),
                    padding=(0, 1),
                )
            )
            try:
                request = AgentRequest(
                    prompt=direction,
                    metadata={
                        "discipline": self.discipline,
                        "competition": self.competition,
                        "future_plan": self.future_plan,
                        "grade": self.grade,
                        "tech_profile": self.tech_profile,
                    },
                )
                response = self.service.process_request_sync(request)
                self.display_response(response)
            except KeyboardInterrupt:
                if self.status_manager:
                    self.status_manager.clear()
                self.console.print()
                self.console.print(
                    Text("Operation cancelled.", style=Style(color=ThemeColors.WARNING))
                )

        # Main loop
        while self.running:
            try:
                user_input = self.get_user_input()
                # Handle ESC key (returns None)
                if user_input is None or user_input == "^[":
                    self.console.print(
                        Text("[Cancelled]", style=Style(color=ThemeColors.DIM))
                    )
                    self.console.print()
                    continue

                # Handle empty input
                if not user_input:
                    continue

                # Check for special commands
                if user_input.startswith("/"):
                    self.running = self.process_command(user_input[1:])
                    continue

                # Display user message
                user_panel = Panel(
                    user_input,
                    title="You",
                    title_align="left",
                    border_style=Style(color=ThemeColors.PRIMARY),
                    padding=(0, 1),
                )
                self.console.print(user_panel)

                # Process request - allow interruption via Ctrl+C
                try:
                    request = AgentRequest(
                        prompt=user_input,
                        metadata={
                            "discipline": self.discipline,
                            "competition": self.competition,
                            "future_plan": self.future_plan,
                            "grade": self.grade,
                            "tech_profile": self.tech_profile,
                        },
                    )
                    response = self.service.process_request_sync(request)
                    self.display_response(response)

                except KeyboardInterrupt:
                    try:
                        if self.status_manager:
                            self.status_manager.clear()
                    except:
                        pass

                    self.console.print()
                    self.console.print(
                        Text(
                            "Operation cancelled.",
                            style=Style(color=ThemeColors.WARNING),
                        )
                    )
                    self.console.print()
                    continue

                except Exception as e:
                    try:
                        if self.status_manager:
                            self.status_manager.clear()
                    except:
                        pass

                    self.console.print()
                    self.console.print(
                        Text(f"Error: {e}", style=Style(color=ThemeColors.ERROR))
                    )
                    self.logger.error(f"Request error: {e}", exc_info=True)

            except KeyboardInterrupt:
                self.console.print("\n\n")
                self.console.print(
                    Text(
                        "Exiting MineIntel CLI. Goodbye!",
                        style=Style(color=ThemeColors.ACCENT),
                    )
                )
                self.console.print()
                self.running = False
                break

            except Exception as e:
                self.console.print(
                    Text(
                        f"\nUnexpected error: {e}", style=Style(color=ThemeColors.ERROR)
                    )
                )
                self.logger.error(f"Unexpected error: {e}", exc_info=True)
                self.running = False
