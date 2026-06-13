#!/usr/bin/env python3
"""
MineIntel CLI - Interactive command-line interface for Agent inference.

This is the simplified entry point that delegates all logic to the backend layer.
"""

import sys
import os
import time
import socket
import subprocess
import atexit
import traceback
import yaml
from pathlib import Path
from rich.console import Console
from rich.text import Text
from rich.panel import Panel
from rich.style import Style

from ui.theme import ThemeColors
from backend.cli_backend import CLIBackend
from config.config_loader import Config

# Tracks background service processes for cleanup on exit
_backend_processes: list = []


def _get_portable_python() -> str:
    """Return the absolute path to the portable Python interpreter (frozen mode)."""
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        python_exe = os.path.join(exe_dir, "python_env", "Scripts", "python.exe")
        if os.path.isfile(python_exe):
            return python_exe
    return sys.executable


def _is_port_in_use(port: int) -> bool:
    """Check if a port is already bound (service already running)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1)
    try:
        sock.bind(("127.0.0.1", port))
        return False
    except OSError:
        return True
    finally:
        sock.close()


def _wait_for_service(port: int, timeout: int = 30, name: str = "service") -> bool:
    """Poll a service's /health endpoint until it responds or timeout."""
    import urllib.request
    import urllib.error

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    return False


def start_backend_services(project_root: str, config_path: str, console: Console):
    """Start RAG and IPython backend services as background subprocesses.

    In frozen (packaged) mode the portable Python is used; in development
    mode the current interpreter is used.  If a service port is already
    occupied the service is skipped (assumed to be running already).
    """
    python_exe = _get_portable_python()

    # Load the relevant port numbers from config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    rag_port = cfg.get("tool_backend", {}).get("rag_port", 39257)
    ipython_port = cfg.get("tool_backend", {}).get("ipython_port", 39256)

    services = [
        {
            "name": "RAG Service",
            "script": os.path.join(project_root, "backend", "tool_backend", "rag_service.py"),
            "port": rag_port,
        },
        {
            "name": "IPython Service",
            "script": os.path.join(project_root, "backend", "tool_backend", "ipython_service.py"),
            "port": ipython_port,
        },
    ]

    for svc in services:
        port = svc["port"]
        name = svc["name"]
        script = svc["script"]

        if _is_port_in_use(port):
            console.print(
                Text(f"  [skip] {name} (port {port}) already running", style=Style(color="yellow"))
            )
            continue

        if not os.path.isfile(script):
            console.print(
                Text(f"  [warn] {name} script not found: {script}", style=Style(color="yellow"))
            )
            continue

        console.print(
            Text(f"  [start] {name} on port {port} ...", style=Style(color="cyan"))
        )

        proc = subprocess.Popen(
            [python_exe, script],
            cwd=project_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        _backend_processes.append(proc)

        if _wait_for_service(port, timeout=30, name=name):
            console.print(
                Text(f"  [ok] {name} ready (port {port})", style=Style(color="green"))
            )
        else:
            console.print(
                Text(
                    f"  [fail] {name} did not respond in time (port {port})",
                    style=Style(color="red"),
                )
            )


def stop_backend_services():
    """Terminate all background service processes started by start_backend_services."""
    for proc in _backend_processes:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def get_project_root() -> str:
    """Resolve the project root directory.

    When running as a PyInstaller bundle (sys.frozen), project files are
    located at <exe_dir>/project/.  Otherwise the current working directory
    is used.
    """
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.dirname(sys.executable), "project")
    return os.path.dirname(os.path.abspath(__file__))


def print_logo(console: Console):
    """Display beautiful MineIntel logo with ASCII art."""
    logo_art = """
    ███╗   ███╗██╗███╗   ██╗███████╗██╗███╗   ██╗████████╗███████╗██╗     
    ████╗ ████║██║████╗  ██║██╔════╝██║████╗  ██║╚══██╔══╝██╔════╝██║     
    ██╔████╔██║██║██╔██╗ ██║█████╗  ██║██╔██╗ ██║   ██║   █████╗  ██║     
    ██║╚██╔╝██║██║██║╚██╗██║██╔══╝  ██║██║╚██╗██║   ██║   ██╔══╝  ██║     
    ██║ ╚═╝ ██║██║██║ ╚████║███████╗██║██║ ╚████║   ██║   ███████╗███████╗
    ╚═╝     ╚═╝╚═╝╚═╝  ╚═══╝╚══════╝╚═╝╚═╝  ╚═══╝   ╚═╝   ╚══════╝╚══════╝
                                                                          
"""

    logo_text = Text()
    logo_text.append(logo_art, style=Style(color=ThemeColors.ACCENT, bold=True))

    logo_panel = Panel(
        logo_text,
        border_style=Style(color=ThemeColors.PRIMARY),
        padding=(1, 2),
        title="[bold]矿小智 MineIntel[/bold]",
        title_align="right",
    )

    console.print(logo_panel)


def load_agent_config(config_path: str, project_root: str) -> tuple:
    """
    Load agent configuration from YAML file.

    Args:
        config_path: Path to configuration file
        project_root: Project root directory for resolving relative paths

    Returns:
        Tuple of (agent_type, agent_config)
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    if "agent" not in config_data:
        raise ValueError(f"Missing 'agent' section in {config_path}")

    agent_config = config_data["agent"]

    # Load system prompt — resolve relative to project root
    system_prompt_path = agent_config.get("system_prompt_path", None)
    if system_prompt_path:
        if not os.path.isabs(system_prompt_path):
            system_prompt_path = os.path.join(project_root, system_prompt_path)
        with open(system_prompt_path, "r", encoding="utf-8") as file:
            system_prompt = file.read()
    else:
        system_prompt = "You are a helpful assistant"

    # Resolve server_config_path relative to project root
    server_config_path = agent_config.get("server_config_path", "config/config.yaml")
    if not os.path.isabs(server_config_path):
        server_config_path = os.path.join(project_root, server_config_path)

    # Build final configuration
    final_config = {
        "name": agent_config.get("name", "MineIntel"),
        "model_name": agent_config.get("model_name", "deepseek-chat"),
        "max_tool_call": agent_config.get("max_tool_call", 5),
        "server_config_path": server_config_path,
        "system_prompt": system_prompt,
    }

    # Add optional API configuration from environment
    base_url = os.getenv("BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")

    if base_url:
        final_config["base_url"] = base_url
    if api_key:
        final_config["api_key"] = api_key

    agent_type = agent_config.get("type", "mcp_base_agent")
    # * cli is not async, thus mcp_async_agent is forbidden
    if agent_type == "mcp_async_agent":
        print("Warning: mcp_async_agent is not suitable for cli_frontend, use `mcp_base_agent` instead.")
        agent_type = "mcp_base_agent"

    return agent_type, final_config


def main():
    """
    Entry point for the CLI.

    Usage:
        python cli.py [config_path]

    Args:
        config_path: Optional path to YAML configuration file.
                    Defaults to config/config.yaml if not provided.
    """
    project_root = get_project_root()

    # When packaged, set CWD to project root so relative paths work everywhere
    if getattr(sys, "frozen", False):
        os.chdir(project_root)

    # Parse command line arguments — resolve config path relative to project root
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/config.yaml"
    if not os.path.isabs(config_path):
        config_path = os.path.join(project_root, config_path)

    # Initialize console
    console = Console()

    try:
        # Initialize global Config singleton
        # This is required for backward compatibility with modules that use Config.get_instance()
        global_config = Config(config_file_path=config_path)
        global_config.load_config(override=True)

        # Print logo
        print_logo(console)

        # Auto-start backend services (RAG + IPython)
        atexit.register(stop_backend_services)
        start_backend_services(project_root, config_path, console)

        # Load configuration
        agent_type, agent_config = load_agent_config(config_path, project_root)

        # Create and run CLI backend
        backend = CLIBackend(
            agent_type=agent_type, agent_config=agent_config, console=console
        )
        backend.run()

    except KeyboardInterrupt as e:
        stop_backend_services()
        console.print(Text(f"KEYBOARD INTERRUPT", style=Style(color="red")))
        sys.exit(0)

    except FileNotFoundError as e:
        console.print(Text(f"\nError: {e}", style=Style(color="red")))
        sys.exit(1)

    except ValueError as e:
        console.print(Text(f"\nConfiguration Error: {e}", style=Style(color="red")))
        sys.exit(1)

    except Exception as e:
        console.print(Text(f"\nFatal error: {e}", style=Style(color="red")))
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
