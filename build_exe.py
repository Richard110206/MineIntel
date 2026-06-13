#!/usr/bin/env python3
"""
MineIntel Build Script

Packages the CLI application into a portable folder-mode distribution:

    MineIntel/
    ├── MineIntel.exe          (PyInstaller entry point)
    ├── _internal/             (PyInstaller runtime)
    ├── python_env/            (Portable Python venv with all dependencies)
    ├── project/               (Source code, config, data, models)
    ├── start.bat              (Convenience launcher)
    └── README.txt

Usage:
    python build_exe.py

Prerequisites:
    - Python 3.12+ with PyInstaller installed:
        pip install pyinstaller
    - The project's pyproject.toml dependencies will be installed into
      the portable venv automatically.
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DIST_DIR = PROJECT_ROOT / "dist" / "MineIntel"
SPEC_FILE = PROJECT_ROOT / "MineIntel.spec"
DIST_PARENT = PROJECT_ROOT / "dist"

# Directories to copy into project/
COPY_DIRS = [
    "agents",
    "backend",
    "config",
    "core",
    "memory",
    "mcp_server",
    "prompts",
    "services",
    "tools",
    "ui",
]

# Data directories to copy into project/
COPY_DATA_DIRS = [
    "data",
    "models",
]

# Files to copy into project/ (relative to project root)
COPY_FILES = [
    "pyproject.toml",
]

# Python packages to exclude from the PyInstaller exe itself
# (they are only needed by MCP server subprocesses via portable Python)
EXCLUDE_PACKAGES = [
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "sentence_transformers",
    "txtai",
    "playwright",
    "IPython",
    "notebook",
    "jupyter",
]


def run(cmd, **kwargs):
    """Run a subprocess command and print output."""
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, **kwargs)
    if result.returncode != 0:
        print(f"  Command failed with exit code {result.returncode}")
        sys.exit(1)
    return result


def clean_dist():
    """Remove previous build artifacts."""
    if DIST_PARENT.exists():
        print("[1/5] Cleaning previous build...")
        # On Windows, use rd command to avoid file-lock issues
        if sys.platform == "win32":
            subprocess.run(f'rmdir /s /q "{DIST_PARENT}"', shell=True, check=False)
        else:
            shutil.rmtree(DIST_PARENT, ignore_errors=True)
    else:
        print("[1/5] No previous build to clean.")


def create_portable_venv():
    """Create a portable Python venv with all project dependencies."""
    venv_dir = DIST_DIR / "python_env"
    print(f"[3/5] Creating portable Python venv at {venv_dir}...")

    run(f'python -m venv "{venv_dir}"')

    python_exe = venv_dir / "Scripts" / "python.exe"
    pyproject = PROJECT_ROOT / "pyproject.toml"

    # Upgrade pip and install setuptools first
    print("[3/5] Upgrading pip and installing setuptools...")
    run(f'"{python_exe}" -m pip install --upgrade pip setuptools wheel')

    # Install project dependencies — extract from pyproject.toml to avoid
    # setuptools flat-layout discovery errors
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
        pyproject_data = tomllib.load(f)
    deps = pyproject_data.get("project", {}).get("dependencies", [])
    deps_str = " ".join(f'"{d}"' for d in deps)

    print(f"[3/5] Installing {len(deps)} dependencies...")
    run(f'"{python_exe}" -m pip install {deps_str}')


def build_pyinstaller():
    """Run PyInstaller to create the exe."""
    print("[2/5] Building PyInstaller exe...")

    workpath = PROJECT_ROOT / "build" / "pyinstaller"
    run(f'pyinstaller "{SPEC_FILE}" -y --distpath "{DIST_PARENT}" --workpath "{workpath}"')


def copy_project_files():
    """Copy project source, config, data, and model files."""
    project_dest = DIST_DIR / "project"
    print(f"[4/5] Copying project files to {project_dest}...")

    # Copy source directories (exclude __pycache__ and .pyc)
    for d in COPY_DIRS:
        src = PROJECT_ROOT / d
        if src.exists():
            dst = project_dest / d
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            print(f"  Copied {d}/")

    # Skip log/ directory — it causes file-lock issues on rebuild
    log_dir = project_dest / "log"
    if log_dir.exists():
        shutil.rmtree(log_dir, ignore_errors=True)

    # Copy data directories
    for d in COPY_DATA_DIRS:
        src = PROJECT_ROOT / d
        if src.exists():
            dst = project_dest / d
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  Copied {d}/")

    # Copy individual files
    for f in COPY_FILES:
        src = PROJECT_ROOT / f
        if src.exists():
            shutil.copy2(src, project_dest / f)
            print(f"  Copied {f}")


def create_launchers():
    """Create start.bat and README.txt."""
    print("[5/5] Creating launchers...")

    # start.bat
    bat_content = """\
@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0"
MineIntel.exe
if errorlevel 1 (
    echo.
    echo 程序运行出错，按任意键退出...
    pause >nul
)
"""
    bat_path = DIST_DIR / "start.bat"
    bat_path.write_text(bat_content, encoding="utf-8")
    print("  Created start.bat")

    # README.txt
    readme_content = """\
 MineIntel (矿小智) — 智能科研助手
==========================================

使用方法:
  双击 start.bat 启动程序

首次使用:
  1. 打开 project/config/config.yaml
  2. 在 env 部分填入你的 API 密钥 (OPENAI_API_KEY, SERPER_API_KEY 等)
  3. 保存后重新运行

目录说明:
  MineIntel.exe    - 主程序
  python_env/      - Python 运行环境 (勿删)
  project/         - 项目文件、配置、数据、模型
  start.bat        - 启动脚本
"""
    readme_path = DIST_DIR / "README.txt"
    readme_path.write_text(readme_content, encoding="utf-8")
    print("  Created README.txt")


def main():
    print("=" * 50)
    print("  MineIntel Build Script")
    print("=" * 50)
    print()

    clean_dist()
    build_pyinstaller()
    create_portable_venv()
    copy_project_files()
    create_launchers()

    print()
    print("=" * 50)
    print(f"  Build complete!")
    print(f"  Output: {DIST_DIR}")
    print(f"  Launch: {DIST_DIR / 'start.bat'}")
    print("=" * 50)


if __name__ == "__main__":
    main()
