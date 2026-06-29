#!/usr/bin/env python3
"""Bot Factory — Quick Launch Script.

Usage:
    python run.py              # Start API server
    python run.py --dev        # Start with hot reload
    python run.py --check      # Verify setup without starting
"""

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_setup():
    """Verify project setup."""
    issues = []

    # Check .env exists
    if not ROOT.joinpath(".env").exists():
        issues.append("⚠️  .env file not found — copy .env.example to .env and fill in your API keys")

    # Check Python version
    py_ver = sys.version_info
    if py_ver < (3, 11):
        issues.append(f"⚠️  Python 3.11+ required, found {py_ver.major}.{py_ver.minor}")

    # Check key files
    for f in ["src/main.py", "src/config.py", "src/llm/router.py"]:
        if not ROOT.joinpath(f).exists():
            issues.append(f"❌ Missing critical file: {f}")

    # Check parsers migrated
    parsers_dir = ROOT / "src" / "parsers"
    if not parsers_dir.exists() or not list(parsers_dir.glob("*.py")):
        issues.append("❌ Parsers not found — run Phase 0 migration first")

    # Print results
    print("=" * 50)
    print("  Bot Factory — Setup Check")
    print("=" * 50)

    if issues:
        print("\nIssues found:\n")
        for i in issues:
            print(f"  {i}")
    else:
        print("\n  ✅ All checks passed!")

    print(f"\n  Python: {sys.version}")
    print(f"  Project root: {ROOT}")
    print(f"  Exes dir: {ROOT / 'exes'}")

    # Check Docker
    try:
        result = subprocess.run(["docker", "--version"], capture_output=True, text=True)
        print(f"  Docker: {result.stdout.strip()}")
    except FileNotFoundError:
        print("  Docker: not found (needed for PostgreSQL)")

    print()
    return len(issues) == 0


def start_server(dev: bool = False):
    """Start the API server."""
    import uvicorn

    # Ensure .env is loaded
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    print("Starting Bot Factory API...")
    print(f"  Swagger UI: http://localhost:8000/docs")
    print(f"  Chat Widget: http://localhost:8000/api/v1/widget/chat")
    print()

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=dev,
        log_level="info",
    )


if __name__ == "__main__":
    dev_mode = "--dev" in sys.argv
    check_only = "--check" in sys.argv

    if check_only:
        ok = check_setup()
        sys.exit(0 if ok else 1)

    check_setup()
    start_server(dev=dev_mode)
