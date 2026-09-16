"""Phase 15, Sub-phase 3: run the FastAPI backend.

    python run_api.py
    python run_api.py --port 8080
    # or, equivalently, the standard uvicorn invocation:
    uvicorn src.api.app:app --reload

See src/api/app.py for the actual endpoints and design notes.
"""
import argparse

import uvicorn


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase 15: run the Semantic Codebase Cartography API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Auto-reload on source changes (development only).")
    args = parser.parse_args(argv)

    uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
