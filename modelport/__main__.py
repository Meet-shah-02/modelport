"""Run the local demo. No configurable public bind address."""

import argparse
import uvicorn


def main():
    parser = argparse.ArgumentParser(description="ModelPort loopback-only demo")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    uvicorn.run("modelport.api:app", host="127.0.0.1", port=args.port,
                access_log=False, server_header=False, limit_concurrency=32,
                timeout_keep_alive=5)


if __name__ == "__main__":
    main()
