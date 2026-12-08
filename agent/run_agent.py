"""
JARVIS Device Agent CLI Runner.
Runs on PC-1 (EndeavourOS) and PC-2 (Ubuntu) to execute distributed workloads.
"""

import argparse
import asyncio
import sys

from agent.jarvis_agent.core.client import DeviceAgentDaemon
from agent.jarvis_agent.core.config import get_agent_config


def main():
    parser = argparse.ArgumentParser(description="JARVIS Distributed Device Agent")
    parser.add_argument("--brain-url", type=str, default=None, help="Central Brain REST URL (e.g. http://pc2-ip:8000)")
    parser.add_argument("--brain-ws", type=str, default=None, help="Central Brain WebSocket URL (e.g. ws://pc2-ip:8000/ws/agent)")
    parser.add_argument("--device-id", type=str, default=None, help="Unique Device Identifier (e.g. pc1-endeavour)")
    parser.add_argument("--device-name", type=str, default=None, help="Human-readable Device Name")
    parser.add_argument("--secret", type=str, default=None, help="Cluster onboarding secret (prefer the JARVIS_CLUSTER_SECRET env var; CLI args are visible in ps)")

    args = parser.parse_args()

    config = get_agent_config()
    if args.brain_url:
        config.brain_url = args.brain_url
    if args.brain_ws:
        config.brain_ws_url = args.brain_ws
    if args.device_id:
        config.device_id = args.device_id
    if args.device_name:
        config.device_name = args.device_name
    if args.secret:
        config.cluster_secret = args.secret

    if not config.cluster_secret:
        print("JARVIS_CLUSTER_SECRET is not set; the agent cannot register with the hub.", file=sys.stderr)
        sys.exit(1)

    agent = DeviceAgentDaemon(config=config)
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        print("\nAgent stopped by user.")

if __name__ == "__main__":
    main()
