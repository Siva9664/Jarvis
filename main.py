"""
JARVIS developer CLI.

Runs the single-machine agent loop locally (chat, voice, or autonomous project
repair) for development. Production deployments run the hub (backend/) and
device agents (agent/) instead.
"""

import argparse
from pathlib import Path
from typing import Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.status import Status

from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.coding.runner import ProjectRunner
from agent.jarvis_agent.coding.workspace import WorkspaceError, Workspaces
from agent.jarvis_agent.core.local_agent import JarvisAgent
from agent.jarvis_agent.core.settings import get_settings
from agent.jarvis_agent.voice.stt import SpeechToText
from agent.jarvis_agent.voice.tts import TextToSpeech
from security.gate import PolicyDenied, PolicyGate
from security.policy import Action
from shared.constants import RiskLevel
from shared.protocols import ApprovalRequest

console = Console()


def cli_ask(request: ApprovalRequest) -> Tuple[bool, Optional[str]]:
    """Show an approval request in this terminal. The PIN is typed, never spoken, also in voice mode."""
    console.print("\n[bold yellow]⚠️  APPROVAL NEEDED[/bold yellow]")
    console.print(request.description, markup=False)
    if request.origin != "owner":
        console.print("[yellow]This was requested after reading content you did not write.[/yellow]")
    for k, v in request.payload.items():
        console.print(f"  • {k}: {v}", markup=False)
    if not Confirm.ask("[bold red]Do you want Jarvis to proceed with this action?[/bold red]", default=False):
        return False, None
    pin = Prompt.ask("Owner PIN", password=True) if request.risk_level == RiskLevel.CONFIRM_PIN else None
    return True, pin


def run_chat_loop(agent: JarvisAgent):
    console.print(
        Panel.fit(
            f"[bold cyan]🤖 JARVIS Personal AI Assistant[/bold cyan]\n"
            f"[dim]Model: {', '.join(str(t) for t in agent.router.routes.get('chat', [])[:1])} | Safety: {agent.safety_mode} | Session: {agent.session_id[:8]}[/dim]\n"
            f"[green]Type 'exit', 'quit', or press Ctrl+C to stop.[/green]",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                console.print("[dim]Goodbye, sir.[/dim]")
                break

            with Status("[cyan]Jarvis is processing...", console=console) as status:
                def update_status(text: str):
                    status.update(f"[cyan]{text}")

                response = agent.handle_message(user_input, on_status_update=update_status)

            console.print(f"\n[bold cyan]Jarvis:[/bold cyan]\n{response}")

        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Session ended by user.[/dim]")
            break
        except Exception as e:
            console.print(f"\n[bold red]Error:[/] {str(e)}")


def run_code_fixer(project_path: str, command: Optional[str] = None, model: Optional[str] = None):
    console.print("[bold cyan]🤖 Jarvis Autonomous Code Fixer[/bold cyan]")
    console.print(f"Target Directory: [bold]{project_path}[/bold]")
    if command:
        console.print(f"Execution Command: [bold]{command}[/bold]")

    project_path = str(Path(project_path).expanduser().resolve())
    command = command or ProjectRunner(project_path).detect_project_type().get("default_command")
    gate = PolicyGate()
    workspaces = Workspaces(gate=gate)
    try:
        dirty = workspaces.check(Path(project_path))
    except WorkspaceError as exc:
        console.print(f"[bold red]{exc}.[/bold red]")
        return
    arguments = {"project_path": project_path, "command": command, "max_iterations": 5, "uncommitted": dirty}
    try:
        grant = gate.authorize(Action("run_and_fix_project", arguments), cli_ask)
    except PolicyDenied as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        return
    fixer = AutonomousFixer(project_path=project_path, workspaces=workspaces,
                            perform=gate.performer(grant, lambda a: gate.authorize(a, cli_ask)))
    if model:
        fixer.client.model = model

    with grant.use("run_and_fix_project", arguments) as running:
        result = fixer.fix_and_verify(command=command, max_iterations=5, verbose=True, uncommitted=dirty)
        running.result(bool(result["success"]), result.get("error") or "")
    if result["success"]:
        console.print(Panel(f"[bold green]PROJECT REPAIRED SUCCESSFULLY![/bold green]\n{result.get('message', '')}", border_style="green"))
    else:
        console.print(Panel(f"[bold red]PROJECT REPAIR FAILED[/bold red]\n{result.get('error', '')}", border_style="red"))


def run_voice_loop(agent: JarvisAgent):
    stt = SpeechToText()
    tts = TextToSpeech()

    if not stt.is_available():
        console.print("[bold red]Voice input (faster-whisper) is not installed.[/bold red]")
        console.print("To enable voice mode, run: pip install faster-whisper sounddevice numpy")
        return

    console.print("[bold cyan]🎙️ Jarvis Voice Mode Activated. Speak into your microphone...[/bold cyan]")
    while True:
        try:
            console.print("[yellow]Listening (5 seconds)...[/yellow]")
            user_text = stt.listen_and_transcribe(duration_seconds=5)
            if not user_text:
                continue

            console.print(f"[bold green]Heard:[/] {user_text}")
            if "exit" in user_text.lower() or "quit" in user_text.lower():
                tts.speak("Goodbye, sir.")
                break

            response = agent.handle_message(user_text)
            console.print(f"[bold cyan]Jarvis:[/] {response}")
            tts.speak(response)

        except (KeyboardInterrupt, EOFError):
            break


def main():
    parser = argparse.ArgumentParser(description="Jarvis - Local Autonomous Personal AI Assistant")
    parser.add_argument("--mode", choices=["chat", "fix", "voice"], default="chat", help="Execution mode")
    parser.add_argument("--path", type=str, default=".", help="Target project path for '--mode fix'")
    parser.add_argument("--cmd", type=str, default=None, help="Custom command for '--mode fix'")
    parser.add_argument("--model", type=str, default=None, help="Ollama model to use (default: $JARVIS_MODEL or qwen3:4b)")
    parser.add_argument("--safety", choices=["strict", "standard"], default=None, help="Safety mode (default: $JARVIS_SAFETY_MODE or standard)")

    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings.default_model = args.model

    if args.mode == "fix":
        run_code_fixer(project_path=args.path, command=args.cmd, model=args.model)
        return

    agent = JarvisAgent(model=args.model, safety_mode=args.safety or settings.safety_mode, ask=cli_ask)
    if args.mode == "chat":
        run_chat_loop(agent)
    elif args.mode == "voice":
        run_voice_loop(agent)

if __name__ == "__main__":
    main()
