"""
JARVIS developer CLI.

Runs the single-machine agent loop locally (chat, voice, or autonomous project
repair) for development. Production deployments run the hub (backend/) and
device agents (agent/) instead.
"""

import argparse
from typing import Any, Dict, Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.status import Status

from agent.jarvis_agent.coding.fixer import AutonomousFixer
from agent.jarvis_agent.core.local_agent import JarvisAgent
from agent.jarvis_agent.core.settings import get_settings
from agent.jarvis_agent.voice.stt import SpeechToText
from agent.jarvis_agent.voice.tts import TextToSpeech

console = Console()


def cli_confirm(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """Interactive confirmation for actions the safety layer flags."""
    console.print("\n[bold yellow]⚠️  SAFETY CONFIRMATION REQUIRED[/bold yellow]")
    console.print(f"Tool: [bold cyan]{tool_name}[/bold cyan]")
    console.print("Arguments:")
    for k, v in arguments.items():
        str_v = str(v)
        if len(str_v) > 200:
            str_v = str_v[:200] + "... [truncated]"
        console.print(f"  • [bold]{k}[/bold]: {str_v}")
    return Confirm.ask("[bold red]Do you want Jarvis to proceed with this action?[/bold red]", default=False)


def run_chat_loop(agent: JarvisAgent):
    console.print(
        Panel.fit(
            f"[bold cyan]🤖 JARVIS Personal AI Assistant[/bold cyan]\n"
            f"[dim]Model: {agent.client.model} | Safety: {agent.safety.mode} | Session: {agent.session_id[:8]}[/dim]\n"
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

    fixer = AutonomousFixer(project_path=project_path)
    if model:
        fixer.client.model = model

    result = fixer.fix_and_verify(command=command, max_iterations=5, verbose=True)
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
    parser.add_argument("--safety", choices=["strict", "standard", "permissive"], default=None, help="Safety mode (default: $JARVIS_SAFETY_MODE or standard)")

    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings.default_model = args.model

    if args.mode == "fix":
        run_code_fixer(project_path=args.path, command=args.cmd, model=args.model)
        return

    agent = JarvisAgent(model=args.model, safety_mode=args.safety or settings.safety_mode, confirmation_hook=cli_confirm)
    if args.mode == "chat":
        run_chat_loop(agent)
    elif args.mode == "voice":
        run_voice_loop(agent)

if __name__ == "__main__":
    main()
