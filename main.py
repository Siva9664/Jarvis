"""
Jarvis - Main CLI Entry Point.
Run interactive chat, voice mode, or autonomous project repair.
"""

import argparse
import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.status import Status

from jarvis.config.settings import get_settings
from jarvis.core.agent import JarvisAgent
from jarvis.coding.fixer import AutonomousFixer
from jarvis.voice.stt import SpeechToText
from jarvis.voice.tts import TextToSpeech

console = Console()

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


def run_code_fixer(project_path: str, command: str = None, model: str = None):
    console.print(f"[bold cyan]🤖 Jarvis Autonomous Code Fixer[/bold cyan]")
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
    parser.add_argument("--model", type=str, default=None, help="Ollama model to use (default: qwen3:8b)")
    parser.add_argument("--safety", choices=["strict", "standard", "permissive"], default="standard", help="Safety mode")

    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings.default_model = args.model

    agent = JarvisAgent(model=args.model, safety_mode=args.safety)

    if args.mode == "chat":
        run_chat_loop(agent)
    elif args.mode == "fix":
        run_code_fixer(project_path=args.path, command=args.cmd, model=args.model)
    elif args.mode == "voice":
        run_voice_loop(agent)

if __name__ == "__main__":
    main()
