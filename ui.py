from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from google.genai.interactions import Step


class UI:
    def __init__(self):
        self.console = Console()

    def print_tool_call(self, step: Step):
        table = Table(show_header=False, box=None, padding=(0, 1), expand=True)
        table.add_column("Параметр", style="bright_cyan", no_wrap=True)
        table.add_column("Значение", style="yellow", overflow="fold")
        for key, value in step.arguments.items():
            value = str(value)
            if len(value) > 64:
                value = value[:64] + "..."
            table.add_row(str(key), value)
        content = table if step.arguments else Text("Без параметров", style="dim")
        self.console.print(Panel(
            content,
            title=f"[bold green]Вызов инструмента[/] [white]{step.name}[/]",
            border_style="green",
            padding=(0, 1),
        ))

    def read_user_text(self) -> str:
        return self.console.input("[bold bright_cyan]Вы[/]> ")

    def print_assistant_text(self, message: str):
        self.console.print(Panel(
            Markdown(message or ""),
            title="[bold bright_cyan]Ассистент[/]",
            border_style="bright_cyan",
            padding=(1, 2),
        ))

    def print_tokens(self, context: int, total: int):
        self.console.print(
            f"[dim]Токены · контекст: [cyan]{context}[/cyan] · всего: [cyan]{total}[/cyan][/dim]"
        )

    def print_start_message(self):
        self.console.print(Panel(
            "[bold]AI агент для работы с проектом[/]\n[dim]Введите запрос. Для выхода нажмите Ctrl+C.[/]",
            border_style="bright_cyan",
            padding=(1, 2),
        ))