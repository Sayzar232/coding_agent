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

    def select_model(self, providers: dict[str, list[str]]) -> tuple[str, str]:
        self.console.print(Panel(
            Text("Сначала выберите провайдера, затем модель", style="dim"),
            title="[bold]Смена модели[/]",
            border_style="blue",
        ))
        provider = self._select_option("Провайдер", list(providers))
        model = self._select_option("Модель", providers[provider])
        self.console.print(Panel(
            f"[bold green]✓[/] Выбрана модель [bold]{model}[/]\n[dim]Провайдер: {provider}[/]",
            border_style="green",
            padding=(0, 1),
        ))
        return provider, model

    def _select_option(self, title: str, options: list[str]) -> str:
        table = Table(show_header=True, header_style="bold cyan", expand=True, border_style="bright_blue")
        table.add_column("#", style="bold yellow", justify="right", width=4)
        table.add_column(title, style="white")
        for number, option in enumerate(options, start=1):
            table.add_row(str(number), option)
        self.console.print(Panel(
            table,
            title=f"[bold bright_cyan]{title}[/]",
            border_style="bright_cyan",
            padding=(0, 1),
        ))

        while True:
            answer = self.console.input(f"[bold bright_cyan]Выберите {title.lower()}[/] [dim](номер)[/]: ")
            try:
                selected = int(answer) - 1
                if 0 <= selected < len(options):
                    return options[selected]
            except ValueError:
                pass
            self.console.print(f"[bold red]Введите число от 1 до {len(options)}.[/]")
