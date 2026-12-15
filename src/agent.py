import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.functions import FunctionManager
from src.config import Config
from src.ui import UI
from src.providers import Gemini, OpenAi
from src.history import ChatHistory
from src.responses import FunctionCall, ResponseOutput
from src.models import models


@dataclass
class FunctionOutput:
    function_id: str | Any
    name: str
    content: str | Any


@dataclass
class AgentTokens:
    tokens_usage: list[int] = field(default_factory=list)
    tokens_context: int = 0
    total_output_tokens: int = 0
    total_input_tokens: int = 0
    total_tokens: int = 0

    def __setattr__(self, name: str, value: Any):
        if name == "tokens_context":
            if not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")

            self.tokens_usage.append(value)
        super().__setattr__(name, value)


class Model:
    def __init__(self, name: str, provider: Any):
        self.name = name
        self.provider = provider
        self.history = ChatHistory()

    def request_chat(self) -> ResponseOutput:
        try:
            output = self.provider.request_chat(self.name, self.history)
        except Exception as e:
            raise
        self.record_response(output)
        return output

    def change_model(self, name: str = None, provider: Any = None):
        if name:
            self.name = name
        if provider:
            self.provider = provider

    def add_user_message(self, content: str | Any):
        self.history.add_user_message(content)

    def record_response(self, response: ResponseOutput):
        if response.output_text:
            self.history.add_assistant_message(response.output_text)

        for call in response.function_calls or []:
            self.history.add_tool_call(
                tool_id=call.call_id,
                name=call.name,
                arguments=call.arguments,
            )

    def add_tool_call_results(self, outputs: list[FunctionOutput]):
        for output in outputs:
            self.history.add_tool_call_result(
                tool_id=output.function_id,
                name=output.name,
                content=output.content,
            )


class Commands:
    def __init__(self, ui: UI):
        self.ui = ui

    def check_for_commands(self, text: str):
        if text.startswith("/model"):
            return self.model()

    def model(self):
        return self.ui.select_model(models)


class ToolHandler:
    def __init__(self, ui: UI, function_manager: FunctionManager):
        self.tools_dict = {
            "read_file": self.read_file,
            "view_files": self.view_files,
            "write_file": self.write_file,
            "create_directory": self.create_directory,
            "edit_file_part": self.edit_file,
            "run_command": self.run_command,
            "grep": self.grep
        }
        self.ui = ui
        self.function_manager = function_manager

    def handle(self, response: ResponseOutput) -> list[FunctionOutput]:
        outputs = []
        for call in response.function_calls or []:
            if call.name not in self.tools_dict:
                raise ValueError(f"Unknown tool name: {call.name}")

            # Tool methods consume the same fields as provider function-call steps.
            outputs.append(self.tools_dict[call.name](call))

        return outputs

    def view_files(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)

        folder_structure = self.function_manager.folder_structure()
        content = json.dumps(folder_structure)

        return FunctionOutput(step.call_id, step.name, content)

    def read_file(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)

        file_name = step.arguments.get("file_name")

        try:
            content = self.function_manager.read(file_name)
        except Exception as e:
            content = f"Error reading file '{file_name}': {e}"

        return FunctionOutput(step.call_id, step.name, content)

    def write_file(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)
        file_name = step.arguments.get("file_name")
        content = step.arguments.get("content")

        try:
            self.function_manager.write(file_name, content)
            output_message = f"File '{file_name}' written successfully."
        except Exception as e:
            output_message = f"Error writing to file '{file_name}': {e}"

        return FunctionOutput(step.call_id, step.name, output_message)

    def create_directory(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)

        directory_name = step.arguments.get("directory_name")

        try:
            self.function_manager.create_directory(directory_name)
            output_message = f"Directory '{directory_name}' created successfully."
        except Exception as e:
            output_message = f"Error creating directory '{directory_name}': {e}"

        return FunctionOutput(step.call_id, step.name, output_message)

    def edit_file(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)
        file_name = step.arguments.get("file_name")
        start_line = step.arguments.get("start_line")
        end_line = step.arguments.get("end_line")
        new_content = step.arguments.get("content")

        try:
            self.function_manager.edit_file(file_name, start_line, end_line, new_content)
            output_message = f"File '{file_name}' edited successfully from line {start_line} to {end_line}."    
        except Exception as e:
            output_message = f"Error editing file '{file_name}': {e}"

        return FunctionOutput(step.call_id, step.name, output_message)

    def run_command(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)
        command = step.arguments.get("command")

        try:
            output = self.function_manager.powershell_command(command)
            output_message = output
        except Exception as e:
            output_message = f"Error executing command '{command}': {e}"

        return FunctionOutput(step.call_id, step.name, output_message)

    def grep(self, step: FunctionCall) -> FunctionOutput:
        self.ui.print_tool_call(step)
        text = step.arguments.get("text")
        path = step.arguments.get("path")

        try:
            output = self.function_manager.grep(text, path)
        except Exception as e:
            output = f"Error: {e}"

        return FunctionOutput(step.call_id, step.name, output)


class Agent:
    def __init__(self):
        self.loop = True
        self.config = Config()
        self.ui = UI()
        self.client = Gemini(self.config)
        self.tokens = AgentTokens()
        self.function_manager = FunctionManager(self.config)
        self.tool_handler = ToolHandler(self.ui, self.function_manager)
        self.model = Model(name="gemini-3.5-flash-lite", provider=Gemini(self.config))
        self.commands = Commands(self.ui)

    def request_chat(self) -> ResponseOutput:
        try:
            output = self.model.request_chat()
        except Exception as e:
            self.ui.console.print(f"[bold red]API error:[/] {e}")
            self.ui.console.print(f"[dim]Details: {e}[/]")
            raise
        return output

    def _is_function_call(self, response: ResponseOutput) -> bool:
        return bool(response.function_calls)

    def change_provider(self, provider_name: str):
        if provider_name.lower() == "google":
            self.model.change_model(provider=Gemini(self.config))
        elif provider_name.lower() == "plusvibe":
            self.model.change_model(provider=OpenAi(self.config))
        else:
            raise ValueError(f"Unknown provider: {provider_name}")

    def handle_command(self, text: str):
        selection = self.commands.check_for_commands(text)
        if selection:
            provider, model = selection
            self.change_provider(provider)
            self.model.change_model(name=model, provider=self.client)

    def run(self):
        self.ui.print_start_message()
        user_input = self.ui.read_user_text()

        while user_input.startswith("/"):
            self.handle_command(user_input)
            user_input = self.ui.read_user_text()

        self.model.add_user_message(user_input)

        while self.loop:
            response = self.request_chat()
            self.tokens.tokens_context = response.usage.total_tokens

            message = response.output_text
            self.ui.print_assistant_text(message)

            if self._is_function_call(response):
                outputs = self.tool_handler.handle(response)
                self.model.add_tool_call_results(outputs)
                continue

            if not self._is_function_call(response):
                self.ui.print_tokens(
                    self.tokens.tokens_context,
                    sum(self.tokens.tokens_usage),
                )
                user_input = self.ui.read_user_text()

                while user_input.startswith("/"):
                    self.handle_command(user_input)
                    user_input = self.ui.read_user_text()

                self.model.add_user_message(user_input)
