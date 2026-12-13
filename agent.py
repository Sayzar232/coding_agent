import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from functions import FunctionManager
from config import Config
from ui import UI
from providers import Gemini, OpenAi
from history import ChatHistory
from responses import FunctionCall, ResponseOutput
from models import models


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
    def __init__(self, name: str, provider: str):
        self.name = name
        self.provider = provider


class Commands:
    def __init__(self):
        pass

    def check_for_commands(self, text: str):
        if text.startswith("/model"):
            return self.model()

    @staticmethod
    def model():
        providers_list = list(models.keys())
        print("Available providers:\n")
        for num, provider in enumerate(providers_list, start=1):
            print(f"{num}. {provider}")
        selected_provider_index = int(input("\nSelect a provider by number: ")) - 1
        selected_provider = providers_list[selected_provider_index]
        models_list = models[selected_provider]
        print("Available models:\n")
        for num, model in enumerate(models_list, start=1):
            print(f"{num}. {model}")
        selected_model_index = int(input("\nSelect a model byselected_model_index number: ")) - 1
        selected_model = models_list[selected_model_index]

        return selected_provider, selected_model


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
        self.context = ChatHistory()
        self.tokens = AgentTokens()
        self.function_manager = FunctionManager(self.config)
        self.tool_handler = ToolHandler(self.ui, self.function_manager)
        self.model = Model(name="gemini-3.5-flash-lite", provider="google")
        self.commands = Commands()

    def request_chat(self) -> ResponseOutput:
        try:
            output = self.client.request_chat(self.model.name, self.context)
        except Exception as e:
            self.ui.console.print(f"[bold red]API error:[/] {e}")
            self.ui.console.print(f"[dim]Details: {e}[/]")
            raise
        return output

    def handle_model_output(self, response: ResponseOutput):
        if response.output_text:
            self.context.add_assistant_message(response.output_text)

        for call in response.function_calls or []:
            if call.name not in self.tool_handler.tools_dict:
                raise ValueError(f"Unknown tool name: {call.name}")

            self.context.add_tool_call(
                tool_id=call.call_id,
                name=call.name,
                arguments=call.arguments
            )

    def _is_function_call(self, response: ResponseOutput) -> bool:
        return bool(response.function_calls)

    def change_provider(self, provider_name: str):
        if provider_name.lower() == "google":
            self.client = Gemini(self.config)
        elif provider_name.lower() == "plusvibe":
            self.client = OpenAi(self.config)
        else:
            raise ValueError(f"Unknown provider: {provider_name}")

    def run(self):
        self.ui.print_start_message()
        user_input = self.ui.read_user_text()

        while user_input.startswith("/"):
            self.commands.check_for_commands(user_input)
            user_input = self.ui.read_user_text()

        self.context.add_user_message(user_input)

        while self.loop:
            response = self.request_chat()
            self.tokens.tokens_context = response.usage.total_tokens

            self.handle_model_output(response)

            message = response.output_text
            self.ui.print_assistant_text(message)

            if self._is_function_call(response):
                outputs = self.tool_handler.handle(response)
                for output in outputs:
                    self.context.add_tool_call_result(
                        tool_id=output.function_id,
                        name=output.name,
                        content=output.content
                    )
                continue

            if not self._is_function_call(response):
                self.ui.print_tokens(
                    self.tokens.tokens_context,
                    sum(self.tokens.tokens_usage),
                )
                user_input = self.ui.read_user_text()
                self.context.add_user_message(user_input)
