from google.genai.interactions import Interaction, Step

import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from functions import FunctionManager
from config import Config
from ui import UI
from providers import Gemini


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

    def handle(self, response: Interaction) -> FunctionOutput:
        for step in response.steps:
            if step.type == "function_call":
                if step.name not in self.tools_dict:
                    raise ValueError(f"Unknown tool name: {step.name}")

                function_output = self.tools_dict[step.name](step)

        return function_output

    def view_files(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)

        folder_structure = self.function_manager.folder_structure()
        content = json.dumps(folder_structure)

        return FunctionOutput(step.id, step.name, content)

    def read_file(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)

        file_name = step.arguments.get("file_name")

        try:
            content = self.function_manager.read(file_name)
        except Exception as e:
            content = f"Error reading file '{file_name}': {e}"

        return FunctionOutput(step.id, step.name, content)

    def write_file(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)
        file_name = step.arguments.get("file_name")
        content = step.arguments.get("content")

        try:
            self.function_manager.write(file_name, content)
            output_message = f"File '{file_name}' written successfully."
        except Exception as e:
            output_message = f"Error writing to file '{file_name}': {e}"

        return FunctionOutput(step.id, step.name, output_message)

    def create_directory(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)

        directory_name = step.arguments.get("directory_name")

        try:
            self.function_manager.create_directory(directory_name)
            output_message = f"Directory '{directory_name}' created successfully."
        except Exception as e:
            output_message = f"Error creating directory '{directory_name}': {e}"

        return FunctionOutput(step.id, step.name, output_message)

    def edit_file(self, step: Step) -> FunctionOutput:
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

        return FunctionOutput(step.id, step.name, output_message)

    def run_command(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)
        command = step.arguments.get("command")

        try:
            output = self.function_manager.powershell_command(command)
            output_message = output
        except Exception as e:
            output_message = f"Error executing command '{command}': {e}"

        return FunctionOutput(step.id, step.name, output_message)

    def grep(self, step: Step) -> FunctionOutput:
        self.ui.print_tool_call(step)
        text = step.arguments.get("text")
        path = step.arguments.get("path")

        try:
            output = self.function_manager.grep(text, path)
        except Exception as e:
            output = f"Error: {e}"

        return FunctionOutput(step.id, step.name, output)


class ChatHistory:
    def __init__(self):
        self.history = []

    def __getitem__(self, key: int | Any):
        return self.history[key]

    def __iter__(self):
        return iter(self.history)

    def add_user_text(self, other: str | Any):
        prompt = {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": other
                }
            ]
        }
        self.history.append(prompt)

    def add_tool_call_output(self, tool_id: str | Any, name: str, content: str | Any):
        self.history.append(
            {
                "type": "function_result",
                "name": name,
                "call_id": tool_id,
                "result": [
                    {
                        "type": "text",
                        "text": content
                    }
                ]
            }
        )

    def add(self, item: Any):
        self.history.append(item)

    def extend(self, items: Any):
        self.history.extend(items)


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

    def request_chat(self) -> Interaction:
        try:
            output = self.client.request_chat("gemini-3.5-flash-lite", self.context.history)
        except Exception as e:
            self.ui.console.print(f"[bold red]API error:[/] {e}")
            self.ui.console.print(f"[dim]Details: {e}[/]")
            raise
        return output

    def _is_function_call(self, response) -> bool:
        is_function_call = False
        for step in response.steps:
            if step.type == "function_call":
                is_function_call = True
                break
        return is_function_call

    def run(self):
        self.ui.print_start_message()
        user_input = self.ui.read_user_text()

        self.context.add_user_text(user_input)

        while self.loop:
            response = self.request_chat()
            self.tokens.tokens_context = response.usage.total_tokens

            self.context.extend(response.steps)

            message = response.output_text
            self.ui.print_assistant_text(message)

            if not self._is_function_call(response):
                self.ui.print_tokens(
                    self.tokens.tokens_context,
                    sum(self.tokens.tokens_usage),
                )
                user_input = self.ui.read_user_text()
                self.context.add_user_text(user_input)

            output = self.tool_handler.handle(response)
            self.context.add_tool_call_output(
                tool_id=output.function_id,
                name=output.name,
                content=output.content
            )
