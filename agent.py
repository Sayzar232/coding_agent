from google import genai
from google.genai import types
from openai import BadRequestError

import os
import json
from dataclasses import dataclass, field
from pathlib import Path

from tools import tools
from functions import FunctionManager
from config import API_KEY, SYSTEM_PROMPT
from ui import UI


@dataclass
class AgentTokens:
    tokens_usage: list[int] = field(default_factory=list())
    tokens_context: int = 0
    total_output_tokens: int = 0
    total_input_tokens: int = 0
    total_tokens: int = 0

    def __setattr__(self, name, value):
        if name == "tokens_context":
            if not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")

            self.tokens_usage.append(value)
        super().__setattr__(name, value)


class ChatHistory:
    def __init__(self):
        self.history = []

    def __getitem__(self, key):
        return self.history[key]

    def __iter__(self):
        return iter(self.history)

    def add_user_text(self, other):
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

    def add_tool_call_output(self, tool_id, name, content):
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

    def add(self, item):
        self.history.append(item)

    def extend(self, items):
        self.history.extend(items)


class Agent:
    def __init__(self):
        self.ui = UI()
        self.client = genai.Client(api_key=API_KEY)
        self.context = ChatHistory()
        self.loop = True
        self.tools_dict = {
            "read_file": self.handle_read_file_tool,
            "view_files": self.handle_view_files_tool,
            "write_file": self.handle_write_file_tool,
            "create_directory": self.handle_create_directory_tool,
            "edit_file_part": self.handle_edit_file_part_tool,
            "run_command": self.handle_run_command_tool
        }
        self.tokens = AgentTokens()
        self.function_manager = FunctionManager()

    def request_chat(self):
        try:
            response = self.client.interactions.create(
                model="gemini-3.5-flash-lite",
                input=self.context.history,
                tools=tools,
                system_instruction=SYSTEM_PROMPT
            )
        except BadRequestError as e:
            self.ui.console.print(f"[bold red]API error:[/] {e}")
            self.ui.console.print(f"[dim]Details: {e.response.text}[/]")
            raise
        return response

    def _is_function_call(self, response):
        is_function_call = False
        for step in response.steps:
            if step.type == "function_call":
                is_function_call = True
                break
        return is_function_call

    def handle_view_files_tool(self, step):
        self.ui.print_tool_call(step)

        folder_structure = self.function_manager.folder_structure()

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=json.dumps(folder_structure)
        )

    def handle_read_file_tool(self, step):
        self.ui.print_tool_call(step)

        file_name = step.arguments.get("file_name")

        try:
            content = self.function_manager.read(file_name)
        except Exception as e:
            content = f"Error reading file '{file_name}': {e}"

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=content
        )

    def handle_write_file_tool(self, step):
        self.ui.print_tool_call(step)
        file_name = step.arguments.get("file_name")
        content = step.arguments.get("content")

        try:
            self.function_manager.write(file_name, content)
            output_message = f"File '{file_name}' written successfully."
        except Exception as e:
            output_message = f"Error writing to file '{file_name}': {e}"

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=output_message
        )

    def handle_create_directory_tool(self, step):
        self.ui.print_tool_call(step)

        directory_name = step.arguments.get("directory_name")

        try:
            self.function_manager.create_directory(directory_name)
            output_message = f"Directory '{directory_name}' created successfully."
        except Exception as e:
            output_message = f"Error creating directory '{directory_name}': {e}"

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=output_message
        )

    def handle_edit_file_part_tool(self, step):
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

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=output_message
        )

    def handle_run_command_tool(self, step):
        self.ui.print_tool_call(step)
        command = step.arguments.get("command")

        try:
            output = self.function_manager.powershell_command(command)
            output_message = output
        except Exception as e:
            output_message = f"Error executing command '{command}': {e}"

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=output_message
        )

    def handle_grep(self, step):
        self.ui.print_tool_call(step)
        text = step.arguments.get("text")
        path = step.arguments.get("path")

        try:
            output = self.function_manager.grep(text, path)
        except Exception as e:
            output = f"Error: {e}"

        self.context.add_tool_call_output(
            tool_id=step.id,
            name=step.name,
            content=output
        )

    def handle_tools(self, response):
        for step in response.steps:
            if step.type == "function_call":
                if step.name not in self.tools_dict:
                    raise ValueError(f"Unknown tool name: {step.name}")

                self.tools_dict[step.name](step)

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

            self.handle_tools(response)
