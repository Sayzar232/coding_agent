import os
import subprocess


class FunctionManager:
    def __init__(self, config):
        self.config = config

    def folder_structure(self, start_path: str | None = None) -> dict:
        if start_path is None:
            start_path = self.config.workspace_path if self.config.workspace_path else os.getcwd()

        structure = {}

        try:
            items = os.listdir(start_path)
            for item in items:
                item_path = os.path.join(start_path, item)

                if os.path.isdir(item_path):
                    structure[item] = self.get_folder_structure(item_path)
                else:
                    structure[item] = None

            return structure if structure else "No files found in the directory."

        except FileNotFoundError:
            return f"Directory '{start_path}' not found."
        except Exception as e:
            return f"Error accessing directory '{start_path}': {e}"

    def _resolve_read_path(self, file_name: str) -> str:
        """Resolve a read target and keep it inside the configured workspace."""
        workspace = os.path.realpath(self.config.workspace_path or os.getcwd())
        candidate = os.path.realpath(os.path.join(workspace, file_name))

        try:
            inside_workspace = os.path.commonpath((workspace, candidate)) == workspace
        except ValueError:  # Different drives on Windows.
            inside_workspace = False

        if not inside_workspace:
            raise PermissionError("File is outside the workspace")
        if not os.path.isfile(candidate):
            raise FileNotFoundError(file_name)
        return candidate

    def read(self, file_name: str, start_line: int | None = None, end_line: int | None = None) -> str:
        if start_line is None:
            start_line = 0
        if not isinstance(start_line, int) or start_line < 0:
            return "start_line must be a non-negative integer"
        if end_line is not None and (
            not isinstance(end_line, int) or end_line < start_line
        ):
            return "end_line must be greater than or equal to start_line"

        content = ""

        try:
            file_path = self._resolve_read_path(file_name)
            # Read incrementally so a large file cannot consume unbounded memory.
            with open(file_path, "r", encoding="utf-8") as file:
                for line_number, line in enumerate(file):
                    zero_based_line = line_number
                    if zero_based_line < start_line:
                        continue
                    if end_line is not None and zero_based_line >= end_line:
                        break
                    numbered_line = f"{line_number + 1}. {line}"
                    if len(content) + len(numbered_line) > self.config.max_file_symbols:
                        break
                    content += numbered_line
        except FileNotFoundError:
            content = f"File '{file_name}' not found."
        except PermissionError:
            content = f"Access denied: file '{file_name}' is outside the workspace."
        except Exception as e:
            content = f"Error reading file '{file_name}': {e}"

        return content

    def write(self, file_name: str, content: str):
        file_path = os.path.join(self.config.workspace_path, file_name) if self.config.workspace_path else file_name

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            raise IOError(f"Error writing to file '{file_name}': {e}")

    def create_directory(self, directory_name: str):
        directory_path = os.path.join(self.config.workspace_path, directory_name) if self.config.workspace_path else directory_name

        try:
            os.makedirs(directory_path, exist_ok=True)
        except Exception as e:
            raise IOError(f"Error creating directory '{directory_name}': {e}")

    def edit_file(
            self, 
            file_name: str, 
            start_line: int, 
            end_line: int, 
            new_content: str
        ):
        file_path = os.path.join(self.config.workspace_path, file_name) if self.config.workspace_path else file_name

        if start_line < 1 or end_line < start_line:
            raise ValueError("Expected 1 <= start_line <= end_line")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except FileNotFoundError:
            raise FileNotFoundError(f"File '{file_name}' not found.")
        except Exception as e:
            raise IOError(f"Error reading file '{file_name}': {e}")

        if end_line > len(lines):
            raise ValueError(f"File '{file_name}' only has {len(lines)} lines")

        replacement = new_content.splitlines(keepends=True)
        if replacement and not replacement[-1].endswith(("\n", "\r")):
            replacement[-1] += "\n"

        lines[start_line - 1:end_line] = replacement

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.writelines(lines)
        except Exception as e:
            raise IOError(f"Error writing to file '{file_name}': {e}")

    def powershell_command(self, command: str) -> str:
        try:
            result = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    command,
                ],
                cwd=self.config.workspace_path or os.getcwd(),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

            output = result.stdout
            if result.stderr:
                output += "\n" + result.stderr
            if result.returncode != 0:
                output += f"\nReturn code: {result.returncode}"

            return output or "(command produced no output)"
        except subprocess.TimeoutExpired:
            return "Command exceeded time limit (30 seconds)"
        except OSError as e:
            return f"Failed to execute PowerShell command: {e}"

    def grep(self, text: str, path: str) -> dict:
        """Return matching lines grouped by file path, relative to the workspace."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            return {}

        workspace = os.path.realpath(self.config.workspace_path or os.getcwd())
        search_path = os.path.realpath(os.path.join(workspace, path))
        try:
            if os.path.commonpath((workspace, search_path)) != workspace:
                raise PermissionError("Search path is outside the workspace")
        except ValueError:
            raise PermissionError("Search path is outside the workspace")

        if not os.path.exists(search_path):
            raise FileNotFoundError(path)

        result = {}
        paths = [search_path] if os.path.isfile(search_path) else (
            os.path.join(root, name)
            for root, _, names in os.walk(search_path)
            for name in names
        )

        for file_path in paths:
            try:
                matches = []
                with open(file_path, "r", encoding="utf-8") as file:
                    for line_number, line in enumerate(file, start=1):
                        if text.casefold() in line.casefold():
                            matches.append(f"{line_number}. {line.rstrip()}" )
                if matches:
                    result[os.path.relpath(file_path, workspace)] = matches
            except (UnicodeError, OSError):
                # Binary, unreadable, or concurrently removed files are skipped.
                continue

        return result