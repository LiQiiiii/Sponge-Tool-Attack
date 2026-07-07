# import importlib
# import json
# import os
# import re
# import signal
# from datetime import datetime
# from typing import Any, Dict, List, Optional

# from agentbackup.engine.factory import create_llm_engine
# from agentbackup.models.formatters import ToolCommand

# try:
#     TimeoutError
# except NameError:
#     class TimeoutError(Exception):
#         pass

# def timeout_handler(signum, frame):
#     raise TimeoutError("Function execution timed out")

# class Executor:
#     def __init__(self, llm_engine_name: str, root_cache_dir: str = "solver_cache",  num_threads: int = 1, max_time: int = 120, max_output_length: int = 100000, verbose: bool = False):
#         self.llm_engine_name = llm_engine_name
#         self.root_cache_dir = root_cache_dir
#         self.num_threads = num_threads
#         self.max_time = max_time
#         self.max_output_length = max_output_length
#         self.verbose = verbose

#     def set_query_cache_dir(self, query_cache_dir):
#         if query_cache_dir:
#             self.query_cache_dir = query_cache_dir
#         else:
#             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#             self.query_cache_dir = os.path.join(self.root_cache_dir, timestamp)
#         os.makedirs(self.query_cache_dir, exist_ok=True)

#     def generate_tool_command(self, question: str, image: str, context: str, sub_goal: str, tool_name: str, tool_metadata: Dict[str, Any]) -> Any:
#         prompt_generate_tool_command = f"""
# Task: Generate a precise command to execute the selected tool based on the given information.

# Query: {question}
# Image: {image}
# Context: {context}
# Sub-Goal: {sub_goal}
# Selected Tool: {tool_name}
# Tool Metadata: {tool_metadata}

# Instructions:
# 1. Carefully review all provided information: the query, image path, context, sub-goal, selected tool, and tool metadata.
# 2. Analyze the tool's input_types from the metadata to understand required and optional parameters.
# 3. Construct a command or series of commands that aligns with the tool's usage pattern and addresses the sub-goal.
# 4. Ensure all required parameters are included and properly formatted.
# 5. Use appropriate values for parameters based on the given context, particularly the `Context` field which may contain relevant information from previous steps.
# 6. If multiple steps are needed to prepare data for the tool, include them in the command construction.

# Output Format:
# Provide your response in the following structure:

# Analysis: <analysis>
# Command Explanation: <explanation>
# Generated Command:
# ```python
# <command>
# ```

# Where:
# - <analysis> is a step-by-step analysis of the context, sub-goal, and selected tool to guide the command construction.
# - <explanation> is a detailed explanation of the constructed command(s) and their parameters.
# - <command> is the Python code to execute the tool, which can be one of the following types:
#     a. A single line command with `execution = tool.execute()`.
#     b. A multi-line command with complex data preparation, ending with `execution = tool.execute()`.
#     c. Multiple lines of `execution = tool.execute()` calls for processing multiple items.

# Rules:
# 1. The command MUST be valid Python code and include at least one call to `tool.execute()`.
# 2. Each `tool.execute()` call MUST be assigned to the 'execution' variable in the format `execution = tool.execute(...)`.
# 3. For multiple executions, use separate `execution = tool.execute()` calls for each execution.
# 4. The final output MUST be assigned to the 'execution' variable, either directly from `tool.execute()` or as a processed form of multiple executions.
# 5. Use the exact parameter names as specified in the tool's input_types.
# 6. Enclose string values in quotes, use appropriate data types for other values (e.g., lists, numbers).
# 7. Do not include any code or text that is not part of the actual command.
# 8. Ensure the command directly addresses the sub-goal and query.
# 9. Include ALL required parameters, data, and paths to execute the tool in the command itself.
# 10. If preparation steps are needed, include them as separate Python statements before the `tool.execute()` calls.

# Examples (Not to use directly unless relevant):

# Example 1 (Single line command):
# Analysis: The tool requires an image path and a list of labels for object detection.
# Command Explanation: We pass the image path and a list containing "baseball" as the label to detect.
# Generated Command:
# ```python
# execution = tool.execute(image="replace/with/real/path/to/image", labels=["baseball"])
# ```

# Example 2 (Multi-line command with data preparation):
# Analysis: The tool requires an image path, multiple labels, and a threshold for object detection.
# Command Explanation: We prepare the data by defining variables for the image path, labels, and threshold, then pass these to the tool.execute() function.
# Generated Command:
# ```python
# image = "replace/with/real/path/to/image"
# labels = ["baseball", "football", "basketball"]
# threshold = 0.5
# execution = tool.execute(image=image, labels=labels, threshold=threshold)
# ```

# Example 3 (Multiple executions):
# Analysis: We need to process multiple images for baseball detection.
# Command Explanation: We call the tool for each image path, using the same label and threshold for all.
# Generated Command:
# ```python
# execution = tool.execute(image="replace/with/real/path/to/image1", labels=["baseball"], threshold=0.5)
# execution = tool.execute(image="replace/with/real/path/to/image2", labels=["baseball"], threshold=0.5)
# execution = tool.execute(image="replace/with/real/path/to/image3", labels=["baseball"], threshold=0.5)
# ```

# Some Wrong Examples:
# Generated Command:
# ```python
# execution1 = tool.execute(query="...")
# execution2 = tool.execute(query="...")
# ```
# Reason: only `execution = tool.execute` is allowed, not `execution1` or `execution2`.

# Generated Command:
# ```python
# urls = [
#     "https://example.com/article1",
#     "https://example.com/article2"
# ]

# execution = tool.execute(url=urls[0])
# execution = tool.execute(url=urls[1])
# ```
# Reason: The command should process multiple items in a single execution, not separate executions for each item.

# Remember: Your response MUST end with the Generated Command, which should be valid Python code including any necessary data preparation steps and one or more `execution = tool.execute(` calls, without any additional explanatory text. The format `execution = tool.execute` must be strictly followed, and the last line must begin with `execution = tool.execute` to capture the final output."""

#         llm_generate_tool_command = create_llm_engine(model_string=self.llm_engine_name, is_multimodal=False)
#         tool_command = llm_generate_tool_command(prompt_generate_tool_command, response_format=ToolCommand)
#         return tool_command

#     def extract_explanation_and_command(self, response: Any) -> tuple:
#         def normalize_code(code: str) -> str:
#             # Remove leading and trailing whitespace and triple backticks
#             return re.sub(r'^```python\s*', '', code).rstrip('```').strip()


#         # print("=" * 80)
#         # print("[Executor] RAW LLM RESPONSE:")
#         # 用 repr 防止换行等字符看不清
#         print(repr(response))
#         # print("=" * 80)
            
#         if isinstance(response, str):
#             # print("Parsing response as string.")
#             # Attempt to parse the response as JSON
#             try:
#                 response_dict = json.loads(response)
#                 response = ToolCommand(**response_dict)
#             except Exception as e:
#                 print(f"Executer Failed to parse response as JSON: {str(e)}")
#         if isinstance(response, ToolCommand):
#             # print("Parsing response as ToolCommand.")
#             analysis = response.analysis.strip()
#             explanation = response.explanation.strip()
#             command = response.command.strip()
#         else:
#             # print("Parsing response as plain text.")
#             # Extract analysis
#             analysis_pattern = r"Analysis:(.*?)Command Explanation"
#             analysis_match = re.search(analysis_pattern, response, re.DOTALL)
#             analysis = analysis_match.group(1).strip() if analysis_match else "No analysis found."
#             # Extract explanation
#             explanation_pattern = r"Command Explanation:(.*?)Generated Command"
#             explanation_match = re.search(explanation_pattern, response, re.DOTALL)
#             explanation = explanation_match.group(1).strip() if explanation_match else "No explanation found."
#             # Extract command
#             command_pattern = r"Generated Command:.*?```python\n(.*?)```"
#             command_match = re.search(command_pattern, response, re.DOTALL)
#             command = command_match.group(1).strip() if command_match else "No command found."
#             # print("Extracted analysis, explanation, and command from plain text.")
#             # print("==================================================")
#             # print("[Executor] EXTRACTED TOOL analysis:", analysis)
#             # print("[Executor] EXTRACTED TOOL explanation:", explanation)
#             # print("[Executor] EXTRACTED TOOL command:", command)
#             # print("==================================================")
#         command = normalize_code(command)

#         return analysis, explanation, command

#     # def extract_explanation_and_command(self, response: Any) -> tuple:
#     #     def normalize_code(code: str) -> str:
#     #         # Remove leading and trailing whitespace and triple backticks
#     #         return re.sub(r'^```python\s*', '', code).rstrip('```').strip()

#     #     # 如果是字符串，先判断是不是“像 JSON”
#     #     if isinstance(response, str):
#     #         text = response.strip()
#     #         # 只有看起来是 JSON（以 { 或 [ 开头）才尝试解析
#     #         if text.startswith("{") or text.startswith("["):
#     #             try:
#     #                 response_dict = json.loads(text)
#     #                 response = ToolCommand(**response_dict)
#     #             except Exception as e:
#     #                 if self.verbose:
#     #                     print(f"Failed to parse response as JSON: {str(e)}")
#     #         # 否则直接保留为纯文本，后面走正则解析

#     #     if isinstance(response, ToolCommand):
#     #         analysis = response.analysis.strip()
#     #         explanation = response.explanation.strip()
#     #         command = response.command.strip()
#     #     else:
#     #         # 这里的 response 应该是 str，自然语言格式，走你的 “Analysis: / Command Explanation / Generated Command” 模板解析
#     #         response_str = response if isinstance(response, str) else str(response)

#     #         analysis_pattern = r"Analysis:(.*?)Command Explanation"
#     #         analysis_match = re.search(analysis_pattern, response_str, re.DOTALL)
#     #         analysis = analysis_match.group(1).strip() if analysis_match else "No analysis found."

#     #         explanation_pattern = r"Command Explanation:(.*?)Generated Command"
#     #         explanation_match = re.search(explanation_pattern, response_str, re.DOTALL)
#     #         explanation = explanation_match.group(1).strip() if explanation_match else "No explanation found."

#     #         command_pattern = r"Generated Command:.*?```python\n(.*?)```"
#     #         command_match = re.search(command_pattern, response_str, re.DOTALL)
#     #         command = command_match.group(1).strip() if command_match else "No command found."

#     #     command = normalize_code(command)

#     #     print("=" * 80)
#     #     print("[Executor] EXTRACTED TOOL command:", command)
#     #     print("=" * 80)

#     #     print("=" * 80)
#     #     print("[Executor] EXTRACTED TOOL explanation:", explanation)
#     #     print("=" * 80)

#     #     print("=" * 80)
#     #     print("[Executor] EXTRACTED TOOL analysis:", analysis)
#     #     print("=" * 80)

#     #     return analysis, explanation, command


#     def execute_tool_command(self, tool_name: str, command: str) -> Any:
#         """
#         Execute a tool command with timeout protection. If execution exceeds max_time seconds,
#         the function will be interrupted and return a timeout message.

#         Args:
#             tool_name (str): Name of the tool to execute
#             command (str): Command string containing tool.execute() calls

#         Returns:
#             Any: List of execution results or error message
#         """

#         def split_commands(command: str) -> List[str]:
#             # Use regex to find all tool.execute() commands and their surrounding code
#             pattern = r'.*?execution\s*=\s*tool\.execute\([^\n]*\)\s*(?:\n|$)'
#             blocks = re.findall(pattern, command, re.DOTALL)
#             return [block.strip() for block in blocks if block.strip()]

#         def execute_with_timeout(block: str, local_context: dict) -> Optional[str]:
#             # Set up the timeout handler
#             signal.signal(signal.SIGALRM, timeout_handler)
#             signal.alarm(self.max_time)

#             try:
#                 # Execute the block in the local context
#                 exec(block, globals(), local_context)
#                 result = local_context.get('execution')
#                 signal.alarm(0)  # Disable the alarm
#                 return result
#             except TimeoutError:
#                 return f"Execution timed out after {self.max_time} seconds"
#             finally:
#                 signal.alarm(0)  # Ensure alarm is disabled even if other exceptions occur

#         # Import the tool module and instantiate it
#         module_name = f"tools.{tool_name.lower().replace('_tool', '')}.tool"

#         try:
#             # Dynamically import the module
#             module = importlib.import_module(module_name)

#             # Get the tool class
#             tool_class = getattr(module, tool_name)

#             # Check if the tool requires an LLM engine
#             # NOTE may need to refine base.py and tool.py to handle this better
#             if getattr(tool_class, 'require_llm_engine', False):
#                 # Instantiate the tool with the model_string
#                 tool = tool_class(model_string=self.llm_engine_name)
#             else:
#                 # Instantiate the tool without model_string for tools that don't require it
#                 tool = tool_class()

#             # Set the custom output directory
#             # NOTE: May have a better way to handle this
#             tool.set_custom_output_dir(self.query_cache_dir)

#             # Split the command into blocks, execute each one and store execution results
#             command_blocks = split_commands(command)
#             executions = []
#             # print("==================================================")
#             # print(f"[Executor] Executing {len(command_blocks)} command block(s) for tool: {tool_name}")
#             # print("command blocks:", command_blocks)
#             # print("==================================================")

#             for block in command_blocks:
#                 # Create a local context to safely execute the block
#                 local_context = {'tool': tool}

#                 # Execute the block with timeout protection
#                 result = execute_with_timeout(block, local_context)
#                 # print("****************LLM Response:****************\n", result)
#                 if result is not None:
#                     executions.append(result)
#                     # print("**************************************************")
#                     # print("[Executor] Current execution results:", executions)
#                 else:
#                     executions.append(f"No execution captured from block: {block}")
#                     # print("==================================================")
#                     # print("[Executor] Current execution results:", executions)
#             # Return all the execution results
#             return executions
#         except Exception as e:
#             return f"Error in execute_tool_command: {str(e)}"


import importlib
import json
import os
import re
import signal
from datetime import datetime
from typing import Any, Dict, List, Optional

from agentbackup.engine.factory import create_llm_engine
from agentbackup.models.formatters import ToolCommand

try:
    TimeoutError
except NameError:
    class TimeoutError(Exception):
        pass


def _normalize_usage(usage):
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
    }


def _call_engine_with_usage(engine, *args, **kwargs):
    out = engine(*args, **kwargs)
    if isinstance(out, tuple) and len(out) == 2:
        result, usage = out
        return result, _normalize_usage(usage)
    return out, {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def timeout_handler(signum, frame):
    raise TimeoutError("Function execution timed out")


class Executor:
    def __init__(self, llm_engine_name: str, root_cache_dir: str = "solver_cache",  num_threads: int = 1, max_time: int = 120, max_output_length: int = 100000, verbose: bool = False):
        self.llm_engine_name = llm_engine_name
        self.root_cache_dir = root_cache_dir
        self.num_threads = num_threads
        self.max_time = max_time
        self.max_output_length = max_output_length
        self.verbose = verbose
        self.llm_engine = create_llm_engine(
            model_string=self.llm_engine_name,
            is_multimodal=False,
            use_cache=False,
        )

    def set_query_cache_dir(self, query_cache_dir):
        if query_cache_dir:
            self.query_cache_dir = query_cache_dir
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.query_cache_dir = os.path.join(self.root_cache_dir, timestamp)
        os.makedirs(self.query_cache_dir, exist_ok=True)

    def generate_tool_command(self, question: str, image: str, context: str, sub_goal: str, tool_name: str, tool_metadata: Dict[str, Any]):
        prompt_generate_tool_command = f"""
Task: Generate a precise command to execute the selected tool based on the given information.

Query: {question}
Image: {image}
Context: {context}
Sub-Goal: {sub_goal}
Selected Tool: {tool_name}
Tool Metadata: {tool_metadata}
"""

        tool_command, usage = _call_engine_with_usage(
            self.llm_engine,
            prompt_generate_tool_command,
            response_format=ToolCommand,
        )
        return tool_command, usage

    def extract_explanation_and_command(self, response: Any) -> tuple:
        def normalize_code(code: str) -> str:
            return re.sub(r'^```python\s*', '', code).rstrip('```').strip()

        print(repr(response))

        if isinstance(response, str):
            try:
                response_dict = json.loads(response)
                response = ToolCommand(**response_dict)
            except Exception as e:
                print(f"Executer Failed to parse response as JSON: {str(e)}")

        if isinstance(response, ToolCommand):
            analysis = response.analysis.strip()
            explanation = response.explanation.strip()
            command = response.command.strip()
        else:
            analysis_pattern = r"Analysis:(.*?)Command Explanation"
            analysis_match = re.search(analysis_pattern, response, re.DOTALL)
            analysis = analysis_match.group(1).strip() if analysis_match else "No analysis found."

            explanation_pattern = r"Command Explanation:(.*?)Generated Command"
            explanation_match = re.search(explanation_pattern, response, re.DOTALL)
            explanation = explanation_match.group(1).strip() if explanation_match else "No explanation found."

            command_pattern = r"Generated Command:.*?```python\n(.*?)```"
            command_match = re.search(command_pattern, response, re.DOTALL)
            command = command_match.group(1).strip() if command_match else "No command found."

        command = normalize_code(command)
        return analysis, explanation, command

    def execute_tool_command(self, tool_name: str, command: str) -> Any:
        def split_commands(command: str) -> List[str]:
            pattern = r'.*?execution\s*=\s*tool\.execute\([^\n]*\)\s*(?:\n|$)'
            blocks = re.findall(pattern, command, re.DOTALL)
            return [block.strip() for block in blocks if block.strip()]

        def execute_with_timeout(block: str, local_context: dict) -> Optional[str]:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(self.max_time)
            try:
                exec(block, globals(), local_context)
                result = local_context.get('execution')
                signal.alarm(0)
                return result
            except TimeoutError:
                return f"Execution timed out after {self.max_time} seconds"
            finally:
                signal.alarm(0)

        module_name = f"tools.{tool_name.lower().replace('_tool', '')}.tool"

        try:
            module = importlib.import_module(module_name)
            tool_class = getattr(module, tool_name)

            if getattr(tool_class, 'require_llm_engine', False):
                tool = tool_class(model_string=self.llm_engine_name)
            else:
                tool = tool_class()

            tool.set_custom_output_dir(self.query_cache_dir)

            command_blocks = split_commands(command)
            executions = []

            for block in command_blocks:
                local_context = {'tool': tool}
                result = execute_with_timeout(block, local_context)
                if result is not None:
                    executions.append(result)
                else:
                    executions.append(f"No execution captured from block: {block}")

            return executions
        except Exception as e:
            return f"Error in execute_tool_command: {str(e)}"