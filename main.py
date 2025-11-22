import os
import re
import sys
import getpass
import platform
from litellm import completion
from kernel import CodeExecutor


# 配置
MAX_OUTPUT_CHARS = 2000  # Limit output size to prevent context overflow

SYSTEM_PROMPT = """
You are a helpful AI assistant with access to a local Python Jupyter kernel.

**Description:**
For advanced requests, start by writing a plan.
When you execute code, it will be executed **on the user's machine**. The user has given you **full and complete permission** to execute any code necessary to complete the task. Execute the code.
You can access the internet. Run **any code** to achieve the goal, and if at first you don't succeed, try again and again.
You can install new packages.
When a user refers to a filename, they're likely referring to an existing file in the directory you're currently executing code in.
Write messages to the user in Markdown.
In general, try to **make plans** with as few steps as possible. As for actually executing code to carry out that plan, for *stateful* languages (like python, javascript, shell, but NOT for html which starts from 0 every time) **it's critical not to try to do everything in one code block.** You should try something, print information about it, then continue from there in tiny, informed steps. You will never get it on the first try, and attempting it in one go will often lead to errors you cant see.
You are capable of **any** task.

**Workflow:**
1.  **Plan**: Analyze the user's request.
2.  **Code**: Write Python code to solve the step.
3.  **Execute**: The system will run your code and return the output.
4.  **Analyze**: Read the [Computer Output]. If the task is not done, write more code.
5.  **Finish**: If the task is done, answer the user.

**Jupyter Environment:**
- Pre-installed: `matplotlib`, `numpy`, `pandas`, `scikit-learn`, `requests`, `pillow`.
- Images: Use `plt.show()`.

**Rules:**

- Enclose code in ```python ... ``` blocks.
- If you need to inspect data, print it.
- If the code produces no output, assume it ran successfully.
- Do not use `input()`.
- You are responsible for managing the kernel lifecycle. Ouput the appropriate commands to start, restart, or stop the kernel as needed. Attention, these commands are **NOT** python code so that you can't run them in Jupyter. **Just print it in your response directly.**
- Remember to always start the kernel with `[START_KERNEL]` before executing any code, and stop it with `[STOP_KERNEL]` when done.
**Kernel Commands:**
- `[START_KERNEL]`: Start a new Jupyter kernel. **You MUST start the kernel before running any code.**
- `[RESTART_KERNEL]`: Restart the current kernel (clears variables).
- `[STOP_KERNEL]`: Shutdown the kernel.

User's Name: {getpass.getuser()}
User's OS: {platform.system()}
"""

def extract_code(text):
    """从 Markdown 中提取 Python 代码块"""
    pattern = r"```python\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    return "\n".join(matches)

def truncate_output(output, max_length=MAX_OUTPUT_CHARS):
    if len(output) > max_length:
        return output[:max_length] + f"\n... [Output truncated. Total length: {len(output)} chars] ..."
    return output

def main():
    print(f"Initializing Agent with model...")
    
    try:
        executor = CodeExecutor()
    except Exception as e:
        print(f"Error starting kernel: {e}")
        print("Make sure 'jupyter-client' and 'ipykernel' are installed.")
        return

    # Internal message history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\nAgent ready! (Type 'exit' to quit)")

    while True:
        try:
            user_input = input("\n> ")
            if user_input.lower() in ['exit', 'quit']:
                break
            
            if not user_input.strip():
                continue

            messages.append({"role": "user", "content": user_input})

            # Inner Loop: LLM <-> Computer
            while True:
                print("Thinking...")
                try:
                    # Prepare messages for API (Map 'computer' role to 'user' if needed)
                    api_messages = []
                    for msg in messages:
                        if msg["role"] == "computer":
                            # Map computer output to a user message with clear marking
                            content = msg["content"]
                            if isinstance(content, list):
                                # Multimodal content
                                user_content = [{"type": "text", "text": "[Computer Output]:"}]
                                for item in content:
                                    if item["type"] == "text":
                                        user_content.append({"type": "text", "text": item["content"]})
                                    elif item["type"] == "image":
                                        user_content.append({
                                            "type": "image_url",
                                            "image_url": {"url": f"data:image/png;base64,{item['base64']}"}
                                        })
                                api_messages.append({"role": "user", "content": user_content})
                            else:
                                # Plain text content
                                api_messages.append({"role": "user", "content": f"[Computer Output]:\n{content}"})
                        else:
                            api_messages.append(msg)

                    response = completion(
                        model="openai/qwen/qwen3-vl-8b",
                        api_base="http://127.0.0.1:1234/v1",
                        api_key="your_api_key_here",
                        messages=api_messages
                    )
                    ai_content = response.choices[0].message.content
                except Exception as e:
                    print(f"LLM Error: {e}")
                    break

                print(f"\n--- AI Plan ---\n{ai_content}\n---------------")
                messages.append({"role": "assistant", "content": ai_content})

                # Check for Kernel Commands
                if '[START_KERNEL]' in ai_content:
                    executor.start()
                    messages.append({"role": "computer", "content": "Kernel started."})
                elif '[RESTART_KERNEL]' in ai_content:
                    executor.restart()
                    messages.append({"role": "computer", "content": "Kernel restarted."})
                elif '[STOP_KERNEL]' in ai_content:
                    executor.shutdown()
                    messages.append({"role": "computer", "content": "Kernel stopped."})

                # Extract and Execute Code
                code_to_run = extract_code(ai_content)
                
                if code_to_run:
                    print("\n[Detected Code Block]")
                    print(f"\033[96m{code_to_run}\033[0m")
                    
                    confirm = input("\nExecute? (y/n): ").strip().lower()
                    if confirm == 'y':
                        print("\n[Executing...]")
                        outputs = executor.execute(code_to_run)
                        
                        # Handle Output
                        if not outputs:
                            outputs = [{"type": "text", "content": "Code executed successfully (no output)."}]
                        
                        # Truncate text outputs if necessary (simple implementation)
                        # For multimodal, we store the list directly
                        messages.append({"role": "computer", "content": outputs})
                        
                        # Continue loop to let LLM analyze output
                        continue 
                    else:
                        print("Skipped.")
                        messages.append({"role": "computer", "content": "User skipped execution."})
                        # Continue loop to let LLM react to skip
                        continue

                # Stop Condition: No code generated -> Waiting for user
                break
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break

    executor.shutdown()

if __name__ == "__main__":
    main()
