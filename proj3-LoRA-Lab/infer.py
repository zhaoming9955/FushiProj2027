"""单题离线推理调试：直接改下面配置运行，只生成文本，不执行命令。"""

from bashlab.model import MODEL, Qwen, read_tools

MODEL_DIR = MODEL
PROMPT = "请输出 app.log 中包含 ERROR 的所有行。"
USE_TOOLS = True
THINKING = False
MAX_NEW_TOKENS = 256


if __name__ == "__main__":
    model = Qwen(MODEL_DIR)
    tools = read_tools() if USE_TOOLS else None
    result = model.generate(PROMPT, tools, THINKING, MAX_NEW_TOKENS)
    print(result["reply"])
    print(f"[{model.device} | {result['output_tokens']} tokens | {result['seconds']} s | truncated={result['truncated']}]")
