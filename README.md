# Local Python Agent

一个最小化的本地代码执行 Agent。
- 使用 `litellm` 调用大模型。
- 使用 `jupyter-client` 在本地运行 Python 代码。
- 支持 `matplotlib` 绘图（通过 PIL 弹窗显示）。
- 执行敏感操作（代码运行）前需人工确认。

## 安装

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

2. 在main.py中修改你的api_key和model

## 运行

```bash
python main.py
```

## 示例

**用户**: "帮我画一个正弦函数图像"
**Agent**: (生成代码) -> (用户确认 'y') -> (弹窗显示图片)
