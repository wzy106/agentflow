# 从零手写 ReAct Agent——为什么要造轮子

> 不用 LangChain，200 行 Python 实现一个能调用工具的 AI Agent。

## 什么是 ReAct

ReAct = Reasoning + Acting。普通的 LLM 调用是"一问一答"，ReAct 把它变成一个循环：

```
Think  →  LLM 分析问题，决定是否需要调工具
Act    →  调用 LLM 指定的工具（计算/搜索/代码执行）
Observe →  把工具执行结果还给 LLM
Repeat →  LLM 判断信息够了就输出答案，不够继续调工具
```

类比：普通 AI 是你问它答；ReAct Agent 是你问它，它先想想、动手查、再想想、再回答。

## 核心代码（30 行）

```python
def chat(self, user_input):
    self.memory.add_user_message(user_input)

    while step < max_steps:
        step += 1

        tools = get_schemas_for(self.allowed_tools)
        response = self.call_llm(self.memory.get_messages(), tools)
        msg = response.choices[0].message

        if not msg.tool_calls:
            self.memory.add_assistant_message(msg.content)
            return msg.content  # LLM 觉得不需要工具了，直接回答

        # 执行所有工具调用
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = execute(tc.function.name, **args)
            self.memory.add_tool_result(tc.id, result)

    return "达到最大步数"
```

关键点：
1. `while` 循环而非单次调用——LLM 可以多次调工具
2. 工具说明书（schemas）每轮都传——LLM 每步都能重新决策
3. 工具结果追加到对话历史——LLM 看到结果后可能继续调工具或结束
4. `max_steps` 上限防止死循环

## 为什么不用 LangChain

| 维度 | LangChain | 自己写 |
|------|-----------|--------|
| 代码量 | `from langchain.agents import create_react_agent` | 约 200 行 |
| 理解深度 | 知道 API 但不知道原理 | 知道每一步在干什么 |
| 调试难度 | 出错时 trace 进框架源码 | 所有代码都是自己写的 |
| 定制灵活性 | 受框架设计约束 | 想怎么改就怎么改 |
| 学习价值 | 学会用工具 | 学会造工具 |

LangChain 是"学开车"，自己写 ReAct 是"学造发动机"。面试官更想听你说后者。

## Function Calling 的坑

1. **tool_calls 是列表**：LLM 可能一次返回多个工具调用，必须全部处理。

2. **嵌套路径**：`response.choices[0].message.tool_calls[0].function.name`——容易写错。建议先从 JSON 转字典再看结构。

3. **arguments 是 JSON 字符串**：`tc.function.arguments` 返回的是 `'{"expression":"2+2"}'`，不是 dict。需要 `json.loads()` 解析。

4. **工具结果追加格式**：必须用 `role: "tool"` + `tool_call_id`，OpenAI 格式要求。

## 对话记忆

不做记忆的 Agent 就像金鱼——每次对话都是新的。滑动窗口机制：

```python
class ConversationMemory:
    def __init__(self, max_messages=20):
        self.messages = []

    def get_messages(self):
        return self.messages[-self.max_messages:]  # 只保留最近 N 条
```

system prompt 永远在第一行不动，后面的对话历史滑动裁剪，控制 token 消耗。

## 工具注册表

新增工具不改 Agent 代码——这是注册表模式的价值：

```python
_tools = {}       # 工具名 → 函数（程序用）
_schemas = []     # 工具说明书（给 LLM 看）

def register(name, desc, params, func):
    _tools[name] = func
    _schemas.append({"type": "function", "function": {...}})

def execute(name, **kwargs):
    return _tools[name](**kwargs)
```

## 总结

ReAct Agent 的本质就是：while 循环 + tool_calls 判断 + 工具执行 + 结果追加。200 行代码，30 行核心，自己写一遍就彻底理解 AI Agent 是怎么工作的。
