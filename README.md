# AI 群聊模拟与接话实验

在同一段对话里运行多个独立人设。规划 LLM 选下一位普通成员，接话模型单独决定实验机器人是否发言。普通成员的每条发言带 `reply_expected`，便于对照模型的接话时机。设计见 [架构说明](docs/design.md)。

## 安装与第一次运行

需要 Python 3.11 或更新版本。在项目目录打开 PowerShell。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m group_chat_sim demo --output runs/demo
```

`demo` 使用固定台词，便于检查日志和统计。打开 `runs/demo/transcript.md`，可以看到发言者标注和模型决定。

## 配置真实 LLM

复制 `experiment.example.toml` 为 `experiment.toml`。配置文件中的 `endpoint` 填**完整的 Chat Completions URL**，例如 `https://api.deepseek.com/chat/completions`。`model` 填供应商支持的模型名，`api_key_env` 填存放密钥的环境变量名。

| 配置项 | 调整内容 |
| --- | --- |
| `rounds` | 每场的普通成员消息数，1–1000。机器人插话单独计数 |
| `scenario` | 当前群聊主题及开场条件 |
| `[[participants]]` | 每段代表一名普通群成员。增删区块调整人数，支持 2–30 人 |
| `participants.persona` | 每人的说话习惯、兴趣和角色背景 |
| `[planner]` | 选择下一位普通成员的 LLM |
| `[experiment]` | 实验机器人姓名、人设和回复生成 LLM |
| `[gate]` | 判定实验机器人何时接话的本地模型 |

所有角色可以共用 `[providers.main]`。要分开配置，增加 `[providers.另一个名称]`，再为对应角色填写其 `provider`。角色表中的 `model` 可覆盖该供应商的默认模型。环回地址允许不填写 `api_key_env`。

项目优先读当前终端的环境变量。在 Windows 上，若当前终端没有该值，也会读取 Windows 用户环境变量。之前持久化的 `GROUP_SIM_API_KEY` 可直接沿用。密钥填入环境变量，TOML 只引用变量名。

```powershell
if (-not (Test-Path .\experiment.toml)) { Copy-Item .\experiment.example.toml .\experiment.toml }
& .\.venv\Scripts\python.exe -m group_chat_sim check --config experiment.toml
& .\.venv\Scripts\python.exe -m group_chat_sim run --config experiment.toml --output runs/live-01
```

`check` 在本地验证设置、模型能否加载、所需密钥是否可读。每次运行使用新的输出目录。

角色返回的 JSON 无法解析或字段不符时，程序会保留当时的聊天历史，要求该角色重试一次。仍失败时，记录对应错误。

## 更换接话模型

模型和插件路径以 **TOML 所在目录** 为基准。`[experiment].model` 控制小舟说什么，`[gate]` 控制小舟何时说话。

### 使用已迁移的 B0、SVM

```toml
[gate]
kind = "frozen"
model_path = "models/B0.json"
```

改为 `models/SVM_text.json` 即可切换。两份文件保留原来的特征与冻结门槛，能脱离原项目运行。它们沿用训练时的“小舟”昵称范围，没有提到昵称的当前消息会记录为跳过。使用自定义模型时，可以选择任意机器人昵称和覆盖范围。

### 加载自己的 sklearn 文本分类器

在训练时把文本编码器和二分类器放进同一个 pipeline。保存的 pipeline 应接受 `list[str]` 形式的当前消息，并以 `1` 代表接话、`0` 代表沉默。使用与训练兼容的 Python、scikit-learn 版本安装 `.[sklearn]`，再配置：

```toml
[gate]
kind = "joblib"
model_path = "local_models/my_classifier.joblib"
threshold = 0.65
nickname_only = false

[gate.options]
score = "probability"  # 用 decision_function 的 SVM 改用 "margin"
```

`check`、`run`、`replay` 命令加 `--allow-local-code`，以显式授权加载自己信任的 joblib 文件。接话条件是分数大于或等于 `threshold`。

### 接任意算法、历史编码器或本地推理后端

```toml
[gate]
kind = "python"
entrypoint = "examples/custom_gate.py:load_gate"
threshold = 0.5
```

从 [自定义判定器示例](examples/custom_gate.py) 开始。工厂接收关键字 `model_path`、`threshold`、`experiment`、`options`。可以配置可选 `model_path`，并在 `[gate.options]` 放自定义参数。工厂返回一个实现 `decide(history)` 的对象。`history` 按时间顺序排列，最后一条是当前普通成员消息。可以使用全部可见历史和发送人关系，返回 `GateDecision(score, should_reply, reason)`，其中 `should_reply=None` 表示无法评分。已安装的 Python 模块也可以写成 `package.module:factory`。运行时加 `--allow-local-code`。

## 查看与重放

- `transcript.md` 按顺序显示正文和两种标志。作者标注是发言者对是否该接话的判断，模型决定是本场分类器的判定。
- `events.jsonl` 保留逐条事件，包括判定分数、跳过原因和生成失败。
- `summary.json` 汇总接对、误接、漏接、正确沉默、跳过和实际回复。没有对应分母时，相关指标记为 `null`。

对同一场对话比较两个判定器时，先换 `[gate]`，再执行：

```powershell
& .\.venv\Scripts\python.exe -m group_chat_sim replay --config experiment.toml `
    --events runs/live-01/events.jsonl --output runs/live-01/replay-svm.json
```

重放读取记录里当时可见的消息，保存新判定及指标。聊天文本来自原记录，后续讨论沿用原轨迹。这个命令可用于此前微信项目生成的完整模拟日志。

开发测试可安装 `.[test,sklearn]` 后运行 `python -m pytest`。
