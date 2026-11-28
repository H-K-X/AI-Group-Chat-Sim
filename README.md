# AI 群聊模拟与接话实验

用多个 LLM 角色模拟群聊，检验训练好的模型能否判断机器人该何时开口。规划 LLM 选择下一位普通成员，成员生成发言并附上 `reply_expected`。接话模型独立评分，决定是否调用实验机器人生成回复。每次运行保存原始对话、参考标签、模型分数和汇总指标。[设计说明](docs/design.md)

## 安装并离线试跑

需要 **Python 3.11 或更新版本**。下载或克隆项目后，在项目根目录运行以下命令。

Windows PowerShell：

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim demo --output runs/demo-01
```

macOS 或 Linux：

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -e .
./.venv/bin/python -X utf8 -m group_chat_sim demo --output runs/demo-01
```

`demo` 用固定台词验证发言、评分和记录流程，无需 API Key 或在线请求。打开 `runs/demo-01/transcript.md` 查看结果。每次运行选择一个新输出目录。

## 配置真实对话

首次使用时，将 [`experiment.example.toml`](experiment.example.toml) 复制为 `experiment.toml`。如果已有本地配置，直接编辑现有文件。PowerShell 的复制命令如下。

```powershell
if (-not (Test-Path .\experiment.toml)) { Copy-Item .\experiment.example.toml .\experiment.toml }
```

在 `[providers.main]` 中填写供应商的**完整 Chat Completions URL**，例如 `https://api.example.com/v1/chat/completions`，以及供应商支持的 `model`。`api_key_env` 填环境变量名，示例使用 `GROUP_SIM_API_KEY`。在启动进程的环境中提供密钥，TOML 只保存变量名。Windows 也支持读取同名的用户环境变量。在本机环回地址使用无需密钥的服务时，可以省略 `api_key_env`。

首次在 Windows PowerShell 使用 API，运行下面这段命令并按提示输入密钥。若系统已保存 `GROUP_SIM_API_KEY`，可以直接运行实验。

```powershell
$simKey = Read-Host '输入 API Key' -AsSecureString
$env:GROUP_SIM_API_KEY = [System.Net.NetworkCredential]::new('', $simKey).Password
Remove-Variable simKey
```

macOS 或 Linux 的 Bash 终端可用 `read -rs GROUP_SIM_API_KEY` 隐藏输入，再用 `export GROUP_SIM_API_KEY` 将它传给实验进程。

| 配置项 | 内容 |
| --- | --- |
| `rounds` | 每场普通成员的发言数，取 1–1000。实验机器人的回复另计。 |
| `scenario` | 群聊主题与开场条件。 |
| `[[participants]]` | 每段代表一个普通成员，支持 2–30 人。为每人设置独立的 ID、显示名和 `persona`。 |
| `[planner]` | 选择下一位普通成员的 LLM。 |
| `[experiment]` | 实验机器人的姓名、人设、供应商和回复生成模型。 |
| `[gate]` | 判定实验机器人何时接话的本地模型。 |

各角色可共享 `[providers.main]`。要分开配置，可以添加 `[providers.another]`，再把指定角色的 `provider` 指向 `another`。角色表中的 `model` 可以覆盖供应商的默认模型。

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim check --config experiment.toml
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim run --config experiment.toml --output runs/live-01
```

在 macOS 或 Linux 上，把 PowerShell 的 Python 启动部分换成 `./.venv/bin/python`。`check` 在本地验证配置、模型加载和所需密钥是否可读。实际的供应商请求在 `run` 时发出。

## 接入接话模型

模型与插件的相对路径以 **TOML 文件所在目录**为基准。`[experiment]` 设置生成回复的 LLM，`[gate]` 设置决定何时接话的分类器。

### 用仓库自带的朴素贝叶斯或 SVM

```toml
[gate]
kind = "frozen"
model_path = "models/B0.json"
```

将路径改成 `models/SVM_text.json` 即可切换。两份模型保留了原特征和冻结门槛，直接从 JSON 加载。设置实验机器人姓名为“小舟”。这两份模型沿用训练时的昵称范围，未提到“小舟”的当前消息会记为跳过。

### 直接加载自己的 sklearn 文本模型

把文本编码器和分类器一起保存为 sklearn Pipeline，例如用 `joblib.dump(pipeline, "my_classifier.joblib")` 导出。Pipeline 应接收 `list[str]` 形式的当前消息，类别必须是整数 `0` 和 `1`，分别表示沉默和接话。使用训练时兼容的 Python、scikit-learn 与其他依赖版本，安装项目的 sklearn 可选依赖。

```powershell
& .\.venv\Scripts\python.exe -m pip install -e '.[sklearn]'
```

将模型放在 `local_models` 并修改 `experiment.toml`。

```toml
[gate]
kind = "joblib"
model_path = "local_models/my_classifier.joblib"
threshold = 0.65
nickname_only = false

[gate.options]
score = "probability"
```

`probability` 使用 `predict_proba` 返回的类别 `1` 概率。使用 `decision_function` 的线性 SVM 改填 `margin`。把示例的 `0.65` 换成在验证集选好的分数门槛，分数达到它就接话。

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim check --config experiment.toml --allow-local-code
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim run --config experiment.toml --allow-local-code --output runs/my-model-01
```

### 用 Python 适配器接入上下文模型

如果模型读取聊天历史、说话人或自定义特征，可以从 [上下文适配器](examples/custom_gate.py) 开始。它在启动时载入已训练的模型，并将聊天历史转成训练时需要的输入。

```toml
[gate]
kind = "python"
entrypoint = "examples/custom_gate.py:load_gate"
model_path = "local_models/my_context_pipeline.joblib"
threshold = 0.65

[gate.options]
history_messages = 6
```

示例接收能对 `current`、`previous_text` 和 `previous_is_bot` 三个字段调用 `predict_proba` 的二分类 Pipeline。使用其他特征或推理框架时，按训练输入修改适配器。

工厂接收 `model_path`、`threshold`、`experiment` 和 `options` 四个关键字参数，返回带 `decide(history)` 方法的对象。`history` 按时间顺序排列，最后一条是当前成员消息。返回 `GateDecision(score, should_reply, reason)`，其中 `should_reply` 为 `true`、`false` 对应的 Python 布尔值，或表示跳过的 `None`。入口也可以写成 `package.module:factory`。

Python 插件和 joblib 文件在加载时能执行本地代码，使用自己信任的工件，并给 `check`、`run` 或 `replay` 加上 `--allow-local-code`。

## 查看结果与重放

- `transcript.md` 按顺序显示发言正文、发言者对“此刻是否该接话”的参考标志，以及分类器实际决定。
- `events.jsonl` 记录逐条判断、模型分数、跳过原因和回复生成错误。
- `summary.json` 汇总接对、误接、漏接、正确沉默、跳过、精确率、召回率和实际回复数。跳过与沉默分开统计，分母为零的指标记作 `null`。

换一个 `[gate]` 后，用同一场的完整 `events.jsonl` 做离线重放。也可以用离线示例生成的日志来检查自定义模型能否推理。

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m group_chat_sim replay --config experiment.toml `
    --events runs/live-01/events.jsonl --output runs/live-01/replay-new-model.json
```

若使用自己的 joblib 或 Python 适配器，在重放命令后加 `--allow-local-code`。重放保留现有对话和参考标志，只计算新模型的分数与判定，无需调用聊天生成 API。比较两场实时运行时，记得机器人先前的回复会影响后面的对话。参考标志由发言者给出，有争议的错例可以结合正文复核。

分享时可只包含源码与配置模板。API Key 由接收者自行配置，本地 `experiment.toml`、`local_models/` 与 `runs/` 已设置为 Git 忽略项。开发测试可安装 `.[test,sklearn]` 后运行 `python -m pytest`。
