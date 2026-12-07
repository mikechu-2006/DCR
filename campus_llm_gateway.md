# 校园 LLM 网关（Qwen 系列）接入文档

> 本文档基于 2026-12-03 对 `10.120.17.81:5000` 的真实探测结果编写。
> 所有模型可用性结论都来自实际调用，而非网关的模型列表（两者差异很大）。
> 复现脚本见文末第 9 节。

---

## 0. 一句话结论

| 项目 | 结论 |
|---|---|
| 协议 | OpenAI 兼容 + Anthropic 兼容，两套都活着 |
| 推荐用法 | **OpenAI 兼容接口 + `openai` SDK**，兼容性最好 |
| 模型总数 | `/v1/models` 列 **199** 个 |
| 实际可对话（OpenAI 侧） | **70 个**（69 个实测正常返回 + `kimi-k3` 需放大 `max_tokens`） |
| 实际可对话（Anthropic 侧） | **21 个**（白名单，见 5.6） |
| 实际可出图 | **7 个** |
| 视觉（读图） | ✅ 可用，但**必须传 base64 data URI**，传 URL 会 400（见 5.8） |
| 视频 | 提交任务可，**查任务接口 502 不可用** |
| ⚠️ 最大坑 | **每个请求有 ~48–52 秒的固定延迟**，即使 `max_tokens=4`、即使流式首 token |
| ⚠️ 第二坑 | 本机 `ALL_PROXY=socks5h` + `no_proxy` 含 `[::1]` 会让 httpx / openai SDK 直接崩 |

---

## 1. 基本信息

| 项 | 值 |
|---|---|
| 主机 | `http://10.120.17.81:5000` |
| OpenAI Base URL | `http://10.120.17.81:5000/llm_gw/v1` |
| Anthropic Base URL | `http://10.120.17.81:5000/llm_gw/anthropic` |
| API Key | `sk-gw-...`（见 `/home/mikechu/Documents/cources/2290/tmp.txt`） |
| 健康检查 | `GET /llm_gw/healthz` → `{"ok":true,"name":"LLM Gateway"}` |
| 网关首页 | `GET /llm_gw/` → 自带端点说明的 HTML 页 |

>`/healthz`（根路径）是 nginx 404，只有 `/llm_gw/healthz` 有效。

---

## 2. 鉴权

两种请求头**都支持**，OpenAI 侧与 Anthropic 侧均可：

```http
Authorization: Bearer sk-gw-xxxxxxxx
```
```http
x-api-key: sk-gw-xxxxxxxx
```

鉴权失败响应：

```json
// OpenAI 侧 401
{"error":{"message":"API Key 无效 / Invalid API key","type":"gateway_error","code":"gateway_error"}}

// Anthropic 侧 401
{"type":"error","error":{"type":"api_error","message":"缺少 API Key：请通过 Authorization: Bearer 或 x-api-key 提供 / Missing API key"}}
```

---

## 3. 端点清单

| 端点 | 方法 | 状态 | 说明 |
|---|---|---|---|
| `/llm_gw/v1/chat/completions` | POST | ✅ 可用 | 主接口，文本 / 视觉 / 图像 |
| `/llm_gw/v1/models` | GET | ✅ 可用 | 返回 199 个模型（超集，含大量不可用） |
| `/llm_gw/anthropic/v1/messages` | POST | ⚠️ 部分可用 | Anthropic 协议，**仅 21 个模型放行** |
| `/llm_gw/anthropic/v1/models` | GET | ✅ 可用 | 与 OpenAI 侧列表完全一致（但不代表都放行） |
| `/llm_gw/v1/images/generations` | POST | ✅ 可用 | 图像生成，返回 `data[].url` |
| `/llm_gw/v1/video/synthesis` | POST | ⚠️ 半可用 | 提交成功返回 `task_id` |
| `/llm_gw/v1/tasks/<id>` | GET | ❌ 不可用 | 恒返回 **502 PoolTimeout** |
| `/llm_gw/v1/embeddings` | POST | ❌ 404 | 未实现 |
| `/llm_gw/v1/audio/speech` | POST | ❌ 404 | 未实现 |
| `/llm_gw/v1/rerank` | POST | ❌ 404 | 未实现 |
| `/healthz` | GET | ❌ 404 | 是 nginx，不是网关 |

---

## 4. 可用模型清单（实测）

### 4.1 文本对话 — 69 个确认可用

判据：`POST /v1/chat/completions`，`max_tokens=64`，返回 HTTP 200 且 `message.content` 非空。

#### Qwen 系（52 个）

| 家族 | 模型 |
|---|---|
| qwen-max / plus | `qwen-max`、`qwen-plus`、`qwen-plus-latest`、`qwen-plus-2025-01-25`、`qwen-plus-2025-04-28`、`qwen-plus-2025-07-14`、`qwen-plus-2025-12-01`、`qwen-plus-character` |
| qwen-flash | `qwen-flash`、`qwen-flash-character` |
| 翻译 mt | `qwen-mt-flash`、`qwen-mt-lite`、`qwen-mt-plus` |
| 视觉 / OCR | `qwen-vl-ocr-2025-11-20`、`qwen3-vl-plus`、`qwen3-omni-flash` |
| 代码 | `qwen3-coder-flash` |
| **qwen3.5**（13） | `qwen3.5-122b-a10b`、`qwen3.5-27b`、`qwen3.5-35b-a3b`、`qwen3.5-397b-a17b`、`qwen3.5-flash`、`qwen3.5-flash-2026-02-23`、`qwen3.5-omni-flash`、`qwen3.5-omni-flash-2026-03-15`、`qwen3.5-omni-plus`、`qwen3.5-omni-plus-2026-03-15`、`qwen3.5-plus`、`qwen3.5-plus-2026-02-15`、`qwen3.5-plus-2026-04-20` |
| **qwen3.6**（6） | `qwen3.6-27b`、`qwen3.6-35b-a3b`、`qwen3.6-flash`、`qwen3.6-flash-2026-04-16`、`qwen3.6-plus`、`qwen3.6-plus-2026-04-02` |
| **qwen3.7**（9） | `qwen3.7-flash`、`qwen3.7-flash-2026-07-15`、`qwen3.7-max`、`qwen3.7-max-2026-05-17`、`qwen3.7-max-2026-05-20`、`qwen3.7-max-2026-06-08`、`qwen3.7-max-preview`、`qwen3.7-plus`、`qwen3.7-plus-2026-05-26` |
| **qwen3.8**（6） | `qwen3.8-2.4t-a95b`、`qwen3.8-27b`、`qwen3.8-flash`、`qwen3.8-max`、`qwen3.8-max-0902`、`qwen3.8-omni-flash` |
| qwen4 | `qwen4-max` |

#### 其他厂商（17 个）

| 厂商 | 模型 |
|---|---|
| DeepSeek（5） | `deepseek-v4-pro`、`deepseek-v4-pro-0813`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017`、`deepseek-v4-flash-0731` |
| GLM（6） | `glm-5`、`glm-5.1`、`glm-5.2`、`glm-5.2-fast-preview`、`glm-5.3`、`glm-5.3-prime` |
| Kimi（4） | `kimi-k2.5`、`kimi-k2.6`、`kimi-k2.7-code`、`kimi-k3.1-pro` |
| MiniMax（1） | `MiniMax-M2.5` |
| 路由（1） | `auto`（网关自动选模型） |

#### 特殊：`kimi-k3`
HTTP 200 能出 token，但 64 token **全被 reasoning 吃掉**，`content` 为空、`finish_reason=length`。
用时把 `max_tokens` 提到 512+ 才能拿到正文。

### 4.2 图像生成 — 7 个确认可用

| 模型 | 实测耗时 | 端点 |
|---|---|---|
| `qwen-image-2.0` | 52s | `/v1/images/generations` |
| `qwen-image-2.0-pro` | 61s | 同上 |
| `qwen-image-3.0` | 93s | 同上 |
| `qwen-image-3.0-pro` | 90s | 同上 |
| `wan2.7-image` | 63s | 同上 |
| `wan2.7-image-pro` | 70s | 同上 |
| `z-image-turbo` | 51s | 同上 |

### 4.3 视频

`wan3.0-video`：`POST /v1/video/synthesis` 返回
```json
{"output":{"task_id":"c394f801-...","task_status":"PENDING"},"request_id":"..."}
```
但 `GET /v1/tasks/<task_id>` 恒返回 502，**拿不到结果**，实际不可用。

### 4.4 不可用 / 半可用（别浪费时间）

| 类别 | 数量 | 表现 |
|---|---|---|
| 列表里有但**不存在** | 77 | `404 {"code":"model_not_found","message":"Model not exist."}` |
| realtime 语音/omni | 11 | HTTP 200 但只返回 `{"status_message":"Success."}`，无内容（需 WebSocket） |
| 网关自带 mock 测试模型 | 9 | `pre-mock_*` 返回固定中文假数据「这是一个模拟的文本生成结果。」 |
| 400 参数/路由问题 | 12 | embedding 走 chat 报 `url error`；TTS 缺 `voice`；`qwq-plus-2025-03-05` 仅支持流式；`mindlab/...` 上游未开通 |
| 上游故障 | 4 | 500：`ccai-pro`、`qwen-audio-3.0-tts-plus`、`qwen3-omni-flash-realtime-2025-09-15`、`qwen3-s2s-flash-realtime` |
| embedding | 3 | `text-embedding-v3/v4`、`qwen3.7-text-embedding` 走 chat 报 `url error`，且无 embeddings 端点 → **不可用** |
| 其他异常 | 2 | `tongyi-tingwu-slp` 返回 HTTP 200 但 body 是 `"[]"`；`kimi-k3` 需放大 `max_tokens`（见 4.1） |

**77 个 404 的完整清单**（在名单里但调不通）：

```
ZHIPU/GLM-5.3, deepseek-v3.2, deepseek-v4-flash, qwen-coder-plus, qwen-image-edit-max,
qwen-image-edit-max-2026-01-16, qwen-image-edit-plus, qwen-image-edit-plus-2025-10-30,
qwen-image-edit-plus-2025-12-15, qwen-image-max, qwen-image-max-2025-12-30, qwen-image-plus,
qwen-image-plus-2026-01-09, qwen-mt-turbo, qwen-omni-turbo, qwen-plus-2025-09-11, qwen-turbo,
qwen-vl-max, qwen-vl-plus, qwen2-7b-instruct, qwen3-14b, qwen3-235b-a22b,
qwen3-235b-a22b-instruct-2507, qwen3-235b-a22b-thinking-2507, qwen3-30b-a3b,
qwen3-30b-a3b-instruct-2507, qwen3-30b-a3b-thinking-2507, qwen3-32b, qwen3-8b,
qwen3-asr-flash-2026-02-10, qwen3-asr-flash-realtime-2025-10-27,
qwen3-asr-flash-realtime-2026-02-10, qwen3-coder-480b-a35b-instruct, qwen3-coder-next,
qwen3-coder-plus, qwen3-coder-plus-2025-07-22, qwen3-coder-plus-2025-09-23,
qwen3-livetranslate-flash-realtime, qwen3-livetranslate-flash-realtime-2025-09-22,
qwen3-max, qwen3-max-2025-09-23, qwen3-max-2026-01-23, qwen3-max-preview,
qwen3-next-80b-a3b-instruct, qwen3-next-80b-a3b-thinking, qwen3-omni-30b-a3b-captioner,
qwen3-omni-flash-2025-09-15, qwen3-omni-flash-2025-12-01, qwen3-omni-flash-realtime,
qwen3-omni-flash-realtime-2025-12-01, qwen3-tts-flash-2025-09-18, qwen3-tts-flash-2025-11-27,
qwen3-tts-flash-realtime-2025-09-18, qwen3-tts-flash-realtime-2025-11-27,
qwen3-tts-instruct-flash, qwen3-tts-instruct-flash-2026-01-26,
qwen3-tts-instruct-flash-realtime, qwen3-tts-instruct-flash-realtime-2026-01-22,
qwen3-tts-vc-2026-01-22, qwen3-tts-vc-realtime-2025-11-27, qwen3-tts-vc-realtime-2026-01-15,
qwen3-tts-vd-2026-01-26, qwen3-tts-vd-realtime-2025-12-16, qwen3-tts-vd-realtime-2026-01-15,
qwen3-vl-235b-a22b-instruct, qwen3-vl-235b-a22b-thinking, qwen3-vl-flash,
qwen3-vl-flash-2025-10-15, qwen3-vl-flash-2026-01-22, qwen3-vl-plus-2025-09-23,
qwen3-vl-plus-2025-12-19, qwen3.6-max-preview, qwq-plus, qvq-max, kimi-k3.1, kimi/kimi-k3,
qwen-image-edit
```

> ⚠️ 注意几个反直觉的：`qwen3-max` 404，但 `qwen3.7-max` 可用；`qwen-turbo` 404，但 `qwen-flash` 可用；`deepseek-v3.2` 404，但 `deepseek-v4-pro` 可用。**别信模型列表，要实测。**

---

## 5. 怎么交互

### 5.1 curl — 最简对话

```bash
curl -sS -m 120 http://10.120.17.81:5000/llm_gw/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.7-max",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 32
  }'
```

实测返回：

```json
{
  "id": "chatcmpl-a549775a-...",
  "object": "chat.completion",
  "created": 1796306836,
  "model": "qwen-plus",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "OK"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 13, "completion_tokens": 1, "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 0}}
}
```

### 5.2 Python + openai SDK（推荐）

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-gw-xxxxxxxx",
    base_url="http://10.120.17.81:5000/llm_gw/v1",
)

# 普通对话
r = client.chat.completions.create(
    model="qwen3.7-max",
    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    max_tokens=32,
)
print(r.choices[0].message.content)          # 'OK'
print(r.choices[0].message.reasoning_content) # 思考过程（多数模型都带）
```

实测输出：`SDK chat: 'OK' | reasoning: True | 50.2s`

>`reasoning_content` 是 OpenAI SDK 的**非标准字段**，访问时用 `getattr(msg, "reasoning_content", None)` 更安全。

### 5.3 流式

```python
stream = client.chat.completions.create(
    model="qwen3.7-flash",
    messages=[{"role": "user", "content": "count 1..3"}],
    max_tokens=24,
    stream=True,
)
for chunk in stream:
    d = chunk.choices[0].delta if chunk.choices else None
    if d and d.content:
        print(d.content, end="", flush=True)
```

实测：`SDK stream: TTFB 47.6s total 49.7s -> '1, 2, 3'`

原始 SSE 帧长这样（`data:` 前缀，每帧含 `delta`，思考阶段走 `reasoning_content` 而非 `content`）：

```
data: {"id":"chatcmpl-48425bbb-...","object":"chat.completion.chunk","choices":[{"index":0,
       "delta":{"content":"","reasoning_content":"Thinking"},"finish_reason":null}]}
```

> ⚠️ 流式**不会**改善首 token 延迟——TTFB 仍是 ~48s。延迟来自网关调度，不是生成。

### 5.4 关闭思考链

加 `"enable_thinking": false`，响应里就没有 `reasoning_content`，`content` 直接给答案：

```json
{"choices":[{"message":{"role":"assistant","content":"Hello! How can I help you today"},
             "finish_reason":"length"}]}
```

### 5.5 Function calling / 工具调用

```python
r = client.chat.completions.create(
    model="qwen3.6-plus",
    messages=[{"role": "user", "content": "Beijing weather? call the tool"}],
    max_tokens=128,
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "get weather",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}},
                           "required": ["city"]},
        },
    }],
)
print(r.choices[0].finish_reason)   # 'tool_calls'
for tc in r.choices[0].message.tool_calls:
    print(tc.function.name, tc.function.arguments)
```

实测返回：`finish=tool_calls calls=[('get_weather', '{"city": "Beijing"}')]`

> 坑：网关**有时会把同一个 tool_call 重复返回两份**（`index: 0` 和 `1`，参数相同）。落库前按 `(name, arguments)` 去重。

### 5.6 Anthropic 协议

```bash
curl -sS -m 120 http://10.120.17.81:5000/llm_gw/anthropic/v1/messages \
  -H "x-api-key: $KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.7-max",
    "max_tokens": 32,
    "messages": [{"role": "user", "content": "Say OK"}]
  }'
```

实测返回（注意 `thinking` 块也会作为 content 返回）：

```json
{
  "id": "msg_b8437f21-...",
  "type": "message",
  "role": "assistant",
  "model": "qwen3.7-max",
  "content": [
    {"type": "thinking", "signature": "", "thinking": "Thinking Process: ..."},
    {"type": "text", "text": "OK"}
  ],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 12, "output_tokens": 107,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
}
```

Anthropic 侧工具调用也正常（`stop_reason: "tool_use"`，`{"type":"tool_use","id":"toolu_...","name":"get_weather","input":{"city":"Beijing"}}`），流式事件也标准（`message_start` → `content_block_start` → `content_block_delta` → …）。

#### ⚠️ Anthropic 侧只支持 21 个模型（白名单）

Anthropic 协议端点和 OpenAI 端点**共用同一份 199 个模型列表**，但实际只放行 **21 个**。
其余全部报 `400 {"request_id":"...","code":"InvalidParameter","message":"Model not exist."}`。

**实测可用的 21 个：**

| 厂商 | 模型 |
|---|---|
| Qwen（7） | `qwen3.6-flash`、`qwen3.6-plus`、`qwen3.7-max`、`qwen3.7-plus`、`qwen3.8-flash`、`qwen3.8-max`、`qwen4-max` |
| DeepSeek（5） | `deepseek-v4-pro`、`deepseek-v4-pro-0813`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017`、`deepseek-v4-flash-0731` |
| GLM（4） | `glm-5`、`glm-5.1`、`glm-5.2`、`glm-5.3` |
| Kimi（3） | `kimi-k2.5`、`kimi-k2.6`、`kimi-k2.7-code` |
| 其他（2） | `MiniMax-M2.5`、`auto` |

**白名单规律**（推测）：
- 只放**旗舰别名**，**任何带日期后缀的快照都不行**（`qwen3.7-max` ✅ 但 `qwen3.7-max-2026-05-17` ❌）。
- `qwen3.5-*` 整代、`qwen-plus`/`qwen-max`/`qwen-flash` 老系、`qwen3-coder-flash`、`glm-5.3-prime`、`kimi-k3.1-pro` 都不在白名单。
- 同一模型在 OpenAI 侧可用、Anthropic 侧不可用是**常态**。

**结论：除非必须用 Anthropic SDK/协议，否则一律走 OpenAI 兼容接口（70 个模型任选）。**

### 5.7 图像生成

方式 A — OpenAI 风格（推荐）：

```bash
curl -sS -m 300 http://10.120.17.81:5000/llm_gw/v1/images/generations \
  -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen-image-2.0","prompt":"a red cube on a white table","n":1,"size":"1024*1024"}'
```

返回（`data[].url`，是带签名的 OSS 临时链接，约 7 天过期）：

```json
{"created":1796308842,"model":"qwen-image-2.0",
 "data":[{"url":"https://dashscope-f4de.oss-accelerate.aliyuncs.com/7d/22/20261203/...png?Expires=1796914641&..."}]}
```

方式 B — 走 chat/completions，`content` 必须是**列表**格式：

```bash
curl -sS -m 300 http://10.120.17.81:5000/llm_gw/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen-image-2.0","messages":[{"role":"user","content":[{"type":"text","text":"a blue cat"}]}]}'
```

返回是 DashScope 原生结构（**不是** OpenAI 结构）：

```json
{"request_id":"006e2ed7-...",
 "output":{"choices":[{"message":{"content":[{"image":"https://...png"}],"role":"assistant"},
                       "finish_reason":"stop"}]},
 "usage":{"image_count":1,"height":2048,"width":2048}}
```

> 坑：图像模型用**字符串** content 会报
> `400 {"code":"InvalidParameter","message":"Input should be a valid list: input.messages.0.content"}`。
> 图像模型也**不支持** `stream`。生成一张要 50–93 秒，客户端超时别设太短。

### 5.8 视觉输入（读图）

**必须用 base64 data URI，不能传图片 URL。**

```python
import base64, json, subprocess

uri = "data:image/png;base64," + base64.b64encode(open("test.png","rb").read()).decode()
payload = {
    "model": "qwen3-vl-plus",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": "What color is this image? One word."},
        ],
    }],
    "max_tokens": 64,
}
```

实测结果：

| 模型 | 方式 | 结果 |
|---|---|---|
| `qwen3-vl-plus` | base64 data URI | ✅ 200，回答 `'Red'`（47s） |
| `qwen3.5-omni-plus` | base64 data URI | ✅ 200，回答 `'Red'`（48s） |
| `qwen3-vl-plus` | OSS 图片 URL | ❌ 400 `Failed to download multimodal content` |
| `qwen-vl-ocr-2025-11-20` | OSS 图片 URL | ❌ 400 `Failed to download multimodal content` |

> 传 URL 时上游尝试下载图片会失败（即使该 URL 在本地 curl 得通），
> 所以**一切视觉请求都要自己转 base64**。base64 会让请求体变大，
> 大图建议先缩到 1024px 以内再编码。

---

## 6. 延迟与容量（重要）

**每个请求都有 ~48–52 秒的固定开销**，与模型、`max_tokens`、是否流式无关：

| 测试 | 耗时 |
|---|---|
| `qwen3.7-max`，`max_tokens=4`，第 1 次 | 50.95s |
| `qwen3.7-max`，`max_tokens=4`，第 2 次 | 51.36s |
| `qwen3.7-max`，`max_tokens=8`，`enable_thinking=false` | 104.36s（有波动） |
| SDK 普通对话 | 50.2s |
| SDK 流式 **首 token（TTFB）** | **47.6s** |
| Anthropic messages | 49.04s |
| 91 个候选模型批量校验（80 条有效响应）中位数 | 49.5s（min 46.9s / max 116.4s） |

**含义**：
- 这是调度/排队开销，**不是**推理慢——流式首包就要等 ~48s。
- 单次交互式使用体验很差；适合**批处理 / 后台任务**。
- 客户端超时**至少设 120s**，建议 300s（图像）。
- 并发探测时 10 并发仍稳定（199 个模型 10 并发 ~11 分钟跑完），未触发限流。

---

## 7. 错误码表

| HTTP | `code` / 类型 | `message` | 含义 / 处理 |
|---|---|---|---|
| 401 | `gateway_error` | API Key 无效 / Invalid API key | key 错了 |
| 401 | `api_error`（Anthropic 体） | 缺少 API Key | 没带鉴权头 |
| 404 | `model_not_found` | Model not exist. | 模型不在该部署上（列表里的也会 404） |
| 400 | `InvalidParameter` | Model not exist. | Anthropic 侧该模型不支持 |
| 400 | `invalid_parameter_error` | Range of max_tokens should be [10, 16384] | 该模型 `max_tokens` 需在 [10, 16384] 内（见下方说明） |
| 400 | `invalid_parameter_error` | The voice property is required. | TTS 缺 `voice` |
| 400 | `invalid_parameter_error` | url error, please check url！ | 模型路由错（如 embedding 走 chat） |
| 400 | `InvalidParameter` | Input should be a valid list: input.messages.0.content | 图像模型必须用 content 列表 |
| 400 | `invalid_parameter_error` | This model only support stream mode | 该类模型必须 `stream: true` |
| 403 | — | Model access denied | 该 key 无此模型权限 |
| 403 | — | Free allocated quota exceeded. | 额度用尽 |
| 403 | — | The product is not activated... | 上游产品未开通 |
| 404 | — | `{"detail":"Not Found"}` | 端点不存在（FastAPI 默认） |
| 500 | `internal_server_error` | Inference engine abort. | 上游引擎崩了 |
| 500 | `BalanceError` | There are no suitable clusters. | 上游无可用集群 |
| 502 | `gateway_error` | 上游连接失败 / Upstream unreachable: PoolTimeout('') | 网关连不上上游（任务查询必现） |

关于 `max_tokens`：主流模型（如 `qwen3.7-max`）接受很小的值（实测 `4`、`8` 都返回 200），
但**部分模型限制区间为 [10, 16384]**（实测 `qwen3-livetranslate-flash`、`qwen3-livetranslate-flash-2025-12-01` 传 8 会 400）。
遇到这个报错就把 `max_tokens` 提到 10 以上。

---

## 8. 已知坑（务必先读）

### 8.1 本机代理会直接搞崩 openai / anthropic SDK ⚠️

本机环境有：

```
ALL_PROXY=socks5h://192.168.145.1:7897
no_proxy=localhost,127.0.0.1,::1,192.168.0.0/16,10.0.0.0/8,100.64.0.0/10,[::1]
```

- `curl` 能正常访问（它支持 CIDR 形式的 `no_proxy`，10.0.0.0/8 已覆盖 10.120.17.81）。
- 但 `httpx`（openai/anthropic SDK 的底层）**不支持 CIDR**，会去用 `ALL_PROXY` 的 socks5h，直接报：
  `ImportError: Using SOCKS proxy, but the 'socksio' package is not installed`
- 更糟的是 `no_proxy` 里的 `[::1]` 会让 httpx 解析 URL 时崩：
  `httpx.InvalidURL: Invalid port: ':1]'`

**三种解法（任选）：**

```bash
# 解法 1：跑之前清掉代理变量（最简单）
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy \
    NO_PROXY='10.120.17.81,127.0.0.1' no_proxy='10.120.17.81,127.0.0.1' \
    python your_script.py
```

```python
# 解法 2：显式忽略环境代理
import httpx
from openai import OpenAI

client = OpenAI(
    api_key="sk-gw-xxxxxxxx",
    base_url="http://10.120.17.81:5000/llm_gw/v1",
    http_client=httpx.Client(trust_env=False),
    timeout=300.0,
)
```

```bash
# 解法 3：装上 socks 支持
pip install "httpx[socks]"
```

### 8.2 模型列表不可信
`/v1/models` 返回 199 个，其中 77 个 404。必须按第 4 节实测清单来写代码。

### 8.3 每次都慢 ~50 秒
见第 6 节。交互式场景不要用；写脚本时超时给足。

### 8.4 视频任务查询接口是坏的
`GET /v1/tasks/<id>` 稳定 502 `PoolTimeout`。`wan3.0-video` 目前只能提交，拿不到成品。

### 8.5 没有 embedding
`text-embedding-v3/v4`、`qwen3.7-text-embedding` 都在列表里，但既无 `/v1/embeddings` 端点，
走 chat 又报 `url error`。**做 RAG 得另找 embedding 方案。**

### 8.6 别用 `pre-mock_*`
9 个 `pre-mock_ptu_auth_v2_*` / `pre-mock_new_gateway_session_affinity` 是网关自测用的假模型，
返回固定的「这是一个模拟的文本生成结果。」，会静默污染实验结果。

### 8.7 realtime 模型静默失败
11 个 `*-realtime` 模型返回 HTTP 200 + `{"status_message":"Success."}`，
**没有 content**。不检查内容只看状态码会以为调用成功。

### 8.8 tool_calls 可能重复
见 5.5，同一调用返回两条，需去重。

### 8.9 图像 URL 会过期
`data[].url` 是 OSS 签名链接（`Expires` 约 7 天后），要落本地或转存。

### 8.10 Anthropic 侧只有 21 个模型放行
70 个能跑的模型里，Anthropic 协议端点只认 21 个（见 5.6），且**带日期后缀的快照一律不认**。
用 Anthropic SDK 前先查 5.6 的白名单，否则会拿到极具误导性的 `Model not exist.`。

### 8.11 视觉输入不能给 URL
传图片 URL 一律 `400 Failed to download multimodal content`，必须转 base64 data URI（见 5.8）。
这个坑很容易误判成"该模型不支持视觉"。

---

## 9. 复现方法

```bash
KEY=$(cat /home/mikechu/Documents/cources/2290/tmp.txt)
BASE=http://10.120.17.81:5000

# 1) 拉模型列表
curl -sS $BASE/llm_gw/v1/models -H "Authorization: Bearer $KEY" | python3 -m json.tool | head -40

# 2) 健康检查
curl -sS $BASE/llm_gw/healthz

# 3) 单模型冒烟测试
curl -sS -m 120 $BASE/llm_gw/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.7-max","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":32}'
```

**批量探测脚本**（本文所有结论都是用它得出的）：

1. **OpenAI 侧**：对 `/v1/models` 里全部 199 个 id 各打一次 `chat/completions`
   （`max_tokens=64`、超时 150s、10 并发），记录 HTTP 码 + `message.content` 是否非空。
   首轮超时的模型（多数只是慢）用 180–300s 超时、2–4 并发**重试一遍**——
   这一步很关键，否则会把 `kimi-k3`、`glm-5.3-prime`、图像模型等 36 个慢模型误判为不可用。
2. **分类**：401/403/404/400/500 按错误码归类；200 但 `content` 为空、
   或响应只有 `{"status_message":"Success."}` 的单独标记（realtime 模型）。
3. **Anthropic 侧**：对第 1 步确认可用的 70 个模型，改打 `/anthropic/v1/messages`
   （`x-api-key` + `anthropic-version: 2023-06-01`、`max_tokens=64`、4 并发）。
4. **图像**：对图像模型打 `/v1/images/generations`（超时 300s，单张 50–93s），
   校验 `data[0].url` 是否存在。

总耗时参考：199 个模型 ≈ 11 分钟；70 个模型 Anthropic 侧 ≈ 15 分钟。

---

## 10. 推荐配置（速抄）

```python
import httpx
from openai import OpenAI

client = OpenAI(
    api_key="sk-gw-xxxxxxxx",
    base_url="http://10.120.17.81:5000/llm_gw/v1",
    http_client=httpx.Client(trust_env=False),   # 绕开本机 socks 代理
    timeout=300.0,                               # 固定 ~50s 开销，超时给足
)

# 默认主力
MODEL = "qwen3.7-max"          # 综合最强
# 快 / 便宜
MODEL_FAST = "qwen3.5-flash"
# 代码
MODEL_CODE = "qwen3-coder-flash"
# 视觉
MODEL_VL = "qwen3-vl-plus"
# 出图
MODEL_IMAGE = "qwen-image-2.0"
```

**优先级建议**：先用 `qwen3.7-max` 跑通，不行再降级 `qwen3.5-plus` / `qwen3.5-flash`；
跨厂商备份用 `deepseek-v4-pro`、`glm-5.3`、`kimi-k3.1-pro`。
