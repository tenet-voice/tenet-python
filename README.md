# Tenet Python SDK

Route OpenAI-compatible LLM calls through [Tenet](https://trytenet.ai) for production voice agent observability.

## Install

```bash
pip install tenet-ai
```

## Quick Start

```python
import openai
import tenet

client = openai.OpenAI(api_key="sk_xxx")
client = tenet.wrap(client, tenet_key="tk_xxx")

# Use as normal — all calls routed through Tenet
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)
```

## LiveKit

```bash
pip install tenet-ai[livekit]
```

```python
from tenet.livekit import TenetLLM
from livekit.plugins import openai

llm = TenetLLM(
    tenet_key="tk_xxx",
    llm=openai.LLM(model="gpt-4o", api_key="sk_xxx"),
)
```

## Configuration

| Option | Default | Description |
|---|---|---|
| `tenet_key` | required | Tenet API key |
| `failover` | `True` | Fall back to direct provider on proxy failure |
| `proxy_url` | `inference.trytenet.ai` | Custom proxy URL (self-hosted) |
| `timeout` | `5.0` | Connection timeout in seconds |

## How It Works

`wrap()` swaps the HTTP transport layer of your OpenAI client. Requests are routed through Tenet's inference proxy, which captures them for scoring and analysis. If the proxy is unreachable, the SDK falls back to calling your provider directly — your agent never goes silent.

## License

MIT
