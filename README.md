# Tenet Python SDK

Route OpenAI-compatible LLM calls through [Tenet](https://trytenet.ai) for production voice agent observability.

## Install

```bash
pip install tenet-router
```

The package is `tenet-router`; the import is `tenet`.

## Quick Start

Your Tenet key is the org-level `sk-tnt-` key from the Studio (Organization →
Inference key). Your provider key stays exactly as it is.

```python
import openai
import tenet

client = openai.OpenAI(api_key="sk-...")            # your OpenAI key
client = tenet.wrap(client, tenet_key="sk-tnt-...")  # your Tenet org key

# Use as normal — all calls routed through Tenet
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)
```

## LiveKit

```bash
pip install "tenet-router[livekit]"
```

```python
from tenet.livekit import TenetLLM
from livekit.plugins import openai

llm = TenetLLM(
    tenet_key="sk-tnt-...",
    llm=openai.LLM(model="gpt-4o", api_key="sk-..."),
)
```

## Configuration

| Option | Default | Description |
|---|---|---|
| `tenet_key` | required | Tenet API key |
| `failover` | `True` | Fall back to direct provider on proxy failure |
| `proxy_url` | `inference.trytenet.ai` | Custom proxy URL (self-hosted) |
| `timeout` | `5.0` | Seconds to wait to *connect* to the proxy before failing over. Does not cap generation time — streaming responses run as long as they need. |
| `session_id` | `None` | Sticky ID for per-caller A/B routing (sent as `X-Tenet-Session-Id`) |
| `session_tags` | `None` | List of tags for the session (sent as `X-Tenet-Session-Tags`, comma-joined) |

`session_id` and `session_tags` can also be set or cleared after `wrap()` via `tenet.set_session_id(client, id)` / `tenet.clear_session_id(client)` and `tenet.set_session_tags(client, tags)` / `tenet.clear_session_tags(client)`.

## How It Works

`wrap()` swaps the HTTP transport layer of your OpenAI client. Requests are routed through Tenet's inference proxy, which captures them for scoring and analysis. If the proxy is unreachable, the SDK falls back to calling your provider directly — your agent never goes silent.

## License

MIT
