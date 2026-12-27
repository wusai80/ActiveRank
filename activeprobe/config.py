"""Resolve per-role endpoints and credentials without serializing secrets."""
import getpass
import os
from urllib.parse import urlsplit

ROLES = ("planner", "reader", "answer")
INHERITED = ("base_url", "api_key_env", "max_input_tokens", "max_output_tokens",
             "image_token_bound", "timeout_seconds", "request_options",
             "image_detail", "output_token_parameter", "temperature")


def role_config(config, role):
    if role not in ROLES:
        raise ValueError("unknown model role")
    entry = {k: config[k] for k in INHERITED if k in config}
    entry.update(config[role])
    entry.setdefault("image_detail", "original")
    entry.setdefault("output_token_parameter", "max_tokens")
    entry.setdefault("temperature", 0)
    # Provider-specific settings must not silently cross endpoints.
    if entry.get("base_url") != config.get("base_url"):
        for field in ("api_key_env", "image_token_bound", "request_options", "image_detail"):
            if field not in config[role]:
                raise ValueError(f"{role}: a different endpoint requires explicit {field}")
    url = urlsplit(entry.get("base_url", ""))
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError(f"{role}: base_url must be an HTTPS endpoint without credentials/query/fragment")
    if not isinstance(entry.get("api_key_env"), str) or not entry["api_key_env"].isidentifier():
        raise ValueError(f"{role}: invalid api_key_env")
    if entry["image_detail"] not in ("original", "high", "low", "auto"):
        raise ValueError(f"{role}: invalid image_detail")
    if entry["output_token_parameter"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError(f"{role}: invalid output token parameter")
    if entry["temperature"] not in (None, 0):
        raise ValueError("experiments require temperature 0 or omitted (null)")
    if not isinstance(entry.get("request_options", {}), dict) or set(entry.get("request_options", {})) - {"thinking", "enable_thinking"}:
        raise ValueError("only provider thinking options may be added")
    if "api_key" in entry or "key" in entry:
        raise ValueError("inline credentials are forbidden; use api_key_env")
    return entry


def load_credentials(config, prompt=False, roles=ROLES):
    credentials = {}
    for role in roles:
        name = role_config(config, role)["api_key_env"]
        if name not in credentials:
            credentials[name] = getpass.getpass(f"{name} (not saved): ") if prompt else os.environ.get(name, "")
        if not credentials[name].strip():
            raise ValueError(f"missing credential in {name}; use --key-prompt or set the environment variable")
    return credentials
