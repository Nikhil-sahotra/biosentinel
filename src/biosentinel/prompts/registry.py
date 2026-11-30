"""Layer 2: versioned system prompts.

Prompts are files in this package (`system_<version>.md`). The version plus a content hash go
into every trace and cache key, so a prompt change invalidates the cache and is traceable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

_VERSION_RE = re.compile(r"^v\d+$")


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str
    sha: str  # first 12 hex chars of sha256(text)

    @property
    def tag(self) -> str:
        return f"{self.version}-{self.sha}"


@lru_cache
def load_prompt(version: str = "v1") -> Prompt:
    if not _VERSION_RE.match(version):  # blocks path tricks like "../../etc"
        raise ValueError(f"invalid prompt version: {version!r}")
    path = resources.files("biosentinel.prompts") / f"system_{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"no prompt file for version {version}")
    text = path.read_text(encoding="utf-8").strip()
    return Prompt(version, text, hashlib.sha256(text.encode()).hexdigest()[:12])
