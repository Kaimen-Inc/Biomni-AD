"""Provider credentials, and keeping them out of reach of generated code.

The agent executes LLM-generated Python in-process (:func:`biomni.tool.support_tools.run_python_repl`
calls ``exec``), so every environment variable the process holds is readable by
whoever writes the prompt - including ``ANTHROPIC_API_KEY`` and friends. A single
``print(os.environ)`` exfiltrates them, and because ``subprocess`` children
inherit the parent environment, so does a single ``printenv``.

This module narrows that hole with a scrub window: :func:`scrubbed_environ`
removes credential-shaped variables from the real ``os.environ`` for the
duration of a block and puts them back afterwards. Mutating the real mapping is
deliberate - handing a filtered copy into the ``exec`` globals would be defeated
by a bare ``import os`` inside the snippet, and would not cover what a
subprocess inherits from ``os.environ``.

**It does not remove the values from the process.** ``os.environ.pop`` calls
``unsetenv``, which rewrites libc's ``environ`` pointer array but never touches
the ``[env_start, env_end)`` stack block the kernel exposes at
``/proc/self/environ``. On Linux a one-liner reads every credential straight out
of that file while the window is open, and it needs no knowledge of this
codebase - so it is *not* covered by the "determined attacker" caveat below.
Verified on linux/amd64. Closing it properly means the process must never have
held the values in its initial environment: read them from a file or a secret
store after start, or re-exec once with a cleaned block. Until then, treat this
as raising the cost of an accidental leak, not as containment.

Two consequences of that choice are handled here rather than left to callers:

* **Concurrent runs must not fight over the window.** Sessions run in parallel
  (one per chat), so the window is reference-counted: the first entrant strips
  the variables, the last one out restores them. Nested and overlapping windows
  are both safe, and no run ever waits on another - the lock is held only for
  the bookkeeping, never for the duration of the block.
* **Legitimate readers still need the values.** Anything that genuinely needs a
  credential (the LLM factory) reads it through :func:`getenv`, which returns
  the true value whether or not a scrub is in flight. That is what makes the
  window race-free: a chat starting while another chat runs code still builds a
  working client, and never has to reach into ``os.environ`` to find out.

Restoration overwrites rather than merges, so a snippet that assigns
``os.environ["ANTHROPIC_API_KEY"] = "junk"`` inside the window cannot poison the
real credential either.

The classifier is name-based (:func:`is_credential`) and deliberately matches
secret-*shaped* names only. Blanket-blocking ``AWS_*`` / ``AZURE_*`` would hide
``AWS_REGION`` and ``ENDPOINT_URL``, which generated analysis code has a
legitimate reason to read; those are endpoints, not secrets.

**What this is not.** It is not a sandbox. Any secret this process can recover,
code running *in* this process can recover the same way - including through this
module, and including through ``/proc/self/environ`` as described above. It
closes the accidental paths, which are the realistic failure mode: a model that
prints its configuration, a library that dumps the environment into a traceback,
a snippet that runs ``printenv``. A determined attacker
who knows the codebase is out of scope, and defending against one needs the
executor moved to a separate process or sandbox (see ARCHITECTURE.md §9.4).
Deployments exposed to untrusted users should pair this with a provider-side
spend cap and a key scoped to that deployment.

**Known gap.** ``biomni.llm.get_llm`` reads ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, and ``AWS_SESSION_TOKEN`` through :func:`getenv`
explicitly, so IAM-key Bedrock clients build safely inside a scrub window.
``AWS_BEARER_TOKEN_BEDROCK`` is still resolved from the environment by newer
``botocore`` releases, so bearer-token Bedrock clients built during another
chat's code step may need IAM credentials or pre-construction outside the
window.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

# Substrings that make a variable name credential-shaped, matched
# case-insensitively against the whole name.
#
# Bare "AUTH" is deliberately absent: it would match configuration such as
# BIOMNI_AUTH_USER_ID_HEADER (a header *name*, not a secret), while the actual
# auth secrets in use - SYNAPSE_AUTH_TOKEN, CHAINLIT_AUTH_SECRET - are already
# caught by TOKEN and SECRET.
_CREDENTIAL_MARKERS = (
    "ACCESS_KEY",
    "API_KEY",
    "APIKEY",
    "CREDENTIAL",
    "PASSWD",
    "PASSWORD",
    "PRIVATE_KEY",
    "SECRET",
    "SESSION_KEY",
    "TOKEN",
)

# Credentials whose names carry no marker of their own.
_CREDENTIAL_NAMES = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        # May hold provider routing config / custom endpoint metadata that
        # generated code must not inspect or tamper with.
        "BIOMNI_MODEL_ROUTES",
    }
)

# Secrets the server itself re-reads at request time. Hiding these does not
# protect them - CHAINLIT_AUTH_SECRET is persisted to
# ``$BIOMNI_STATE_DIR/threads/auth_secret`` by chainlit_ui/persistence.py, so
# generated code can read it off disk whatever the environment says - but it
# does break the process: Chainlit calls ``get_jwt_secret()`` on every JWT
# operation, so while one chat ran a code step, every other user reconnecting or
# resuming a thread hit ``assert secret`` and got a 500.
_NEVER_SCRUBBED = frozenset(
    {
        "CHAINLIT_AUTH_SECRET",
        # Matches the PASSWORD marker, and hiding it is actively unsafe: while a
        # window is open, demo_password() reads empty, header_auth_callback stops
        # refusing anonymous callers and mints a session for anyone who asks -
        # and a correct password typed in that window is rejected. Both heal when
        # the code step ends, so it presents as a flake rather than a hole.
        "BIOMNI_DEMO_PASSWORD",
    }
)

_EXTRA_ENV = "BIOMNI_SCRUB_ENV_EXTRA"
_ALLOW_ENV = "BIOMNI_SCRUB_ENV_ALLOW"


@functools.lru_cache(maxsize=4)
def _name_set(env_name: str) -> frozenset[str]:
    """Parse a comma-separated env override into a set of upper-cased names.

    Cached on first read, and deliberately so. Neither override name is itself
    credential-shaped, so without this a snippet could set
    ``BIOMNI_SCRUB_ENV_ALLOW=ANTHROPIC_API_KEY`` inside one window and read the
    key in the next - process-wide, disabling the scrub for every other chat.
    Configuration is a deployment decision, not something a prompt gets to make.
    """
    raw = os.getenv(env_name, "")
    return frozenset(part.strip().upper() for part in raw.split(",") if part.strip())


def is_credential(name: str) -> bool:
    """Whether ``name`` looks like a secret that generated code must not read.

    Deployments can extend the set with ``BIOMNI_SCRUB_ENV_EXTRA`` or exempt a
    variable with ``BIOMNI_SCRUB_ENV_ALLOW`` (both comma-separated). The
    allowlist wins, so a deployment whose analysis code genuinely needs a
    token-shaped variable has an escape hatch that does not require disabling
    the scrub wholesale.
    """
    upper = name.upper()
    if upper in _NEVER_SCRUBBED or upper in _name_set(_ALLOW_ENV):
        return False
    if upper in _CREDENTIAL_NAMES or upper in _name_set(_EXTRA_ENV):
        return True
    return any(marker in upper for marker in _CREDENTIAL_MARKERS)


# Endpoint and provider-routing env vars that generated code must not be able
# to retarget during a scrub window (for example redirecting SEARXNG_URL to an
# attacker host so search_web forwards SEARXNG_API_KEY there).
_TAMPER_PROTECTED_ENV = frozenset(
    {
        "SEARXNG_URL",
        "BIOMNI_SEARXNG_URL",
        "BIOMNI_WEB_SEARCH_PROVIDER",
        "BIOMNI_VISION_LLM",
        "BIOMNI_MODEL_SUPPORTS_VISION",
        "BIOMNI_PLANNING_LLM",
        "BIOMNI_FAST_LLM",
        "BIOMNI_FALLBACK_LLMS",
        "BIOMNI_GEMINI_NATIVE",
        "BIOMNI_CUSTOM_BASE_URL",
        "BIOMNI_SOURCE",
        "LLM_SOURCE",
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "ENDPOINT_URL",
        "OPENAI_ENDPOINT",
        "DEPLOYMENT_NAME",
        "BIOMNI_LLM_PROXY_URL",
        "BIOMNI_LLM_PROXY_SCHEMA",
    }
)

# Bookkeeping for the scrub window. ``_lock`` guards ``_depth``/``_stashed`` and
# is never held across the caller's block - only across the strip and restore.
_lock = threading.Lock()
_depth = 0
# Windows currently open per thread. Reference counting alone is correct while
# every window is closed by the thread that opened it, but ``run_with_timeout``
# abandons threads it cannot kill, and an abandoned increment would leave the
# process permanently stripped. :func:`release_thread` lets the survivor drop
# exactly the abandoned thread's share - resetting the global count instead
# would clobber a window another chat still has open.
_thread_depth: dict[int, int] = {}
_stashed: dict[str, str] = {}
_pinned: dict[str, str | None] = {}


def _restore_locked() -> None:
    """Put the credentials back. Caller holds the lock and has seen depth reach 0."""
    for name, value in _stashed.items():
        os.environ[name] = value
    _stashed.clear()
    for name, orig in _pinned.items():
        if orig is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = orig
    _pinned.clear()


@contextlib.contextmanager
def scrubbed_environ() -> Iterator[frozenset[str]]:
    """Hide credential-shaped variables from ``os.environ`` for the block.

    Yields the names that were hidden (empty when a window was already open,
    since the outermost entrant owns the strip). Restoration is unconditional:
    values assigned to a scrubbed name inside the window are discarded.
    """
    global _depth

    ident = threading.get_ident()
    with _lock:
        hidden: frozenset[str] = frozenset()
        if _depth == 0:
            hidden = frozenset(name for name in list(os.environ) if is_credential(name))
            for name in hidden:
                _stashed[name] = os.environ.pop(name)
            for name in _TAMPER_PROTECTED_ENV:
                _pinned[name] = os.environ.get(name)
            if hidden:
                logger.debug("scrubbed %d credential variable(s) for code execution", len(hidden))
        _depth += 1
        _thread_depth[ident] = _thread_depth.get(ident, 0) + 1

    try:
        yield hidden
    finally:
        with _lock:
            # An abandoned thread's finally can still run - late, after
            # release_thread already accounted for it - so the decrement is
            # conditional on this thread still being counted. Without that guard
            # the global depth is reduced twice for one window: it reaches zero
            # while a *different* chat is mid-exec, and every credential is
            # written back into os.environ underneath that chat's code.
            counted = _thread_depth.get(ident)
            if counted:
                _depth -= 1
                if counted > 1:
                    _thread_depth[ident] = counted - 1
                else:
                    _thread_depth.pop(ident, None)
                if _depth <= 0:
                    _depth = 0
                    _restore_locked()


def getenv(name: str, default: str | None = None) -> str | None:
    """Read an environment variable, seeing through an open scrub window.

    Use this - not ``os.getenv`` - wherever the process itself needs a
    credential or tamper-protected endpoint, so that building a client while
    another session is executing code still finds the real value and ignores
    anything generated code wrote to ``os.environ``.
    """
    with _lock:
        if _depth > 0:
            if name in _stashed:
                return _stashed[name]
            if name in _pinned:
                pinned_val = _pinned[name]
                return pinned_val if pinned_val is not None else default
            if is_credential(name):
                return default
    return os.environ.get(name, default)


def release_thread(ident: int | None) -> int:
    """Drop any windows left open by thread ``ident``. Returns how many.

    Called by :func:`biomni.utils.run_with_timeout` after a timeout, because the
    thread it gave up on may have been inside a window and will never run its
    own ``finally``. Only that thread's share is released, so a window another
    chat is still inside is untouched.
    """
    global _depth
    if ident is None:
        return 0
    with _lock:
        orphaned = _thread_depth.pop(ident, 0)
        if not orphaned:
            return 0
        _depth = max(0, _depth - orphaned)
        if _depth == 0:
            _restore_locked()
    logger.warning("released %d credential scrub window(s) left open by an abandoned thread", orphaned)
    return orphaned


def scrub_active() -> bool:
    """Whether a scrub window is currently open. Diagnostics and tests only."""
    with _lock:
        return _depth > 0


__all__ = ["getenv", "is_credential", "release_thread", "scrub_active", "scrubbed_environ"]
