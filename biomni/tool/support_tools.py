"""Execution environment for LLM-generated code, isolated per chat session.

The REPL state here used to be three module-level globals shared by the whole
process. That is correct for a notebook and wrong for a server: the Chainlit app
runs one chat per session and several sessions at once, so two people asking a
question at the same moment executed against the same namespace, the same plot
list and - worst of all - the same ``sys.stdout``. Concretely, run A would
receive run B's printed output and B's ``OUTPUT_DIR``, so A's generated files
landed in B's run directory; and because each execution restored whatever
``sys.stdout`` happened to be installed when it started, a single overlap left
the process writing to a discarded buffer, silently swallowing every subsequent
print.

State is therefore keyed by the chat session (``biomni.observability.session_id_var``,
which the Chainlit app binds per chat and which :func:`biomni.utils.run_with_timeout`
propagates into the execution thread). Outside a bound session - notebooks, the
CLI, tests - every caller shares one default session, which is exactly the old
single-namespace behaviour.

Stdout is routed rather than swapped: one installed router dispatches each write
to the buffer of the execution that is running in the calling context, falling
back to the real stream. Nothing restores a stale handle, so concurrent
executions cannot corrupt each other's capture or the process's stdout.

**Known residual.** ``matplotlib.pyplot``'s figure manager is process-global, so
two sessions plotting at the same instant can still capture each other's
figures. Fixing that means driving generated code to the object-oriented API,
which is not something this layer can impose.
"""

import base64
import contextvars
import io
import ipaddress
import logging
import math
import os
import socket
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict
from io import StringIO
from typing import Any

from biomni import credentials
from biomni.credentials import scrubbed_environ
from biomni.message_utils import extract_message_text as extract_message_text
from biomni.observability import carry_context_into_thread_pools, session_id_var

logger = logging.getLogger(__name__)


def _positive_int(env_name: str, default: int) -> int:
    """An int from the environment, never fatal.

    Parsed at import, so an unparseable value - a typo, or a ConfigMap key with
    an empty value - would otherwise raise on ``import biomni.tool.support_tools``
    and the app would never boot. Matching the guards biomni/status.py already
    has for its own windows.
    """
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("ignoring invalid %s=%r; using %d", env_name, raw, default)
        return default
    if value < 1:
        logger.warning("ignoring non-positive %s=%r; using %d", env_name, raw, default)
        return default
    return value


# Session used by every caller that has not bound a session id: notebooks, the
# CLI, direct library use. Keeping them on one shared session preserves the
# "variables persist between calls" contract those callers rely on.
_DEFAULT_SESSION = "__default__"


# Upper bound on retained session state. Chat sessions end without a reliable
# callback (a closed tab never says goodbye), so the registry evicts the least
# recently used entry instead of trusting a teardown hook to fire. On any real
# deployment the cap is never reached; it exists so a long-lived server cannot
# grow a namespace per visitor forever.
_MAX_SESSIONS = _positive_int("BIOMNI_MAX_REPL_SESSIONS", 32)

# Upper bound on figures left open across executions. Capture deliberately no
# longer closes them - doing so mid-savefig blanked the user's next save - but
# pyplot's figure manager is process-global, so without a bound every figure any
# chat ever drew stays resident for the life of the pod. Closing the oldest
# preserves the Jupyter-like behaviour that makes a figure usable in a later
# step, while keeping the registry from growing without limit.
_MAX_OPEN_FIGURES = _positive_int("BIOMNI_MAX_OPEN_FIGURES", 50)


def _open_figure_numbers() -> list[int]:
    """Figure numbers currently open, or an empty list if matplotlib is absent."""
    try:
        import matplotlib.pyplot as plt

        return sorted(plt.get_fignums())
    except Exception:
        return []


def _bound_open_figures(preexisting: set[int]) -> int:
    """Close figures *this execution* created beyond the cap.

    ``preexisting`` is what was open before the snippet ran, and is never
    touched: pyplot allocates numbers monotonically, so the lowest-numbered
    figures are the longest-lived, which means they belong to another chat that
    is still working on them. Closing those reintroduced exactly the blank-file
    bug across sessions - the other chat's next ``plt.figure(3); plt.savefig()``
    would silently write an empty image. If a session's own figures are not
    enough to get under the cap, the registry is left too large rather than
    reaching into somebody else's.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return 0
    numbers = _open_figure_numbers()
    excess = len(numbers) - _MAX_OPEN_FIGURES
    if excess <= 0:
        return 0
    mine = [n for n in numbers if n not in preexisting]
    closed = 0
    for number in mine[: min(excess, len(mine))]:
        try:
            plt.close(number)
            closed += 1
        except Exception:
            logger.debug("could not close figure %s", number, exc_info=True)
    if closed:
        logger.info("closed %d figure(s) this execution created, beyond the %d kept open", closed, _MAX_OPEN_FIGURES)
    return closed


# How long a session's state is protected from eviction, regardless of how many
# other chats have run since. The cap below bounds memory; this bounds the
# damage, because eviction is silent from the user's side: their next step comes
# back "name 'adata' is not defined" for a frame they correctly believe they
# loaded.
_SESSION_TTL_SECONDS = float(_positive_int("BIOMNI_REPL_SESSION_TTL_SECONDS", 6 * 60 * 60))


class _ReplSession:
    """Per-chat execution state: the exec namespace, captured plots, and pending multimodal media."""

    __slots__ = ("last_used", "namespace", "pending_media", "plots")

    def __init__(self, now: float) -> None:
        self.namespace: dict = {}
        self.plots: list[str] = []
        self.pending_media: list[dict[str, Any]] = []
        self.last_used: float = now


_sessions: OrderedDict[str, _ReplSession] = OrderedDict()
_sessions_lock = threading.Lock()

# Buffer for the execution running in the current context. Set for the duration
# of one ``run_python_repl`` call; ``None`` means "not inside an execution", and
# writes fall through to the real stream.
_active_buffer: contextvars.ContextVar[StringIO | None] = contextvars.ContextVar("biomni_repl_stdout", default=None)


def current_session_key() -> str:
    """Session key for the calling context, or the shared default."""
    return session_id_var.get() or _DEFAULT_SESSION


def _evict_locked(now: float) -> None:
    """Bring the registry back under the cap. Caller holds the lock.

    Idle entries go first, oldest first. A session is "idle" only once it has
    gone ``_SESSION_TTL_SECONDS`` without being touched, so a researcher reading
    a result for twenty minutes is not evicted merely because a busy deployment
    ran thirty other chats meanwhile - which is the same user the status
    endpoint's open-session window exists to protect, and evicting them here
    would undo that protection one layer down.

    If nothing is idle the cap still has to hold, so the least-recently-used
    live session is dropped - but at WARNING, because that one costs somebody
    their working state and means the cap is set too low for the deployment.
    """
    while len(_sessions) > _MAX_SESSIONS:
        # Genuinely idle entries first, oldest of those first; only if none has
        # aged out is a live session taken, because that costs somebody their
        # working state. Both branches evict - the cap has to hold either way -
        # but which entry goes, and how loudly, is the point.
        idle = [(k, v) for k, v in _sessions.items() if now - v.last_used >= _SESSION_TTL_SECONDS]
        if idle:
            key, session = idle[0]
            _sessions.pop(key)
            logger.info("released idle REPL session state (key=%s, idle=%.0fs)", key, now - session.last_used)
            continue
        key, session = next(iter(_sessions.items()))
        _sessions.pop(key)
        logger.warning(
            "evicted REPL session state that was still in use (key=%s, idle=%.0fs); "
            "raise BIOMNI_MAX_REPL_SESSIONS above %d - that chat's variables are gone",
            key,
            now - session.last_used,
            _MAX_SESSIONS,
        )


def _session() -> _ReplSession:
    key = current_session_key()
    now = time.monotonic()
    with _sessions_lock:
        session = _sessions.get(key)
        if session is None:
            session = _ReplSession(now)
            _sessions[key] = session
            _evict_locked(now)
        else:
            session.last_used = now
            _sessions.move_to_end(key)
        return session


def get_repl_namespace() -> dict:
    """The ``exec`` namespace for the calling session.

    This is what callers inject into (custom tools, ``OUTPUT_DIR``); mutating
    the returned dict mutates the live namespace.
    """
    return _session().namespace


def discard_repl_session(session_key: str | None = None) -> None:
    """Drop one session's REPL state. Defaults to the calling session."""
    key = session_key or current_session_key()
    with _sessions_lock:
        _sessions.pop(key, None)


class _StdoutRouter(io.TextIOBase):
    """Dispatches writes to the running execution's buffer, else to ``fallback``.

    Installed once on ``sys.stdout`` and left there. The alternative - swapping
    ``sys.stdout`` per execution - is what made concurrent runs cross-capture
    and permanently break the stream, because each execution restored the handle
    it found rather than the one it replaced.
    """

    def __init__(self, fallback):
        self._fallback = fallback

    @property
    def fallback(self):
        return self._fallback

    def _target(self):
        return _active_buffer.get() or self._fallback

    def write(self, s) -> int:
        return self._target().write(s)

    def flush(self) -> None:
        target = self._target()
        if hasattr(target, "flush"):
            target.flush()

    def isatty(self) -> bool:
        # False while capturing: the buffer is not a terminal, and answering for
        # the real stream made rich and tqdm write ANSI escapes into text that
        # ends up in the agent's observation.
        if _active_buffer.get() is not None:
            return False
        return getattr(self._fallback, "isatty", lambda: False)()

    def fileno(self) -> int:
        # No descriptor while capturing. subprocess(stdout=sys.stdout) would
        # otherwise be handed the real fd and write past the buffer straight to
        # the container log, so the agent never sees that output.
        if _active_buffer.get() is not None:
            raise io.UnsupportedOperation("fileno: stdout is captured for this execution")
        return self._fallback.fileno()

    @property
    def encoding(self):
        return getattr(self._fallback, "encoding", "utf-8")

    def writable(self) -> bool:
        return True

    def __getattr__(self, name):
        # Everything not overridden above is answered by the stream we wrap.
        # The router is installed on the first code step and never removed, so
        # without this the standard binary-stdout idioms break process-wide and
        # permanently once any chat has run code:
        #   fig.savefig(sys.stdout.buffer, format="png")
        #   df.to_parquet(sys.stdout.buffer)
        #   sys.stdout.reconfigure(encoding="utf-8")
        # all raised AttributeError, and only on a server that had served a
        # previous session - the same snippet worked in a fresh process.
        return getattr(self._fallback, name)


_router_lock = threading.Lock()


def _ensure_stdout_router() -> None:
    """Install the router, re-wrapping if something else replaced ``sys.stdout``.

    Self-healing rather than install-once: Chainlit, uvicorn or a notebook may
    install their own stream after we do, and a router still pointing at a
    superseded fallback would send output nowhere.

    Locked because concurrent chats reach this at the same moment, and an
    unguarded check-then-set lets both see a foreign stream and wrap it twice -
    ``router(router(real))``, which observability's single-level ``fallback``
    unwrap cannot see through, so log records would be captured into whichever
    snippet happened to be running.
    """
    with _router_lock:
        current = sys.stdout
        if isinstance(current, _StdoutRouter):
            return
        # Unwrap any router already buried under a foreign wrapper so the chain
        # never nests: routing through a stale router would send output to a
        # fallback that is no longer the real stream.
        inner = getattr(current, "fallback", None)
        while isinstance(inner, _StdoutRouter):
            current, inner = inner, getattr(inner, "fallback", None)
        sys.stdout = _StdoutRouter(current)


def run_python_repl(command: str) -> str:
    """Executes the provided Python command in a persistent environment and returns the output.
    Variables defined in one execution will be available in subsequent executions.
    """

    def execute_in_repl(command: str) -> str:
        """Execute the command in this session's namespace, capturing its output."""
        namespace = get_repl_namespace()
        preexisting_figures = set(_open_figure_numbers())
        buffer = StringIO()
        _ensure_stdout_router()
        # Thread pools the snippet starts stay in its session: their model calls
        # name its user to the LLM proxy, and their prints land in this buffer.
        carry_context_into_thread_pools()
        token = _active_buffer.set(buffer)

        try:
            # Apply matplotlib monkey patches before execution
            _apply_matplotlib_patches()

            # Provider credentials are stripped from os.environ for the duration
            # of the call: this code is written by the model, from a prompt any
            # user can supply, and it runs un-sandboxed in this process.
            with scrubbed_environ():
                exec(command, namespace)
            output = buffer.getvalue()

            # Capture any matplotlib plots that were generated
            # _capture_matplotlib_plots()

        except Exception as e:
            # Keep whatever the snippet printed before it failed - the agent
            # uses it to work out which step broke, and discarding it turns an
            # informative traceback into a bare error string.
            partial = buffer.getvalue()
            output = f"{partial}Error: {str(e)}" if partial else f"Error: {str(e)}"
        finally:
            _active_buffer.reset(token)
            _bound_open_figures(preexisting_figures)
        return output

    command = command.strip("```").strip()
    return execute_in_repl(command)


def _capture_matplotlib_plots(target=None):
    """Capture ``target`` (default: the current figure) as a base64 PNG.

    Only ever one figure, and never via ``plt.figure(n)``. Iterating every open
    figure was wrong three ways once figures stopped being closed: it re-encoded
    the whole registry on every ``savefig`` - N(N+1)/2 renders at dpi=150 with
    ``bbox_inches='tight'``, measured at 6.5x slower for 20 figures - it swept in
    figures belonging to *other* chat sessions, since pyplot's registry is
    process-global while the plot list is per session, and ``plt.figure(n)``
    makes each one current as a side effect, so a bare ``plt.savefig()`` after a
    capture wrote whichever figure the loop happened to leave selected.
    """
    plots = _session().plots
    try:
        import matplotlib

        # Enforce a headless backend for threaded/server execution contexts.
        if matplotlib.get_backend().lower() != "agg":
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        figure = target if target is not None else (plt.gcf() if plt.get_fignums() else None)
        if figure is not None:
            for fig in (figure,):
                # Save figure to base64
                buffer = io.BytesIO()
                fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
                buffer.seek(0)

                # Convert to base64
                image_data = base64.b64encode(buffer.getvalue()).decode("utf-8")
                plot_data = f"data:image/png;base64,{image_data}"

                # Add to captured plots if not already there
                if plot_data not in plots:
                    plots.append(plot_data)

                # The figure is deliberately NOT closed. This runs from the
                # savefig/show monkey patches, i.e. in the middle of the user's
                # own plotting code, and closing here destroyed the figure they
                # were still working on: the extremely common
                #   plt.savefig("x.png"); plt.savefig("x.pdf")
                # wrote a correct PNG and then a blank 1 KB PDF, because by the
                # second call there was no figure left. Capture must observe,
                # not dispose - the generated code owns the figure's lifetime.
                # Duplicates are already prevented by the identity check above.

    except ImportError:
        # matplotlib not available
        pass
    except Exception as e:
        print(f"Warning: Could not capture matplotlib plots: {e}")


def _apply_matplotlib_patches():
    """Apply simple monkey patches to matplotlib functions to automatically capture plots."""
    try:
        import matplotlib

        # On macOS, GUI backends (e.g. MacOSX) crash when used outside the main thread.
        # Biomni executes Python snippets in worker threads, so force a non-GUI backend.
        if matplotlib.get_backend().lower() != "agg":
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        # Only patch if matplotlib is available and not already patched
        if hasattr(plt, "_biomni_patched"):
            return

        # Store original functions
        original_show = plt.show
        original_savefig = plt.savefig

        def show_with_capture(*args, **kwargs):
            """Enhanced show function that captures plots before displaying them."""
            # Capture before showing - this figure, not every open one.
            _capture_matplotlib_plots(plt.gcf() if plt.get_fignums() else None)
            # Print a message to indicate plot was generated
            print("Plot generated and displayed")
            # Call the original show function
            return original_show(*args, **kwargs)

        def savefig_with_capture(*args, **kwargs):
            """Enhanced savefig function that captures plots after saving them."""
            # Get the filename from args if provided
            filename = args[0] if args else kwargs.get("fname", "unknown")
            # Call the original savefig function
            result = original_savefig(*args, **kwargs)
            # Capture the plot after saving - this figure, not every open one.
            _capture_matplotlib_plots(plt.gcf() if plt.get_fignums() else None)
            # Print a message to indicate plot was saved
            print(f"Plot saved to: {filename}")
            return result

        # Replace functions with enhanced versions
        plt.show = show_with_capture
        plt.savefig = savefig_with_capture

        # Mark as patched to avoid double-patching
        plt._biomni_patched = True

    except ImportError:
        # matplotlib not available
        pass
    except Exception as e:
        print(f"Warning: Could not apply matplotlib patches: {e}")


def get_captured_plots():
    """Get the plots captured for the calling session."""
    return _session().plots.copy()


def clear_captured_plots():
    """Clear the plots captured for the calling session."""
    _session().plots.clear()


# --------------------------------------------------------------------------- #
# Session-isolated multimodal attachment queue and viewers (TOOL-04 / D3 / D4)
# --------------------------------------------------------------------------- #

_MAX_PENDING_MEDIA_ITEMS = 8
_MAX_PENDING_MEDIA_BYTES = 12 * 1024 * 1024  # 12 MiB decoded image ceiling per turn
_MAX_RAW_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_IMAGE_PIXELS = 80_000_000  # 80 MP guard against decompression bombs
_MAX_RAW_PDF_BYTES = 30 * 1024 * 1024
_PNG_TO_JPEG_THRESHOLD_BYTES = int(2.5 * 1024 * 1024)
_MAX_SINGLE_IMAGE_RAW_BYTES = 3_500_000  # ~4.67 MiB base64 (safely under Anthropic 5 MB image cap)
_MAX_PDF_TEXT_CHARS_PER_PAGE = 6000
_MAX_PDF_TEXT_PAGES = 50
_MAX_TOTAL_PDF_TEXT_CHARS = 100_000
_PDF_URL_MAX_REDIRECTS = 5
_PDF_URL_TIMEOUT_S = (10, 30)
_VALID_IMAGE_DETAILS = frozenset({"auto", "low", "high"})

_BLOCKED_PDF_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "instance-data.ec2.internal",
    }
)
_BLOCKED_PDF_SUFFIXES = (".local", ".internal", ".localhost", ".svc", ".cluster.local")
_AWS_IMDS_IPV6 = ipaddress.ip_address("fd00:ec2::254")

# PDFium's C library is strictly non-thread-safe even across independent
# PdfDocument instances. Serialize all pypdfium2 calls across Chainlit sessions
# and release the lock before Pillow resizing / PNG / JPEG encoding.
_pdfium_lock = threading.Lock()


def queue_pending_media(item: dict[str, Any]) -> bool:
    """Queue a multimodal attachment for the calling session's next ReAct turn.

    Validates the attachment structure and enforces per-turn item count and
    decoded-byte caps so a single execution step cannot exhaust model context
    or container memory. Returns ``True`` if queued, or ``False`` if invalid
    or if the session's per-turn budget is already full.
    """
    if not isinstance(item, dict):
        return False
    data_url = item.get("data_url")
    if not isinstance(data_url, str) or not data_url.startswith("data:image/"):
        return False

    payload_part = data_url.split(",", 1)[1] if "," in data_url else data_url
    estimated_bytes = (len(payload_part) * 3) // 4
    declared_raw = item.get("bytes")
    declared_bytes = 0
    if isinstance(declared_raw, int) and not isinstance(declared_raw, bool):
        declared_bytes = max(0, declared_raw)
    item_bytes = max(0, declared_bytes, estimated_bytes)

    session = _session()
    sanitized = {**item, "bytes": item_bytes}
    with _sessions_lock:
        if len(session.pending_media) >= _MAX_PENDING_MEDIA_ITEMS:
            return False
        current_bytes = sum(int(m.get("bytes") or 0) for m in session.pending_media)
        if current_bytes + item_bytes > _MAX_PENDING_MEDIA_BYTES:
            return False
        session.pending_media.append(sanitized)
        return True


def consume_pending_media() -> list[dict[str, Any]]:
    """Atomically drain and return all queued multimodal items for the calling session."""
    key = current_session_key()
    with _sessions_lock:
        session = _sessions.get(key)
        if session is None or not session.pending_media:
            return []
        items = list(session.pending_media)
        session.pending_media.clear()
        return items


def clear_pending_media() -> None:
    """Drop any queued multimodal items for the calling session."""
    key = current_session_key()
    with _sessions_lock:
        session = _sessions.get(key)
        if session is not None:
            session.pending_media.clear()


def _detect_blank_image(rgb_img) -> bool:
    """Return True when an RGB PIL image appears visually uniform/blank."""
    try:
        from PIL import ImageStat

        stat = ImageStat.Stat(rgb_img)
        return all(s < 1.0 for s in stat.stddev)
    except Exception:
        return False


def _normalize_numeric_image_to_rgb(pil_img):
    """Min-max scale 16-bit integer (I;16/I) or float (F) scientific images into 8-bit RGB."""
    from PIL import Image

    work = pil_img if pil_img.mode in ("I", "F") else pil_img.convert("I")
    try:
        extrema = work.getextrema()
        lo = float(extrema[0])
        hi = float(extrema[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            try:
                import numpy as np

                arr = np.asarray(work, dtype=np.float64)
                finite = arr[np.isfinite(arr)]
                if finite.size == 0:
                    return Image.new("RGB", work.size, (0, 0, 0))
                lo_f = float(finite.min())
                hi_f = float(finite.max())
                arr = np.nan_to_num(arr, nan=lo_f, posinf=hi_f, neginf=lo_f)
                if hi_f > lo_f:
                    scaled_u8 = np.clip((arr - lo_f) * (255.0 / (hi_f - lo_f)), 0.0, 255.0).astype(np.uint8)
                else:
                    fill = 0 if hi_f <= 0 else 255
                    scaled_u8 = np.full(arr.shape, fill, dtype=np.uint8)
                return Image.fromarray(scaled_u8, mode="L").convert("RGB")
            except ImportError:
                return Image.new("RGB", work.size, (0, 0, 0))
        if hi > lo:
            scale = 255.0 / (hi - lo)
            l_img = work.point(lambda v, _lo=lo, _s=scale: (v - _lo) * _s).convert("L")
            try:
                return l_img.convert("RGB")
            finally:
                l_img.close()
        val = 0 if hi <= 0 else 255
        return Image.new("RGB", work.size, (val, val, val))
    finally:
        if work is not pil_img:
            work.close()


def _prepare_and_encode_pil(
    pil_img,
    *,
    max_dim: int,
    label: str,
    detail: str,
    owned_rgb: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize, EXIF-transpose, downscale, check blankness, and base64-encode a PIL image."""
    from PIL import Image, ImageOps

    source_img = pil_img
    transposed = False
    if not owned_rgb:
        try:
            rotated = ImageOps.exif_transpose(pil_img)
            if rotated is not None and rotated is not pil_img:
                source_img = rotated
                transposed = True
        except Exception:
            source_img = pil_img

    rgb = None
    try:
        orig_w, orig_h = source_img.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"Image '{label}' has non-positive dimensions ({orig_w}x{orig_h})")

        mode = source_img.mode
        if owned_rgb and mode == "RGB":
            rgb = source_img
        elif mode.startswith("I") or mode == "F":
            rgb = _normalize_numeric_image_to_rgb(source_img)
        elif mode in ("RGBA", "LA", "PA", "RGBa") or (mode == "P" and "transparency" in source_img.info):
            rgba = source_img if mode == "RGBA" else source_img.convert("RGBA")
            try:
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                rgb = background
            finally:
                if rgba is not source_img:
                    rgba.close()
        elif mode == "RGB":
            rgb = source_img.copy()
        else:
            rgb = source_img.convert("RGB")

        # Aspect-preserving downscale when either side exceeds max_dim.
        if max(orig_w, orig_h) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        w, h = rgb.size
        blank_warning = _detect_blank_image(rgb)

        png_buf = io.BytesIO()
        rgb.save(png_buf, format="PNG", optimize=True)
        raw_bytes = png_buf.getvalue()
        mime_type = "image/png"

        if len(raw_bytes) > _PNG_TO_JPEG_THRESHOLD_BYTES:
            jpg_buf = io.BytesIO()
            rgb.save(jpg_buf, format="JPEG", quality=85, optimize=True)
            raw_bytes = jpg_buf.getvalue()
            mime_type = "image/jpeg"

        # Guarantee the encoded image stays below Anthropic's 5 MB per-image ceiling
        # even for dense high-resolution figures at max_dim=4096.
        if len(raw_bytes) > _MAX_SINGLE_IMAGE_RAW_BYTES:
            mime_type = "image/jpeg"
            for quality in (70, 55):
                jpg_buf = io.BytesIO()
                rgb.save(jpg_buf, format="JPEG", quality=quality, optimize=True)
                raw_bytes = jpg_buf.getvalue()
                if len(raw_bytes) <= _MAX_SINGLE_IMAGE_RAW_BYTES:
                    break
            while len(raw_bytes) > _MAX_SINGLE_IMAGE_RAW_BYTES and max(rgb.size) > 256:
                next_w = max(256, int(rgb.size[0] * 0.75))
                next_h = max(256, int(rgb.size[1] * 0.75))
                if (next_w, next_h) == rgb.size:
                    break
                rgb.thumbnail((next_w, next_h), Image.Resampling.LANCZOS)
                w, h = rgb.size
                jpg_buf = io.BytesIO()
                rgb.save(jpg_buf, format="JPEG", quality=55, optimize=True)
                raw_bytes = jpg_buf.getvalue()

        b64 = base64.b64encode(raw_bytes).decode("ascii")
        media_item = {
            "label": label,
            "mime_type": mime_type,
            "data_url": f"data:{mime_type};base64,{b64}",
            "width": w,
            "height": h,
            "detail": detail,
            "bytes": len(raw_bytes),
        }
        meta = {
            "label": label,
            "original_size": [orig_w, orig_h],
            "width": w,
            "height": h,
            "mime_type": mime_type,
            "bytes": len(raw_bytes),
            "blank_warning": blank_warning,
        }
        return media_item, meta
    finally:
        if rgb is not None and rgb is not source_img and rgb is not pil_img:
            rgb.close()
        if transposed and source_img is not pil_img:
            source_img.close()


def _safe_svg_url_fetcher(url: str, resource_type: str = "") -> bytes:
    """Allow only inline data: URIs during SVG rendering; block all external/file fetches."""
    del resource_type
    cleaned = (url or "").strip()
    if cleaned.lower().startswith("data:"):
        from cairosvg.url import fetch as cairosvg_fetch  # type: ignore[import-not-found]

        return cairosvg_fetch(cleaned, "image/svg+xml")
    raise ValueError(f"Blocked external SVG reference: {cleaned!r}")


def _check_pixel_ceiling(img, label: str) -> None:
    """Guard against decompression bombs regardless of process-global Image.MAX_IMAGE_PIXELS."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Image '{label}' has non-positive dimensions ({w}x{h})")
    if w * h > _MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image '{label}' ({w}x{h} = {w * h:,} pixels) exceeds maximum pixel limit ({_MAX_IMAGE_PIXELS:,})"
        )


def _parse_positive_clamped_int(value: Any, name: str, lo: int, hi: int) -> tuple[int | None, str | None]:
    if isinstance(value, bool):
        return None, f"{name} must be an integer"
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None, f"{name} must be an integer, got {value!r}"
    return max(lo, min(parsed, hi)), None


def view_images(
    paths: str | list[str],
    max_dim: int = 1568,
    detail: str = "auto",
) -> dict[str, Any]:
    """Queue one or more local image files for visual inspection in the next ReAct turn.

    Supports PNG, JPEG, TIFF, WebP, BMP, GIF (first frame), and SVG (when
    ``cairosvg`` is installed). Downscales large images to ``max_dim`` pixels
    on the longest edge, flags visually blank plots, and attaches encoded
    images strictly to the calling chat session's multimodal observation queue.

    Parameters
    ----------
    paths : str | list[str]
        One image file path or a list of up to 8 local image paths.
    max_dim : int, optional
        Maximum width or height in pixels after downscaling (default: 1568,
        clamped to 256..4096).
    detail : str, optional
        Vision detail hint: ``"auto"``, ``"low"``, or ``"high"`` (default: ``"auto"``).

    Returns
    -------
    dict
        Summary metadata (dimensions, MIME type, byte size, blank warnings,
        queued status, and any per-file errors). Base64 payloads are attached
        out-of-band via the session queue rather than printed to stdout.
    """
    if isinstance(paths, str):
        path_list = [paths]
    elif isinstance(paths, list | tuple):
        if not all(isinstance(p, str) for p in paths):
            return {"success": False, "error": "paths must be a file path string or a list of path strings."}
        path_list = list(paths)
    else:
        return {"success": False, "error": "paths must be a file path string or a list of path strings."}

    cleaned_paths = [p.strip() for p in path_list if p.strip()]
    if not cleaned_paths:
        return {"success": False, "error": "At least one non-empty image path must be provided."}

    dim_val, dim_err = _parse_positive_clamped_int(max_dim, "max_dim", 256, 4096)
    if dim_err or dim_val is None:
        return {"success": False, "error": dim_err}

    if not isinstance(detail, str):
        return {"success": False, "error": f"detail must be one of {sorted(_VALID_IMAGE_DETAILS)}, got {detail!r}."}
    detail_norm = detail.strip().lower()
    if detail_norm not in _VALID_IMAGE_DETAILS:
        return {"success": False, "error": f"detail must be one of {sorted(_VALID_IMAGE_DETAILS)}, got {detail!r}."}

    try:
        from PIL import Image
    except ImportError:
        return {
            "success": False,
            "error": "Pillow (PIL) is required for view_images(). Install with: pip install Pillow",
        }

    images_meta: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    queued_count = 0

    for raw_path in cleaned_paths[:_MAX_PENDING_MEDIA_ITEMS]:
        resolved = os.path.abspath(os.path.expanduser(raw_path))
        if not os.path.exists(resolved):
            errors.append({"path": raw_path, "error": f"File not found: {raw_path}"})
            continue
        if not os.path.isfile(resolved):
            errors.append({"path": raw_path, "error": f"Not a regular file: {raw_path}"})
            continue
        try:
            file_size = os.path.getsize(resolved)
        except OSError as exc:
            errors.append({"path": raw_path, "error": f"Could not stat file: {exc}"})
            continue
        if file_size <= 0:
            errors.append({"path": raw_path, "error": "File is empty (0 bytes)"})
            continue
        if file_size > _MAX_RAW_IMAGE_BYTES:
            errors.append(
                {
                    "path": raw_path,
                    "error": f"Image exceeds maximum raw file size ({_MAX_RAW_IMAGE_BYTES // (1024 * 1024)} MiB)",
                }
            )
            continue

        ext = os.path.splitext(resolved)[1].lower()
        label = os.path.basename(resolved)
        try:
            if ext == ".svg":
                try:
                    import cairosvg  # type: ignore[import-not-found]
                except ImportError:
                    errors.append(
                        {
                            "path": raw_path,
                            "error": (
                                "SVG rendering requires cairosvg (not installed). "
                                "Save or convert the figure to PNG/JPEG first, then call view_images()."
                            ),
                        }
                    )
                    continue
                with open(resolved, "rb") as fh:
                    svg_bytes = fh.read(_MAX_RAW_IMAGE_BYTES + 1)
                if len(svg_bytes) > _MAX_RAW_IMAGE_BYTES:
                    raise ValueError(f"SVG exceeds maximum raw file size ({_MAX_RAW_IMAGE_BYTES // (1024 * 1024)} MiB)")
                # Do not force output_width blindly (an extreme tall/narrow SVG would explode
                # Cairo's surface allocation), and block all external href/url fetches.
                png_bytes = cairosvg.svg2png(
                    bytestring=svg_bytes,
                    unsafe=False,
                    url_fetcher=_safe_svg_url_fetcher,
                    scale=1.0,
                )
                if len(png_bytes) > _MAX_RAW_IMAGE_BYTES:
                    raise ValueError("Rendered SVG PNG exceeds maximum raw image size")
                with Image.open(io.BytesIO(png_bytes)) as img:
                    _check_pixel_ceiling(img, label)
                    img.load()
                    media_item, meta = _prepare_and_encode_pil(img, max_dim=dim_val, label=label, detail=detail_norm)
            else:
                with Image.open(resolved) as img:
                    _check_pixel_ceiling(img, label)
                    img.load()
                    media_item, meta = _prepare_and_encode_pil(img, max_dim=dim_val, label=label, detail=detail_norm)
        except Exception as exc:
            errors.append({"path": raw_path, "error": f"Failed to decode image: {exc}"})
            continue

        queued = queue_pending_media(media_item)
        meta["path"] = resolved
        meta["queued"] = queued
        if queued:
            queued_count += 1
        else:
            errors.append(
                {
                    "path": raw_path,
                    "error": (
                        f"Per-turn visual attachment limit reached "
                        f"(max {_MAX_PENDING_MEDIA_ITEMS} images / {_MAX_PENDING_MEDIA_BYTES // (1024 * 1024)} MiB)."
                    ),
                }
            )
        images_meta.append(meta)

    if len(cleaned_paths) > _MAX_PENDING_MEDIA_ITEMS:
        errors.append(
            {
                "path": "(overflow)",
                "error": f"Only the first {_MAX_PENDING_MEDIA_ITEMS} image paths were processed per call.",
            }
        )

    note = (
        f"Attached {queued_count} image(s) to the next observation for visual inspection."
        if queued_count
        else "No images were queued for visual inspection."
    )
    if any(m.get("blank_warning") for m in images_meta):
        note += " Warning: one or more images appear visually blank or uniform."

    return {
        "success": queued_count > 0,
        "count": queued_count,
        "images": images_meta,
        "errors": errors,
        "note": note,
    }


def _is_public_global_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only when ``ip`` (and any embedded/wrapped IPv4 address) is globally routable."""
    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or ip == _AWS_IMDS_IPV6
    ):
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and not _is_public_global_ip(ip.ipv4_mapped):
            return False
        if ip.sixtofour is not None and not _is_public_global_ip(ip.sixtofour):
            return False
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if not _is_public_global_ip(server_ip) or not _is_public_global_ip(client_ip):
                return False
    return True


def _resolve_and_validate_public_pdf_url(raw_url: str) -> tuple[str | None, str | None, str | None]:
    """Validate an HTTP(S) PDF URL, resolve DNS, and return ``(url, pinned_ip, error)``.

    Fails closed if DNS resolution fails or if ANY resolved address is private,
    loopback, link-local, metadata, or otherwise non-global. Returning the
    validated IP lets the HTTP adapter pin the TCP dial to that IP without a
    second DNS lookup (closing DNS-rebinding TOCTOU).
    """
    cleaned = raw_url.strip()
    if any(ch.isspace() for ch in cleaned):
        return None, None, "PDF URL must not contain whitespace"
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"https", "http"}:
        return None, None, "PDF URL must start with https:// or http://"
    if parsed.username is not None or parsed.password is not None:
        return None, None, "PDF URL must not embed credentials"
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return None, None, "PDF URL contains an invalid port"
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return None, None, "PDF URL must include a valid hostname"
    if hostname in _BLOCKED_PDF_HOSTS or hostname.endswith(_BLOCKED_PDF_SUFFIXES):
        return None, None, "PDF URL points to a blocked local or metadata host"

    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_global_ip(literal_ip):
            return None, None, "PDF URL points to a blocked private, loopback, or metadata IP address"
        return cleaned, str(literal_ip), None

    try:
        addrinfo = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        return None, None, f"PDF URL hostname could not be resolved: {exc}"

    if not addrinfo:
        return None, None, "PDF URL hostname resolved to no addresses"

    resolved_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for entry in addrinfo:
        sockaddr = entry[4]
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            return None, None, f"PDF URL resolved to an invalid IP address: {raw_ip!r}"
        if not _is_public_global_ip(resolved_ip):
            return None, None, "PDF URL resolves to a blocked private, loopback, or metadata IP address"
        resolved_ips.append(resolved_ip)

    # Prefer IPv4 on dual-stack hosts so IPv4-only Kubernetes/AKS pods don't fail
    # with ENETUNREACH when DNS returns AAAA ahead of A (every address is validated).
    resolved_ips.sort(key=lambda ip: 0 if ip.version == 4 else 1)
    return cleaned, str(resolved_ips[0]), None


def _validate_public_pdf_url(raw_url: str) -> tuple[str | None, str | None]:
    """Validate an HTTP(S) PDF URL and block local/private/cloud-metadata SSRF targets."""
    cleaned, _pinned_ip, err = _resolve_and_validate_public_pdf_url(raw_url)
    return cleaned, err


def _make_pinned_ip_adapter(pinned_ip: str):
    """Build a requests HTTPAdapter that dials ``pinned_ip`` while preserving Host and TLS SNI."""
    from requests.adapters import HTTPAdapter  # type: ignore[import-untyped]
    from urllib3.connection import HTTPConnection, HTTPSConnection
    from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
    from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
    from urllib3.util import connection as urllib3_conn

    def _dial_pinned(conn_self):
        try:
            return urllib3_conn.create_connection(
                (pinned_ip, conn_self.port),
                conn_self.timeout,
                source_address=conn_self.source_address,
                socket_options=conn_self.socket_options,
            )
        except TimeoutError as exc:
            raise ConnectTimeoutError(
                conn_self,
                f"Connection to {conn_self.host} timed out. (connect timeout={conn_self.timeout})",
            ) from exc
        except OSError as exc:
            raise NewConnectionError(
                conn_self,
                f"Failed to establish a new connection to {conn_self.host}: {exc}",
            ) from exc

    class _PinnedHTTPConnection(HTTPConnection):
        def _new_conn(self):
            return _dial_pinned(self)

    class _PinnedHTTPSConnection(HTTPSConnection):
        def _new_conn(self):
            return _dial_pinned(self)

    class _PinnedHTTPPool(HTTPConnectionPool):
        ConnectionCls = _PinnedHTTPConnection

    class _PinnedHTTPSPool(HTTPSConnectionPool):
        ConnectionCls = _PinnedHTTPSConnection

    class _PinnedAdapter(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            super().init_poolmanager(*args, **kwargs)
            self.poolmanager.pool_classes_by_scheme = {
                "http": _PinnedHTTPPool,
                "https": _PinnedHTTPSPool,
            }

    return _PinnedAdapter(max_retries=0)


def _download_pdf_bytes(url: str) -> tuple[bytes | None, str | None]:
    """Fetch a remote PDF with DNS-pinned SSRF-validated redirect hops and a strict size cap."""
    import requests  # type: ignore[import-untyped]

    current_url, pinned_ip, err = _resolve_and_validate_public_pdf_url(url)
    if err or current_url is None or pinned_ip is None:
        return None, err

    headers = {"User-Agent": "Biomni-AD (+https://github.com/Kaimen-Inc/Biomni-AD)", "Accept": "application/pdf"}
    for _ in range(_PDF_URL_MAX_REDIRECTS + 1):
        session = requests.Session()
        # Disable proxy environment variables so HTTP_PROXY/HTTPS_PROXY cannot bypass IP validation.
        session.trust_env = False
        adapter = _make_pinned_ip_adapter(pinned_ip)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        resp = None
        try:
            try:
                resp = session.get(
                    current_url,
                    headers=headers,
                    timeout=_PDF_URL_TIMEOUT_S,
                    allow_redirects=False,
                    stream=True,
                )
            except (requests.RequestException, OSError) as exc:
                return None, f"Failed to download PDF: {exc}"

            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("Location")
                if not location:
                    return None, f"PDF URL returned HTTP {resp.status_code} without a Location header"
                next_url = urllib.parse.urljoin(current_url, location)
                current_url, pinned_ip, err = _resolve_and_validate_public_pdf_url(next_url)
                if err or current_url is None or pinned_ip is None:
                    return None, f"PDF redirect blocked: {err}"
                continue

            if resp.status_code != 200:
                return None, f"PDF URL returned HTTP {resp.status_code}"

            content_length_raw = resp.headers.get("Content-Length")
            if content_length_raw is not None:
                try:
                    if int(content_length_raw) > _MAX_RAW_PDF_BYTES:
                        return None, f"Remote PDF exceeds maximum size ({_MAX_RAW_PDF_BYTES // (1024 * 1024)} MiB)"
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_RAW_PDF_BYTES:
                    return None, f"Remote PDF exceeds maximum size ({_MAX_RAW_PDF_BYTES // (1024 * 1024)} MiB)"
                chunks.append(chunk)
            raw = b"".join(chunks)
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if b"%PDF" not in raw[:1024] and "application/pdf" not in content_type:
                return None, f"URL did not return a valid PDF document (Content-Type: {content_type or 'unknown'})"
            return raw, None
        finally:
            if resp is not None:
                resp.close()
            session.close()

    return None, f"PDF URL exceeded maximum redirect limit ({_PDF_URL_MAX_REDIRECTS})"


def _parse_page_selection(
    pages: str | int | list[int] | tuple[int, ...], total_pages: int
) -> tuple[list[int], str | None]:
    """Parse 1-based page specs like '1-5', '1,3,5-7', 'all', 2, or [1, 2] into sorted 1-based page numbers."""
    if total_pages <= 0:
        return [], None
    selected: list[int] = []
    seen: set[int] = set()

    def _add(p: int) -> None:
        if 1 <= p <= total_pages and p not in seen:
            seen.add(p)
            selected.append(p)

    if isinstance(pages, int) and not isinstance(pages, bool):
        if pages < 1:
            return [], "Page numbers must be >= 1"
        _add(pages)
        return selected, None

    if isinstance(pages, str):
        spec = pages.strip().lower()
        if not spec or spec == "all":
            return list(range(1, total_pages + 1)), None
        for token in spec.split(","):
            part = token.strip()
            if not part:
                continue
            if "-" in part:
                bounds = part.split("-", 1)
                start_s, end_s = bounds[0].strip(), bounds[1].strip()
                if not start_s.isdigit() or not end_s.isdigit():
                    return [], f"Invalid page range {part!r}; use 1-based ranges like '1-5'"
                start, end = int(start_s), int(end_s)
                if start > end or start < 1:
                    return [], f"Invalid page range {part!r}; start must be >= 1 and <= end"
                for p in range(start, min(end, total_pages) + 1):
                    _add(p)
            elif part.isdigit():
                p_num = int(part)
                if p_num < 1:
                    return [], "Page numbers must be >= 1"
                _add(p_num)
            else:
                return [], f"Invalid page token {part!r}; expected integer or range like '1-5'"
        return selected, None

    if isinstance(pages, list | tuple):
        for item in pages:
            if isinstance(item, bool):
                return [], "Page numbers must be integers"
            try:
                p_num = int(item)
            except (TypeError, ValueError):
                return [], f"Invalid page number {item!r}"
            if p_num < 1:
                return [], "Page numbers must be >= 1"
            _add(p_num)
        return selected, None

    return [], "pages must be a string (e.g. '1-5', 'all'), a positive integer, or a list of 1-based integers"


def view_pdf(
    source: str,
    pages: str | int | list[int] = "1-5",
    render_pages: bool = True,
    extract_text: bool = True,
    dpi: int = 150,
    max_dim: int = 1568,
    detail: str = "auto",
) -> dict[str, Any]:
    """Inspect a local PDF file or public HTTPS PDF URL with text extraction and page rendering.

    Uses license-clean ``pypdf`` (BSD-3-Clause) for text extraction and
    ``pypdfium2`` (Apache-2.0 / BSD-3-Clause) for rendering pages to images
    queued into the calling session's multimodal observation buffer.

    Parameters
    ----------
    source : str
        Local path to a PDF file or a public HTTP(S) PDF URL.
    pages : str | int | list[int], optional
        1-based page selection such as ``"1-5"``, ``"1,3,5-7"``, ``"all"``,
        ``2``, or ``[1, 2]`` (default: ``"1-5"``).
    render_pages : bool, optional
        Render selected pages (up to 8 per call) to images for visual inspection
        (default: True).
    extract_text : bool, optional
        Extract selectable text from selected pages via ``pypdf`` (default: True).
    dpi : int, optional
        Rendering DPI for ``pypdfium2`` (default: 150, clamped to 72..300).
    max_dim : int, optional
        Maximum rendered page dimension in pixels (default: 1568, clamped to 256..4096).
    detail : str, optional
        Vision detail hint: ``"auto"``, ``"low"``, or ``"high"`` (default: ``"auto"``).

    Returns
    -------
    dict
        Structured summary with ``success``, ``source``, ``total_pages``,
        ``pages_inspected``, ``rendered_count``, ``pages``, ``errors``, and ``note``.
    """
    if not isinstance(source, str) or not source.strip():
        return {"success": False, "error": "source must be a non-empty local PDF path or HTTPS URL."}
    source_clean = source.strip()

    dpi_val, dpi_err = _parse_positive_clamped_int(dpi, "dpi", 72, 300)
    if dpi_err or dpi_val is None:
        return {"success": False, "error": dpi_err}

    dim_val, dim_err = _parse_positive_clamped_int(max_dim, "max_dim", 256, 4096)
    if dim_err or dim_val is None:
        return {"success": False, "error": dim_err}

    if not isinstance(detail, str):
        return {"success": False, "error": f"detail must be one of {sorted(_VALID_IMAGE_DETAILS)}, got {detail!r}."}
    detail_norm = detail.strip().lower()
    if detail_norm not in _VALID_IMAGE_DETAILS:
        return {"success": False, "error": f"detail must be one of {sorted(_VALID_IMAGE_DETAILS)}, got {detail!r}."}

    if not render_pages and not extract_text:
        return {"success": False, "error": "At least one of render_pages or extract_text must be True."}

    is_url = source_clean.lower().startswith(("http://", "https://"))
    if is_url:
        pdf_bytes, dl_err = _download_pdf_bytes(source_clean)
        if dl_err or pdf_bytes is None:
            return {"success": False, "source": source_clean, "error": dl_err or "Failed to download PDF"}
        label_prefix = os.path.basename(urllib.parse.urlparse(source_clean).path) or "document.pdf"
        resolved_source = source_clean
    else:
        resolved_source = os.path.abspath(os.path.expanduser(source_clean))
        if not os.path.exists(resolved_source):
            return {"success": False, "source": source_clean, "error": f"PDF file not found: {source_clean}"}
        if not os.path.isfile(resolved_source):
            return {"success": False, "source": source_clean, "error": f"Not a regular file: {source_clean}"}
        try:
            file_size = os.path.getsize(resolved_source)
        except OSError as exc:
            return {"success": False, "source": source_clean, "error": f"Could not stat PDF file: {exc}"}
        if file_size <= 0:
            return {"success": False, "source": source_clean, "error": "PDF file is empty (0 bytes)"}
        if file_size > _MAX_RAW_PDF_BYTES:
            return {
                "success": False,
                "source": source_clean,
                "error": f"PDF exceeds maximum size ({_MAX_RAW_PDF_BYTES // (1024 * 1024)} MiB)",
            }
        try:
            with open(resolved_source, "rb") as fh:
                pdf_bytes = fh.read(_MAX_RAW_PDF_BYTES + 1)
        except OSError as exc:
            return {"success": False, "source": source_clean, "error": f"Could not read PDF file: {exc}"}
        if len(pdf_bytes) > _MAX_RAW_PDF_BYTES:
            return {
                "success": False,
                "source": source_clean,
                "error": f"PDF exceeds maximum size ({_MAX_RAW_PDF_BYTES // (1024 * 1024)} MiB)",
            }
        if b"%PDF" not in pdf_bytes[:1024]:
            return {
                "success": False,
                "source": source_clean,
                "error": "File does not appear to be a valid PDF (%PDF header missing)",
            }
        label_prefix = os.path.basename(resolved_source)

    errors: list[str] = []
    reader = None
    reader_total_pages = 0
    pdfium_doc = None
    pdfium_total_pages = 0
    total_pages = 0

    if extract_text:
        try:
            import pypdf

            candidate_reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            if getattr(candidate_reader, "is_encrypted", False):
                decrypted = candidate_reader.decrypt("")
                if not decrypted:
                    raise ValueError("PDF is password-protected/encrypted and could not be decrypted")
            reader_total_pages = len(candidate_reader.pages)
            reader = candidate_reader
            total_pages = max(total_pages, reader_total_pages)
        except ImportError:
            reader = None
            errors.append("pypdf is not installed; skipping text extraction.")
        except Exception as exc:
            reader = None
            errors.append(f"pypdf failed to parse PDF: {exc}")

    if render_pages:
        try:
            import pypdfium2 as pdfium  # type: ignore[import-untyped]

            with _pdfium_lock:
                candidate_doc = None
                try:
                    candidate_doc = pdfium.PdfDocument(pdf_bytes)
                    pdfium_total_pages = len(candidate_doc)
                    pdfium_doc = candidate_doc
                    total_pages = max(total_pages, pdfium_total_pages)
                except Exception:
                    if candidate_doc is not None:
                        try:
                            candidate_doc.close()
                        except Exception:
                            pass
                    raise
        except ImportError:
            pdfium_doc = None
            errors.append("pypdfium2 is not installed; skipping visual page rendering.")
        except Exception as exc:
            pdfium_doc = None
            errors.append(f"pypdfium2 failed to open PDF: {exc}")

    if reader is None and pdfium_doc is None:
        return {
            "success": False,
            "source": resolved_source,
            "error": "; ".join(errors) or "Could not open PDF with either pypdf or pypdfium2.",
        }

    try:
        selected_pages, page_err = _parse_page_selection(pages, total_pages)
        if page_err:
            return {"success": False, "source": resolved_source, "total_pages": total_pages, "error": page_err}
        if not selected_pages:
            return {
                "success": False,
                "source": resolved_source,
                "total_pages": total_pages,
                "error": f"No requested pages fall within document range 1..{total_pages}.",
            }

        page_records: list[dict[str, Any]] = []
        rendered_count = 0
        text_extracted_count = 0
        total_text_chars = 0
        text_budget_truncated = False
        scale = dpi_val / 72.0

        for page_num in selected_pages:
            idx = page_num - 1
            rec: dict[str, Any] = {"page": page_num}

            if extract_text and reader is not None and idx < reader_total_pages:
                if text_extracted_count >= _MAX_PDF_TEXT_PAGES or total_text_chars >= _MAX_TOTAL_PDF_TEXT_CHARS:
                    text_budget_truncated = True
                    rec["text_skipped"] = True
                else:
                    try:
                        raw_text = (reader.pages[idx].extract_text() or "").strip()
                        remaining_total = max(0, _MAX_TOTAL_PDF_TEXT_CHARS - total_text_chars)
                        cap = min(_MAX_PDF_TEXT_CHARS_PER_PAGE, remaining_total)
                        if len(raw_text) > cap:
                            rec["text"] = raw_text[:cap] + "\n...[truncated]"
                            rec["text_truncated"] = True
                            total_text_chars += cap
                        else:
                            rec["text"] = raw_text
                            total_text_chars += len(raw_text)
                        text_extracted_count += 1
                    except Exception as exc:
                        rec["text"] = ""
                        errors.append(f"Page {page_num} text extraction failed: {exc}")

            if render_pages and pdfium_doc is not None and idx < pdfium_total_pages:
                if rendered_count >= _MAX_PENDING_MEDIA_ITEMS:
                    rec["queued"] = False
                else:
                    pil_rgb = None
                    try:
                        with _pdfium_lock:
                            page_obj = None
                            bitmap = None
                            try:
                                page_obj = pdfium_doc[idx]
                                effective_scale = scale
                                try:
                                    pw, ph = page_obj.get_size()
                                    longest_pt = max(float(pw), float(ph))
                                    if longest_pt > 0:
                                        effective_scale = min(scale, float(dim_val) / longest_pt)
                                except Exception:
                                    effective_scale = scale
                                effective_scale = max(0.1, effective_scale)
                                bitmap = page_obj.render(scale=effective_scale)
                                # Convert to an owned RGB image before closing the PDFium
                                # bitmap buffer so the lock can be released before encoding.
                                raw_pil = bitmap.to_pil()
                                pil_rgb = raw_pil.convert("RGB")
                                if pil_rgb is raw_pil:
                                    pil_rgb = raw_pil.copy()
                            finally:
                                if bitmap is not None:
                                    bitmap.close()
                                if page_obj is not None:
                                    page_obj.close()

                        media_item, meta = _prepare_and_encode_pil(
                            pil_rgb,
                            max_dim=dim_val,
                            label=f"{label_prefix} (page {page_num}/{total_pages})",
                            detail=detail_norm,
                            owned_rgb=True,
                        )
                        queued = queue_pending_media(media_item)
                        rec["width"] = meta["width"]
                        rec["height"] = meta["height"]
                        rec["mime_type"] = meta["mime_type"]
                        rec["bytes"] = meta["bytes"]
                        rec["queued"] = queued
                        if queued:
                            rendered_count += 1
                        else:
                            errors.append(f"Page {page_num} skipped: per-turn visual attachment budget reached.")
                    except Exception as exc:
                        rec["queued"] = False
                        errors.append(f"Page {page_num} rendering failed: {exc}")
                    finally:
                        if pil_rgb is not None:
                            pil_rgb.close()

            page_records.append(rec)

        if render_pages and len(selected_pages) > _MAX_PENDING_MEDIA_ITEMS:
            errors.append(
                f"Rendered at most {_MAX_PENDING_MEDIA_ITEMS} pages per call; "
                "call view_pdf() again with a later page range to inspect more pages visually."
            )
        if text_budget_truncated:
            errors.append(
                f"Text extraction stopped after {_MAX_PDF_TEXT_PAGES} pages / "
                f"{_MAX_TOTAL_PDF_TEXT_CHARS:,} characters; pass a narrower page range for later pages."
            )

        succeeded = (rendered_count > 0) or (text_extracted_count > 0)
        note = (
            f"Inspected {len(page_records)} of {total_pages} PDF page(s); "
            f"attached {rendered_count} rendered page image(s) for visual inspection."
        )
        result: dict[str, Any] = {
            "success": succeeded,
            "source": resolved_source,
            "total_pages": total_pages,
            "pages_inspected": selected_pages,
            "rendered_count": rendered_count,
            "pages": page_records,
            "errors": errors,
            "note": note,
        }
        if not succeeded:
            result["error"] = "; ".join(errors) or "Failed to extract text or render any requested PDF pages."
        return result
    finally:
        if pdfium_doc is not None:
            with _pdfium_lock:
                pdfium_doc.close()


def read_function_source_code(function_name: str) -> str:
    """Read the source code of a function from any module path.

    Parameters
    ----------
        function_name (str): Fully qualified function name (e.g., 'bioagentos.tool.support_tools.write_python_code')

    Returns
    -------
        str: The source code of the function

    """
    import importlib
    import inspect

    # Split the function name into module path and function name
    parts = function_name.split(".")
    module_path = ".".join(parts[:-1])
    func_name = parts[-1]

    try:
        # Import the module
        module = importlib.import_module(module_path)

        # Get the function object from the module
        function = getattr(module, func_name)

        # Get the source code of the function
        source_code = inspect.getsource(function)

        return source_code
    except (ImportError, AttributeError) as e:
        return f"Error: Could not find function '{function_name}'. Details: {str(e)}"


# def request_human_feedback(question, context, reason_for_uncertainty):
#     """
#     Request human feedback on a question.

#     Parameters:
#         question (str): The question that needs human feedback.
#         context (str): Context or details that help the human understand the situation.
#         reason_for_uncertainty (str): Explanation for why the LLM is uncertain about its answer.

#     Returns:
#         str: The feedback provided by the human.
#     """
#     print("Requesting human feedback...")
#     print(f"Question: {question}")
#     print(f"Context: {context}")
#     print(f"Reason for Uncertainty: {reason_for_uncertainty}")

#     # Capture human feedback
#     human_response = input("Please provide your feedback: ")

#     return human_response


def download_synapse_data(
    entity_ids: str | list[str],
    download_location: str = ".",
    follow_link: bool = False,
    recursive: bool = False,
    timeout: int = 300,
    entity_type: str = "dataset",
):
    """Download data from Synapse using entity IDs.

    Uses the synapse CLI to download files, folders, or projects from Synapse.
    Requires SYNAPSE_AUTH_TOKEN environment variable for authentication.
    Automatically installs synapseclient if not available.

    CRITICAL: Always check entity type from query_synapse() search results or user hints and pass the correct entity_type!
    The default entity_type="dataset" may not be appropriate for your entity.

    IMPORTANT: Multiple entity IDs are only supported for entity_type="file".
    For datasets, folders, and projects, only a single entity_id is supported.

    Parameters
    ----------
    entity_ids : str or list of str
        Synapse entity ID(s) to download.
        - For files: Can be a single ID string or list of ID strings
        - For datasets/folders/projects: Must be a single ID string only
    download_location : str, default "."
        Directory where files will be downloaded (current directory by default)
    follow_link : bool, default False
        Whether to follow links to download the linked entity
    recursive : bool, default False
        Whether to recursively download folders and their contents
        ONLY valid for entity_type="folder" - ignored for other types
    timeout : int, default 300
        Timeout in seconds for each download operation
    entity_type : str, default "dataset"
        Type of Synapse entity ("dataset", "file", "folder", "project")
        MUST match the actual entity type from search results or user hints!
        The default "dataset" should only be used for actual datasets.
        Check the 'node_type' field in search results to determine correct type.

    Returns
    -------
    dict
        Dictionary containing download results and any errors

    Notes
    -----
    Requires SYNAPSE_AUTH_TOKEN environment variable with your Synapse personal
    access token for authentication.

    AGENT USAGE GUIDANCE:
    1. Always check the 'node_type' field from query_synapse() search results or user hints
    2. Pass the correct entity_type parameter matching the node_type
    3. Do NOT rely on the default entity_type="dataset" unless confirmed
    4. For multiple downloads, ensure all entities are of type "file"
    5. Only use recursive=True with entity_type="folder"

    Examples
    --------
    # After searching with query_synapse(), check node_type and use appropriate entity_type:

    # If search result shows 'node_type': 'dataset'
    download_synapse_data("syn123456", entity_type="dataset")

    # If search result shows 'node_type': 'file'
    download_synapse_data("syn654321", entity_type="file")

    # If search result shows 'node_type': 'folder'
    download_synapse_data("syn789012", entity_type="folder", recursive=True)

    # Multiple files (only if all are 'node_type': 'file')
    download_synapse_data(["syn111", "syn222"], entity_type="file")
    """
    import os
    import subprocess

    # Check for required authentication token
    synapse_token = credentials.getenv("SYNAPSE_AUTH_TOKEN")
    if not synapse_token:
        return {
            "success": False,
            "error": "SYNAPSE_AUTH_TOKEN environment variable is required for downloading",
            "suggestion": "Set SYNAPSE_AUTH_TOKEN with your Synapse personal access token",
        }

    # Check if synapse CLI is available
    try:
        subprocess.run(["synapse", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            # Try to install synapseclient
            print("Installing synapseclient...")
            subprocess.run(["pip", "install", "synapseclient"], check=True)
            print("✓ synapseclient installed successfully")
        except subprocess.CalledProcessError as e:
            return {
                "success": False,
                "error": f"Failed to install synapseclient: {e}",
                "suggestion": "Please install manually: pip install synapseclient",
            }

    # Ensure entity_ids is a list
    if isinstance(entity_ids, str):
        entity_ids = [entity_ids]

    # Validate that multiple IDs are only used with file entity type
    if len(entity_ids) > 1 and entity_type != "file":
        return {
            "success": False,
            "error": f"Multiple entity IDs are only supported for entity_type='file'. "
            f"For entity_type='{entity_type}', only a single entity_id is supported.",
            "suggestion": "Use a single entity_id string instead of a list, or change entity_type to 'file'",
        }

    # Validate that recursive is only used with folder entity type
    if recursive and entity_type != "folder":
        return {
            "success": False,
            "error": f"recursive=True is only valid for entity_type='folder'. "
            f"For entity_type='{entity_type}', recursive should be False.",
            "suggestion": "Set recursive=False, or change entity_type to 'folder' if appropriate",
        }

    # Create download directory if it doesn't exist
    os.makedirs(download_location, exist_ok=True)

    results = []
    errors = []

    for entity_id in entity_ids:
        try:
            # Build synapse download command with authentication
            if entity_type == "dataset":
                # For datasets, use query syntax to download the actual files
                cmd = [
                    "synapse",
                    "-p",
                    synapse_token,
                    "get",
                    "-q",
                    f"select * from {entity_id}",
                    "--downloadLocation",
                    download_location,
                ]
            else:
                # For files, folders, projects, use direct ID
                cmd = ["synapse", "-p", synapse_token, "get", entity_id, "--downloadLocation", download_location]

            # Add recursive flag only for folders (validation above ensures recursive is only True for folders)
            if entity_type == "folder" and recursive:
                cmd.append("-r")

            if follow_link:
                cmd.append("--followLink")

            # Execute download
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)

            results.append(
                {
                    "entity_id": entity_id,
                    "success": True,
                    "stdout": result.stdout,
                    "download_location": download_location,
                }
            )

        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to download {entity_id}: {e.stderr if e.stderr else str(e)}"
            errors.append(error_msg)
            results.append({"entity_id": entity_id, "success": False, "error": error_msg})
        except subprocess.TimeoutExpired:
            error_msg = f"Download timeout for {entity_id} (>{timeout} seconds)"
            errors.append(error_msg)
            results.append({"entity_id": entity_id, "success": False, "error": error_msg})

    # Summary
    successful_downloads = [r for r in results if r["success"]]
    failed_downloads = [r for r in results if not r["success"]]

    return {
        "success": len(failed_downloads) == 0,
        "total_requested": len(entity_ids),
        "successful": len(successful_downloads),
        "failed": len(failed_downloads),
        "download_location": download_location,
        "results": results,
        "errors": errors if errors else None,
    }
