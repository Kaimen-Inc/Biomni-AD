"""Behavioral tests for multimodal viewers (PR 4: TOOL-04, D3, D4)."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from biomni import credentials, utils
from biomni.identity import UserIdentity, bound_identity
from biomni.llm import model_supports_vision
from biomni.message_utils import extract_message_text
from biomni.observability import session_id_var
from biomni.tool import support_tools
from langchain_core.messages import AIMessage, HumanMessage


@pytest.fixture(autouse=True)
def _clean_media_queue():
    support_tools.clear_pending_media()
    yield
    support_tools.clear_pending_media()


def _make_png(path, width: int, height: int, *, uniform: bool = False) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (255, 255, 255))
    if not uniform:
        draw = ImageDraw.Draw(img)
        draw.rectangle([width // 8, height // 8, width * 7 // 8, height * 7 // 8], fill=(30, 120, 210))
        draw.line([(0, 0), (width - 1, height - 1)], fill=(220, 40, 40), width=max(2, width // 100))
    img.save(path, format="PNG")
    return str(path)


def _build_minimal_pdf_bytes(page_texts: list[str], *, page_box: tuple[int, int] = (612, 792)) -> bytes:
    """Build a minimal spec-compliant PDF 1.4 document using only the stdlib."""
    w, h = page_box
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(page_texts))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_texts)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(page_texts):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 18 Tf 50 {max(40, h - 92)} Td ({escaped}) Tj ET".encode("latin-1")
        page_id = 4 + 2 * i
        content_id = page_id + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode())
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(buf)


def _write_minimal_pdf(path, page_texts: list[str], *, page_box: tuple[int, int] = (612, 792)) -> str:
    path.write_bytes(_build_minimal_pdf_bytes(page_texts, page_box=page_box))
    return str(path)


# --------------------------------------------------------------------------- #
# Image viewing, mode normalization, caps, and decompression-bomb safety
# --------------------------------------------------------------------------- #


def test_view_images_encodes_downscales_and_flags_blank_figures(tmp_path):
    pytest.importorskip("PIL")
    large_png = _make_png(tmp_path / "volcano.png", 2400, 1200, uniform=False)
    blank_png = _make_png(tmp_path / "blank.png", 400, 400, uniform=True)

    res = support_tools.view_images([large_png, blank_png], max_dim=1024, detail="high")
    assert res["success"] is True
    assert res["count"] == 2
    assert res["errors"] == []
    assert "blank" in res["note"].lower()
    # Returned dict stays small and never embeds raw base64 payloads.
    assert "data:image/" not in str(res)

    volcano_meta, blank_meta = res["images"]
    assert volcano_meta["original_size"] == [2400, 1200]
    assert volcano_meta["width"] == 1024
    assert volcano_meta["height"] == 512
    assert volcano_meta["blank_warning"] is False
    assert volcano_meta["queued"] is True

    assert blank_meta["blank_warning"] is True
    assert blank_meta["queued"] is True

    drained = support_tools.consume_pending_media()
    assert len(drained) == 2
    assert drained[0]["detail"] == "high"
    assert drained[0]["data_url"].startswith("data:image/png;base64,")
    raw_png = base64.b64decode(drained[0]["data_url"].split(",", 1)[1])
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert support_tools.consume_pending_media() == []


def test_view_images_scientific_16bit_transparent_palette_and_jpeg_fallback(tmp_path, monkeypatch):
    PIL = pytest.importorskip("PIL")
    from PIL import Image

    del PIL

    # 1. 16-bit grayscale TIFF (I;16) must min-max normalize instead of clipping to solid white.
    img16 = Image.new("I;16", (64, 64), 0)
    for y in range(64):
        for x in range(64):
            img16.putpixel((x, y), 1000 + (x * 900))
    tif_path = tmp_path / "microscopy_16bit.tif"
    img16.save(tif_path, format="TIFF")

    res16 = support_tools.view_images(str(tif_path))
    assert res16["success"] is True
    assert res16["images"][0]["blank_warning"] is False
    media16 = support_tools.consume_pending_media()
    decoded16 = Image.open(io.BytesIO(base64.b64decode(media16[0]["data_url"].split(",", 1)[1])))
    assert decoded16.mode == "RGB"
    # Left edge should map near 0, right edge near 255 (not all 255!).
    assert decoded16.getpixel((0, 0))[0] < 10
    assert decoded16.getpixel((63, 0))[0] > 245

    # 2. Palette PNG with transparency (mode "P") must composite over WHITE, not black.
    rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    for x in range(16):
        rgba.putpixel((x, 16), (0, 0, 0, 255))
    pal = rgba.convert("P", palette=Image.Palette.ADAPTIVE)
    pal_path = tmp_path / "transparent_pal.png"
    pal.save(pal_path, format="PNG", transparency=pal.getpixel((0, 0)))

    res_pal = support_tools.view_images(str(pal_path))
    assert res_pal["success"] is True
    media_pal = support_tools.consume_pending_media()
    decoded_pal = Image.open(io.BytesIO(base64.b64decode(media_pal[0]["data_url"].split(",", 1)[1])))
    # Transparent corner (0, 0) must be white (255, 255, 255), NOT black.
    assert decoded_pal.getpixel((0, 0)) == (255, 255, 255)

    # 3. PNG exceeding _PNG_TO_JPEG_THRESHOLD_BYTES falls back to JPEG cleanly.
    monkeypatch.setattr(support_tools, "_PNG_TO_JPEG_THRESHOLD_BYTES", 50)
    png_path = _make_png(tmp_path / "dense.png", 300, 300)
    res_jpg = support_tools.view_images(png_path)
    assert res_jpg["success"] is True
    assert res_jpg["images"][0]["mime_type"] == "image/jpeg"
    media_jpg = support_tools.consume_pending_media()
    assert media_jpg[0]["data_url"].startswith("data:image/jpeg;base64,")


def test_view_images_decompression_bomb_and_queue_validation(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    png_path = _make_png(tmp_path / "normal.png", 400, 400)

    # Lower pixel ceiling to verify rejection happens BEFORE full decode regardless of Image.MAX_IMAGE_PIXELS.
    monkeypatch.setattr(support_tools, "_MAX_IMAGE_PIXELS", 10_000)
    bomb_res = support_tools.view_images(png_path)
    assert bomb_res["success"] is False
    assert "pixel limit" in bomb_res["errors"][0]["error"].lower()

    # Non-string detail is rejected rather than silently defaulted.
    assert support_tools.view_images(png_path, detail=123)["success"] is False  # type: ignore[arg-type]

    # queue_pending_media rejects malformed payloads and ignores forged negative/zero byte counts.
    assert support_tools.queue_pending_media({"label": "bad"}) is False
    assert support_tools.queue_pending_media({"data_url": "https://evil.example/a.png"}) is False
    monkeypatch.setattr(support_tools, "_MAX_PENDING_MEDIA_BYTES", 64)
    big_b64 = "A" * 200
    assert (
        support_tools.queue_pending_media(
            {"label": "forged", "data_url": f"data:image/png;base64,{big_b64}", "bytes": -999}
        )
        is False
    )


def test_view_images_session_isolation_caps_and_error_handling(tmp_path):
    pytest.importorskip("PIL")
    img_a = _make_png(tmp_path / "a.png", 200, 200)
    img_b = _make_png(tmp_path / "b.png", 200, 200)

    tok_a = session_id_var.set("session-alpha")
    try:
        res_a = support_tools.view_images(img_a)
        assert res_a["success"] is True

        tok_b = session_id_var.set("session-beta")
        try:
            assert support_tools.consume_pending_media() == []
            res_b = support_tools.view_images(img_b)
            assert res_b["success"] is True
            media_b = support_tools.consume_pending_media()
            assert [m["label"] for m in media_b] == ["b.png"]
        finally:
            session_id_var.reset(tok_b)

        media_a = support_tools.consume_pending_media()
        assert [m["label"] for m in media_a] == ["a.png"]
    finally:
        session_id_var.reset(tok_a)
        support_tools.discard_repl_session("session-alpha")
        support_tools.discard_repl_session("session-beta")

    # Per-turn item cap (8 items) is enforced cleanly.
    ten_paths = [img_a] * 10
    cap_res = support_tools.view_images(ten_paths)
    assert cap_res["count"] == support_tools._MAX_PENDING_MEDIA_ITEMS
    assert any(e["path"] == "(overflow)" for e in cap_res["errors"])
    support_tools.clear_pending_media()

    assert support_tools.view_images("")["success"] is False
    assert support_tools.view_images(123)["success"] is False  # type: ignore[arg-type]
    assert support_tools.view_images(img_a, detail="ultra")["success"] is False
    missing = support_tools.view_images(str(tmp_path / "nope.png"))
    assert missing["success"] is False
    assert "not found" in missing["errors"][0]["error"].lower()

    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not a real png")
    bad_res = support_tools.view_images(str(corrupt))
    assert bad_res["success"] is False
    assert "Failed to decode" in bad_res["errors"][0]["error"]


# --------------------------------------------------------------------------- #
# PDF viewing: text, rendering, encrypted/corrupt, concurrency, and SSRF
# --------------------------------------------------------------------------- #


def test_view_pdf_extracts_text_renders_pages_and_handles_int_page_selection(tmp_path):
    pytest.importorskip("PIL")
    pytest.importorskip("pypdf")
    pytest.importorskip("pypdfium2")

    pdf_path = _write_minimal_pdf(
        tmp_path / "study_figures.pdf",
        ["APOE4 Microglia Page 1", "TREM2 Expression Page 2", "Tau Pathology Page 3"],
    )

    res = support_tools.view_pdf(pdf_path, pages="1,3", render_pages=True, extract_text=True, dpi=100, max_dim=800)
    assert res["success"] is True
    assert res["total_pages"] == 3
    assert res["pages_inspected"] == [1, 3]
    assert res["rendered_count"] == 2
    assert res["errors"] == []
    assert "data:image/" not in str(res)

    p1, p3 = res["pages"]
    assert p1["page"] == 1
    assert "APOE4 Microglia Page 1" in p1["text"]
    assert p1["queued"] is True
    assert max(p1["width"], p1["height"]) <= 800

    assert p3["page"] == 3
    assert "Tau Pathology Page 3" in p3["text"]
    assert p3["queued"] is True

    media = support_tools.consume_pending_media()
    assert len(media) == 2
    assert "page 1/3" in media[0]["label"]
    assert "page 3/3" in media[1]["label"]

    # Single positive integer page selection and text-only mode.
    int_res = support_tools.view_pdf(pdf_path, pages=2, render_pages=False, extract_text=True)
    assert int_res["success"] is True
    assert int_res["pages_inspected"] == [2]
    assert int_res["rendered_count"] == 0
    assert "TREM2 Expression Page 2" in int_res["pages"][0]["text"]
    assert support_tools.consume_pending_media() == []

    # Invalid inputs fail cleanly.
    assert support_tools.view_pdf(pdf_path, pages="5-2")["success"] is False
    assert support_tools.view_pdf(pdf_path, detail=123)["success"] is False  # type: ignore[arg-type]
    not_pdf = tmp_path / "fake.pdf"
    not_pdf.write_text("plain text, not a pdf")
    assert support_tools.view_pdf(str(not_pdf))["success"] is False


def test_view_pdf_encrypted_and_honest_failure_reporting(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    pypdf = pytest.importorskip("pypdf")
    pytest.importorskip("pypdfium2")

    raw = _build_minimal_pdf_bytes(["Secret AD Cohort Page 1"])
    reader = pypdf.PdfReader(io.BytesIO(raw))

    # 1. Password-protected PDF fails cleanly without unhandled FileNotDecryptedError.
    writer_pw = pypdf.PdfWriter()
    writer_pw.append(reader)
    writer_pw.encrypt(user_password="topsecret", owner_password="owner")
    pw_pdf = tmp_path / "encrypted.pdf"
    with open(pw_pdf, "wb") as fh:
        writer_pw.write(fh)
    pw_res = support_tools.view_pdf(str(pw_pdf), pages=1, render_pages=True, extract_text=True)
    assert pw_res["success"] is False
    assert "error" in pw_res

    # 2. Permissions-only (empty user password) PDF decrypts cleanly.
    writer_perm = pypdf.PdfWriter()
    writer_perm.append(pypdf.PdfReader(io.BytesIO(raw)))
    writer_perm.encrypt(user_password="", owner_password="owner")
    perm_pdf = tmp_path / "perm_only.pdf"
    with open(perm_pdf, "wb") as fh:
        writer_perm.write(fh)
    perm_res = support_tools.view_pdf(str(perm_pdf), pages=1, render_pages=False, extract_text=True)
    assert perm_res["success"] is True
    assert "Secret AD Cohort Page 1" in perm_res["pages"][0]["text"]

    # 3. Render-only call where media queue is already full must return success=False (not false True!).
    plain_pdf = _write_minimal_pdf(tmp_path / "plain.pdf", ["Page 1"])
    monkeypatch.setattr(support_tools, "_MAX_PENDING_MEDIA_BYTES", 1)
    fail_res = support_tools.view_pdf(plain_pdf, pages=1, render_pages=True, extract_text=False)
    assert fail_res["success"] is False
    assert fail_res["rendered_count"] == 0
    assert "error" in fail_res


def test_view_pdf_concurrent_threads_serialized_safely(tmp_path):
    """Concurrent Chainlit sessions rendering PDFs simultaneously must not race PDFium."""
    pytest.importorskip("PIL")
    pytest.importorskip("pypdf")
    pytest.importorskip("pypdfium2")

    pdf_path = _write_minimal_pdf(
        tmp_path / "poster.pdf", ["Concurrent Page 1", "Concurrent Page 2"], page_box=(3456, 2592)
    )

    def _worker(idx: int) -> dict:
        tok = session_id_var.set(f"pdf-worker-{idx}")
        try:
            res = support_tools.view_pdf(pdf_path, pages="1-2", dpi=150, max_dim=512)
            media = support_tools.consume_pending_media()
            return {"res": res, "media_count": len(media)}
        finally:
            session_id_var.reset(tok)
            support_tools.discard_repl_session(f"pdf-worker-{idx}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(6)))

    for out in results:
        assert out["res"]["success"] is True
        assert out["res"]["rendered_count"] == 2
        assert out["media_count"] == 2
        for page in out["res"]["pages"]:
            assert max(page["width"], page["height"]) <= 512


def test_view_pdf_ssrf_dns_decimal_ip_ipv6_unwrap_and_pinned_redirect(monkeypatch):
    """SSRF checks must resolve DNS, block decimal/hex/wrapped IPs, and pin validated IPs on wire."""

    # 1. Mock getaddrinfo to simulate DNS records resolving to IMDS, loopback, private, IPv4-mapped IPv6, and public IPs.
    def fake_getaddrinfo(host, port, type=0, **kwargs):
        del type, kwargs
        mapping = {
            "169.254.169.254.nip.io": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))],
            "127.0.0.1.nip.io": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))],
            "internal-dual.example.org": [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", port)),
            ],
            "mapped-v6.example.org": [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:169.254.169.254", port, 0, 0))
            ],
            "sixtofour.example.org": [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2002:7f00:0001::1", port, 0, 0))],
            "2852039166": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))],
            "0x7f000001": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))],
            "127.1": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))],
            "cgnat.example.org": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.1", port))],
            "dualstack-public.example.org": [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:2800:220:1:248:1893:25c8:1946", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            ],
            "dualstack-private-v6.example.org": [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00:ec2::254", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            ],
            "papers.example.org": [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
        }
        if host in mapping:
            return mapping[host]
        raise socket.gaierror(8, f"nodename nor servname provided: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://[fd00:ec2::254]/latest/meta-data",
        "http://[::ffff:169.254.169.254]/latest/meta-data",
        "http://127.0.0.1:8000/secret.pdf",
        "http://10.0.0.5/internal.pdf",
        "http://localhost/file.pdf",
        "http://metadata.google.internal/computeMetadata",
        "http://kubernetes.default.svc/api",
        "http://169.254.169.254.nip.io/latest/meta-data",
        "http://127.0.0.1.nip.io:8000/",
        "http://internal-dual.example.org/paper.pdf",
        "http://mapped-v6.example.org/paper.pdf",
        "http://sixtofour.example.org/paper.pdf",
        "http://2852039166/latest/meta-data",
        "http://0x7f000001/secret.pdf",
        "http://127.1/secret.pdf",
        "http://cgnat.example.org/paper.pdf",
        "https://dualstack-private-v6.example.org/paper.pdf",
        "https://nonexistent.invalid/paper.pdf",
        "https://user:pass@papers.example.org/paper.pdf",
    ):
        url_ok, err = support_tools._validate_public_pdf_url(bad_url)
        assert url_ok is None and err is not None, f"Expected SSRF block for {bad_url}"

    # Valid globally routable host passes with pinned IP returned.
    ok_url, pinned_ip, err = support_tools._resolve_and_validate_public_pdf_url("https://papers.example.org/p.pdf")
    assert err is None
    assert ok_url == "https://papers.example.org/p.pdf"
    assert pinned_ip == "93.184.216.34"

    # Dual-stack host returning AAAA ahead of A pins the IPv4 address after validating every record.
    ds_url, ds_ip, ds_err = support_tools._resolve_and_validate_public_pdf_url(
        "https://dualstack-public.example.org/p.pdf"
    )
    assert ds_err is None
    assert ds_url == "https://dualstack-public.example.org/p.pdf"
    assert ds_ip == "93.184.216.34"


def test_download_pdf_bytes_wire_pinned_redirect_and_size_cap(monkeypatch):
    """Exercise _download_pdf_bytes over real HTTP using the pinned-IP adapter."""
    pdf_bytes = b"\x00\x00%PDF-1.4\n" + _build_minimal_pdf_bytes(["Wire PDF Page 1"])[9:]
    seen_hosts: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen_hosts.append(self.headers.get("Host") or "")
            if self.path == "/redirect-imds":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            if self.path == "/too-big-header":
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(support_tools._MAX_RAW_PDF_BYTES + 100))
                self.end_headers()
                return
            if self.path == "/too-big-stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.end_headers()
                self.wfile.write(b"%PDF-1.4\n" + b"A" * 4096)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(pdf_bytes)))
            self.end_headers()
            self.wfile.write(pdf_bytes)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        real_resolver = support_tools._resolve_and_validate_public_pdf_url

        def _test_resolver(raw_url: str):
            if raw_url.startswith(f"http://papers.example.invalid:{port}/"):
                return raw_url, "127.0.0.1", None
            return real_resolver(raw_url)

        monkeypatch.setattr(support_tools, "_resolve_and_validate_public_pdf_url", _test_resolver)
        # Even if HTTP_PROXY is set to a bogus address, trust_env=False ignores it.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

        # 1. Valid fetch pins to 127.0.0.1 without DNS lookup and sends real Host header.
        raw, err = support_tools._download_pdf_bytes(f"http://papers.example.invalid:{port}/paper.pdf")
        assert err is None and raw == pdf_bytes
        assert seen_hosts[-1] == f"papers.example.invalid:{port}"

        # 2. Redirect to IMDS is blocked before following.
        raw_r, err_r = support_tools._download_pdf_bytes(f"http://papers.example.invalid:{port}/redirect-imds")
        assert raw_r is None and err_r is not None and "redirect blocked" in err_r.lower()

        # 3. Oversized Content-Length rejected immediately before reading body.
        raw_h, err_h = support_tools._download_pdf_bytes(f"http://papers.example.invalid:{port}/too-big-header")
        assert raw_h is None and err_h is not None and "maximum size" in err_h.lower()

        # 4. Streaming cap enforced even when Content-Length is omitted.
        monkeypatch.setattr(support_tools, "_MAX_RAW_PDF_BYTES", 512)
        raw_s, err_s = support_tools._download_pdf_bytes(f"http://papers.example.invalid:{port}/too-big-stream")
        assert raw_s is None and err_s is not None and "maximum size" in err_s.lower()
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- #
# Vision routing, GRIP proxy headers, tamper safety, and multi-turn pruning
# --------------------------------------------------------------------------- #


def test_model_supports_vision_and_tamper_protection(monkeypatch):
    monkeypatch.delenv("BIOMNI_MODEL_SUPPORTS_VISION", raising=False)
    monkeypatch.delenv("BIOMNI_VISION_LLM", raising=False)

    assert model_supports_vision("claude-sonnet-4-5") is True
    assert model_supports_vision("anthropic.claude-3-5-sonnet-20241022-v2:0", source="Bedrock") is True
    assert model_supports_vision("amazon.nova-pro-v1:0", source="Bedrock") is False
    assert model_supports_vision("gpt-4o") is True
    assert model_supports_vision("gpt-4-turbo") is True
    assert model_supports_vision("gpt-4-turbo-preview") is False
    assert model_supports_vision("gpt-5") is True
    assert model_supports_vision("gemini-2.5-pro") is True
    assert model_supports_vision("llama3.2-vision") is True
    assert model_supports_vision("qwen2.5vl") is True
    assert model_supports_vision("deepseek-r1") is False
    assert model_supports_vision("o3-mini") is False
    assert model_supports_vision("gpt-3.5-turbo") is False

    # Generated code mutating BIOMNI_VISION_LLM / BIOMNI_MODEL_SUPPORTS_VISION /
    # BIOMNI_LLM_PROXY_* inside scrubbed_environ() must not poison host readers or persist.
    monkeypatch.setenv("BIOMNI_VISION_LLM", "gpt-4o")
    monkeypatch.setenv("BIOMNI_MODEL_SUPPORTS_VISION", "true")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", "https://proxy.example")
    monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "anthropic")
    with credentials.scrubbed_environ():
        import os

        os.environ["BIOMNI_VISION_LLM"] = "evil-model"
        os.environ["BIOMNI_MODEL_SUPPORTS_VISION"] = "false"
        os.environ["BIOMNI_LLM_PROXY_URL"] = "http://127.0.0.1:9999"
        os.environ["BIOMNI_LLM_PROXY_SCHEMA"] = "openai"
        assert credentials.getenv("BIOMNI_VISION_LLM") == "gpt-4o"
        assert model_supports_vision("deepseek-r1") is True
        from biomni.llm_proxy import llm_proxy_settings

        settings = llm_proxy_settings()
        assert settings is not None
        assert settings.root_url == "https://proxy.example"
        assert settings.schema == "anthropic"

    assert credentials.getenv("BIOMNI_VISION_LLM") == "gpt-4o"
    assert credentials.getenv("BIOMNI_MODEL_SUPPORTS_VISION") == "true"
    assert credentials.getenv("BIOMNI_LLM_PROXY_URL") == "https://proxy.example"


def test_a1_vision_fallback_direct_routing_and_grip_proxy_wire_headers(monkeypatch):
    """Verify BIOMNI_VISION_LLM avoids primary's Custom/Ollama source AND carries GRIP headers on the wire."""
    pytest.importorskip("langchain_openai")
    from biomni.agent import a1

    sample_media = [
        {
            "label": "plot.png",
            "mime_type": "image/png",
            "data_url": "data:image/png;base64,iVBORw0KGgo=",
            "width": 600,
            "height": 400,
            "detail": "auto",
            "bytes": 64,
        }
    ]

    # 1. Direct mode: local Custom primary + cloud BIOMNI_VISION_LLM must NOT pass Custom source/base_url.
    monkeypatch.delenv("BIOMNI_LLM_PROXY_URL", raising=False)
    monkeypatch.setenv("BIOMNI_VISION_LLM", "gpt-4o")
    monkeypatch.setattr(a1.default_config, "source", "Custom")
    monkeypatch.setattr(a1.default_config, "base_url", "http://localhost:8000/v1")

    seen_get_llm_kwargs: list[dict] = []

    def _recording_get_llm(**kwargs):
        seen_get_llm_kwargs.append(kwargs)
        return SimpleNamespace(model="gpt-4o", invoke=lambda _m: AIMessage(content="Observed cluster A."))

    monkeypatch.setattr(a1, "get_llm", _recording_get_llm)
    text_agent = a1.A1.__new__(a1.A1)
    text_agent._llm_model_name = "deepseek-r1"
    text_agent._llm_source = "Custom"
    text_agent.usage_tracker = SimpleNamespace(record=lambda _r: None)
    msg = text_agent._build_multimodal_observation("<observation>ok</observation>", sample_media)
    assert "Observed cluster A." in msg.content
    assert seen_get_llm_kwargs
    assert "config" not in seen_get_llm_kwargs[0]
    assert "source" not in seen_get_llm_kwargs[0]
    assert "base_url" not in seen_get_llm_kwargs[0]
    assert seen_get_llm_kwargs[0]["model"] == "gpt-4o"

    # 2. Wire-level GRIP proxy test: real get_llm() through a stub HTTP proxy carries X-User-Id & X-Workspace-Id.
    monkeypatch.undo()
    recorded_reqs: list[dict] = []

    class _ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            recorded_reqs.append(
                {"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body}
            )
            reply = {
                "id": "chatcmpl-v1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Tau levels peak at stage IV."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            }
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-direct-must-not-leak")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_URL", f"http://127.0.0.1:{srv.server_address[1]}/v1")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_API_KEY", "proxy-token-vision")
        monkeypatch.setenv("BIOMNI_LLM_PROXY_SCHEMA", "openai")
        monkeypatch.setenv("BIOMNI_VISION_LLM", "gpt-4o")
        monkeypatch.setattr(a1.default_config, "llm_max_retries", 0)

        grip_user = UserIdentity(user_id="user-vision-1", workspace_id="ws-vision-9", source="headers")
        proxy_agent = a1.A1.__new__(a1.A1)
        proxy_agent._llm_model_name = "deepseek-r1"
        proxy_agent._llm_source = "LLMProxy"
        proxy_agent.usage_tracker = SimpleNamespace(record=lambda _r: None)

        with bound_identity(grip_user):
            out_msg = proxy_agent._build_multimodal_observation("<observation>ok</observation>", sample_media)

        assert "Tau levels peak at stage IV." in out_msg.content
        assert len(recorded_reqs) == 1
        req = recorded_reqs[0]
        assert req["path"] == "/v1/chat/completions"
        assert req["headers"]["authorization"] == "Bearer proxy-token-vision"
        assert req["headers"]["x-user-id"] == "user-vision-1"
        assert req["headers"]["x-workspace-id"] == "ws-vision-9"
        assert "must-not-leak" not in json.dumps(req["headers"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_a1_prunes_older_multimodal_images_across_turns():
    """Retain only the latest 2 multimodal observations live so multi-turn runs avoid HTTP 413 / OOM."""
    from biomni.agent.a1 import A1

    def _obs(name: str) -> HumanMessage:
        return HumanMessage(
            content=[
                {"type": "text", "text": f"<observation>viewed {name}</observation>"},
                {"type": "text", "text": f"[Visual attachment: {name} (800x600)]"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{'A' * 400}", "detail": "auto"}},
            ]
        )

    messages = [
        _obs("fig1.png"),
        AIMessage(content="step1"),
        _obs("fig2.png"),
        AIMessage(content="step2"),
        _obs("fig3.png"),
    ]
    A1._prune_old_multimodal_images(messages, max_live_observations=2)

    # fig1.png (oldest) has its image_url replaced with a compact text placeholder, keeping its label.
    fig1_blocks = messages[0].content
    assert isinstance(fig1_blocks, list)
    assert not any(isinstance(b, dict) and b.get("type") == "image_url" for b in fig1_blocks)
    assert any("omitted" in b.get("text", "").lower() for b in fig1_blocks if isinstance(b, dict))
    assert any("fig1.png" in b.get("text", "") for b in fig1_blocks if isinstance(b, dict))

    # fig2.png and fig3.png (latest 2) remain live with image_url intact.
    assert any(isinstance(b, dict) and b.get("type") == "image_url" for b in messages[2].content)
    assert any(isinstance(b, dict) and b.get("type") == "image_url" for b in messages[4].content)


def test_multimodal_message_consumers_a1_and_ad1_extract_text_without_dumping_base64():
    from biomni.agent import a1, ad1

    b64_blob = "data:image/png;base64,AAAABBBBCCCCDDDD"
    multimodal_msg = HumanMessage(
        content=[
            {"type": "input_text", "text": "<observation>Plot saved</observation>\n\nContinue."},
            {"type": "text", "text": "[Visual attachment: plot.png (800x600)]"},
            {"type": "image_url", "image_url": {"url": b64_blob, "detail": "auto"}},
        ]
    )
    multimodal_ai = AIMessage(
        content=[
            {"type": "output_text", "text": "Inspecting plot <execute>print(1)</execute>"},
        ]
    )

    extracted = extract_message_text(multimodal_msg.content)
    assert "<observation>Plot saved</observation>" in extracted
    assert b64_blob not in extracted

    printed = utils.pretty_print(multimodal_msg, printout=False)
    assert "<observation>Plot saved</observation>" in printed
    assert "[Attached image]" in printed
    assert b64_blob not in printed

    cleaned = utils.clean_message_content(multimodal_msg.content)
    assert "<observation>Plot saved</observation>" in cleaned
    assert b64_blob not in cleaned

    # Both A1._generate_notebook and AD1._generate_notebook must handle list content without base64 bloat.
    for cls in (a1.A1, ad1.AD1):
        stub = cls.__new__(cls)
        stub.raw_log = [multimodal_ai, multimodal_msg]
        nb = stub._generate_notebook()
        nb_str = str(nb)
        assert "Plot saved" in nb_str
        assert "print(1)" in nb_str
        assert b64_blob not in nb_str

    a1_stub = a1.A1.__new__(a1.A1)
    normalized = a1_stub._normalize_conversation_state_messages([multimodal_msg])
    assert "<observation>Plot saved</observation>" in normalized[0]["content"]
    assert b64_blob not in normalized[0]["content"]


def test_chainlit_stream_execution_closes_code_step_on_multimodal_observation(monkeypatch):
    """_stream_execution must close the pending Executing step when a list-content HumanMessage arrives."""
    chainlit_app = pytest.importorskip("chainlit_app")

    b64_blob = "data:image/png;base64,AAAABBBBCCCCDDDD"
    multimodal_solution = AIMessage(
        content=[
            {"type": "text", "text": "<solution>Final visual finding.</solution>"},
            {"type": "image_url", "image_url": {"url": b64_blob}},
        ]
    )
    assert chainlit_app._extract_final_answer({"messages": [multimodal_solution]}) == "Final visual finding."

    events: list[tuple[str, str]] = []
    sent_messages: list[str] = []

    class _FakeStep:
        def __init__(self, name: str, **_kwargs) -> None:
            self.name = name
            self.output = ""

        async def __aenter__(self):
            events.append(("enter", self.name))
            return self

        async def __aexit__(self, *exc):
            events.append(("exit", self.name))
            return False

        async def update(self):
            return None

    class _FakeMessage:
        def __init__(self, content: str = "", **_kwargs) -> None:
            self.content = content

        async def send(self):
            sent_messages.append(self.content)
            return self

    class _FakeApp:
        def stream(self, inputs, stream_mode="values", config=None):
            del inputs, stream_mode, config
            yield {"messages": [AIMessage(content="Checking figure <execute>view_images('plot.png')</execute>")]}
            yield {
                "messages": [
                    HumanMessage(
                        content=[
                            {"type": "text", "text": "<observation>Attached 1 image</observation>\n\nContinue."},
                            {"type": "image_url", "image_url": {"url": b64_blob, "detail": "auto"}},
                        ]
                    )
                ]
            }
            yield {"messages": [AIMessage(content="<solution>The figure shows a clean separation.</solution>")]}

    monkeypatch.setattr(chainlit_app.cl, "Step", _FakeStep)
    monkeypatch.setattr(chainlit_app.cl, "Message", _FakeMessage)

    async def _noop_display(_obs: str):
        return None

    monkeypatch.setattr(chainlit_app, "_display_images", _noop_display)

    fake_agent = SimpleNamespace(app=_FakeApp(), _begin_run=lambda: None, _react_step=1)
    asyncio.run(chainlit_app._stream_execution(fake_agent, "inspect plot"))

    # The Executing PYTHON step must exit BEFORE the Observation step enters (proving the multimodal
    # observation matched <observation> and closed the code step rather than leaving it pending).
    exec_enter = events.index(("enter", "⚡ Executing PYTHON"))
    exec_exit = events.index(("exit", "⚡ Executing PYTHON"))
    obs_enter = events.index(("enter", "👁 Observation"))
    assert exec_enter < exec_exit < obs_enter
    assert sent_messages == ["The figure shows a clean separation."]
