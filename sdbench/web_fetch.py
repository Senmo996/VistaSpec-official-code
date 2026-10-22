"""Child-only standard library HTTP/body processing; Pillow is loaded on demand."""
from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zlib

from .web_tools import _private_file, validate_url


class FetchError(Exception):
    """A safe, controlled diagnostic that cannot contain proxy credentials."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def validate_public_dns(url):
    parsed = urllib.parse.urlsplit(validate_url(url))
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or
                                   (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global
                            for item in addresses):
        raise FetchError("URL resolves to a nonpublic address")


class Page(HTMLParser):
    def __init__(self, final_url, limit):
        super().__init__(convert_charrefs=True)
        self.final_url, self.limit = final_url, limit
        self.parts, self.links, self.images = [], [], []
        self.characters, self.hidden = 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        if self.hidden:
            return
        attrs = dict(attrs)
        if tag in {"a", "img"}:
            target = attrs.get("href" if tag == "a" else "src")
            if target:
                try:
                    absolute = validate_url(urllib.parse.urljoin(self.final_url, target))
                except ValueError:
                    return
                collection = self.links if tag == "a" else self.images
                # Bound structured link output as well as body text.
                if absolute not in collection and sum(map(len, collection)) \
                        + len(absolute) <= self.limit // 2:
                    collection.append(absolute)
        if tag in {"p", "div", "br", "h1", "h2", "li", "tr"}:
            self.handle_data("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden and self.characters < self.limit:
            fragment = data[:self.limit - self.characters]
            self.parts.append(fragment)
            self.characters += len(fragment)


def fetch(config, journal, body):
    url = config["url"]
    redirects = []
    # Default ProxyHandler honors http_proxy/https_proxy/no_proxy from env.
    opener = urllib.request.build_opener(NoRedirect())
    while True:
        parsed = urllib.parse.urlsplit(validate_url(url))
        proxy_dns = (parsed.hostname in config["proxy_dns_hosts"]
                     and bool(urllib.request.getproxies().get(parsed.scheme))
                     and not urllib.request.proxy_bypass(parsed.netloc))
        policy = ("configured_proxy_exact_host_allowlist" if proxy_dns else "strict_public_dns")
        journal.write(json.dumps({"dns_policy": policy, "dns_url": url,
                                  "proxy_dns_hosts": config["proxy_dns_hosts"]}) + "\n")
        journal.flush()
        if not proxy_dns:
            validate_public_dns(url)
        request = urllib.request.Request(url, headers={
            "User-Agent": "sdbench-web-observation/1.0", "Accept-Encoding": "identity"})
        try:
            response = opener.open(request, timeout=config["timeout_seconds"])
        except urllib.error.HTTPError as error:
            response = error  # Keep the actual bounded HTTP error response body.
        try:
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            event = {"final_url": url, "http_status": status,
                     "content_type": content_type, "redirects": list(redirects),
                     "content_encoding": ", ".join(response.headers.get_all("Content-Encoding", []))}
            journal.write(json.dumps(event) + "\n")
            journal.flush()
            if status in {301, 302, 303, 307, 308}:
                location = response.headers.get("Location")
                if not location:
                    raise FetchError("redirect has no Location")
                target = urllib.parse.urljoin(url, location)
                redirects.append({"url": url, "status": status, "location": target})
                journal.write(json.dumps({"redirects": list(redirects)}) + "\n")
                journal.flush()
                if len(redirects) > config["max_redirects"]:
                    raise FetchError("redirect budget exhausted")
                url = validate_url(target)
                # Redirect bodies are deliberately not read; zero charged bytes.
                continue
            remaining = config["max_bytes"]
            read = getattr(response, "read1", response.read)
            while remaining:
                chunk = read(min(65536, remaining))
                if not chunk:
                    break
                body.write(chunk)
                body.flush()
                remaining -= len(chunk)
            else:
                # No extra probing byte beyond the strict download cap.
                raise FetchError("response reached byte budget; body may be partial")
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) != config["max_bytes"] - remaining:
                raise FetchError("response body differs from Content-Length")
            if not 200 <= status < 300:
                raise FetchError(f"HTTP status {status}")
            return event
        finally:
            response.close()


def page_content(source, text, links, images, limit):
    """Reserve space for discoverable URLs even when page text fills its cap."""
    prefix = f"Source: {source}\n"
    headings = "\nText:\n", "\nLinks:\n", "\nImages:\n"
    available = max(0, limit - len(prefix) - sum(map(len, headings)))
    image_budget = available // 4
    link_budget = available // 4
    text_budget = available - image_budget - link_budget
    def lines(values, budget):
        chosen = []
        for value in values:
            if len(value) + 1 <= budget:
                chosen.append(value + "\n")
                budget -= len(value) + 1
        return "".join(chosen)
    return (prefix + headings[0] + text[:text_budget]
            + headings[1] + lines(links, link_budget)
            + headings[2] + lines(images, image_budget))[:limit]


def decode_payload(config, headers):
    """Decode one bounded HTTP content-coding while retaining raw wire evidence."""
    path = Path(config["body_path"])
    encoding = headers["content_encoding"].strip().lower()
    if encoding in ("", "identity"):
        return path
    if encoding not in {"gzip", "deflate"}:
        raise FetchError("unsupported Content-Encoding")
    decoder = zlib.decompressobj(31 if encoding == "gzip" else 15)
    decoded_path = Path(config["decoded_path"])
    limit = config["max_decoded_bytes"]
    with _private_file(decoded_path) as output:
        decoded = decoder.decompress(path.read_bytes(), limit + 1)
        output.write(decoded[:limit])
        if len(decoded) > limit or decoder.unconsumed_tail:
            raise FetchError("decoded body exceeds byte budget")
        if not decoder.eof or decoder.unused_data:
            raise FetchError("compressed body is truncated or has trailing data")
    return decoded_path


def pdf_command(config, arguments, limit):
    """Bound Poppler stdout; descendants share the web child's kill group."""
    process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        # read is bounded even for a hostile text stream. The enclosing parent
        # enforces the hard deadline while this read is blocked.
        output = process.stdout.read(limit + 1)
        if len(output) > limit:
            raise FetchError("PDF processing output exceeds byte budget")
        remaining = config["deadline_monotonic"] - time.monotonic()
        if remaining <= 0:
            raise FetchError("PDF processing exceeded deadline")
        if process.wait(timeout=remaining):
            raise FetchError("PDF processing failed")
        return output
    except subprocess.TimeoutExpired:
        raise FetchError("PDF processing exceeded deadline") from None
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()


def pdf_observation(config, headers, path):
    """Extract a bounded text excerpt or render exactly one uncropped page."""
    with path.open("rb") as source:
        if source.read(5) != b"%PDF-":
            raise FetchError("PDF content does not have PDF magic")
    info = pdf_command(config, ["/usr/bin/pdfinfo", str(path)], 65536)
    match = re.search(rb"^Pages:\s+(\d+)\s*$", info, re.MULTILINE)
    if not match or not 1 <= int(match[1]) <= 1000:
        raise FetchError("PDF page count must be in [1, 1000]")
    count = int(match[1])
    if config["action"] == "view_pdf_page":
        page = config["page"]
        if type(page) is not int or not 1 <= page <= count:
            raise FetchError("requested PDF page is out of range")
        # No prefix makes pdftoppm write PNG to stdout. Exclusive creation here
        # protects prior artifacts and gives the render the same private mode.
        with _private_file(config["rendered_path"]) as output:
            png = pdf_command(config, ["/usr/bin/pdftoppm", "-f", str(page), "-l", str(page),
                              "-singlefile", "-scale-to", "1400", "-png", str(path)],
                              10 * 1024 * 1024)
            output.write(png)
        from PIL import Image
        with Image.open(config["rendered_path"]) as image:
            if image.format != "PNG" or image.width * image.height > 1960000:
                raise FetchError("PDF render exceeds image bounds")
            image.verify()
        return {"page": page, "page_count": count, "render_scale_to": 1400,
                "content": [{"type": "text", "text":
                    f"PDF page {page} of {count} from {headers['final_url']}; "
                    "full page scaled to at most 1400 pixels per dimension."},
                    {"type": "image", "path": config["rendered_path"]}],
                "links": [], "images": []}
    last = min(count, 20)
    text = pdf_command(config, ["/usr/bin/pdftotext", "-f", "1", "-l", str(last),
                       "-layout", "-enc", "UTF-8", str(path), "-"], 256 * 1024)
    prefix = (f"Source: {headers['final_url']}\nPDF pages: {count}. "
              f"Text excerpt from first {last} pages, at most 2000 characters per page.\n"
              "For a visual observation use view_pdf_page with this URL and a 1-based page.\n")
    pages = text.decode("utf-8", errors="replace").split("\f")[:last]
    excerpt = "".join(f"\nPage {index}:\n{value[:2000]}\n"
                      for index, value in enumerate(pages, 1))
    return {"page_count": count, "text_pages": last,
            "content": (prefix + excerpt)[:config["max_text_chars"]],
            "links": [], "images": []}


def observe(config, headers):
    path = decode_payload(config, headers)
    mime = (headers["content_type"] or "").split(";", 1)[0].strip().lower()
    if config["action"] == "view_pdf_page":
        if mime != "application/pdf":
            raise FetchError("view_pdf_page requires PDF content type")
        return pdf_observation(config, headers, path)
    if config["action"] == "visit_page" and mime == "application/pdf":
        return pdf_observation(config, headers, path)
    if config["action"] == "view_image":
        if not mime.startswith("image/"):
            raise FetchError("view_image requires image content type")
        from PIL import Image
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
        return {"content": [
            {"type": "text", "text": f"Original image from {headers['final_url']}"},
            {"type": "image", "path": str(path)}], "links": [], "images": []}
    if mime not in {"text/html", "application/xhtml+xml", "text/plain"}:
        raise FetchError("visit_page requires HTML or plain text content type")
    # Header parsing stays in the child so pathological encodings share deadline.
    from email.message import Message
    content_header = Message()
    content_header["Content-Type"] = headers["content_type"]
    charset = content_header.get_content_charset() or "utf-8"
    try:
        text = path.read_bytes().decode(charset, errors="replace")
    except LookupError:
        text = path.read_bytes().decode("utf-8", errors="replace")
    if mime == "text/plain":
        links, images = [], []
    else:
        page = Page(headers["final_url"], config["max_text_chars"])
        page.feed(text)
        page.close()
        text, links, images = "".join(page.parts).strip(), page.links, page.images
    return {"content": page_content(headers["final_url"], text, links, images,
                                    config["max_text_chars"]),
            "links": links, "images": images}


def main(config):
    result = {"exit_code": 0}
    try:
        with open(config["progress_path"], "a", encoding="utf-8") as journal, \
                open(config["body_path"], "ab", buffering=0) as body:
            headers = fetch(config, journal, body)
        result.update(observe(config, headers))
    except Exception as error:
        # Only our fixed diagnostics are safe to serialize. OS/urllib messages
        # can include credentials from an inherited proxy URL.
        result.update(exit_code=1, error_type=type(error).__name__,
                      error=str(error) if isinstance(error, FetchError)
                      else "web fetch or body validation failed")
    print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
