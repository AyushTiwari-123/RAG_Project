"""Small, bounded fetcher for public HTML pages entered by an app user."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup


MAX_HTML_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 5
TIMEOUT = (5, 20)


def _validate_public_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("Use a public website URL that starts with http:// or https://.")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Enter a valid website URL without embedded login credentials.")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("The URL contains an invalid port number.") from error
    if port not in {None, 80, 443}:
        raise ValueError("Only standard public website ports (80 and 443) are supported.")

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost") or hostname.endswith(".local"):
        raise ValueError("Local and private network addresses cannot be loaded.")
    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(hostname, port or (443 if parsed.scheme == "https" else 80))
            }
        except OSError as error:
            raise ValueError("That website address could not be resolved.") from error
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Local and private network addresses cannot be loaded.")

    # Drop fragments since they are not sent to the server.
    return urlunsplit((parsed.scheme.lower(), parsed.netloc, parsed.path or "/", parsed.query, ""))


def load_public_webpage(url: str) -> dict[str, str]:
    """Fetch and extract one public HTML page, with bounded size and redirects."""
    current_url = _validate_public_url(url)
    headers = {
        "User-Agent": "PapertrailDocumentReader/1.0 (+public webpage text extraction)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
    }

    for redirect_count in range(MAX_REDIRECTS + 1):
        current_url = _validate_public_url(current_url)
        try:
            response = requests.get(
                current_url,
                headers=headers,
                timeout=TIMEOUT,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            raise ValueError(f"Could not reach that page: {error}") from error

        try:
            if response.is_redirect or response.is_permanent_redirect:
                if redirect_count == MAX_REDIRECTS:
                    raise ValueError("This page redirected too many times.")
                location = response.headers.get("Location")
                if not location:
                    raise ValueError("The page returned an invalid redirect.")
                current_url = urljoin(current_url, location)
                continue

            if response.status_code >= 400:
                raise ValueError(f"The website returned HTTP {response.status_code}.")
            content_type = response.headers.get("Content-Type", "").lower()
            if not any(kind in content_type for kind in ("text/html", "application/xhtml+xml", "text/plain")):
                raise ValueError("That link does not point to a readable HTML or text page.")
            declared_size = response.headers.get("Content-Length")
            if declared_size and int(declared_size) > MAX_HTML_BYTES:
                raise ValueError("That webpage is larger than the 5 MB text-extraction limit.")
            body = bytearray()
            for block in response.iter_content(chunk_size=64 * 1024):
                body.extend(block)
                if len(body) > MAX_HTML_BYTES:
                    raise ValueError("That webpage is larger than the 5 MB text-extraction limit.")
            page_html = response.encoding and bytes(body).decode(response.encoding, errors="replace")
            if page_html is None:
                page_html = bytes(body).decode("utf-8", errors="replace")
        finally:
            response.close()

        soup = BeautifulSoup(page_html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else "Webpage"
        for element in soup.select(
            "script, style, nav, footer, header, aside, form, noscript, svg, button, template"
        ):
            element.decompose()
        main = soup.select_one("main") or soup.select_one("article") or soup.body or soup
        text = "\n".join(
            line.strip()
            for line in main.get_text("\n", strip=True).splitlines()
            if line.strip()
        )
        if len(text) < 80:
            raise ValueError(
                "Very little readable text was found. This page may require sign-in or JavaScript to load its content."
            )
        return {"url": current_url, "title": title[:300], "text": text[:500_000]}

    raise ValueError("Could not load that webpage.")
