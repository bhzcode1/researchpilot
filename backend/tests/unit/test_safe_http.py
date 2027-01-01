import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.ingest import loaders, safe_http
from app.ingest.safe_http import BlockedAddress, is_public


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1", "0.0.0.0", "10.0.0.5", "172.16.0.1", "192.168.1.1", "100.64.0.2",
        "169.254.169.254", "224.0.0.1", "::1", "::", "fe80::1%eth0", "fd12::1",
        "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::",
    ],
)  # fmt: skip
def test_private_addresses_are_not_public(ip):
    assert not is_public(ip)


@pytest.mark.parametrize("ip", ["8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_internet_addresses_are_public(ip):
    assert is_public(ip)


@pytest.fixture
def server():
    """A local site: /secret answers, /big is endless, /redirect goes to another local address."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.2:{self.server.server_port}/secret")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"x" * 5000 if self.path == "/big" else b"<p>internal page</p>")

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("0.0.0.0", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port, hits
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "2130706433", "127.1"])
def test_local_urls_are_blocked_before_any_request(server, host):
    port, hits = server
    with pytest.raises(BlockedAddress):
        loaders.load(f"http://{host}:{port}/secret")
    assert hits == []


def test_https_is_checked_too(server):
    with pytest.raises(BlockedAddress):
        loaders.load(f"https://127.0.0.1:{server[0]}/secret")


def test_a_domain_that_resolves_to_a_private_address_is_blocked(monkeypatch):
    def resolve(host, port, **_):
        return [(0, 0, 0, "", ("8.8.8.8", port)), (0, 0, 0, "", ("10.0.0.5", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    with pytest.raises(BlockedAddress):
        loaders.load("http://rebind.example/")


def test_a_public_page_cannot_redirect_to_a_private_one(server, monkeypatch):
    port, hits = server
    monkeypatch.setattr(safe_http, "is_public", lambda ip: ip == "127.0.0.1")  # our "public" site
    assert loaders.load(f"http://127.0.0.1:{port}/page")[0].page_content == "internal page"
    with pytest.raises(BlockedAddress):
        loaders.load(f"http://127.0.0.1:{port}/redirect")
    assert hits == ["/page", "/redirect"]  # /secret was never requested


def test_proxy_settings_cannot_bypass_the_check(server, monkeypatch):
    port, hits = server
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{port}")
    with pytest.raises(BlockedAddress):
        loaders.load("http://127.0.0.1:1/")
    assert hits == []


def test_downloads_are_capped(server, monkeypatch):
    monkeypatch.setattr(safe_http, "is_public", lambda ip: True)
    monkeypatch.setattr(loaders, "MAX_DOWNLOAD_BYTES", 1000)
    with pytest.raises(ValueError, match="larger than"):
        loaders.load(f"http://127.0.0.1:{server[0]}/big")
