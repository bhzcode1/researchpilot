"""HTTP for URLs users paste: connects to public internet addresses only.

Without this, "add a URL" could read the server's own network (localhost, cloud metadata, private
services) and the user could then ask the chatbot what it said. The check runs on the resolved IP
of every connection, and we connect to that same IP, so redirects and DNS tricks can't get around
it.
"""

import ipaddress
import socket

import requests
from requests.adapters import HTTPAdapter
from urllib3 import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.exceptions import NameResolutionError, NewConnectionError
from urllib3.util.connection import create_connection

NAT64 = ipaddress.ip_network("64:ff9b::/96")


class BlockedAddress(ValueError):
    """The URL points at an address that isn't on the public internet."""


def is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.partition("%")[0])
    if addr.version == 6:  # an IPv4 address wrapped in IPv6 is judged as the IPv4 one
        inner = addr.ipv4_mapped or addr.sixtofour
        if addr in NAT64:
            inner = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
        if inner:
            return is_public(str(inner))
    return addr.is_global and not addr.is_multicast


class _PublicOnly:
    def _new_conn(self) -> socket.socket:
        try:
            infos = socket.getaddrinfo(self._dns_host, self.port, type=socket.SOCK_STREAM)
        except (socket.gaierror, UnicodeError) as e:
            raise NameResolutionError(self.host, self, e) from e
        ips = list(dict.fromkeys(info[4][0] for info in infos))
        if not ips or not all(is_public(ip) for ip in ips):
            raise BlockedAddress("This URL is not on the public internet")
        error = None
        for ip in ips:
            try:
                return create_connection(
                    (ip, self.port),
                    self.timeout,
                    source_address=self.source_address,
                    socket_options=self.socket_options,
                )
            except OSError as e:
                error = e
        raise NewConnectionError(self, f"Could not connect: {error}") from error


class _HTTPConnection(_PublicOnly, HTTPConnection):
    pass


class _HTTPSConnection(_PublicOnly, HTTPSConnection):
    pass


class _HTTPPool(HTTPConnectionPool):
    ConnectionCls = _HTTPConnection


class _HTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _HTTPSConnection


class _Adapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _HTTPPool, "https": _HTTPSPool}


def public_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # a proxy would make the connection for us, past the check
    s.mount("http://", _Adapter())
    s.mount("https://", _Adapter())
    return s
