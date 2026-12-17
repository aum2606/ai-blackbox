"""Access control at the deployment boundary (ADR-014): loopback by default, else a token.

There are no accounts: whoever holds the token has full access.
"""

import hmac
import ipaddress


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_remote_address(host: str | None) -> bool:
    """True for a peer that is provably another machine (a non-loopback IP address)."""
    if host is None:  # unix socket
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:  # not an IP: servers report IPs, so this is an in-process test client
        return False


def token_matches(authorization: str | None, token: str) -> bool:
    expected = f"Bearer {token}".encode()
    return hmac.compare_digest((authorization or "").encode(), expected)


def check_startup(bind_host: str, token: str | None) -> None:
    if token is None and not is_loopback(bind_host):
        raise RuntimeError(
            f"refusing to serve on {bind_host!r} without BLACKBOX_API_TOKEN: the API has no other"
            " access control"
        )
