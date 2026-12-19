"""Mutual TLS 1.3 between paired devices, using each device's own Ed25519 key.

Every device has one self-signed certificate made from its identity key. Pairing exchanges the certificates;
afterwards each side accepts exactly the certificates in its trust store. There is no certificate authority.

* A client dialing a device accepts only that device's certificate.
* The listener asks for a client certificate. An unknown one fails the handshake. No certificate at all is allowed
  only to start pairing (`mesh.node` checks this); nothing else is reachable that way.

All cryptography is OpenSSL's TLS and the `cryptography` package.
"""

from __future__ import annotations

import datetime
import os
import ssl
import tempfile
from pathlib import Path
from typing import Iterable, Optional

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.x509.oid import NameOID

from security.identity import DeviceIdentity, b64e, device_id_for

# Fixed, very wide validity: a machine whose clock was reset by a power cut must still be reachable.
# Access ends by revoking the device, not by a date.
_FROM = datetime.datetime(2020, 1, 1)
_UNTIL = datetime.datetime(9999, 12, 31, 23, 59, 59)


class TLSIdentityError(ValueError):
    """A certificate that cannot belong to a JARVIS device."""


def certificate_pem(identity: DeviceIdentity) -> str:
    """This device's certificate. Always the same for the same key."""
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, identity.device_id)])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(identity.signing_public)
            .serial_number(1).not_valid_before(_FROM).not_valid_after(_UNTIL)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(identity.signing_private, None))
    return cert.public_bytes(serialization.Encoding.PEM).decode()


def signing_key_of(certificate: "str | bytes") -> str:
    """The Ed25519 public key (base64url) in a PEM or DER certificate."""
    try:
        cert = x509.load_pem_x509_certificate(certificate.encode()) if isinstance(certificate, str) \
            else x509.load_der_x509_certificate(certificate)
        key = cert.public_key()
    except ValueError as exc:
        raise TLSIdentityError(f"unreadable certificate: {exc}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise TLSIdentityError("not a device certificate (wrong key type)")
    return b64e(key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw))


def peer_certificate(ws) -> Optional[bytes]:
    """DER certificate the other side of a WebSocket proved to own, or None."""
    obj = ws.transport.get_extra_info("ssl_object")
    return obj.getpeercert(binary_form=True) if obj is not None else None


def device_of(certificate: bytes) -> str:
    return device_id_for(signing_key_of(certificate))


def _load_own(ctx: ssl.SSLContext, identity: DeviceIdentity) -> None:
    # OpenSSL reads the key from a file. The file is encrypted with a random password and removed at once.
    password = os.urandom(32).hex().encode()
    key = identity.signing_private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                 serialization.BestAvailableEncryption(password))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "identity"
        path.write_bytes(key + certificate_pem(identity).encode())
        ctx.load_cert_chain(path, password=password)


def server_context(identity: DeviceIdentity, trusted: Iterable[str]) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.num_tickets = 0  # no session resumption: every connection proves its certificate again
    ctx.verify_mode = ssl.CERT_OPTIONAL  # sent certificates must be trusted; none = may only pair
    _load_own(ctx, identity)
    for pem in trusted:
        ctx.load_verify_locations(cadata=pem)
    return ctx


def client_context(identity: DeviceIdentity, peer_pem: str) -> ssl.SSLContext:
    """For dialing one paired device: it must present exactly this certificate."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False  # devices are identified by key, not by name or address
    ctx.load_verify_locations(cadata=peer_pem)
    _load_own(ctx, identity)
    return ctx


def pairing_context() -> ssl.SSLContext:
    """For the first contact with a device that is not trusted yet. Encrypted, but the other side is unknown until
    the pairing code proves its certificate (`security.pairing`). Never used for anything else."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx
