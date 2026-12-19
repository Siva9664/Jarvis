import sqlite3

import pytest

from security.identity import DeviceIdentity, PublicIdentity, device_id_for
from security.pairing import MAX_ATTEMPTS, PairingError, PairingManager
from security.pin import HashedPinVerifier, check_pin_hash, hash_pin
from security.scopes import Scope, scope_for_operation
from security.tls import TLSIdentityError, certificate_pem, signing_key_of
from security.trust import TrustStore


@pytest.fixture
def a():
    return DeviceIdentity.generate("phone")


@pytest.fixture
def b():
    return DeviceIdentity.generate("laptop")


def test_identity_persists_with_private_permissions(tmp_path):
    ident = DeviceIdentity.load_or_create(tmp_path / "keys", "pc")
    again = DeviceIdentity.load_or_create(tmp_path / "keys", "pc")
    assert ident.device_id == again.device_id == device_id_for(ident.signing_key)
    assert (tmp_path / "keys" / "identity.key").stat().st_mode & 0o777 == 0o600


def test_public_identity_rejects_mismatched_device_id(a, b):
    forged = dict(a.public.to_dict(), device_id=b.device_id)
    with pytest.raises(ValueError):
        PublicIdentity.from_dict(forged)


def test_trust_store_scopes_and_final_revocation(tmp_path, b):
    store = TrustStore(tmp_path / "trust.db")
    peer = store.add(b.public, {Scope.CHAT})
    assert peer.has_scope(Scope.CHAT) and not peer.has_scope(Scope.SHELL)
    assert store.revoke(b.device_id)
    assert store.get(b.device_id) is None
    with pytest.raises(PermissionError):
        store.add(b.public, {Scope.CHAT})


def managers(tmp_path, a, b):
    return PairingManager(a, TrustStore(tmp_path / "a.db")), PairingManager(b, TrustStore(tmp_path / "b.db"))


def pair(issuer, joiner, code, issuer_certificate=None):
    """What the two devices do over the network; `issuer_certificate` is the one seen on the connection."""
    seen = issuer_certificate or issuer.certificate
    pake, start = joiner.start(code, signing_key_of(seen))
    session, reply = issuer.respond(start)
    joined, confirm = joiner.confirm(pake, start, reply, seen)
    _, proof = issuer.accept(session, confirm)
    return joiner.complete(joined, proof)


def test_pairing_trusts_both_ways_once(tmp_path, a, b):
    issuer, joiner = managers(tmp_path, a, b)
    offer = issuer.create_offer({Scope.CHAT, Scope.STATUS})
    assert pair(issuer, joiner, offer.code.lower()).device_id == a.device_id
    peer = issuer.trust.get(b.device_id)
    assert peer.scopes == {Scope.CHAT, Scope.STATUS} and peer.certificate == joiner.certificate
    assert joiner.trust.get(a.device_id).certificate == issuer.certificate
    with pytest.raises(PairingError):
        pair(issuer, joiner, offer.code)


def test_pairing_rejects_expired_codes_and_guessing(tmp_path, a, b):
    issuer, joiner = managers(tmp_path, a, b)
    expired = issuer.create_offer(ttl=-1)
    with pytest.raises(PairingError, match="no valid"):
        pair(issuer, joiner, expired.code)
    offer = issuer.create_offer()
    for _ in range(MAX_ATTEMPTS):
        with pytest.raises(PairingError, match="wrong"):
            pair(issuer, joiner, "WRONGCDE")
    with pytest.raises(PairingError):  # offer burned even with the right code
        pair(issuer, joiner, offer.code)
    assert issuer.trust.list() == joiner.trust.list() == []


def test_pairing_detects_someone_in_the_middle(tmp_path, a, b):
    """The attacker relays everything but shows the joiner its own certificate."""
    issuer, joiner = managers(tmp_path, a, b)
    mitm = PairingManager(DeviceIdentity.generate("mitm"), TrustStore(tmp_path / "m.db"))
    offer = issuer.create_offer()
    with pytest.raises(PairingError):
        pair(issuer, joiner, offer.code, issuer_certificate=mitm.certificate)
    assert issuer.trust.list() == joiner.trust.list() == []


def test_pairing_attacker_cannot_answer_for_the_issuer_without_the_code(tmp_path, a, b):
    _, joiner = managers(tmp_path, a, b)
    mitm = PairingManager(DeviceIdentity.generate("mitm"), TrustStore(tmp_path / "m.db"))
    mitm.create_offer()  # its own code, not the one the owner typed
    pake, start = joiner.start("THEREALC", signing_key_of(mitm.certificate))
    session, reply = mitm.respond(start)
    joined, _ = joiner.confirm(pake, start, reply, mitm.certificate)
    with pytest.raises(PairingError, match="could not prove"):
        joiner.complete(joined, {"mac": session.mac("issuer")})
    assert joiner.trust.list() == []


def test_pair_request_must_come_from_the_owner_of_the_certificate(tmp_path, a, b):
    issuer, joiner = managers(tmp_path, a, b)
    offer = issuer.create_offer()
    pake, start = joiner.start(offer.code, signing_key_of(issuer.certificate))
    with pytest.raises(PairingError, match="different device"):
        issuer.respond({**start, "identity": DeviceIdentity.generate("x").public.to_dict()})
    session, reply = issuer.respond(start)
    _, confirm = joiner.confirm(pake, start, reply, issuer.certificate)
    with pytest.raises(PairingError, match="not signed"):
        issuer.accept(session, {**confirm, "signature": a.sign(b"x")})


def test_certificate_is_stable_and_names_the_device(a, b):
    assert certificate_pem(a) == certificate_pem(a) != certificate_pem(b)
    assert signing_key_of(certificate_pem(a)) == a.signing_key
    with pytest.raises(TLSIdentityError):
        signing_key_of("not a certificate")


def test_old_trust_store_is_upgraded_in_place(tmp_path, b):
    store = TrustStore(tmp_path / "t.db")
    store.add(b.public, {Scope.CHAT})
    with sqlite3.connect(tmp_path / "t.db") as conn:
        conn.execute("ALTER TABLE trusted_peers DROP COLUMN certificate")
    assert TrustStore(tmp_path / "t.db").get(b.device_id).certificate is None


def test_pin_hash_and_lockout():
    h = hash_pin("4826")
    assert check_pin_hash("4826", h) and not check_pin_hash("0000", h)
    now = [0.0]
    v = HashedPinVerifier(h, clock=lambda: now[0])
    for _ in range(5):
        assert not v.verify("owner", "0000")
    assert v.locked_for("owner") > 0
    assert not v.verify("owner", "4826")  # locked even with the right PIN
    now[0] += 61
    assert v.verify("owner", "4826")


def test_pin_verifier_without_hash_fails_closed():
    assert not HashedPinVerifier(None).verify("owner", "1234")


def test_unknown_operation_requires_admin_scope():
    assert scope_for_operation("shell_command") == Scope.SHELL
    assert scope_for_operation("something_new") == Scope.ADMIN
