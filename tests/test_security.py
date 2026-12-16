import time

import pytest

from security.envelope import EnvelopeError, ReplayGuard, open_envelope, seal
from security.identity import DeviceIdentity, PublicIdentity, device_id_for
from security.pairing import MAX_ATTEMPTS, PairingError, PairingManager, make_proof
from security.pin import HashedPinVerifier, check_pin_hash, hash_pin
from security.scopes import Scope, scope_for_operation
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


def test_encrypted_envelope_roundtrip(a, b):
    env = seal(a, "chat.request", {"text": "வணக்கம்"}, recipient=b.public)
    assert "body" not in env and "வணக்கம்" not in str(env)
    assert open_envelope(env, a.public, b, ReplayGuard()) == {"text": "வணக்கம்"}


def test_envelope_tamper_replay_and_misaddress_are_rejected(a, b):
    guard = ReplayGuard()
    env = seal(a, "t", {"x": 1}, recipient=b.public, encrypt=False)
    tampered = dict(env, body={"x": 2})
    with pytest.raises(EnvelopeError, match="signature"):
        open_envelope(tampered, a.public, b, guard)
    open_envelope(env, a.public, b, guard)
    with pytest.raises(EnvelopeError, match="replayed"):
        open_envelope(env, a.public, b, guard)
    c = DeviceIdentity.generate("other")
    with pytest.raises(EnvelopeError, match="another device"):
        open_envelope(seal(a, "t", {}, recipient=b.public), a.public, c, ReplayGuard())


def test_envelope_rejects_wrong_sender_key_and_stale_messages(a, b):
    env = seal(a, "t", {"x": 1}, recipient=b.public)
    with pytest.raises(EnvelopeError):
        open_envelope(env, b.public, b, ReplayGuard())
    with pytest.raises(EnvelopeError, match="stale"):
        open_envelope(env, a.public, b, ReplayGuard(), now=time.time() + 3600)


def test_trust_store_scopes_and_final_revocation(tmp_path, b):
    store = TrustStore(tmp_path / "trust.db")
    peer = store.add(b.public, {Scope.CHAT})
    assert peer.has_scope(Scope.CHAT) and not peer.has_scope(Scope.SHELL)
    assert store.revoke(b.device_id)
    assert store.get(b.device_id) is None
    with pytest.raises(PermissionError):
        store.add(b.public, {Scope.CHAT})


def test_pairing_happy_path_and_single_use(tmp_path, a, b):
    mgr = PairingManager(a, TrustStore(tmp_path / "a.db"))
    offer = mgr.create_offer({Scope.CHAT, Scope.STATUS})
    proof = make_proof(offer.code, b.public, a.device_id)
    peer = mgr.accept(b.public.to_dict(), proof)
    assert peer.device_id == b.device_id and peer.scopes == {Scope.CHAT, Scope.STATUS}
    with pytest.raises(PairingError):
        mgr.accept(b.public.to_dict(), proof)


def test_pairing_rejects_expired_and_brute_force(tmp_path, a, b):
    mgr = PairingManager(a, TrustStore(tmp_path / "a.db"))
    expired = mgr.create_offer(ttl=-1)
    with pytest.raises(PairingError):
        mgr.accept(b.public.to_dict(), make_proof(expired.code, b.public, a.device_id))

    offer = mgr.create_offer()
    for _ in range(MAX_ATTEMPTS):
        with pytest.raises(PairingError):
            mgr.accept(b.public.to_dict(), "0" * 64)
    with pytest.raises(PairingError):  # offer burned even with the right code
        mgr.accept(b.public.to_dict(), make_proof(offer.code, b.public, a.device_id))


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
