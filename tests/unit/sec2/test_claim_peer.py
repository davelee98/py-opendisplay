"""Record logical H0 scenarios without exporting digits or credential material."""

import asyncio
import json
from pathlib import Path

import pytest
from refdevice import ClaimPeer

import opendisplay
from opendisplay.exceptions import NoStoredConfigError
from opendisplay.sec2.errors import Sec2KeyRequiredError
from opendisplay.sec2.keystore import MemoryKeyStore

SCENARIOS = ("success", "two-typos", "exhausted", "reselect", "lost-receipt", "reconnect", "proxy", "unknown", "locked")
TRANSCRIPT = Path(__file__).with_name("claim_events.json")


class PendingStore(MemoryKeyStore):
    """Supply the selected UID for SEC2 authentication while promotion is pending."""

    def __init__(self, selected_uid: bytes) -> None:
        super().__init__()
        self.selected_uid = selected_uid

    def uid(self, name: str) -> bytes | None:
        return super().uid(name) or self.selected_uid


async def verify(peer: ClaimPeer, store: PendingStore) -> None:
    async with opendisplay.connect(transport=peer, key_store=store) as device:
        assert device.security.sec2_session_open
        assert device.security.status is not None and device.security.status.uid == store.selected_uid
        with pytest.raises(NoStoredConfigError):
            await device.config.read()
        assert MemoryKeyStore.uid(store, peer.device_name) == store.selected_uid
        peer.events.append("verified")


async def record(scenario: str) -> list[str]:
    """Model selection and submission with synthetic preflight results."""
    peer = ClaimPeer(eligible_at=10 if scenario == "reselect" else 0)
    events = peer.events
    events.append("select")
    route = scenario if scenario in ("unknown", "proxy") else "direct"
    if route != "direct" or scenario == "locked":
        events.append("unsupported")
        return events
    await peer.connect()
    store = PendingStore(peer.uid)
    if not peer.start():
        peer.advance(10)
        events.append("eligible")
        assert events.count("start") == 1
        events.append("reselect")
        assert peer.start()
    peer.advance(5)
    peer.panel_complete()
    typos = {"two-typos": 2, "exhausted": 3, "reselect": 2}.get(scenario, 0)
    for attempt in range(3):
        events.append("enter")
        digits = "111111" if attempt < typos else "012345"
        events.append("claim")
        key = peer.submit(digits)
        if key is None:
            continue
        assert peer.shown_code is None
        store.stage(peer.device_name, key, "claim")
        events.append("staged")
        peer.commit(lose_receipt=scenario in ("lost-receipt", "reconnect"))
        if scenario == "reconnect":
            await peer.disconnect()
            events.append("reconnect")
        elif scenario == "lost-receipt":
            assert peer.phase == "owned"
            events.append("ready-to-verify")
        await verify(peer, store)
        break
    return events


@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_recording(scenario: str) -> None:
    assert await record(scenario) == json.loads(TRANSCRIPT.read_text())[scenario]


async def test_panel_and_late_corrections() -> None:
    peer = ClaimPeer()
    await peer.connect()
    assert peer.start()
    peer.advance(45)
    with pytest.raises(AssertionError):
        peer.submit("012345")
    peer.panel_complete()
    peer.advance(119)
    for remaining in (2, 1):
        assert peer.submit("111111") is None
        assert peer.events[-1] == f"retry-{remaining}"
        assert peer.expiry == peer.now + 32
        peer.advance(31)
    assert peer.submit("012345") is not None
    assert peer.events.count("draw") == 1


@pytest.mark.parametrize("attempts", [0, 3])
async def test_entry_closes(attempts: int) -> None:
    peer = ClaimPeer()
    await peer.connect()
    assert peer.start()
    peer.panel_complete()
    for _ in range(attempts):
        peer.submit("111111")
    if not attempts:
        peer.advance(120)
    with pytest.raises(AssertionError):
        peer.submit("012345")
    assert peer.k_dev is None


@pytest.mark.parametrize("phase", ["drawing", "waiting", "proved"])
async def test_disconnect_invalidates_unfinished_claim(phase: str) -> None:
    peer = ClaimPeer()
    await peer.connect()
    assert peer.start()
    if phase != "drawing":
        peer.panel_complete()
    if phase == "proved":
        assert peer.submit("012345") is not None
    await peer.disconnect()
    assert peer.shown_code is None
    await peer.connect()
    with pytest.raises(AssertionError):
        peer.panel_complete()
    with pytest.raises(AssertionError):
        peer.submit("012345")
    with pytest.raises(AssertionError):
        peer.commit()
    assert peer.k_dev is None


async def test_recovery_rejects_same_key_on_another_uid() -> None:
    peer = ClaimPeer()
    await peer.connect()
    store = PendingStore(peer.uid)
    assert peer.start()
    peer.panel_complete()
    key = peer.submit("012345")
    assert key is not None and peer.shown_code is None
    store.stage(peer.device_name, key, "claim")
    peer.commit(lose_receipt=True)
    await peer.disconnect()
    peer.uid = bytes([peer.uid[0] ^ 1]) + peer.uid[1:]
    with pytest.raises(Sec2KeyRequiredError):
        await verify(peer, store)
    assert "verified" not in peer.events
    assert MemoryKeyStore.uid(store, peer.device_name) is None
    assert store.keys_to_try(peer.device_name) == [key]
    peer.uid = store.selected_uid
    await verify(peer, store)
    assert peer.events.count("verified") == 1


if __name__ == "__main__":
    TRANSCRIPT.write_text(json.dumps({name: asyncio.run(record(name)) for name in SCENARIOS}, indent=2) + "\n")
