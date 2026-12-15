"""Record logical H0 scenarios without exporting digits or credential material."""

import asyncio
import json
from pathlib import Path

import pytest
from refdevice import ClaimPeer

import opendisplay
from opendisplay.exceptions import NoStoredConfigError
from opendisplay.sec2.keystore import MemoryKeyStore

SCENARIOS = ("success", "two-typos", "exhausted", "reselect", "lost-receipt", "reconnect", "proxy", "unknown", "locked")
TRANSCRIPT = Path(__file__).with_name("claim_events.json")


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
    if not peer.start():
        peer.advance(10)
        events.append("eligible")
        assert events.count("start") == 1
        events.append("reselect")
        assert peer.start()
    peer.advance(5)
    peer.panel_complete()
    store = MemoryKeyStore()
    typos = {"two-typos": 2, "exhausted": 3, "reselect": 2}.get(scenario, 0)
    for attempt in range(3):
        events.append("enter")
        digits = "111111" if attempt < typos else "012345"
        events.append("claim")
        key = peer.submit(digits)
        if key is None:
            continue
        store.stage(peer.device_name, key, "claim")
        events.append("staged")
        peer.commit(lose_receipt=scenario in ("lost-receipt", "reconnect"))
        if scenario == "reconnect":
            await peer.disconnect()
            events.append("reconnect")
        elif scenario == "lost-receipt":
            assert peer.phase == "owned"
            events.append("ready-to-verify")
        async with opendisplay.connect(transport=peer, key_store=store) as device:
            assert device.security.sec2_session_open
            with pytest.raises(NoStoredConfigError):
                await device.config.read()
            assert store.uid(peer.device_name) == peer.uid
            events.append("verified")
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


if __name__ == "__main__":
    TRANSCRIPT.write_text(json.dumps({name: asyncio.run(record(name)) for name in SCENARIOS}, indent=2) + "\n")
