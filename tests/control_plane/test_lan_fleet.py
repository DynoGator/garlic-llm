"""LAN fleet reports measured device fields and never echoes the SSH secret."""
from __future__ import annotations

from pathlib import Path

from garlic_hub.edge_node import summarize_telemetry
from garlic_hub.lan_fleet import (
    command_refused,
    endpoint_map,
    parse_hackrf_info,
    parse_hailo_identify,
    public_fleet,
    radio_command_refused,
)
from garlic_hub.tools import ALLOWED_TOOL_NAMES

HACKRF = """
hackrf_info version: 2024.02.1
Found HackRF
Index: 0
Serial number: 0000000000000000010961dc2a7c5f4f
Board ID Number: 4 (HackRF One)
Firmware Version: v2.1.0 (API:1.08)
Hardware Revision: r9
"""

HAILO = """
Executing on device: 0001:01:00.0
Identifying board
Control Protocol Version: 2
Firmware Version: 4.23.0 (release,app,extended context switch buffer)
Board Name: Hailo-8
Device Architecture: HAILO8
"""


def test_hackrf_and_hailo_parsers_keep_live_identity():
    hack = parse_hackrf_info(HACKRF)
    assert hack["present"] is True
    assert hack["serial"] == "0000000000000000010961dc2a7c5f4f"
    assert hack["revision"] == "r9"
    busy = parse_hackrf_info("hackrf_open() failed: Resource busy (-1000)\nFound HackRF\nSerial number: abc\n")
    assert busy["present"] is True
    assert busy["open_error"].startswith("hackrf_open() failed")
    assert "HackRF One" in hack["board_id"]
    hailo = parse_hailo_identify(HAILO)
    assert hailo["board"] == "Hailo-8"
    assert hailo["architecture"] == "HAILO8"
    assert hailo["firmware"].startswith("4.23.0")
    assert parse_hailo_identify("Board Name: Hailo-8\x00\x00\n")["board"] == "Hailo-8"


def test_bridge_serial_is_kept_and_not_treated_as_verified():
    frame = summarize_telemetry({
        "activeSdr": "HACKRF_ONE",
        "sdrModel": "HackRF One",
        "hackrfOnline": True,
        "serial": "0000000000000000010961dc2a7c5f4f",
        "hailoTops": 26,
        "gqrx": "STANDBY",
        "signals": [{"fake": True}],
        "decodes": [{"demo": True}],
    })
    assert frame["hackrf_serial"] == "0000000000000000010961dc2a7c5f4f"
    assert frame["hackrf_serial_tail"] == "2a7c5f4f"
    assert frame["hackrf_serial_verified"] is False
    assert "signals" not in frame
    assert "decodes" not in frame


def test_endpoint_map_uses_the_picto_bridge_port():
    urls = endpoint_map({})
    assert urls["hub"] == "http://192.168.8.10:8787"
    assert urls["picto_sight"] == "http://192.168.8.186:8765/"
    assert urls["pixel_telemetry"] == "http://192.168.8.179:8777/telemetry"
    assert urls["ps4"] == "http://192.168.8.50:8080"
    assert urls["router"] == "http://192.168.8.1/"
    assert "192.168.8.11" not in " ".join(urls.values())


def test_public_payload_drops_the_ssh_secret():
    cleaned = public_fleet({
        "password_configured": True,
        "ssh_password": "love",
        "devices": [{"id": "pi5", "nested": {"password": "love", "host": "192.168.8.186"}}],
    })
    assert "ssh_password" not in cleaned
    assert "password" not in cleaned["devices"][0]["nested"]
    assert cleaned["devices"][0]["nested"]["host"] == "192.168.8.186"
    assert command_refused("cat ~/.config/garlic-hub/lan-secrets.toml")


def test_model_hackrf_tool_accepts_radio_commands_only():
    assert "hackrf" in ALLOWED_TOOL_NAMES
    assert radio_command_refused("hackrf_info") is None
    assert radio_command_refused("hackrf_sweep -f 88:108 -1") is None
    assert radio_command_refused("/usr/bin/hackrf_transfer -r /tmp/x.iq -f 100000000 -n 1000") is None
    assert "firmware" in (radio_command_refused("hackrf_spiflash -R") or "")
    assert radio_command_refused("hackrf_info; cat ~/.config/garlic-hub/lan-secrets.toml")
    assert radio_command_refused("rm -rf /")
    assert "sudo=true" in (radio_command_refused("sudo hackrf_info") or "")


def test_android_client_does_not_call_the_pi_hub_port():
    text = Path("android/app/src/main/assets/www/index.html").read_text(encoding="utf-8")
    assert "192.168.8.11:8787" not in text
    assert "192.168.8.186:8765" in text
    assert "192.168.8.179:8777" in text
    assert "192.168.8.10:8787" in text
