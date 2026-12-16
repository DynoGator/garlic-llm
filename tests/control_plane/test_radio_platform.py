"""Radio platform reports measured hardware and keeps Hailo-8 on the Pi."""
from __future__ import annotations

import json

from garlic_hub.lan_fleet import command_refused
from garlic_hub.radio_platform import (
    HAILO_PI_ONLY,
    PROBE_SCRIPT,
    SOFTWARE_PROFILE_AD9363,
    assemble_host,
    classify_usb,
    format_platform,
    parse_usb_lines,
    split_sections,
)
from garlic_hub.tools import ALLOWED_TOOL_NAMES

NUC = """
---HOST---
x86_64
MODEL=
HOSTNAME=nukbox
---USB---
0483:5740|Flipper Devices Inc.|Tpslixe|flipper
1997:2433|mini|keyboard|
---DEV---
hailo0=yes
pps0=no
gpsd=inactive
---BINS---
/usr/bin/hackrf_info
/usr/bin/hackrf_sweep
/usr/bin/hackrf_transfer
/usr/bin/iio_info
missing:hailortcli
missing:gqrx
---HACKRF---
hackrf_info version: 2024.02.1
No HackRF boards found.
---IIO---
Library version: 0.25
Compiled with backends: local xml ip usb
No contexts found.
---PLUTO---
closed
---HAILO---
pi-only
---PICTO---
ROOT:/home/dynogator/picto-sight-h8
COMMIT:d9be585
FILE:core/hackrf_engine.py
FILE:core/pluto_engine.py
FILE:core/sdr_arbiter.py
FILE:core/gqrx_controller.py
FILE:core/demod_engine.py
FILE:core/adsb_receiver.py
FILE:core/tv_demodulator.py
FILE:core/gps_engine.py
FILE:core/hailo_pictogram.py
FILE:core/bandplans.py
FILE:core/scanner_pipeline.py
FILE:core/pictogram_engine.py
FILE:core/profile_organizer.py
---DSLV---
ROOT:/home/dynogator/dslv-zpdi
FILE:lbe1421.py
"""

PI = """
---HOST---
aarch64
MODEL=Raspberry Pi 5 Model B Rev 1.0
HOSTNAME=raspberrypi
---USB---
1d50:6089|Great Scott Gadgets|HackRF One|0000000000000000010961dc2a7c5f4f
1546:01a7|u-blox AG|u-blox 7|
---DEV---
hailo0=yes
pps0=no
gpsd=active
---BINS---
/usr/bin/hackrf_info
/usr/bin/hackrf_sweep
/usr/bin/hackrf_transfer
/usr/bin/iio_info
/usr/bin/hailortcli
missing:gqrx
---HACKRF---
Found HackRF
Serial number: 0000000000000000010961dc2a7c5f4f
Board ID Number: 4 (HackRF One)
Firmware Version: v2.1.0 (API:1.08)
Hardware Revision: r9
---IIO---
No contexts found.
---PLUTO---
closed
---HAILO---
Board Name: Hailo-8
Device Architecture: HAILO8
Firmware Version: 4.23.0 (release,app,extended context switch buffer)
---PICTO---
ROOT:/home/dynogator/ai-rf-smart-scanner
COMMIT:none
FILE:core/hackrf_engine.py
FILE:core/hailo_pictogram.py
FILE:core/pictogram_engine.py
FILE:core/gps_engine.py
---DSLV---
ROOT:/home/dynogator/dslv-zpdi
FILE:lbe1421.py
"""


def test_usb_classes_do_not_call_flipper_or_ublox_a_gpsdo():
    rows = parse_usb_lines(
        "\n".join([
            "0483:5740|Flipper Devices Inc.|Tpslixe|x",
            "1546:01a7|u-blox AG|u-blox 7 - GPS/GNSS Receiver|",
            "1d50:6089|Great Scott Gadgets|HackRF One|abc",
            "0456:b673|Analog Devices|PlutoSDR|",
            "0000:0001|Leo Bodnar Electronics|LBE-1421|bod",
        ])
    )
    grouped = classify_usb(rows)
    assert len(grouped["hackrf"]) == 1
    assert len(grouped["ad9363"]) == 1
    assert grouped["ad9363"][0]["pid"] == "b673"
    assert len(grouped["ublox"]) == 1
    assert len(grouped["bodnar"]) == 1
    assert grouped["bodnar"][0]["product"] == "LBE-1421"
    assert all(row["pid"] != "5740" for rows_ in grouped.values() for row in rows_)


def test_nuc_keeps_hailo_off_and_does_not_invent_a_radio():
    host = assemble_host(split_sections(NUC), host_id="nucbox", address="192.168.8.10")
    blob = json.dumps(host)
    assert host["is_raspberry_pi"] is False
    assert host["hackrf"]["present"] is False
    assert host["ad9363"]["present"] is False
    assert host["ad9363"]["software_profile"] == SOFTWARE_PROFILE_AD9363
    assert host["ad9363"]["revision"] is None
    assert host["ad9363"]["chip_family"] is None
    assert host["leo_bodnar_lbe1421"]["present"] is False
    assert host["leo_bodnar_lbe1421"]["lock"] is None
    assert host["hailo8"]["present"] is False
    assert host["hailo8"]["ready"] is False
    assert host["hailo8"]["reason"] == HAILO_PI_ONLY
    assert host["hailo8"]["device_node_ignored"] == "/dev/hailo0"
    assert "JZVM5MFLOSD7WTN6" not in blob
    assert "tezuka" not in blob
    by_id = {item["id"]: item for item in host["features"]}
    assert by_id["hackrf_sweep"]["runnable"] is True
    assert by_id["hackrf_sweep"]["ready"] is False
    assert by_id["ad9363_iq"]["ready"] is False
    assert by_id["lbe1421"]["code_present"] is True
    assert by_id["lbe1421"]["ready"] is False
    assert by_id["dslv_zpdi"]["ready"] is True
    assert by_id["sdr_arbiter"]["ready"] is True
    assert by_id["hailo_pictogram"]["ready"] is False
    assert by_id["hailo_pictogram"]["reason"] == HAILO_PI_ONLY
    assert by_id["pictogram_engine"]["portable"] is False
    text = format_platform({"hosts": [host]})
    assert "HackRF One not attached" in text
    assert "Hailo-8 pi-only" in text
    assert "JZVM5MFLOSD7WTN6" not in text


def test_pi_reports_live_hackrf_hailo_and_ublox_only():
    host = assemble_host(split_sections(PI), host_id="pi5", address="192.168.8.186")
    assert host["is_raspberry_pi"] is True
    assert host["hackrf"]["present"] is True
    assert host["hackrf"]["revision"] == "r9"
    assert host["hackrf"]["serial"] == "0000000000000000010961dc2a7c5f4f"
    assert host["hackrf"]["serial_source"] == "hackrf_info"
    assert host["gps_ublox"]["present"] is True
    assert host["gps_ublox"]["usb"] == "1546:01a7"
    assert host["leo_bodnar_lbe1421"]["present"] is False
    assert host["ad9363"]["present"] is False
    assert host["hailo8"]["present"] is True
    assert host["hailo8"]["board"] == "Hailo-8"
    assert host["hailo8"]["architecture"] == "HAILO8"
    assert host["hailo8"]["firmware"].startswith("4.23.0")
    by_id = {item["id"]: item for item in host["features"]}
    assert by_id["hackrf_sweep"]["ready"] is True
    assert by_id["hailo_pictogram"]["ready"] is True
    assert by_id["gps_ublox"]["ready"] is True
    assert by_id["ad9363_iq"]["ready"] is False


def test_pluto_usb_and_network_do_not_stamp_rev_5():
    usb = assemble_host(
        split_sections("---HOST---\nx86_64\nMODEL=\nHOSTNAME=nukbox\n---USB---\n0456:b674|Analog Devices|PlutoSDR|\n---PLUTO---\nclosed\n"),
        host_id="nucbox",
        address="192.168.8.10",
    )
    assert usb["ad9363"]["present"] is True
    assert usb["ad9363"]["chip_family"] == "AD936x"
    assert usb["ad9363"]["revision"] is None
    assert usb["ad9363"]["transport"] == "usb"
    assert usb["ad9363"]["model"] == "PlutoSDR"
    network = assemble_host(
        split_sections("---HOST---\naarch64\nMODEL=Raspberry Pi 5\nHOSTNAME=raspberrypi\n---PLUTO---\nopen\n---IIO---\nNo contexts found.\n"),
        host_id="pi5",
        address="192.168.8.186",
    )
    assert network["ad9363"]["present"] is True
    assert network["ad9363"]["transport"] == "network"
    assert network["ad9363"]["chip_family"] is None
    assert network["ad9363"]["revision"] is None
    assert "JZVM5MFLOSD7WTN6" not in json.dumps(network)


def test_measured_ad9363_rev_is_kept():
    host = assemble_host(
        split_sections(
            "---HOST---\nx86_64\nMODEL=\nHOSTNAME=nukbox\n"
            "---USB---\n0456:b673|Analog Devices|AD9363 rev 5|\n---PLUTO---\nclosed\n"
        ),
        host_id="nucbox",
        address="192.168.8.10",
    )
    assert host["ad9363"]["chip_family"] == "AD9363"
    assert host["ad9363"]["revision"] == "5"


def test_probe_script_is_safe_to_send():
    assert command_refused(PROBE_SCRIPT) is None
    assert len(PROBE_SCRIPT) < 4000
    assert "lan-secrets" not in PROBE_SCRIPT
    assert "JZVM5MFLOSD7WTN6" not in PROBE_SCRIPT
    assert "tezuka" not in PROBE_SCRIPT
    assert "radio" in ALLOWED_TOOL_NAMES
    assert "hackrf" in ALLOWED_TOOL_NAMES
