"""The ear for the sensor in her hat, a process of its own on the Mac. It needs a Python with pyobjc's CoreBluetooth, and nothing else from here.

It listens to what Bluetooth devices say of themselves and writes a line of JSON for each report of a Shelly door sensor (BTHome, in the open, no pairing):

    {"radio": 5}    the state of the Mac's Bluetooth every two seconds. 5 is on, 4 off, 3 not allowed
    {"at": 1800000000.1, "address": "02:00:00:00:00:01", "packet": 51, "window": 0, "battery": 100, "rssi": -43}

``window`` is 0 when the switch feels its magnet. No other device is mentioned to anybody. It ends when nobody reads it any more.
"""

import json
import sys
import time

WIDTH = {0x00: 1, 0x01: 1, 0x2D: 1, 0x3A: 1, 0x3F: 2, 0x64: 1, 0xF0: 2, 0xF1: 4, 0xF2: 3}  # bytes of each value that this sensor sends
NAMES = {0x00: "packet", 0x01: "battery", 0x2D: "window", 0x3A: "button"}
SHELLY = "a90b"
ON, DENIED = 5, 3
JOIN_S = 2.  # the address comes in a message of its own, before or after the report


def decode(hexes):
    """What a report says, or None for one that is not understood to its last byte."""
    data = bytes.fromhex(hexes)
    if not data or data[0] not in (0x40, 0x44):
        return None
    row, i = {}, 1
    while i < len(data):
        n = WIDTH.get(data[i])
        if n is None or i + 1 + n > len(data) or NAMES.get(data[i]) in row:
            return None
        if data[i] in NAMES:
            row[NAMES[data[i]]] = int.from_bytes(data[i + 1:i + 1 + n], "little")
        i += 1 + n
    return row if row.get("window", 0) in (0, 1) else None


def address(maker):
    """The sensor's own address from what its maker adds, or None. The Mac's name for it changes, and this does not."""
    data, i = bytes.fromhex(maker), 2
    while maker.startswith(SHELLY) and i < len(data):
        n = {0x01: 2, 0x0A: 6, 0x0B: 2}.get(data[i])
        if n is None or i + 1 + n > len(data):
            return None
        if data[i] == 0x0A:
            return data[i + 1:i + 7][::-1].hex(":")
        i += 1 + n
    return None


class Sorter:
    """Puts each report together with the address of whoever sent it, and passes every report on once."""

    def __init__(self, tell):
        self.tell, self.peers = tell, {}

    def hear(self, now, peer, service, maker, rssi):
        """``service`` and ``maker`` are what came in one message, as hex or ""."""
        known = self.peers.setdefault(peer, dict(address=None, packet=None, waits=None))
        known["address"] = address(maker) or known["address"]
        row = decode(service) if service else None
        if row and "window" in row and (row.get("packet") is None or row.get("packet") != known["packet"]):
            known["packet"], known["waits"] = row.get("packet"), dict(at=round(now, 3), **row, rssi=rssi)
        if known["waits"] and known["address"]:
            if now - known["waits"]["at"] < JOIN_S:
                self.tell(dict(address=known["address"], **known["waits"]))
            known["waits"] = None


def tell(row):
    print(json.dumps(row), flush=True)


def main():
    import CoreBluetooth as CB
    from Foundation import NSDate, NSObject, NSRunLoop

    sorter = Sorter(tell)

    def data_of(service):
        return next((bytes(v).hex() for k, v in (service or {}).items() if "FCD2" in str(k.UUIDString()).upper()[:8]), "")

    class Ear(NSObject):
        def centralManagerDidUpdateState_(self, manager):
            tell(dict(radio=int(manager.state())))
            if manager.state() == ON:
                manager.scanForPeripheralsWithServices_options_(None, {CB.CBCentralManagerScanOptionAllowDuplicatesKey: True})

        def centralManager_didDiscoverPeripheral_advertisementData_RSSI_(self, manager, peer, data, rssi):
            maker = data.get(CB.CBAdvertisementDataManufacturerDataKey)
            maker = "" if maker is None else bytes(maker).hex()
            service = data_of(data.get(CB.CBAdvertisementDataServiceDataKey))
            if service or maker.startswith(SHELLY):
                sorter.hear(time.time(), str(peer.identifier().UUIDString()), service, maker, int(rssi))

    ear = Ear.alloc().init()
    manager = CB.CBCentralManager.alloc().initWithDelegate_queue_(ear, None)
    while True:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(2.))
        tell(dict(radio=int(manager.state())))


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        sys.exit(0)
