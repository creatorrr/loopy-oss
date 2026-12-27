"""The runtime's bank reader, with the starter bank as the default."""

from pathlib import Path

from loopy.motion import bank
from loopy.motion.bank import HZ, OCTAVES, STEP, Clip

STARTER = Path(__file__).with_name("starter_bank.npz")


class Bank(bank.Bank):
    def __init__(self, path=STARTER):
        super().__init__(path)


__all__ = ["HZ", "OCTAVES", "STARTER", "STEP", "Bank", "Clip"]
