# ruff: noqa
import asyncio, sys
import numpy as np
sys.path.insert(0, "/tmp/er")
import av_probe, av_hb_fast as av_hb
Z = lambda s: np.zeros(int(16000*s), np.float32)
av_hb.PLAN[:] = [("settle", "desk", Z(8), None), ("person appears", "person", Z(12), "face|person"),
                 ("person leaves, banana held up", "banana", Z(12), "banana"), ("back to empty desk", "desk", Z(12), None)]
asyncio.run(av_hb.run(sys.argv[1]))
