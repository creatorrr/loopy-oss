"""One thing of her own at a time.

She may ask something that she has been wondering about, take a picture because she wants one, propose a game or do what she has just been wishing for, and nobody has asked for any of
it. Each of these finds its own moment, and a good silence is a good moment for all of them. So whichever begins has it to itself for a while, and people have time to answer.

    host.hers.free(now)             whether something of hers may begin now
    host.hers.begins(now, "why")    it does
"""

import math

APART_S = 45.


class OneThing:
    def __init__(self):
        self.at, self.what = -math.inf, ""

    def free(self, now):
        return now - self.at > APART_S

    def begins(self, now, what):
        self.at, self.what = now, what
