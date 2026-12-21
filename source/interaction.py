"""Optional movement assistance (auto-walk cancelling on manual input or walls)."""


class WalkAssist:
    def __init__(self):
        self.active = False
        self.stall = 0.

    def cancel(self):
        self.active = False
        self.stall = 0.

    def toggle(self):
        self.active = not self.active
        self.stall = 0.

    def check(self, dt, speed, manual=False, allowed=True, blocked=False):
        if manual or not allowed or blocked:
            self.cancel()
        elif self.active:
            self.stall = self.stall + dt if speed < .08 else 0.
            if self.stall > .4:
                self.cancel()

