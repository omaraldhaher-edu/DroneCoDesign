"""Gate-preserving spatial deformation and smooth, monotone gate-aware timing."""

import math

from .track import Reference


class GatePath:
    def __init__(self, base, contraction=0.):
        self.base = base
        self.contraction = contraction
        self.ax, self.ay, self.h, self.dz = base.ax, base.ay, base.h, base.dz

    def _scale(self, phi):
        c = self.contraction
        return 1 - c*(1 + math.cos(6*phi))/2, 3*c*math.sin(6*phi), 18*c*math.cos(6*phi)

    def p(self, phi):
        value = self.base.p(phi).copy()
        value[:2] *= self._scale(phi)[0]
        return value

    def dp(self, phi):
        scale, first, _ = self._scale(phi)
        value = self.base.dp(phi).copy()
        value[:2] = scale*value[:2] + first*self.base.p(phi)[:2]
        return value

    def ddp(self, phi):
        scale, first, second = self._scale(phi)
        value = self.base.ddp(phi).copy()
        value[:2] = scale*value[:2] + 2*first*self.base.dp(phi)[:2] + second*self.base.p(phi)[:2]
        return value


class GateTimedReference(Reference):
    def __init__(self, *args, slowdown=0., **kwargs):
        super().__init__(*args, **kwargs)
        self.slowdown = slowdown

    def phase(self, t):
        phi, rate, acceleration = super().phase(t)
        a = self.slowdown
        derivative = 1 + a*math.cos(6*phi)
        return (phi + a*math.sin(6*phi)/6, derivative*rate,
                derivative*acceleration - 6*a*math.sin(6*phi)*rate**2)
