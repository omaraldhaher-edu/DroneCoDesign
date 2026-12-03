"""Bounded desired-attitude-rate feedforward around Alan's geometric controller.

Desired angular velocity is estimated from consecutive desired rotations and
mapped into the actual body frame. This is a discrete implementation, without
the full angular-acceleration feedforward of an ideal geometric tracking law.
"""

import numpy as np

from .controller import QuadController, _vee


class TrackingController(QuadController):
    def __init__(self, model, design, *, feedforward_scale=1., **kwargs):
        super().__init__(model, design, **kwargs)
        self.feedforward_scale = feedforward_scale
        self._previous_desired = None
        self._dt = float(model.opt.timestep)

    def position_controller(self, pos, vel, R, ref, *, heading_rad=None):
        thrust, rates = super().position_controller(pos, vel, R, ref, heading_rad=heading_rad)
        desired = self._desired_attitude
        if self._previous_desired is not None:
            derivative = (desired - self._previous_desired) / self._dt
            skew = desired.T @ derivative
            desired_rates = .5 * _vee(skew - skew.T)
            norm = np.linalg.norm(desired_rates)
            if norm > 8:
                desired_rates *= 8 / norm
            rates += self.feedforward_scale * (R.T @ desired @ desired_rates)
        self._previous_desired = desired.copy()
        norm = np.linalg.norm(rates)
        if norm > 12:
            rates *= 12 / norm
        return thrust, rates
