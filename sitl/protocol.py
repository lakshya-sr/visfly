"""ArduPilot JSON SITL datagrams and actuator conversion."""

import json
import math
import struct
from dataclasses import dataclass


_FORMATS = {18458: struct.Struct("<HHI16H"), 29569: struct.Struct("<HHI32H")}


@dataclass(frozen=True)
class ServoFrame:
    rate_hz: int
    index: int
    pwm: tuple[int, ...]

    @classmethod
    def decode(cls, packet: bytes) -> "ServoFrame":
        message = _FORMATS.get(int.from_bytes(packet[:2], "little"))
        if message is None or message.size != len(packet):
            raise ValueError(f"invalid SITL actuator datagram ({len(packet)} bytes)")
        _, rate, index, *pwm = message.unpack(packet)
        if rate <= 0:
            raise ValueError("SITL reported a zero actuator rate")
        return cls(rate, index, tuple(pwm))

    def aircraft_controls(self) -> dict[str, float]:
        """Convert the standard outputs in config/sitl_plane.parm to JSBSim."""
        aileron, elevator, throttle, rudder = self.pwm[:4]
        for name, value in zip(("aileron", "elevator", "throttle", "rudder"), self.pwm):
            if not 1000 <= value <= 2000:
                raise ValueError(f"SITL {name} output outside configured PWM range: {value}")
        # Both supported models use positive elevator and rudder commands for
        # negative pitch and yaw moments, the opposite of Plane's PWM offsets.
        return dict(aileron=(aileron - 1500) / 500, elevator=-(elevator - 1500) / 500,
                    throttle=(throttle - 1000) / 1000, rudder=-(rudder - 1500) / 500)


def sensor_datagram(timestamp_s, state, fixed_attitude, specific_force, gyro, *, airspeed_mps=None) -> bytes:
    """Build a physics sample on the bridge clock, with position in fixed world NED."""
    fields = {
        "timestamp": timestamp_s, "position": state.position_ned_m, "velocity": state.velocity_ned_mps,
        "quaternion": fixed_attitude, "imu": {"accel_body": tuple(map(float, specific_force)), "gyro": gyro},
    }
    if airspeed_mps is not None:
        fields["airspeed"] = airspeed_mps
    return ("\n" + json.dumps(fields, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def attitude_quaternion(rotation) -> tuple[float, float, float, float]:
    """Return a body-to-world quaternion in w, x, y, z order."""
    import cv2

    vector = cv2.Rodrigues(rotation)[0].ravel()
    angle = math.hypot(*vector)
    if angle == 0:
        return 1.0, 0.0, 0.0, 0.0
    scale = math.sin(angle / 2) / angle
    return math.cos(angle / 2), *(float(value * scale) for value in vector)
