"""VR lens projection and radial correction, from the EE405 implementation.
The original function bodies are unchanged. The configuration and CLI demo
were added for this portfolio so no instructor graphics toolbox is required.
Example screen geometry uses the team's measured iPhone 14 configuration.
"""
import numpy as np

# Team laboratory measurements (millimeters, pixels), December 2026.
W, H = 2532, 1170
p = 1000 / 54.0
s = 60.0
ipd = 70.0
f = 1 / (1 / 2400.0 + 1 / 42.8)


def screen_to_pixel(x_mm, y_mm):
    """Convert positions relative to the screen center to pixel coordinates."""
    return W / 2 + p * x_mm, H / 2 - p * y_mm

def direction_to_pixel(T, eye):
    """Draw directions (tan(theta_x), tan(theta_y)) for an ideal lens."""
    T = np.asarray(T, dtype=float)
    x_mm = eye * s / 2 + f * T[:, 0]
    y_mm = f * T[:, 1]
    return screen_to_pixel(x_mm, y_mm)

def distort(q, k1):
    """Map normalized screen radius q to the apparent radial tangent."""
    q = np.asarray(q, dtype=float)
    return q * (1 + k1 * q**2)

def predistort(t, k1):
    """Invert the radial distortion for the lab's nonnegative k1 values."""
    t = np.asarray(t, dtype=float)
    if k1 == 0:
        return t

    # For k1 >= 0, q <= t. Ignore the NaN separators in the toolbox paths.
    finite_t = t[np.isfinite(t)]
    upper = max(1.0, finite_t.max(initial=0.0))
    q_table = np.linspace(0.0, upper, 16385)
    return np.interp(t, distort(q_table, k1), q_table)

def direction_to_pixel_pre(T, eye, k1):
    """Apply radial pre-distortion around the axis of the selected lens."""
    T = np.asarray(T, dtype=float)
    radius = np.hypot(T[:, 0], T[:, 1])
    q = predistort(radius, k1)
    # Straight ahead stays on the lens axis. NaN rows still break the lines.
    scale = np.ones_like(radius)
    np.divide(q, radius, out=scale, where=radius > 0)
    return direction_to_pixel(T * scale[:, None], eye)

def point_to_pixel(P, eye, ipd, k1):
    """Project head-coordinate points for one eye, then pre-distort them."""
    P = np.asarray(P, dtype=float)
    x_eye = P[:, 0] - eye * ipd / 2
    directions = np.column_stack((x_eye / P[:, 2], P[:, 1] / P[:, 2]))
    return direction_to_pixel_pre(directions, eye, k1)

if __name__ == "__main__":
    depths = np.array([250.0, 500.0, 1000.0, 2000.0])
    points = np.column_stack((np.zeros_like(depths), np.zeros_like(depths), depths))
    u_left, _ = point_to_pixel(points, -1, ipd, 0.4)
    u_right, _ = point_to_pixel(points, 1, ipd, 0.4)
    separation_mm = (u_right - u_left) / p
    print("Depth (mm) | binocular separation (mm)")
    for z, gap in zip(depths, separation_mm):
        print(f"{z:9.0f} | {gap:9.3f}")
    assert np.all(np.diff(separation_mm) > 0)
    assert np.allclose(distort(predistort(np.array([0., 0.5, 1.]), 0.4), 0.4),
                       [0., 0.5, 1.], atol=1e-7)
