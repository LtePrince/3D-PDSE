"""Shared timing contract for live and persisted RGBD pairs."""


def corrected_skews(depth_a, depth_b, color_a, color_b, offset_us):
    """Signed depth and color deltas, including candidates outside the pairing tolerance."""
    return depth_b - depth_a - offset_us, color_b - color_a - offset_us


def pair_skew(depth_a, depth_b, color_a, color_b, offset_us, tolerance_us, fps):
    """Return signed, delay-corrected B minus A depth skew in microseconds."""
    depth, color = corrected_skews(depth_a, depth_b, color_a, color_b, offset_us)
    if abs(depth) > tolerance_us or abs(color) > tolerance_us:
        raise ValueError("Depth skew {} us, color skew {} us".format(depth, color))
    # Exposure timing can offset color from depth even in a valid SDK capture.
    # Reject adjacent frame matches even if both devices made the same mistake.
    if max(abs(depth_a - color_a), abs(depth_b - color_b)) * fps >= 500000:
        raise ValueError("RGB and depth timestamps differ by at least half a frame")
    return depth
