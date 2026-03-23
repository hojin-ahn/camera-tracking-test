"""
Regression tests for tracker.py bugs and debouncer.py implementation.

Bug 1 — Dead zone check was `abs(dx) > 0` instead of `abs(dx) > dz_half_w`
         (and same for Y), so ANY face movement triggered crop movement,
         completely defeating the dead zone.

Bug 2 — Snap-on-cut was never executed. `should_snap` only appended to
         scene_cut_frames but then fell through to the normal smoothed-movement
         path instead of teleporting the crop to the face position.
"""

import pytest
from src.tracker import track_face_crop
from src.debouncer import debounce_speaker_ids


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def expand_compressed(compressed):
    """Expand RLE-compressed crop output to a per-frame list of (cx, cy)."""
    result = []
    for cx, cy, count in compressed:
        result.extend([(cx, cy)] * int(count))
    return result


def make_bbox(cx, cy, half_w=20, half_h=20):
    """Create a bounding box centered at (cx, cy)."""
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


# ---------------------------------------------------------------------------
# Regression tests for Bug 1: dead zone check
# ---------------------------------------------------------------------------

class TestDeadZoneBug:
    """
    The dead zone should hold the crop position when face movement is smaller
    than dz_half_w (horizontal) or dz_half_h (vertical).

    For video_width=640, video_height=360, deadzone_ratio=0.10:
        crop_w  = 360 * 9/16 = 202.5
        crop_h  = 360
        dz_half_w = 202.5 * 0.10 / 2 ≈ 10.125
        dz_half_h = 360   * 0.10 / 2 = 18.0
    """

    def test_tiny_horizontal_move_does_not_move_crop(self):
        """
        Face moves 5 px horizontally (< dz_half_w ≈ 10.1).
        Crop center must not change.

        On buggy code: abs(dx)>0 triggers movement → two distinct RLE segments.
        On fixed code: abs(dx) ≤ dz_half_w → crop holds → single RLE segment.
        """
        bboxes = [
            make_bbox(320, 180),        # frame 0 — snap here
            make_bbox(325, 180),        # frame 1 — 5 px right, inside dead zone
            make_bbox(325, 180),        # frame 2 — same, still inside
        ]
        compressed, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            deadzone_ratio=0.10,
            smoothing=1.0,   # instant convergence so buggy behavior is obvious
            pixel_tolerance=1,
        )
        frames = expand_compressed(compressed)
        # All three frames must have the same crop center
        assert frames[0] == frames[1] == frames[2], (
            "Dead zone should hold the crop position for small face movements"
        )

    def test_tiny_vertical_move_does_not_move_crop(self):
        """
        Face moves 10 px vertically (< dz_half_h = 18).
        Crop center must not change.
        """
        bboxes = [
            make_bbox(320, 180),
            make_bbox(320, 190),  # 10 px down, inside dead zone
            make_bbox(320, 190),
        ]
        compressed, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            deadzone_ratio=0.10,
            smoothing=1.0,
            pixel_tolerance=1,
        )
        frames = expand_compressed(compressed)
        assert frames[0] == frames[1] == frames[2], (
            "Dead zone should hold the crop position for small vertical movements"
        )

    def test_large_move_outside_dead_zone_does_move_crop(self):
        """
        Face moves 50 px horizontally (>> dz_half_w ≈ 10.1).
        Crop center must follow — dead zone should not suppress large movements.
        """
        bboxes = [
            make_bbox(320, 180),
            make_bbox(370, 180),  # 50 px right — outside dead zone
        ]
        compressed, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            deadzone_ratio=0.10,
            smoothing=1.0,
            pixel_tolerance=1,
        )
        frames = expand_compressed(compressed)
        assert frames[1][0] != frames[0][0], (
            "Large face movement should trigger crop movement"
        )

    def test_accumulated_drift_without_dead_zone_active(self):
        """
        Face oscillates by ±4 px around center (within dead zone).
        With fixed code the crop never moves; with buggy code it drifts.
        """
        center_cx, center_cy = 320, 180
        bboxes = [make_bbox(center_cx, center_cy)]
        for i in range(20):
            offset = 4 if i % 2 == 0 else -4   # ±4 px, within dz_half_w ≈ 10.1
            bboxes.append(make_bbox(center_cx + offset, center_cy))

        compressed, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            deadzone_ratio=0.10,
            smoothing=0.25,
            pixel_tolerance=0,  # no compression tolerance — every pixel counts
        )
        frames = expand_compressed(compressed)
        initial_cx = frames[0][0]
        final_cx = frames[-1][0]
        assert abs(final_cx - initial_cx) < 1.0, (
            "Oscillating face within dead zone must not drift the crop"
        )


# ---------------------------------------------------------------------------
# Regression tests for Bug 2: snap-on-cut
# ---------------------------------------------------------------------------

class TestSnapOnCutBug:
    """
    At a scene boundary or speaker switch the crop must teleport instantly
    to the new face position instead of smoothly approaching it.
    """

    def _crop_at_frame(self, compressed, frame_idx):
        """Decompress and return (cx, cy) for a specific frame."""
        return expand_compressed(compressed)[frame_idx]

    def test_scene_cut_snaps_to_new_face_position(self):
        """
        Two scenes with faces on opposite sides.  At the cut (frame 5) the
        crop must jump directly to the new face position.

        On buggy code: crop smooths from left toward right — not at face_x.
        On fixed code: crop == clamp(face_x) immediately.
        """
        left_face_cx, right_face_cx = 100, 540
        bboxes = (
            [make_bbox(left_face_cx, 180)] * 5
            + [make_bbox(right_face_cx, 180)] * 5
        )
        face_scenes = [(0, 4), (5, 9)]

        compressed, scene_cuts = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            face_scenes=face_scenes,
            smoothing=0.25,
            pixel_tolerance=1,
        )

        assert 5 in scene_cuts, "Scene cut frame must be recorded"

        frames = expand_compressed(compressed)
        # crop_w = 202.5, max_cx = 640 - 101.25 = 538.75
        expected_cx = min(right_face_cx, 640 - (360 * 9 / 16) / 2)
        assert abs(frames[5][0] - expected_cx) < 2, (
            f"After scene cut, crop_cx should snap to {expected_cx:.1f}, "
            f"got {frames[5][0]:.1f}"
        )

    def test_speaker_switch_snaps_to_new_face_position(self):
        """
        Speaker switches from ID=1 (face left) to ID=2 (face right) at frame 5.
        Crop must snap instantly on the switch frame.
        """
        left_face_cx, right_face_cx = 100, 540
        bboxes = (
            [make_bbox(left_face_cx, 180)] * 5
            + [make_bbox(right_face_cx, 180)] * 5
        )
        speaker_ids = [1] * 5 + [2] * 5

        compressed, scene_cuts = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            speaker_track_ids=speaker_ids,
            smoothing=0.25,
            pixel_tolerance=1,
            min_speaker_hold_frames=1,  # disable debounce for this test
        )

        assert 5 in scene_cuts, "Speaker-switch frame must be recorded"

        frames = expand_compressed(compressed)
        expected_cx = min(right_face_cx, 640 - (360 * 9 / 16) / 2)
        assert abs(frames[5][0] - expected_cx) < 2, (
            f"After speaker switch, crop_cx should snap to {expected_cx:.1f}, "
            f"got {frames[5][0]:.1f}"
        )

    def test_snap_does_not_apply_smoothing(self):
        """
        Snap at cut must produce a different crop position than smoothing alone.

        With smoothing=0.25, a 440-px face shift would give:
            target = face_x - dz_half_w
            crop   = old_cx + 0.25 * (target - old_cx)   [< face_x]

        With snap the crop must equal clamp(face_x), which is clearly larger.
        """
        bboxes = [make_bbox(100, 180)] * 5 + [make_bbox(540, 180)] * 5
        face_scenes = [(0, 4), (5, 9)]

        compressed_snap, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            face_scenes=face_scenes,
            smoothing=0.25,
            pixel_tolerance=0,
        )

        compressed_no_snap, _ = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            face_scenes=None,   # no scene data → no snap
            smoothing=0.25,
            pixel_tolerance=0,
        )

        cx_snap = expand_compressed(compressed_snap)[5][0]
        cx_no_snap = expand_compressed(compressed_no_snap)[5][0]

        assert cx_snap > cx_no_snap, (
            "Snap should place crop further right than smoothing alone on cut frame"
        )

    def test_scene_cut_record_is_accurate(self):
        """scene_cuts must list exactly the frames where a snap occurred."""
        bboxes = (
            [make_bbox(100, 180)] * 5
            + [make_bbox(540, 180)] * 5
            + [make_bbox(100, 180)] * 5
        )
        face_scenes = [(0, 4), (5, 9), (10, 14)]
        _, scene_cuts = track_face_crop(
            bboxes,
            video_width=640, video_height=360,
            face_scenes=face_scenes,
        )
        # scene_starts = {0, 5, 10}; frame 0 is the first frame so it triggers
        # the "not initialized" branch, not the snap. Frames 5 and 10 are cuts.
        assert 5 in scene_cuts
        assert 10 in scene_cuts


# ---------------------------------------------------------------------------
# Tests for debounce_speaker_ids
# ---------------------------------------------------------------------------

class TestDebounceSpeakerIds:

    def test_empty_input(self):
        assert debounce_speaker_ids([]) == []

    def test_single_frame(self):
        assert debounce_speaker_ids([1]) == [1]

    def test_single_none_frame(self):
        assert debounce_speaker_ids([None]) == [None]

    def test_all_stable_unchanged(self):
        ids = [0] * 50 + [1] * 50
        assert debounce_speaker_ids(ids, min_hold_frames=10) == ids

    def test_short_run_replaced_by_prev(self):
        """Classic flicker: [0]*50 + [1]*3 + [0]*50 → all 0s."""
        ids = [0] * 50 + [1] * 3 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == [0] * 103

    def test_short_run_at_start_replaced_by_next(self):
        """Short run at beginning with no prev → replaced by next stable."""
        ids = [1] * 3 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == [0] * 53

    def test_none_segments_never_modified(self):
        """None segments pass through unchanged even when surrounded by speakers."""
        ids = [None] * 10 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=15)
        assert result == ids

    def test_none_in_middle_unchanged(self):
        ids = [0] * 20 + [None] * 5 + [1] * 3 + [0] * 20
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        # None stays None; short [1]*3 replaced by prev stable [0]
        assert result[:20] == [0] * 20
        assert result[20:25] == [None] * 5
        assert result[25:28] == [0] * 3   # was [1]*3, replaced by 0
        assert result[28:] == [0] * 20

    def test_short_run_exactly_at_threshold_not_replaced(self):
        """A run of length == min_hold_frames is stable and should not change."""
        ids = [0] * 50 + [1] * 10 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == ids  # [1]*10 is exactly at threshold → stable

    def test_short_run_one_below_threshold_is_replaced(self):
        """A run of length == min_hold_frames - 1 is short and should be replaced."""
        ids = [0] * 50 + [1] * 9 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == [0] * 109

    def test_multiple_short_flickers_all_replaced(self):
        """Multiple short flickers between stable segments all get replaced."""
        ids = [0] * 50 + [1] * 3 + [0] * 50 + [1] * 2 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == [0] * 155

    def test_output_length_preserved(self):
        """Output must always have the same length as input."""
        ids = [0] * 30 + [1] * 5 + [None] * 10 + [2] * 40
        result = debounce_speaker_ids(ids, min_hold_frames=15)
        assert len(result) == len(ids)

    def test_all_none_unchanged(self):
        ids = [None] * 20
        assert debounce_speaker_ids(ids, min_hold_frames=5) == ids

    def test_no_stable_run_short_run_kept(self):
        """If no stable run exists, short runs should be kept as-is."""
        ids = [0] * 3 + [1] * 3
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result == ids  # neither run is stable; no replacement possible

    def test_short_run_flanked_by_none_uses_next(self):
        """
        [None]*5 + [1]*3 + [0]*50 — no non-None prev; should use next stable.
        """
        ids = [None] * 5 + [1] * 3 + [0] * 50
        result = debounce_speaker_ids(ids, min_hold_frames=10)
        assert result[:5] == [None] * 5
        assert result[5:8] == [0] * 3   # [1]*3 replaced by next stable 0
        assert result[8:] == [0] * 50

    def test_docstring_example_1(self):
        """Verify the first docstring example exactly."""
        ids = [0] * 50 + [1] * 3 + [0] * 50
        assert debounce_speaker_ids(ids, min_hold_frames=10) == [0] * 103

    def test_docstring_example_2(self):
        """Verify the second docstring example exactly."""
        ids = [None] * 10 + [0] * 50
        assert debounce_speaker_ids(ids, min_hold_frames=15) == ids
