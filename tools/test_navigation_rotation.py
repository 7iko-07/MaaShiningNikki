"""Rotation guard regressions: no capture or click while display settles."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.test_page_navigation import navigation, ROOT, WithoutExitPopupTests
from tools.validate_schema import load_jsonc


class RotationGuardTests(WithoutExitPopupTests):
    def setUp(self):
        super().setUp()
        self.action = navigation.NavigationClickAction()
        self.context = Mock()
        self.context.tasker.stopping = False
        self.now = 0.0

    def advance(self, seconds):
        self.now += seconds

    def shell(self, value):
        return SimpleNamespace(success=True, result=SimpleNamespace(
            success=True, output=f"SurfaceOrientation: {value}"))

    def run_guard(self, values, deadline=15, target_directions=()):
        values = iter(values)
        last = [0]

        def query(*args, **kwargs):
            last[0] = next(values, last[0])
            timeout = kwargs["pipeline_override"]["导航查询屏幕方向"]["action"]["param"]["shell_timeout"]
            self.assertLessEqual(timeout, max(1, int((min(12, deadline) - self.now) * 1000)))
            self.advance(0.05)
            return self.shell(last[0])

        self.context.run_action.side_effect = query
        with patch.object(navigation.time, "monotonic", side_effect=lambda: self.now), \
             patch.object(navigation.time, "sleep", side_effect=self.advance):
            result = self.action._wait_screen_direction(self.context, deadline, target_directions)
        self.context.tasker.controller.post_screencap.assert_not_called()
        self.context.tasker.controller.post_connection.assert_not_called()
        self.context.run_action_direct.assert_not_called()
        return result

    def test_waits_for_one_landscape_orientation_half_second(self):
        self.assertEqual(self.run_guard([0, 0, 1]), 1)
        self.assertGreaterEqual(self.now, 0.85)
        self.assertLess(self.now, 1)

    def test_portrait_resets_stability(self):
        self.assertEqual(self.run_guard([1, 1, 1, 0, 1]), 1)
        self.assertGreaterEqual(self.now, 1.15)

    def test_change_between_landscape_directions_resets_stability(self):
        self.assertEqual(self.run_guard([1, 1, 1, 3]), 3)
        self.assertGreaterEqual(self.now, 1)

    def test_stable_portrait_allows_fresh_homepage_check(self):
        self.assertEqual(self.run_guard([0]), 0)
        self.assertGreaterEqual(self.now, .5)
        self.assertLess(self.now, 1)

    def test_source_is_not_accepted_after_rotation_starts(self):
        self.assertIsNone(self.run_guard([1, 0, 1], target_directions=(0, 2)))

    def test_unstable_direction_times_out_without_resuming_capture(self):
        self.assertIsNone(self.run_guard([0, 1] * 60))
        self.assertLessEqual(self.now, 12.05)

    def test_click_deadline_is_shared_and_cannot_return_late_success(self):
        self.assertIsNone(self.run_guard([1], deadline=0.45))
        self.assertLessEqual(self.now, 0.5)

    def test_cancellation_does_not_query(self):
        self.context.tasker.stopping = True
        self.assertIsNone(self.action._wait_screen_direction(self.context, 15))
        self.context.run_action.assert_not_called()

    def test_failed_missing_ambiguous_and_exception_query_stop(self):
        cases = [None, SimpleNamespace(success=False),
                 SimpleNamespace(success=True, result=SimpleNamespace(success=False)),
                 self.shell("unknown"), self.shell("1\nSurfaceOrientation: 3")]
        for result in cases:
            with self.subTest(result=result):
                self.context.run_action.return_value = result
                self.assertIsNone(self.action._wait_screen_direction(self.context, navigation.time.monotonic() + 15))
        self.context.run_action.side_effect = RuntimeError("shell failed")
        self.assertIsNone(self.action._wait_screen_direction(self.context, navigation.time.monotonic() + 15))

    def simulate_entry(self, arrive_after=None, source=lambda t: True,
                       button=lambda t: True, loading=lambda t: False, orientation="landscape"):
        clicks, captures = [], []
        source_shape, target_shape = (1280, 720, 3), (720, 1280, 3)
        source_direction, target_direction = 0, 1
        if orientation == "portrait":
            source_shape, target_shape = target_shape, source_shape
            source_direction, target_direction = target_direction, source_direction
        controller = self.context.tasker.controller
        controller.post_connection.return_value.wait.return_value = SimpleNamespace(succeeded=True)
        controller.cached_image = SimpleNamespace(shape=target_shape)
        self.context.run_action.side_effect = lambda *a, **kw: self.shell(
            target_direction if arrive_after is not None and len(clicks) >= arrive_after else source_direction)
        self.context.run_recognition.side_effect = lambda name, image: SimpleNamespace(
            hit=button(image.time), box=SimpleNamespace(x=int(image.time * 100), y=20, w=30, h=40))

        def capture(ctx):
            captures.append(self.now)
            return SimpleNamespace(
                shape=target_shape if controller.post_connection.called else source_shape, time=self.now)

        def capture_after_reconnect():
            controller.cached_image = capture(self.context)
            return SimpleNamespace(succeeded=True)

        controller.post_screencap.return_value.wait.side_effect = capture_after_reconnect

        def click(kind, params):
            clicks.append((self.now, params.target))
            return SimpleNamespace(success=True)

        def recognize(ctx, image, node):
            return controller.post_connection.called if node == "dream" else source(image.time)

        self.context.run_action_direct.side_effect = click
        with patch.object(navigation.time, "monotonic", side_effect=lambda: self.now), \
             patch.object(navigation.time, "sleep", side_effect=self.advance), \
             patch.object(navigation.PageNavigateAction, "_screencap", side_effect=capture), \
             patch.object(navigation.PageNavigateAction, "_recognize", side_effect=recognize), \
             patch.object(navigation.PageNavigateAction, "_intermediate_reason",
                          side_effect=lambda ctx, image, nodes: "loading" if loading(image.time) else ""):
            ok = self.action.run(self.context, SimpleNamespace(
                node_name="entry", custom_action_param=json.dumps({
                    "source_nodes": ["home"], "target_nodes": ["dream"], "target_orientation": orientation})))
        return ok, clicks, captures

    def test_failed_first_entry_retries_each_second_with_fresh_box(self):
        ok, clicks, captures = self.simulate_entry(arrive_after=2)
        self.assertTrue(ok)
        self.assertEqual(len(clicks), 2)
        self.assertAlmostEqual(clicks[1][0] - clicks[0][0], 1)
        self.assertNotEqual(clicks[0][1], clicks[1][1])
        self.assertEqual(len(captures), 3)
        self.assertLess(self.now, 15)
        self.context.tasker.controller.post_connection.assert_called_once()

    def test_unchanged_home_has_three_clicks_and_one_fifteen_second_budget(self):
        ok, clicks, captures = self.simulate_entry()
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 3)
        for i in range(1, 3):
            self.assertAlmostEqual(clicks[i][0] - clicks[i - 1][0], 1)
        self.assertEqual(len(captures), 15)
        self.assertEqual(self.now, 15)
        self.context.tasker.controller.post_connection.assert_not_called()

    def test_loading_prevents_retry(self):
        ok, clicks, _ = self.simulate_entry(loading=lambda t: t >= 1)
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 1)
        self.assertEqual(self.now, 15)

    def test_exit_reconnects_once_after_portrait_stabilizes(self):
        ok, clicks, captures = self.simulate_entry(arrive_after=1, orientation="portrait")
        self.assertTrue(ok)
        self.assertEqual(len(clicks), 1)
        self.assertEqual(len(captures), 2)
        self.context.tasker.controller.post_connection.assert_called_once()

    def test_leaving_homepage_prevents_retry(self):
        ok, clicks, _ = self.simulate_entry(source=lambda t: t < 1)
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 1)

    def test_missing_entry_prevents_retry(self):
        ok, clicks, _ = self.simulate_entry(button=lambda t: t < 1)
        self.assertFalse(ok)
        self.assertEqual(len(clicks), 1)

    def test_direction_guard_precedes_capture_and_landscape_reconnect(self):
        events = []
        argv = SimpleNamespace(node_name="entry", custom_action_param=json.dumps({
            "source_nodes": ["home"], "target_nodes": ["dream"], "target_orientation": "landscape"}))
        source = SimpleNamespace(name="home", shape=(1280, 720, 3))
        target = SimpleNamespace(name="dream", shape=(720, 1280, 3))
        self.context.run_recognition.return_value = SimpleNamespace(
            hit=True, box=SimpleNamespace(x=1, y=2, w=3, h=4))

        def screenshot(*args):
            events.append("capture")
            return source

        def click(*args):
            events.append("click")
            return SimpleNamespace(success=True)

        def guard(*args):
            events.append("guard")
            return 1 if "click" in events else 0

        def refresh(*args):
            events.append("refresh")
            return target

        self.context.run_action_direct.side_effect = click
        with patch.object(navigation.PageNavigateAction, "_screencap", side_effect=screenshot), \
             patch.object(navigation.PageNavigateAction, "_recognize", side_effect=lambda ctx, image, node: image.name == node), \
             patch.object(navigation.PageNavigateAction, "_intermediate_reason", return_value=""), \
             patch.object(self.action, "_wait_screen_direction", side_effect=guard), \
             patch.object(self.action, "_refresh_rotated_capture", side_effect=refresh):
            self.assertTrue(self.action.run(self.context, argv))
        self.assertEqual(events, ["guard", "capture", "click", "guard", "refresh"])

    def test_refresh_reconnects_before_capturing_new_dimensions(self):
        events = []
        controller = self.context.tasker.controller
        controller.post_connection.return_value.wait.side_effect = lambda: (
            events.append("reconnect") or SimpleNamespace(succeeded=True))
        controller.post_screencap.return_value.wait.side_effect = lambda: (
            events.append("capture") or SimpleNamespace(succeeded=True))
        controller.cached_image = SimpleNamespace(shape=(720, 1280, 3))
        self.assertIs(self.action._refresh_rotated_capture(
            self.context, navigation.time.monotonic() + 15, "landscape"), controller.cached_image)
        self.assertEqual(events, ["reconnect", "capture"])

    def test_failed_reconnect_never_captures(self):
        controller = self.context.tasker.controller
        controller.post_connection.return_value.wait.return_value = SimpleNamespace(succeeded=False)
        self.assertIsNone(self.action._refresh_rotated_capture(
            self.context, navigation.time.monotonic() + 15, "landscape"))
        controller.post_screencap.assert_not_called()

    def test_landscape_arrival_does_not_repeat_entry_or_reconnect(self):
        argv = SimpleNamespace(node_name="entry", custom_action_param=json.dumps({
            "source_nodes": ["home"], "target_nodes": ["dream"], "target_orientation": "landscape"}))
        source = SimpleNamespace(shape=(1280, 720, 3))
        target = SimpleNamespace(shape=(720, 1280, 3))
        self.context.run_recognition.return_value = SimpleNamespace(
            hit=True, box=SimpleNamespace(x=1, y=2, w=3, h=4))
        self.context.run_action_direct.return_value = SimpleNamespace(success=True)
        with patch.object(navigation.time, "monotonic", side_effect=lambda: self.now), \
             patch.object(navigation.time, "sleep", side_effect=self.advance), \
             patch.object(navigation.PageNavigateAction, "_screencap", side_effect=[source, target, target]), \
             patch.object(navigation.PageNavigateAction, "_recognize", side_effect=lambda ctx, image, node: node == "home" or self.now >= 2), \
             patch.object(navigation.PageNavigateAction, "_intermediate_reason", return_value=""), \
             patch.object(self.action, "_wait_screen_direction", side_effect=[0, 1]) as guard, \
             patch.object(self.action, "_refresh_rotated_capture", return_value=target) as refresh:
            self.assertTrue(self.action.run(self.context, argv))
        self.assertEqual(self.context.run_action_direct.call_count, 1)
        self.assertEqual(guard.call_count, 2)
        refresh.assert_called_once()

    def test_failed_or_wrong_direction_capture_cannot_pass_refresh(self):
        controller = self.context.tasker.controller
        controller.post_connection.return_value.wait.return_value = SimpleNamespace(succeeded=True)
        landscape = SimpleNamespace(shape=(720, 1280, 3))
        portrait = SimpleNamespace(shape=(1280, 720, 3))
        for succeeded, image, orientation in ((False, landscape, "landscape"), (True, portrait, "landscape"),
                                              (True, landscape, "portrait"), (True, None, "landscape")):
            with self.subTest(succeeded=succeeded, image=image, orientation=orientation):
                controller.post_screencap.return_value.wait.return_value = SimpleNamespace(succeeded=succeeded)
                controller.cached_image = image
                self.assertIsNone(self.action._refresh_rotated_capture(
                    self.context, navigation.time.monotonic() + 15, orientation))

    def test_reconnect_past_deadline_never_captures(self):
        controller = self.context.tasker.controller
        def slow_connection():
            self.now = 16
            return SimpleNamespace(succeeded=True)
        controller.post_connection.return_value.wait.side_effect = slow_connection
        with patch.object(navigation.time, "monotonic", side_effect=lambda: self.now):
            self.assertIsNone(self.action._refresh_rotated_capture(self.context, 15, "landscape"))
        controller.post_screencap.assert_not_called()

    def test_capture_past_deadline_cannot_report_late_arrival(self):
        argv = SimpleNamespace(node_name="entry", custom_action_param=json.dumps({
            "source_nodes": ["home"], "target_nodes": ["dream"]}))
        def slow_capture(*args):
            self.now = 31
            return "dream"
        with patch.object(navigation.time, "monotonic", side_effect=lambda: self.now), \
             patch.object(navigation.PageNavigateAction, "_screencap", side_effect=slow_capture), \
             patch.object(navigation.PageNavigateAction, "_recognize", return_value=True) as recognize:
            self.assertFalse(self.action.run(self.context, argv))
        recognize.assert_not_called()
        self.context.run_action_direct.assert_not_called()

    def test_guard_failure_stops_without_another_capture_or_retry(self):
        argv = SimpleNamespace(node_name="entry", custom_action_param=json.dumps({
            "source_nodes": ["home"], "target_nodes": ["dream"], "target_orientation": "landscape"}))
        self.context.run_recognition.return_value = SimpleNamespace(
            hit=True, box=SimpleNamespace(x=1, y=2, w=3, h=4))
        self.context.run_action_direct.return_value = SimpleNamespace(success=True)
        with patch.object(navigation.PageNavigateAction, "_screencap", return_value=SimpleNamespace(
                shape=(1280, 720, 3))) as cap, \
             patch.object(navigation.PageNavigateAction, "_recognize", side_effect=lambda ctx, image, node: node == "home"), \
             patch.object(navigation.PageNavigateAction, "_intermediate_reason", return_value=""), \
             patch.object(self.action, "_wait_screen_direction", side_effect=[0, None]):
            self.assertFalse(self.action.run(self.context, argv))
        cap.assert_called_once()
        self.context.run_action_direct.assert_called_once()

    def test_only_dream_entry_and_exit_enable_rotation_and_shell_has_no_successors(self):
        nodes = load_jsonc(ROOT / "assets/resource/pipeline/navigation.json")
        guarded = {}
        for name, node in nodes.items():
            action = node.get("action")
            if isinstance(action, dict):
                orientation = action.get("param", {}).get("custom_action_param", {}).get("target_orientation")
                if orientation:
                    guarded[name] = orientation
        self.assertEqual(guarded, {"导航识别并点击织梦空间": "landscape", "导航退出织梦空间": "portrait"})
        self.assertNotIn("next", nodes["导航查询屏幕方向"])


if __name__ == "__main__":
    unittest.main()
