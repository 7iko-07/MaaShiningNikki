"""甜点防线：在桌布范围内查找任意朝向的猫爪。"""

import struct
import time
from pathlib import Path

import numpy as np
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from utils import logger


# 从三张截图提取的轮廓采样点，原点在爪掌，手臂朝右。每 5 度匹配一次。
def _rotate(points):
    angle = np.deg2rad(np.arange(0, 360, 5))
    c, s = np.cos(angle), np.sin(angle)
    return np.rint(np.array(points) @ np.array([[c, s], [-s, c]]).transpose(2, 0, 1)).astype(int)


_TOES = _rotate([(-45, 0)] + [
    (x, side * y) for side in (-1, 1)
    for x, y in [(-42, 11), (-33, 19), (-34, 28), (-27, 37), (-15, 44), (0, 46), (13, 43)]
])
_ARM = _rotate([(x, side * w) for side in (-1, 1)
                for x, w in [(24, 42), (40, 41), (56, 41), (72, 41), (88, 41),
                             (104, 42), (120, 43), (136, 45), (152, 46)]])
# 手臂末端逐渐透明，计算整只猫爪的外框时也包含这部分。
_OUTLINE = np.concatenate((_TOES, _ARM, _rotate([(178, -32), (190, 0), (178, 32)])), axis=1)


def find_paw(image):
    # 每个 4×4 网格采样四点，保留细棕边，忽略桌布和盘子的粉色线条。
    table = image[185:1095, :720]
    rows, cols = table.shape[0] // 4, table.shape[1] // 4
    b, g, r = table[:rows * 4:2, :cols * 4:2].astype(np.int16).transpose(2, 0, 1)
    edge = ((r >= 178) & (r <= 230) & (r - g >= 26) & (r - g <= 48)
            & (g - b >= 13) & (g - b <= 36))
    fur = (r >= 232) & (g >= 218) & (b >= 208) & (r - b < 30)
    edge = edge.reshape(rows, 2, cols, 2).any(axis=(1, 3))
    fur = fur.reshape(rows, 2, cols, 2).any(axis=(1, 3))

    # 先筛出可能的爪掌，再核对同一朝向的爪趾和两侧手臂。
    center = fur[12:-12, 12:-12]
    outline = np.zeros_like(center, dtype=np.uint8)
    inside = np.zeros_like(outline)

    def sample(mask, radius):
        x, y = 12 + round(dx * radius), 12 + round(dy * radius)
        return mask[y:y + center.shape[0], x:x + center.shape[1]]

    for angle in np.arange(24) * np.pi / 12:
        dx, dy = np.cos(angle), np.sin(angle)
        outline += sample(edge, 10) | sample(edge, 11) | sample(edge, 12)
        inside += sample(fur, 7)
    y, x = np.nonzero(center & (inside >= 20) & (outline >= 10))
    if not x.size:
        return None
    x, y = (x + 12) * 4 + 2, (y + 12) * 4 + 2
    # 轮廓允许一个网格的误差。伸出画面的手臂只比较可见部分。
    padded = np.pad(edge, 1)
    nearby = np.logical_or.reduce([padded[dy:dy + rows, dx:dx + cols]
                                   for dy in range(3) for dx in range(3)])

    def match(template):
        u = (x[:, None, None] + template[:, :, 0]) // 4
        v = (y[:, None, None] + template[:, :, 1]) // 4
        visible = (u >= 0) & (u < cols) & (v >= 0) & (v < rows)
        hits = visible & nearby[v.clip(0, rows - 1), u.clip(0, cols - 1)]
        return hits.sum(axis=2), visible.sum(axis=2)

    toes, _ = match(_TOES)
    arm, visible = match(_ARM)
    score = np.where((toes >= 12) & (arm >= 6) & (arm >= visible * 0.7), toes + arm, 0)
    if not score.any():
        return None
    pos, angle = np.unravel_index(score.argmax(), score.shape)
    points = _OUTLINE[angle] + (x[pos], y[pos] + 185)
    left, top = np.maximum(points.min(axis=0), (0, 185))
    right, bottom = np.minimum(points.max(axis=0), (720, 1095))
    return int(left), int(top), int(right), int(bottom)


def _save_click(image, box, point, index):
    # 调试图循环覆盖，直接写 BGR 位图，避免逐帧压缩影响下一次截图。
    frame = image.copy()
    left, top, right, bottom = box
    x, y = point
    frame[top:bottom, left:left + 3] = frame[top:bottom, right - 3:right] = (0, 230, 0)
    frame[top:top + 3, left:right] = frame[bottom - 3:bottom, left:right] = (0, 230, 0)
    frame[y - 1:y + 2, x - 12:x + 13] = frame[y - 12:y + 13, x - 1:x + 2] = (0, 0, 255)
    height, width = frame.shape[:2]
    header = struct.pack("<2sIHHIIiiHHIIiiII", b"BM", 54 + frame.nbytes, 0, 0, 54,
                         40, width, -height, 1, 24, 0, frame.nbytes, 0, 0, 0, 0)
    path = Path("debug/custom/dessert_defense") / f"paw_{index % 20:02d}.bmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            file.write(header)
            file.write(frame)
        logger.debug(f"甜点防线：框={box}，点击={point}，截图={path}")
    except OSError as exc:
        logger.debug(f"甜点防线：保存点击截图失败，{exc}")


@AgentServer.custom_recognition("dessert_start_ready")
class DessertStartReady(CustomRecognition):
    def analyze(self, context, argv):
        # 上限弹窗没有遮住开始按钮，必须在同一帧确认弹窗消失且开始页可见。
        popup = context.run_recognition("甜点防线上限弹窗", argv.image)
        if popup is None or popup.hit:
            return None
        start = context.run_recognition("甜点防线开始", argv.image)
        return start.box if start and start.hit else None


@AgentServer.custom_action("dessert_defense")
class DessertDefenseAction(CustomAction):
    def run(self, context, argv):
        controller = context.tasker.controller
        deadline = time.monotonic() + 90
        check_page_at = 0
        clicks = 0
        while not context.tasker.stopping and time.monotonic() < deadline:
            capture = controller.post_screencap().wait()
            image = controller.cached_image if capture.succeeded else None
            if image is None or image.shape[0] < 1095 or image.shape[1:] != (720, 3):
                logger.error("甜点防线：无法获取完整画面")
                return False

            box = find_paw(image)
            if box is None and time.monotonic() < check_page_at:
                time.sleep(0.03)
                continue

            # 点击必须在同一帧确认仍在局内；没有猫爪时定期检查页面切换。
            playing = context.run_recognition("甜点防线拦截猫爪", image)
            if playing is None:
                logger.error("甜点防线：无法识别游戏画面")
                return False
            check_page_at = time.monotonic() + 0.3
            if not playing.hit:
                for node in ("甜点防线结算", "甜点防线开始"):
                    result = context.run_recognition(node, image)
                    if result is None:
                        logger.error("甜点防线：无法识别当前页面")
                        return False
                    if result.hit:
                        return not context.tasker.stopping
                continue
            if box is None:
                continue
            if context.tasker.stopping or time.monotonic() >= deadline:
                break
            left, top, right, bottom = box
            point = ((left + right) // 2, (top + bottom) // 2)
            if not controller.post_click(*point).wait().succeeded:
                logger.error("甜点防线：点击猫爪失败")
                return False
            _save_click(image, box, point, clicks)
            clicks += 1
        if not context.tasker.stopping:
            logger.error("甜点防线：等待结算超时")
        return False
