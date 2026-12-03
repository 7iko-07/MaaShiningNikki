import json
import re
import time
from collections import deque

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context
from maa.pipeline import JClick
from utils import logger


DEFAULT_PAGES = {
    "独自": ["导航在独自页面"],
    "主页面": ["是否是主页面"],
    "名片": ["导航在名片页面"],
    "设计中心": ["导航在设计中心页面"],
    "美甲": ["导航在美甲页面"],
    "制衣": ["导航在制衣页面"],
    "情报屋": ["导航在情报屋页面"],
    "结伴": ["导航在结伴页面"],
    "联盟": ["导航在联盟页面"],
    "入夜派对": ["导航在入夜派对页面"],
    "入夜派对说明": ["入夜派对点击前往派对"],
    "回家": ["导航在回家页面"],
    "织梦空间": ["导航在织梦空间页面"],
    "邮件": ["导航在邮件页面"],
    "好友": ["导航在好友页面"],
    "福利": ["导航在福利页面"],
    "任务": ["导航在任务页面"],
    "竞技场": ["导航在竞技场页面"],
    "搭配评选赛": ["导航在搭配评选赛页面"],
    "美甲采购": ["导航在美甲采购页面"],
    "美甲我的店铺": ["导航在美甲我的店铺页面"],
    "美甲评价": ["导航在美甲评价页面"],
    "美甲投稿征集": ["导航在美甲此刻投稿页面"],
    "商城": ["导航在商城页面"],
    "心阶": ["导航在心阶页面"],
    "心之门": ["导航在心之门页面"],
    "时空回廊": ["导航在时空回廊页面"],
    "主线故事": ["导航在主线故事页面"]
}

DEFAULT_ROUTES = [
    {"from": "主页面", "to": "名片", "tasks": ["导航点击名片入口"]},
    {"from": "主页面", "to": "设计中心", "tasks": ["导航确保底部菜单打开", "导航点击设计中心入口"]},
    {"from": "主页面", "to": "回家", "tasks": ["导航确保底部菜单打开", "导航点击回家入口"]},
    {"from": "主页面", "to": "织梦空间", "tasks": ["导航确保底部菜单打开", "导航点击织梦空间入口"]},
    {"from": "织梦空间", "to": "主页面", "tasks": ["导航退出织梦空间"]},
    {"from": "设计中心", "to": "美甲", "tasks": ["导航点击美甲"]},
    {"from": "设计中心", "to": "制衣", "tasks": ["导航点击制衣引导"]},
    {"from": "设计中心", "to": "情报屋", "tasks": ["导航点击情报屋"]},
    {"from": "主页面", "to": "结伴", "tasks": ["导航确保底部菜单打开", "导航点击开始旅程入口", "导航点击结伴"]},
    {"from": "主页面", "to": "联盟", "tasks": ["导航确保侧边菜单打开", "导航点击联盟入口"]},
    {"from": "联盟", "to": "入夜派对说明", "tasks": ["入夜派对点击入口"]},
    {"from": "入夜派对说明", "to": "入夜派对", "tasks": ["入夜派对点击前往派对"]},
    {"from": "入夜派对", "to": "联盟", "tasks": ["导航点击返回"]},
    {"from": "主页面", "to": "邮件", "tasks": ["导航确保侧边菜单打开", "导航点击邮件入口"]},
    {"from": "主页面", "to": "好友", "tasks": ["导航确保侧边菜单打开", "导航点击好友入口"]},
    {"from": "主页面", "to": "福利", "tasks": ["导航确保侧边菜单打开", "导航点击福利入口"]},
    {"from": "主页面", "to": "任务", "tasks": ["导航确保侧边菜单打开", "导航点击任务入口"]},
    {"from": "主页面", "to": "商城", "tasks": ["导航确保侧边菜单打开", "导航点击商城入口"]},
    {"from": "主页面", "to": "独自", "tasks": ["导航确保底部菜单打开", "导航点击开始旅程入口", "导航确保独自页面"]},
    {"from": "独自", "to": "结伴", "tasks": ["导航点击结伴"]},
    {"from": "结伴", "to": "独自", "tasks": ["导航点击独自"]},
    {"from": "独自", "to": "竞技场", "tasks": ["导航点击钻石竞技场"]},
    {"from": "独自", "to": "主线故事", "tasks": ["导航点击主线故事"]},
    {"from": "独自", "to": "时空回廊", "tasks": ["导航点击时空回廊"]},
    {"from": "独自", "to": "心阶", "tasks": ["导航点击心阶"]},
    {"from": "竞技场", "to": "独自", "tasks": ["导航点击返回"]},
    {"from": "主线故事", "to": "独自", "tasks": ["导航主线返回独自"]},
    {"from": "时空回廊", "to": "独自", "tasks": ["导航点击返回"]},
    {"from": "心阶", "to": "独自", "tasks": ["导航点击返回"]},
    {"from": "搭配评选赛", "to": "独自", "tasks": ["导航点击返回"]},
    {"from": "主页面", "to": "心之门", "tasks": ["导航点击心之门入口"]},
    {
        "from": "独自",
        "to": "搭配评选赛",
        "tasks": ["导航点击搭配评选赛"],
    },
    {"from": "美甲", "to": "美甲采购", "tasks": ["导航点击前往美甲采购"]},
    {"from": "美甲采购", "to": "美甲", "tasks": ["导航点击返回"]},
    {"from": "美甲", "to": "美甲我的店铺", "tasks": ["导航点击我的店铺"]},
    {"from": "美甲我的店铺", "to": "美甲", "tasks": ["导航点击返回"]},
    {"from": "美甲", "to": "美甲评价", "tasks": ["导航点击此刻投稿", "导航点击浏览点赞"]},
    {"from": "美甲", "to": "美甲投稿征集", "tasks": ["导航点击此刻投稿"]},
    {"from": "美甲投稿征集", "to": "美甲", "tasks": ["导航点击返回"]},
    {"from": "美甲", "to": "设计中心", "tasks": ["导航点击返回"]},
    {"from": "制衣", "to": "设计中心", "tasks": ["导航点击返回"]},
    {"from": "情报屋", "to": "设计中心", "tasks": ["导航点击返回"]},
]

DEFAULT_ALIASES = {
    "此刻投稿": "美甲投稿征集",
    "首页": "主页面",
    "主页": "主页面",
    "主界面": "主页面",
    "设计": "设计中心",
    "制作目标服装": "制衣",
    "目标服装": "制衣",
    "情报": "情报屋",
    "家园": "回家",
    "一键领取": "任务",
    "每日任务": "任务",
    "商店": "商城",
    "联盟页面": "联盟",
    "结伴页面": "结伴",
    "分享": "时空回廊",
    "独自页面": "独自",
    "钻石竞技场": "竞技场",
    "忆海心阶": "心阶",
}

DEFAULT_WAIT_RECOGNITIONS = ["在加载页面", "在接受投稿页面", "导航在空白页面"]
PLAYER_CARD_NODE = "玩家名片页面点击空白"
DEFAULT_FALLBACK_STEPS = [PLAYER_CARD_NODE, "点击返回", "点击体力用尽确定", "主页点击esc", "点击OK-竞技场", "点击esc"]
DEFAULT_DETECTION_HUBS = ["主页面", "独自", "设计中心", "结伴"]
EXIT_CONFIRM_NODE = "关闭退出游戏确认弹窗"
DREAMWEAVER_LOADING = "织梦空间专属加载中"
DREAMWEAVER_HOME = "导航在织梦空间页面"
DREAMWEAVER_RETURN_PAGES = (
    DREAMWEAVER_HOME, "七日妙想页面", "七日制衣面料选择", "七日制衣作品页", "七日制衣切换部位",
)


def _image_orientation(image):
    shape = getattr(image, "shape", ())
    if len(shape) < 2 or shape[0] == shape[1]:
        return None
    return "landscape" if shape[1] > shape[0] else "portrait"


class ExitConfirmError(RuntimeError):
    pass


class PlayerCardRecoveryError(RuntimeError):
    pass


@AgentServer.custom_action("page_navigate")
class PageNavigateAction(CustomAction):
    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        try:
            return self._navigate(context, argv)
        except (ExitConfirmError, PlayerCardRecoveryError) as exc:
            logger.debug(f"page_navigate: {exc}")
            logger.error("页面切换失败")
            return False
        except TimeoutError as exc:
            logger.debug(f"page_navigate: {exc}")
            logger.warning("页面切换：等待页面超时")
            return False

    def _navigate(self, context, argv):
        params = json.loads(argv.custom_action_param) if argv.custom_action_param else {}
        if params.get("ignore_background_download"):
            context = context.clone()
            if not context.override_pipeline({
                "在加载页面": {
                    "recognition": {"type": "Or", "param": {"any_of": ["在阻塞加载页面"]}},
                },
            }):
                return False
        target_page = self._normalize_page(
            self._get_first_param(params, "target", "target_page", "目标页面"),
            params,
        )
        if not target_page:
            logger.debug("page_navigate: missing target page")
            logger.error("页面切换：未设置目标页面")
            return False

        pages = self._build_pages(params)
        routes = self._build_routes(params)
        if target_page not in pages:
            logger.debug(f"page_navigate: unknown target page {target_page!r}")
            logger.error("页面切换：目标页面配置无效")
            return False
        ordered_pages = self._build_detection_order(pages, routes, target_page)

        retry_detect = self._as_int(params.get("retry_detect"), 1)
        retry_delay = self._as_float(params.get("retry_delay"), 1)
        wait_nodes = self._build_wait_nodes(params)
        fallback_steps = self._build_fallback_steps(params)
        wait_timeout = self._as_float(params.get("wait_timeout"), 15.0)
        wait_interval = max(0.1, self._as_float(params.get("wait_interval"), 0.25))
        max_steps = self._as_int(params.get("max_steps"), 30)
        current_page = None

        for step_index in range(max(1, max_steps)):
            # A completed route already confirmed its destination on fresh images.
            # Detect again only at entry or after an unverified fallback action.
            if current_page is None:
                current_page = self._detect_current_page(
                    context,
                    pages,
                    retry=retry_detect,
                    retry_delay=retry_delay,
                    ordered_pages=ordered_pages,
                    target_page=target_page,
                    timeout=wait_timeout,
                    interval=wait_interval,
                    wait_nodes=wait_nodes,
                )
                if context.tasker.stopping:
                    return False

            logger.debug(
                f"page_navigate: step={step_index + 1}/{max_steps}, "
                f"current={current_page}, target={target_page}"
            )
            if current_page == target_page:
                return self._wait_for_page(
                    context, pages[target_page], target_page, wait_nodes,
                    wait_timeout, wait_interval, initial_ready=True,
                )

            path = self._shortest_path(routes, current_page, target_page) if current_page else []
            if path:
                logger.debug(
                    "page_navigate: path="
                    + " -> ".join([current_page] + [edge["to"] for edge in path])
                )
                edge = path[0]
                route_context = context
                if "导航点击返回" in edge["tasks"]:
                    # Return buttons look alike on multiple pages. Keep the guard local.
                    route_context = context.clone()
                    if not route_context.override_pipeline({"导航点击返回": {"action": {
                        "type": "Custom", "param": {
                            "custom_action": "navigation_click",
                            "custom_action_param": {
                                "source_nodes": pages[current_page],
                                "target_nodes": pages[edge["to"]],
                            },
                        },
                    }}}):
                        return False
                for task_index, task_name in enumerate(edge["tasks"]):
                    if not self._run_task(route_context, task_name):
                        logger.debug(f"page_navigate: route task failed: {task_name!r}")
                        logger.error("页面切换：前往目标页面失败")
                        return False
                    # Keep guards between tasks; the final task is guarded by
                    # the two-observation destination wait below.
                    if task_index < len(edge["tasks"]) - 1 and not self._wait_while_intermediate(
                        context,
                        wait_nodes=wait_nodes,
                        timeout=wait_timeout,
                        interval=wait_interval,
                    ):
                        return False
                if not self._wait_for_page(
                    context, pages[edge["to"]], edge["to"], wait_nodes,
                    wait_timeout, wait_interval,
                ):
                    return False
                current_page = edge["to"]
                if current_page == target_page:
                    return True
                continue

            if current_page:
                logger.debug(f"page_navigate: no route from {current_page} to {target_page}")
                logger.warning("页面切换：当前页面无法直接前往目标页面")
            else:
                logger.debug("page_navigate: no target-reachable page matched; trying fallback")

            if not self._run_fallback_step(
                context, fallback_steps, wait_nodes, wait_timeout, wait_interval,
                target_nodes=pages[target_page],
            ):
                logger.debug("page_navigate: no fallback step matched current screen")
                logger.error("页面切换：无法确认当前页面")
                return False
            current_page = None

        logger.debug(f"page_navigate: exceeded maximum steps ({max_steps})")
        logger.error("页面切换：多次尝试后仍未到达目标页面")
        return False

    def _wait_for_page(self, context, nodes, page, wait_nodes, timeout, interval,
                       initial_ready=False):
        """Require two fresh, non-loading observations before the next route edge."""
        started = time.monotonic()
        deadline = started + max(0, timeout)
        # Entry detection has already checked its fresh image for loading and
        # modals. Count that target hit once; route arrivals still start at zero.
        hits = int(initial_ready)
        if initial_ready:
            time.sleep(min(max(0.1, interval), max(0, deadline - time.monotonic())))
        while True:
            if context is not None and context.tasker.stopping:
                return False
            image = self._screencap(context)
            image, dismissed = self._dismiss_exit_confirm(context, image, deadline, interval)
            if dismissed:
                hits = 0
            ready = not self._intermediate_reason(context, image, wait_nodes)
            ready = ready and any(self._recognize(context, image, node) for node in nodes)
            if context is not None and context.tasker.stopping:
                return False
            hits = hits + 1 if ready else 0
            if hits >= 2 and time.monotonic() < deadline:
                logger.debug(f"page_navigate: ready page={page}, elapsed={time.monotonic() - started:.3f}s")
                return True
            if time.monotonic() >= deadline:
                logger.debug(f"page_navigate: destination timeout page={page}, nodes={nodes}, elapsed={time.monotonic() - started:.3f}s")
                logger.error("页面切换：等待目标页面超时")
                return False
            time.sleep(min(max(0.1, interval), max(0, deadline - time.monotonic())))

    def _run_fallback_step(self, context, fallback_steps, wait_nodes=None, timeout=15, interval=.25,
                           target_nodes=None):
        # Detection can take several seconds. Check loading again on the image
        # used for the fallback, rather than trusting the pre-detection screen.
        wait_nodes = DEFAULT_WAIT_RECOGNITIONS if wait_nodes is None else wait_nodes
        deadline = time.monotonic() + max(0, timeout)
        waited = False
        while True:
            if context.tasker.stopping:
                return False
            image = self._screencap(context)
            image, dismissed = self._dismiss_exit_confirm(context, image, deadline, interval)
            if dismissed:
                # Closing the modal may reveal a routable page. Do not immediately
                # run another fallback Esc against the newly exposed homepage.
                return True
            if not self._intermediate_reason(context, image, wait_nodes):
                if waited:
                    # Loading may have reached the destination. Let the caller
                    # identify the new page before selecting a fallback action.
                    return True
                break
            if time.monotonic() >= deadline:
                logger.debug("page_navigate: loading timeout before fallback")
                logger.warning("页面切换：游戏加载超时")
                return False
            waited = True
            time.sleep(min(interval, max(0, deadline - time.monotonic())))
        # The screen may have reached the target while the page scan was running.
        # Yield to the caller for fresh detection and confirmation, without a click.
        if any(self._recognize(context, image, node) for node in target_nodes or []):
            logger.debug("page_navigate: target seen before fallback; confirming on next scan")
            return True
        if _image_orientation(image) == "landscape":
            returned = self._return_from_dreamweaver_subpage(context, image, deadline, interval, wait_nodes)
            if returned is not None:
                return returned
        for task_name in fallback_steps:
            if context.tasker.stopping:
                return False
            if task_name == PLAYER_CARD_NODE and "导航在名片页面" in (target_nodes or []):
                continue
            if task_name == "点击返回":
                result = context.run_recognition(task_name, image)
                if result is None or not result.hit:
                    continue
                box = result.box
                if box is None or box.w <= 0 or box.h <= 0:
                    logger.debug("page_navigate: fallback return has invalid recognition box")
                    logger.warning("页面切换：无法定位返回按钮")
                    continue
                if context.tasker.stopping:
                    return False
                logger.debug(f"page_navigate: running fallback step {task_name!r}")
                started = time.monotonic()
                # A local DirectHit carries the box already recognised above;
                # it is not a page-readiness shortcut. Keep the existing action
                # and delays. run_action(Custom) has no valid reco_id in the
                # installed Python SDK, so it cannot dispatch its callback.
                task = context.clone().run_task(
                    task_name, pipeline_override={task_name: {
                        "recognition": "DirectHit",
                        "action": {"param": {"target": [box.x, box.y, box.w, box.h]}},
                        "pre_delay": 0,
                    }},
                )
                success = task is not None and task.status.succeeded
                logger.debug(f"page_navigate: task={task_name}, success={success}")
                if success:
                    return True
                # Once a matched action fails, do not try a different button on
                # the stale pre-action image.
                return False
            if not self._recognize(context, image, task_name):
                continue
            logger.debug(f"page_navigate: running fallback step {task_name!r}")
            if self._run_task(context, task_name):
                return True
            if task_name == PLAYER_CARD_NODE:
                return False
            logger.debug(f"page_navigate: fallback step failed: {task_name!r}")
            logger.warning("页面切换：返回操作失败")
        return False

    def _return_from_dreamweaver_subpage(self, context, image, deadline, interval, wait_nodes):
        wait_nodes = [*wait_nodes, DREAMWEAVER_LOADING]
        if self._recognize(context, image, DREAMWEAVER_LOADING):
            remaining = deadline - time.monotonic()
            return remaining > 0 and self._wait_while_intermediate(context, wait_nodes, remaining, interval)

        def page(frame):
            return next((node for node in DREAMWEAVER_RETURN_PAGES if self._recognize(context, frame, node)), None)

        source = page(image)
        if source is None:
            return None
        if source == DREAMWEAVER_HOME:
            return True  # The caller can now take the explicit route to the portrait homepage.

        result = context.run_recognition("七日分享返回按钮", image)
        box = result.box if result and result.hit else None
        if box is None or box.w <= 0 or box.h <= 0:
            logger.error("织梦空间：未找到返回按钮")
            return False
        if context.tasker.stopping or time.monotonic() >= deadline:
            return False
        action = context.run_action_direct("Click", JClick(target=(box.x + box.w // 2, box.y + box.h // 2)))
        if not action or not action.success:
            logger.error("织梦空间：点击返回失败")
            return False

        previous = None
        while not context.tasker.stopping and time.monotonic() < deadline:
            image = self._screencap(context)
            if image is None:
                logger.error("织梦空间：获取返回画面失败")
                return False
            current = None
            if _image_orientation(image) == "landscape" and not self._intermediate_reason(context, image, wait_nodes):
                current = page(image)
            if time.monotonic() >= deadline or context.tasker.stopping:
                return False
            if current and current != source and current == previous:
                logger.debug(f"page_navigate: returned within dreamweaver: {source} -> {current}")
                return True
            previous = current
            time.sleep(min(interval, max(0, deadline - time.monotonic())))
        if not context.tasker.stopping:
            logger.error("织梦空间：等待返回后页面超时")
        return False

    def _wait_while_intermediate(
        self,
        context,
        wait_nodes,
        timeout,
        interval,
    ):
        if timeout <= 0:
            return True

        deadline = time.monotonic() + timeout
        waited = False
        while time.monotonic() < deadline:
            image = self._screencap(context)
            image, _ = self._dismiss_exit_confirm(context, image, deadline, interval)
            reason = self._intermediate_reason(
                context,
                image,
                wait_nodes=wait_nodes,
            )
            if not reason:
                if waited:
                    logger.debug("page_navigate: intermediate page finished")
                return True

            waited = True
            logger.debug(f"page_navigate: waiting intermediate page: {reason}")
            time.sleep(interval)

        logger.debug("page_navigate: intermediate page wait timeout")
        logger.warning("页面切换：等待页面超时")
        return False

    def _intermediate_reason(self, context, image, wait_nodes):
        for node_name in wait_nodes:
            if self._recognize(context, image, node_name):
                return node_name

        return ""

    def _build_detection_order(self, pages, routes, target_page):
        """Keep only pages that can reach the target through the merged routes."""
        incoming = {}
        for route in routes:
            incoming.setdefault(route["to"], []).append(route["from"])
        reachable = {target_page}
        queue = deque([target_page])
        while queue:
            for source in incoming.get(queue.popleft(), []):
                if source not in reachable:
                    reachable.add(source)
                    queue.append(source)

        candidates = [target_page]
        candidates.extend(route["from"] for route in routes if route["to"] == target_page)
        candidates.extend(DEFAULT_DETECTION_HUBS)
        candidates.extend(pages)
        return list(dict.fromkeys(page for page in candidates if page in pages and page in reachable))

    def _detect_current_page(self, context: Context, pages, retry, retry_delay, ordered_pages, target_page,
                             timeout=15, interval=.25, wait_nodes=()):
        deadline = time.monotonic() + max(0, timeout)
        for attempt in range(max(1, retry)):
            started = time.monotonic()
            while True:
                if context is not None and context.tasker.stopping:
                    return None
                image = self._screencap(context)
                image, _ = self._dismiss_exit_confirm(context, image, deadline, interval)
                reason = self._intermediate_reason(context, image, wait_nodes)
                if time.monotonic() >= deadline:
                    raise TimeoutError("入口页面检查超时")
                if not reason:
                    # An accidental avatar click can expose the card during a
                    # return. Close it before scanning unrelated page candidates.
                    if (target_page != "名片" and "主页面" in ordered_pages
                            and self._recognize(context, image, PLAYER_CARD_NODE)):
                        if context.tasker.stopping or time.monotonic() >= deadline:
                            raise PlayerCardRecoveryError("名片恢复已取消或超时")
                        if not self._run_task(context, PLAYER_CARD_NODE):
                            raise PlayerCardRecoveryError("关闭名片或确认主页失败")
                        return "主页面"
                    break
                logger.debug(f"page_navigate: waiting intermediate page: {reason}")
                time.sleep(min(max(.1, interval), max(0, deadline - time.monotonic())))
            checked_nodes = set()
            detected = None
            landscape = _image_orientation(image) == "landscape"
            for page_name in ordered_pages:
                for node_name in pages[page_name]:
                    if node_name in checked_nodes or (node_name == DREAMWEAVER_HOME and not landscape):
                        continue
                    checked_nodes.add(node_name)
                    if self._recognize(context, image, node_name):
                        detected = page_name
                        break
                if detected is not None:
                    break
            logger.debug(
                f"page_navigate: target={target_page}, candidates={len(ordered_pages)}/{len(pages)}, "
                f"checked_nodes={len(checked_nodes)}, detected={detected}, "
                f"attempt={attempt + 1}, elapsed={time.monotonic() - started:.3f}s"
            )
            if time.monotonic() >= deadline:
                raise TimeoutError("入口页面识别超时")
            if detected is not None:
                return detected
            if attempt < retry - 1:
                time.sleep(retry_delay)

        return None

    def _dismiss_exit_confirm(self, context, image, deadline, interval=.25):
        """Consume the modal before trusting its visible background; never repeat Esc."""
        if image is None:
            raise ExitConfirmError("退出弹窗检查截图失败")
        if not self._exit_confirm_present(context, image):
            return image, False
        if context.tasker.stopping or time.monotonic() >= deadline:
            raise ExitConfirmError("退出弹窗处理已取消或超时")
        logger.debug("page_navigate: 检测到退出游戏确认弹窗，按 Esc 关闭")
        try:
            action = context.run_action("点击esc")
        except Exception as exc:
            raise ExitConfirmError(f"退出弹窗 Esc 动作异常：{exc}") from exc
        if not action or not action.success:
            raise ExitConfirmError("退出弹窗 Esc 动作失败")
        while True:
            if context.tasker.stopping or time.monotonic() >= deadline:
                raise ExitConfirmError("退出弹窗未在期限内消失")
            image = self._screencap(context)
            if image is None:
                raise ExitConfirmError("退出弹窗检查截图失败")
            present = self._exit_confirm_present(context, image)
            if context.tasker.stopping or time.monotonic() >= deadline:
                raise ExitConfirmError("退出弹窗处理已取消或超时")
            if not present:
                logger.debug("page_navigate: 已确认退出游戏弹窗消失，重新判断页面")
                return image, True
            time.sleep(min(max(.1, interval), max(0, deadline - time.monotonic())))

    def _exit_confirm_present(self, context, image):
        # Recognition errors must not expose background buttons to navigation.
        try:
            result = context.run_recognition(EXIT_CONFIRM_NODE, image)
            if result is None:
                raise ExitConfirmError("退出弹窗识别未返回结果")
            return bool(result.hit)
        except ExitConfirmError:
            raise
        except Exception as exc:
            raise ExitConfirmError(f"退出弹窗识别失败：{exc}") from exc

    def _recognize(self, context: Context, image, node_name):
        try:
            result = context.run_recognition(node_name, image)
            return bool(result and getattr(result, "hit", False))
        except Exception as e:
            logger.debug(f"page_navigate: recognition {node_name!r} failed: {e}")
            return False

    def _run_task(self, context: Context, task_name):
        started = time.monotonic()
        try:
            result = context.run_task(task_name)
            success = getattr(result, "success", None)
            if success is None:
                success = getattr(getattr(result, "status", None), "succeeded", False)
            succeeded = result is not None and bool(success)
            logger.debug(f"page_navigate: task={task_name}, success={succeeded}")
            return succeeded
        except Exception as e:
            logger.debug(f"page_navigate: task {task_name!r} raised: {e}")
            logger.error("页面切换：执行异常")
            return False

    def _screencap(self, context: Context):
        controller = context.tasker.controller
        capture = controller.post_screencap().wait()
        return controller.cached_image if capture.succeeded else None

    def _shortest_path(self, routes, start, target):
        graph = {}
        for route in routes:
            graph.setdefault(route["from"], []).append(route)

        queue = deque([(start, [])])
        visited = {start}
        while queue:
            page, path = queue.popleft()
            if page == target:
                return path

            for edge in graph.get(page, []):
                next_page = edge["to"]
                if next_page in visited:
                    continue
                visited.add(next_page)
                queue.append((next_page, path + [edge]))

        return []

    def _build_pages(self, params):
        pages = {name: list(nodes) for name, nodes in DEFAULT_PAGES.items()}
        custom_pages = params.get("pages") or {}
        for page_name, nodes in custom_pages.items():
            normalized = self._normalize_page(page_name, params)
            if isinstance(nodes, str):
                pages[normalized] = [nodes]
            elif isinstance(nodes, list):
                pages[normalized] = [node for node in nodes if isinstance(node, str)]
        return pages

    def _build_wait_nodes(self, params):
        nodes = list(DEFAULT_WAIT_RECOGNITIONS)
        custom_nodes = self._get_first_param(params, "wait_nodes", "waiting_nodes", "intermediate_nodes") or []
        if isinstance(custom_nodes, str):
            custom_nodes = [custom_nodes]
        for node_name in custom_nodes:
            if isinstance(node_name, str) and node_name not in nodes:
                nodes.append(node_name)
        return nodes

    def _build_fallback_steps(self, params):
        steps = params.get("fallback_steps", DEFAULT_FALLBACK_STEPS)
        if isinstance(steps, str):
            steps = [steps]
        if not isinstance(steps, list):
            return list(DEFAULT_FALLBACK_STEPS)
        return [step for step in steps if isinstance(step, str) and step]

    def _build_routes(self, params):
        routes = [self._normalize_route(route, params) for route in DEFAULT_ROUTES]
        for route in params.get("routes") or []:
            normalized = self._normalize_route(route, params)
            if normalized:
                routes.append(normalized)
        return [route for route in routes if route]

    def _normalize_route(self, route, params):
        if not isinstance(route, dict):
            return None

        from_page = self._normalize_page(route.get("from") or route.get("source"), params)
        to_page = self._normalize_page(route.get("to") or route.get("target"), params)
        tasks = route.get("tasks") or route.get("task")
        if isinstance(tasks, str):
            tasks = [tasks]
        if not from_page or not to_page or not isinstance(tasks, list) or not tasks:
            return None

        return {
            "from": from_page,
            "to": to_page,
            "tasks": [task for task in tasks if isinstance(task, str)],
        }

    def _normalize_page(self, page_name, params):
        if not page_name:
            return ""

        page_name = str(page_name)
        aliases = dict(DEFAULT_ALIASES)
        aliases.update(params.get("aliases") or {})
        return aliases.get(page_name, page_name)

    def _get_first_param(self, params, *names):
        for name in names:
            value = params.get(name)
            if value is not None:
                return value
        return None

    def _as_int(self, value, default):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _as_float(self, value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default


@AgentServer.custom_action("main_story_return_to_solo")
class MainStoryReturnToSoloAction(CustomAction):
    """Return through the optional investigation page with page-guarded clicks."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        navigation = PageNavigateAction()
        route_context = context.clone()
        solo = "导航在独自页面"
        investigation = "导航在调查行动页面"
        stages = [
            (["导航在主线故事页面"], [solo, investigation]),
            ([investigation], [solo]),
        ]
        for sources, targets in stages:
            if not route_context.override_pipeline({"导航点击返回": {"action": {
                "type": "Custom", "param": {
                    "custom_action": "navigation_click",
                    "custom_action_param": {
                        "source_nodes": sources,
                        "target_nodes": targets,
                    },
                },
            }}}):
                return False
            # navigation_click checks arrival before clicking, so the second stage
            # is a no-op when the first return already reached the solo page.
            if not navigation._run_task(route_context, "导航点击返回"):
                return False
        return True


@AgentServer.custom_action("dismiss_exit_confirm")
class DismissExitConfirmAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        navigation = PageNavigateAction()
        deadline = time.monotonic() + 15
        try:
            navigation._dismiss_exit_confirm(context, navigation._screencap(context), deadline)
            return True
        except ExitConfirmError as exc:
            logger.debug(f"dismiss_exit_confirm: {exc}")
            logger.error("关闭退出确认弹窗失败")
            return False


@AgentServer.custom_action("navigation_click")
class NavigationClickAction(CustomAction):
    """Retry only a recognised button on the original, non-loading page."""

    def _wait_screen_direction(self, context, deadline, target_directions=()):
        # A screencap during MuMu's rotation can enter its long failure backoff.
        # A stable source allows a guarded retry until rotation is observed.
        deadline = min(deadline, time.monotonic() + 12)
        orientation, since = None, None
        rotation_seen = False
        while time.monotonic() < deadline:
            if context.tasker.stopping:
                return None
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            try:
                action = context.run_action("导航查询屏幕方向", pipeline_override={
                    "导航查询屏幕方向": {"action": {"param": {
                        "shell_timeout": min(1500, remaining_ms),
                    }}},
                })
                result = action.result if action and action.success else None
                if not result or not result.success:
                    logger.debug("navigation_click: display direction query failed")
                    logger.error("页面切换：无法确认屏幕方向")
                    return None
                values = set(re.findall(r"SurfaceOrientation:\s*([0-3])\b", result.output))
                if len(values) != 1:
                    logger.debug("navigation_click: display direction missing or ambiguous")
                    logger.error("页面切换：无法确认屏幕方向")
                    return None
                value = int(values.pop())
            except Exception as exc:
                logger.debug(f"navigation_click: display direction query raised: {exc}")
                logger.error("页面切换：读取屏幕方向失败")
                return None
            now = time.monotonic()
            if context.tasker.stopping:
                return None
            if now >= deadline:
                break
            if value != orientation:
                orientation, since = value, now
            rotation_seen |= value in target_directions
            if now - since >= 0.5 and (not rotation_seen or value in target_directions):
                logger.debug(f"navigation_click: screen direction stable: {value}")
                return value
            time.sleep(min(0.1, max(0, deadline - now)))
        logger.debug("navigation_click: screen direction stability timeout")
        logger.error("页面切换：等待屏幕方向稳定超时")
        return None

    def _refresh_rotated_capture(self, context, deadline, target_orientation):
        # Reconnect before the first capture with the new dimensions.
        controller = context.tasker.controller
        try:
            if context.tasker.stopping or time.monotonic() >= deadline:
                return None
            connection = controller.post_connection().wait()
            if not connection.succeeded:
                logger.debug("navigation_click: reconnect after rotation failed")
                logger.error("页面切换：旋转屏幕后连接失败")
                return None
            if context.tasker.stopping or time.monotonic() >= deadline:
                return None
            capture = controller.post_screencap().wait()
            if context.tasker.stopping or time.monotonic() >= deadline:
                return None
            image = controller.cached_image if capture.succeeded else None
            if _image_orientation(image) != target_orientation:
                logger.debug(f"navigation_click: no fresh {target_orientation} capture after reconnect")
                logger.error("页面切换：旋转屏幕后无法获取画面")
                return None
            logger.debug(f"navigation_click: {target_orientation} capture refreshed after reconnect")
            return image
        except Exception as exc:
            logger.debug(f"navigation_click: reconnect after rotation raised: {exc}")
            logger.error("页面切换：旋转屏幕后重新连接失败")
            return None

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            return self._click(context, argv)
        except ExitConfirmError as exc:
            logger.debug(f"navigation_click: {exc}")
            logger.error("页面切换：点击操作异常")
            return False

    def _click(self, context, argv):
        params = json.loads(argv.custom_action_param) if argv.custom_action_param else {}
        sources = params.get("source_nodes", [])
        targets = params.get("target_nodes", [])
        if not sources or not targets:
            logger.debug(f"navigation_click: missing page guards node={argv.node_name}")
            logger.error("页面切换：页面识别配置不完整")
            return False
        navigation = PageNavigateAction()
        wait_nodes = navigation._build_wait_nodes(params)
        started = time.monotonic()
        deadline = started + navigation._as_float(params.get("timeout"), 15000) / 1000.0
        next_click = started
        clicks = 0
        target_seen = False
        rotation_refreshed = False
        target_orientation = params.get("target_orientation")
        target_directions = {"landscape": (1, 3), "portrait": (0, 2)}.get(target_orientation, ())
        source_orientation = "portrait" if target_orientation == "landscape" else "landscape"
        while True:
            if time.monotonic() >= deadline:
                logger.debug(f"navigation_click: timeout node={argv.node_name}, clicks={clicks}, target_seen={target_seen}")
                logger.error("页面切换：点击后未能及时进入目标页面")
                return False
            checked_at = time.monotonic()
            if context.tasker.stopping:
                return False
            image = None
            if target_directions and not rotation_refreshed:
                direction = self._wait_screen_direction(context, deadline, target_directions)
                if direction is None:
                    return False
                if direction in target_directions:
                    image = self._refresh_rotated_capture(context, deadline, target_orientation)
                    if image is None:
                        return False
                    rotation_refreshed = True
            if image is None:
                image = navigation._screencap(context)
                if image is None:
                    logger.error("页面切换：获取画面失败")
                    return False
            if target_directions:
                expected_orientation = target_orientation if rotation_refreshed else source_orientation
                if _image_orientation(image) != expected_orientation:
                    time.sleep(min(0.25, max(0, deadline - time.monotonic())))
                    continue
            image, _ = navigation._dismiss_exit_confirm(context, image, deadline)
            if time.monotonic() >= deadline:
                logger.debug(f"navigation_click: capture exceeded deadline node={argv.node_name}")
                logger.error("页面切换：获取画面超时")
                return False
            # Latch arrival: even a later transient miss must never click the old entry.
            target_hit = (not target_directions or rotation_refreshed) and any(
                navigation._recognize(context, image, node) for node in targets
            )
            target_seen = target_seen or target_hit
            loading = navigation._intermediate_reason(context, image, wait_nodes)
            if time.monotonic() >= deadline:
                logger.debug(f"navigation_click: recognition exceeded deadline node={argv.node_name}")
                logger.error("页面切换：识别页面超时")
                return False
            if (target_hit if target_directions else target_seen) and not loading:
                logger.debug(f"navigation_click: arrived node={argv.node_name}, clicks={clicks}, elapsed={time.monotonic() - started:.3f}s")
                return True
            if (not loading and not target_seen and not rotation_refreshed
                    and clicks < 3 and time.monotonic() >= next_click):
                on_source = any(navigation._recognize(context, image, node) for node in sources)
                if on_source:
                    result = context.run_recognition(argv.node_name, image)
                    if result and result.hit and time.monotonic() < deadline:
                        box = result.box
                        target = params.get("target")
                        if target is None:
                            if box is None or box.w <= 0 or box.h <= 0:
                                logger.debug(f"navigation_click: invalid button box node={argv.node_name}")
                                logger.error("页面切换：无法定位目标按钮")
                                return False
                            if params.get("click_center"):
                                target = (box.x + box.w // 2, box.y + box.h // 2)
                            else:
                                target = [box.x, box.y, box.w, box.h]
                        action = context.run_action_direct("Click", JClick(target=target))
                        clicks += 1
                        next_click = checked_at + 1 if target_directions else time.monotonic() + 1.5
                        logger.debug(f"navigation_click: node={argv.node_name}, click={clicks}/3, target={target}, success={bool(action and action.success)}")
                        if not action or not action.success:
                            return False
            now = time.monotonic()
            delay = max(0, checked_at + 1 - now) if target_directions else 0.25
            time.sleep(min(delay, max(0, deadline - now)))
