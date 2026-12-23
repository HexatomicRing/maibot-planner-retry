"""通过 Maisaka 原生主动任务唤醒断线会话。"""
from pathlib import Path
from typing import Dict, Literal
import asyncio
import contextlib
import time

from maibot_sdk import ON_MODEL_CONFIG_RELOAD, ConfigWidget, ConfigWidgetState, Field, MaiBotPlugin, PluginConfigBase

from .recovery import Recovery


class Options(PluginConfigBase):
    __ui_label__ = "断线续聊"
    enabled: bool = Field(default=True, description="自动重试 Planner 连接失败的对话")
    config_version: str = Field(default="1.0.0", description="配置版本")
    window_minutes: int = Field(default=30, ge=1, le=180, description="从收到用户消息算起，超过该分钟数停止续聊")
    delay_seconds: int = Field(default=30, ge=5, le=300, description="首次等待秒数，后续每轮乘 4，最长 10 分钟")
    max_retries: int = Field(default=3, ge=1, le=6, description="每条消息的续聊上限，模型配置更新后可额外重试一次")
    mentions_only: bool = Field(default=False, description="群聊只重试提及麦麦的消息，私聊照常处理")
    language: Literal["zh", "en", "ja"] = Field(default="zh", description="续聊指令语言")


class Config(PluginConfigBase):
    plugin: Options = Field(default_factory=Options)


INTENTS = {
    "zh": "刚才连接中断。请接着本会话最近尚未处理的用户消息自然判断是否需要回复。若已答复、话题已变或没有相关消息，结束本轮。避免重复执行已有操作，无需提及重试。",
    "en": "The connection dropped. Resume the latest unanswered user turn in this chat and decide naturally whether to reply. Stop if already answered, the topic changed, or no matching message remains. Avoid repeating actions or mentioning the retry.",
    "ja": "接続が途切れました。この会話の直近の未対応メッセージに戻り、返信するか自然に判断してください。回答済み、話題が変わった、または対象がない場合は終了してください。操作の重複や再試行への言及は避けてください。",
}


RESUME = {
    "zh": "上次续聊没有输出。请用已有信息，直接用 reply 工具简短回答本会话最后一条未答的用户消息。信息不足时说明已确认的部分或询问缺失的信息。不要再查记忆或重复操作。若用户已获答复或消息已失效，请结束。",
    "en": "The last retry produced no output. Use the reply tool now to briefly answer the last unanswered user message using what you already know. If necessary, ask for missing information. Avoid repeated lookups or actions. Stop if already answered or obsolete.",
    "ja": "前回の再試行では出力がありませんでした。今ある情報を使い、直近の未回答メッセージに reply ツールで簡潔に返答してください。不明点は質問し、検索や操作を繰り返さないでください。回答済み、または無効なら終了してください。",
}


class PlannerRetry(MaiBotPlugin):
    config_model = Config
    config_reload_subscriptions = (ON_MODEL_CONFIG_RELOAD,)
    config_widgets = [
        ConfigWidget(id="status", kind="status", label="续聊状态"),
        ConfigWidget(id="retry", kind="action", label="补试最近一条断线对话（含安装前）"),
    ]

    async def on_load(self):
        folder = Path(self.ctx.paths.data_dir)
        self.recovery = await asyncio.to_thread(Recovery, folder.parent.parent / "MaiBot.db", folder)
        self.changed_at = 0.0
        self.status = ConfigWidgetState(text="正在监听 Planner 连接失败")
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.worker = asyncio.create_task(self.watch())
        self.ctx.logger.info("断线续聊已启动，检查最近 %d 分钟的 Planner 连接失败", self.config.plugin.window_minutes)

    async def on_config_update(self, scope: str, config_data: dict, version: str):
        if scope == ON_MODEL_CONFIG_RELOAD:
            self.changed_at = time.time()
            self.ctx.logger.info("断线续聊收到模型配置更新，Planner 输出上限 %s",
                                 config_data.get("model_task_config", {}).get("planner", {}).get("max_tokens"))
        self.wake.set()

    async def get_config_widget_state(self) -> Dict[str, ConfigWidgetState]:
        status = self.status
        if status.tone == "neutral":
            result = await asyncio.to_thread(self.recovery.latest)
            if result:
                tone = "success" if result.sent else "warning" if result.event else "neutral"
                status = ConfigWidgetState(text=result.status, tone=tone)
        return {
            "status": status,
            "retry": ConfigWidgetState(disabled=self.lock.locked() or not self.config.plugin.enabled),
        }

    async def on_config_widget_action(self, action_id: str):
        if action_id == "retry" and self.config.plugin.enabled and not self.lock.locked():
            async with self.lock:
                await self.retry_one(manual=True)

    async def on_unload(self):
        self.worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.worker

    async def watch(self):
        while True:
            self.wake.clear()
            try:
                if self.config.plugin.enabled:
                    async with self.lock:
                        await self.retry_one()
            except Exception as exc:
                self.status = ConfigWidgetState(text=f"续聊检查失败 {type(exc).__name__}", tone="error")
                self.ctx.logger.exception("断线续聊检查失败")
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.wake.wait(), timeout=5)

    async def retry_one(self, manual: bool = False):
        job = await asyncio.to_thread(self.recovery.claim, self.config.plugin, self.changed_at, manual)
        if not job:
            if manual:
                self.status = ConfigWidgetState(text="当前时间范围内没有可补试的断线对话", tone="warning")
            return
        intents = RESUME if job.resume_empty else INTENTS
        result = await self.ctx.maisaka.proactive.trigger(job.session, intents[self.config.plugin.language])
        if not isinstance(result, dict) or not result.get("success"):
            self.status = ConfigWidgetState(text=f"事件 #{job.failure} 未获宿主确认", tone="warning")
            self.ctx.logger.warning("断线续聊事件 #%d 未获宿主确认，停止本轮", job.failure)
            return
        kind = "群聊" if job.is_group else "私聊"
        text = f"{time.strftime('%H:%M:%S')} 已唤醒{kind} Planner，第 {job.attempt} 次，事件 #{job.failure}"
        self.status = ConfigWidgetState(text=text)
        self.ctx.logger.info("断线续聊 %s", text)


def create_plugin() -> PlannerRetry:
    return PlannerRetry()
