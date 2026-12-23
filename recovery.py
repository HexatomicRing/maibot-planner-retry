"""从宿主只读观察事件确认失败。在插件库中按失败轮次领取任务。"""
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional
import json
import re
import sqlite3
import time

if TYPE_CHECKING:
    from .plugin import Options


NETWORK_ERROR = re.compile(
    r"connection (?:error|reset|refused|aborted|closed|failed)|(?:api)?connectionerror|"
    r"connecterror|readerror|remoteprotocolerror|server disconnected|network (?:error|is unreachable)|"
    r"timed? ?out|timeout|name resolution|failed to establish a new connection|"
    r"all connection attempts failed|econnreset|econnrefused|network is down|"
    r"bad gateway|service unavailable|(?:http|status(?: code)?|error code)\D{0,8}50[0234]\b|"
    r"连接(?:错误|失败|超时|断开|中断|被拒绝|被重置)|网络(?:异常|错误)|请求超时",
    re.I,
)


@dataclass(frozen=True)
class Retry:
    session: str
    failure: int
    attempt: int
    is_group: bool
    resume_empty: bool = False


@dataclass(frozen=True)
class Outcome:
    status: str
    event: int = 0
    timestamp: float = 0
    empty: bool = False
    sent: bool = False


def outcome(db: sqlite3.Connection, session: str, failure: int, claimed: float) -> Outcome:
    """跟踪一次主动任务，只有原会话发出消息才能确认回复。"""
    events = db.execute("""
        SELECT event_id, event_type, timestamp, json_extract(payload_json,'$.step') AS step,
            json_extract(payload_json,'$.final_state.end_reason') AS reason,
            json_extract(payload_json,'$.interrupted') AS interrupted,
            json_extract(payload_json,'$.tools') AS tools,
            length(json_extract(payload_json,'$.planner.content')) AS content,
            json_array_length(payload_json,'$.planner.tool_calls') AS calls,
            json_extract(payload_json,'$.planner.completion_tokens') AS tokens
        FROM maisaka_monitor_events WHERE session_id=? AND event_id>?
          AND event_type IN ('message.sent','message.ingested','flow.step','planner.finalized')
        ORDER BY event_id LIMIT 100
    """, (session, failure))
    result = Outcome("等待 Planner 处理")
    started = False
    read_only = True
    for row in events:
        kind = row["event_type"]
        if kind == "message.ingested":
            return Outcome("已有新消息，停止补试")
        if kind == "message.sent":
            return Outcome("已发出回复", sent=True)
        if kind == "flow.step":
            if row["step"] == "turn.proactive":
                if started or abs(row["timestamp"] - claimed) > 120:
                    return Outcome("已进入其他回合")
                started = True
            elif not started or result.event or row["step"] in ("turn.silence", "turn.silent"):
                return Outcome("已进入其他回合")
            continue
        if not started or row["interrupted"] or result.event:
            return Outcome("原回合已中断")
        tools = json.loads(row["tools"] or "[]")
        if any(tool["tool_name"] != "query_memory" for tool in tools):
            read_only = False
        if row["reason"] == "tool_continue":
            continue
        empty = False
        if row["reason"] == "cycle_error":
            status = "Planner 执行异常，尚未回复"
        elif (row["reason"] == "planner_no_tool_end" and read_only and not tools
              and not row["content"] and not row["calls"] and row["tokens"]):
            status = "Planner 返回空结果，未回复。可调整模型输出上限后补试"
            empty = True
        else:
            status = "本轮已结束，未检测到发送记录"
        result = Outcome(status, row["event_id"], row["timestamp"], empty=empty)
    return result


class Recovery:
    def __init__(self, host: Path, folder: Path):
        self.host = host.resolve().as_uri() + "?mode=ro"
        folder.mkdir(parents=True, exist_ok=True)
        self.state = folder / "retries.sqlite3"
        with closing(sqlite3.connect(self.state)) as state, state:
            state.execute("""CREATE TABLE IF NOT EXISTS claims (
                failure INTEGER PRIMARY KEY, anchor INTEGER, claimed REAL, attempt INTEGER)""")
            state.execute("CREATE TABLE IF NOT EXISTS installation (id INTEGER PRIMARY KEY, since REAL)")
            state.execute("INSERT OR IGNORE INTO installation VALUES (1, ?)", (time.time(),))
            self.since = state.execute("SELECT since FROM installation WHERE id=1").fetchone()[0]

    def latest(self) -> Optional[Outcome]:
        with closing(sqlite3.connect(self.state)) as state:
            last = state.execute("SELECT failure,claimed FROM claims ORDER BY claimed DESC LIMIT 1").fetchone()
        if not last:
            return None
        with closing(sqlite3.connect(self.host, uri=True)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT session_id FROM maisaka_monitor_events WHERE event_id=?", (last[0],)).fetchone()
            if row:
                return outcome(db, row[0], *last)
        return None

    @staticmethod
    def _resume_empty(db: sqlite3.Connection, state: sqlite3.Connection, cutoff: float, now: float,
                      settings: "Options", changed_at: float, manual: bool) -> Optional[Retry]:
        # 已手动接续的旧对话从接续时刻计算窗口。只在改模型或点击按钮后补一次空返回。
        if not manual and changed_at < cutoff:
            return None
        claims = state.execute("""
            SELECT failure,anchor,claimed,attempt FROM claims WHERE claimed>=?
              AND failure IN (SELECT MAX(failure) FROM claims GROUP BY anchor)
            ORDER BY claimed DESC
        """, (cutoff,))
        for failure, anchor, claimed, attempt in claims:
            if attempt > settings.max_retries or (not manual and changed_at <= claimed):
                continue
            target = db.execute("""
                SELECT session_id,json_extract(payload_json,'$.message_id') FROM maisaka_monitor_events
                WHERE event_id=? AND event_type='message.ingested'
            """, (anchor,)).fetchone()
            if not target or not target[1]:
                continue
            session, message_id = target
            prior = db.execute("""
                SELECT json_extract(payload_json,'$.final_state.end_reason') FROM maisaka_monitor_events
                WHERE event_id=? AND session_id=?
            """, (failure, session)).fetchone()
            if not prior or prior[0] != "cycle_error":
                continue
            result = outcome(db, session, failure, claimed)
            if not result.empty or now - result.timestamp < 5:
                continue
            if not manual and changed_at <= result.timestamp:
                continue
            message = latest_message(db, session, message_id, settings.mentions_only)
            if not message:
                continue
            state.execute("INSERT INTO claims VALUES (?,?,?,?)", (result.event, anchor, now, attempt+1))
            return Retry(session, result.event, attempt+1, bool(message["group_id"]), True)
        return None

    def claim(self, settings: "Options", changed_at: float, manual: bool = False) -> Optional[Retry]:
        now = time.time()
        cutoff = now - settings.window_minutes * 60
        with closing(sqlite3.connect(self.state, timeout=3)) as state, state:
            state.execute("BEGIN IMMEDIATE")
            state.execute("DELETE FROM claims WHERE claimed < ?", (now - 86400,))
            with closing(sqlite3.connect(self.host, uri=True, timeout=3)) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                resume = self._resume_empty(db, state, cutoff, now, settings, changed_at, manual)
                if resume:
                    return resume
                if not manual:
                    cutoff = max(self.since, cutoff)
                sessions = db.execute("""
                    SELECT session_id FROM maisaka_monitor_events
                    WHERE timestamp >= ? AND event_type='llm.error'
                      AND json_extract(payload_json,'$.request_type')='maisaka.planner'
                    GROUP BY session_id ORDER BY MAX(event_id) DESC
                """, (cutoff,))
                for (session,) in sessions:
                    job = self._candidate(db, state, session, cutoff, now, settings, changed_at, manual)
                    if job:
                        return job
        return None

    @staticmethod
    def _candidate(db: sqlite3.Connection, state: sqlite3.Connection, session: str, cutoff: float,
                   now: float, settings: "Options", changed_at: float, manual: bool) -> Optional[Retry]:
        # 以原会话最后一条真实消息为锚点。宿主已落库的回复或新消息也会使它失效。
        anchor = db.execute("""
            SELECT event_id, timestamp, json_extract(payload_json,'$.message_id') AS message_id
            FROM maisaka_monitor_events WHERE session_id=? AND event_type='message.ingested'
              AND timestamp >= ? ORDER BY event_id DESC LIMIT 1
        """, (session, cutoff)).fetchone()
        if not anchor:
            return None
        message = latest_message(db, session, anchor["message_id"], settings.mentions_only)
        if not message:
            return None
        group = bool(message['group_id'])

        last = state.execute("""
            SELECT failure, claimed, attempt FROM claims WHERE anchor=? ORDER BY failure DESC LIMIT 1
        """, (anchor['event_id'],)).fetchone()
        after, start, attempts = last or (anchor['event_id'], anchor['timestamp'], 0)
        if attempts > settings.max_retries:
            return None
        # 第二次调度需要看到上次主动回合确实再次断线。投递成功本身不能证明失败。
        rows = db.execute("""
            SELECT event_id, event_type, timestamp,
              CASE event_type
                WHEN 'flow.step' THEN json_extract(payload_json,'$.step')
                WHEN 'llm.error' THEN json_extract(payload_json,'$.message')
                WHEN 'planner.finalized' THEN json_extract(payload_json,'$.final_state.end_reason')
              END AS detail,
              json_extract(payload_json,'$.cycle_id') AS cycle,
              json_extract(payload_json,'$.run_id') AS run,
              json_extract(payload_json,'$.request_type') AS request_type,
              json_extract(payload_json,'$.interrupted') AS interrupted,
              json_array_length(payload_json,'$.tools') AS tools,
              json_type(payload_json,'$.planner') AS planner
            FROM maisaka_monitor_events WHERE session_id=? AND event_id>?
              AND event_type IN ('message.sent','planner.progress','planner.finalized','flow.step','llm.error')
            ORDER BY event_id
        """, (session, after))
        cycle = None
        requested = disconnected = proactive = False
        failure = None
        for event in rows:
            kind, detail = event['event_type'], event['detail']
            key = (event['run'], event['cycle'])
            if kind == 'llm.error':
                if event['request_type'] == 'maisaka.planner' and requested:
                    if failure and event['timestamp'] > failure['timestamp'] + 5:
                        return None
                    disconnected = bool(NETWORK_ERROR.search(detail or ""))
                continue
            if failure or kind in ('message.sent', 'planner.progress'):
                return None
            if kind == 'flow.step':
                if detail == 'turn.proactive' and last and not cycle:
                    proactive = True
                elif detail == 'cycle.started' and not cycle:
                    if event['timestamp'] - start > 120 or bool(last) != proactive:
                        return None
                    cycle = key
                elif detail == 'planner.requested' and cycle == key:
                    requested = True
                elif detail != 'context.trimmed':
                    return None
            elif kind == 'planner.finalized':
                if (key != cycle or detail != 'cycle_error' or event['interrupted']
                        or event['tools'] or event['planner'] not in (None, 'null')):
                    return None
                failure = event
        if not failure or not disconnected:
            return None

        # 重载模型后可以提前唤醒，常规次数已用完时最多额外试一次。
        changed = changed_at > failure['timestamp']
        if attempts >= settings.max_retries + int(changed):
            return None
        delay = 5 if changed or manual else min(settings.delay_seconds * 4 ** attempts, 600)
        if now - failure['timestamp'] < delay:
            return None
        state.execute("INSERT INTO claims VALUES (?, ?, ?, ?)",
                      (failure['event_id'], anchor['event_id'], now, attempts + 1))
        return Retry(session, failure['event_id'], attempts + 1, group)


def latest_message(db: sqlite3.Connection, session: str, message_id: str, mentions_only: bool) -> Optional[sqlite3.Row]:
    message = db.execute("""
        SELECT message_id, group_id, is_at, is_mentioned, is_command, is_notify,
               user_id=account_id AS own
        FROM mai_messages WHERE session_id=? ORDER BY id DESC LIMIT 1
    """, (session,)).fetchone()
    if not message or not message_id or message['message_id'] != message_id:
        return None
    if message['is_command'] or message['is_notify'] or message['own']:
        return None
    if message['group_id'] and mentions_only and not (message['is_at'] or message['is_mentioned']):
        return None
    return message
