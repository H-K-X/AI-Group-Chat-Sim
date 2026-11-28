"""Inference-only encodings carried over from ChatBot-Wechat reply experiment v2.

Retain the trained feature order and regex semantics for exact frozen inference.
A new experiment can load a different encoder through its gate plugin.
"""

from collections import Counter
import re


REPAIRED_NAMES = (
    "direct_address", "request_to_bot", "other_member_address", "reported_speech",
    "quoted_or_literal", "question", "action_request", "followup_reference",
    "acknowledgement", "has_wait_cue", "negated_wait", "has_task_pause",
    "has_explicit_no_reply", "final_none", "final_wait", "final_pause",
    "final_no_reply", "final_go", "final_request", "last_context_is_bot",
    "first_named_member_matches_last_context_member", "last_bot_question",
    "multiple_member_speakers",
)
OVERLAP_SOURCES = ("last_bot", "other_members", "last_1", "last_3", "last_6")
OVERLAP_STATES = ("missing_history", "current_empty", "history_empty", "zero", "low", "high")
OVERLAP_NAMES = tuple(
    name
    for source in OVERLAP_SOURCES
    for name in (
        *(f"{source}_coverage_{state}" for state in OVERLAP_STATES),
        *(f"{source}_max_frequency_{count}" for count in ("0", "1", "2plus")),
    )
) + ("current_topic_empty", "current_speaker_in_history", "last_member_same_speaker")

QUESTION = re.compile(r"[?？]|为什么|怎么|怎样|如何|能不能|有没有|是不是|可不可以|能否|哪些|哪一|多少|几点|[吗呢](?:[，。！!?？]|$)")
WAIT = re.compile(r"等我(?:发完|说完|补完)|还没(?:发|说|补)完|等材料齐|等.{0,12}再(?:回答|答|处理)|先别回答|先不要回答")
NEGATION_BEFORE_WAIT = re.compile(r"(?:不用|不必|无需|不要|别|不需要)(?:再)?$")
PAUSE = re.compile(r"暂停|先停一停|先停下来|先别说话|先不要说话|不用(?:再)?(?:整理|处理|分析|补|写|解释|回答)|先别(?:整理|处理|分析|补|写)|取消|到这里|这一轮结束|结束就行")
# Content waiting/"不用回答" is deliberately separate from a ban on messages.
NO_REPLY = re.compile(r"(?:不用|不必|无需|不要|别)(?:再)?(?:回复确认|确认|回应)|(?:不用|不必|无需|不要|别)(?:再)?回复(?!正文)|不要发(?:送)?(?:任何)?消息|保持(?:绝对)?沉默")
GO = re.compile(r"现在(?:就)?开始|现在(?:请你|请|可以)(?:开始|回答|整理|归纳|总结|处理|起草)|现在就做|(?:发完|说完|补齐)了|材料齐了|条件齐了|不用等|不必等|不要等|无需等")
REQUEST = re.compile(r"(?:请|帮我|帮我们|麻烦|拜托).{0,16}?(?:整理|解释|总结|归纳|检查|校对|改写|重写|起草|看看|说明|列|问|处理)|(?:把|给).{0,24}?(?:整理|解释|总结|归纳|检查|校对|改写|重写|列|起草)")
ACTION = re.compile(r"整理|解释|总结|归纳|检查|校对|改写|重写|起草|说明|列出|核对|帮忙|帮我|帮我们")
FOLLOWUP = re.compile(r"刚才|上一[条个]|前面|第二[个种]|再来|继续|再解释|这[个种版]|那[个种版]")
ACK = re.compile(r"收到|明白|谢谢|知道了|了解|好的|^好[，。！!]?|^行[，。！!]?|^ok[，。！!]?", re.I)
LITERAL = re.compile(r"引用|转述|转发|旧消息|原文|测试字符串|示例名字|名单占位|只是名单|不是(?:在)?(?:重新)?提问|只是归档|只转给")
CHAR_RUN = re.compile(r"[a-z0-9\u3400-\u9fff]+", re.I)
TOPIC_FILLERS = re.compile(r"我们|你们|他们|她们|请你|帮我|帮我们|一下|这个|那个|[的了呢吗吧啊呀我你他她它]")


def _member_messages(sample):
    return [message for message in sample["batch"] if message["role"] == "member"]


def _message_ngrams(document):
    """A callable analyzer; NUL delimits messages and is never a learned token."""
    for text in document.split("\0"):
        for run in CHAR_RUN.findall(text.lower()):
            for width in (2, 3, 4):
                for index in range(len(run) - width + 1):
                    yield run[index:index + width]


def _document(sample):
    return "\0".join(message["text"] for message in _member_messages(sample))


def _topic_grams(text, nickname):
    cleaned = TOPIC_FILLERS.sub(" ", text.lower().replace(nickname.lower(), " "))
    for run in CHAR_RUN.findall(cleaned):
        for width in (2, 3):
            for index in range(len(run) - width + 1):
                yield run[index:index + width]


def _repaired(sample, nickname):
    members = _member_messages(sample)
    texts = [message["text"] for message in members]
    nick = re.escape(nickname)
    direct = re.compile(r"^\s*" + nick + r"(?=$|[\s，,！!：:、？?]|你)")
    to_bot = re.compile(r"(?:请|让|交给|麻烦|拜托)\s*" + nick + r"|" + nick + r"\s*(?:来|帮|你(?:再|先|能|帮|把))")
    reported = re.compile(nick + r"(?:说过|说的|的建议|的回答|刚才说|提到|推荐)")
    other = re.compile(r"(?:^|[，,。；;])\s*(小[\u3400-\u9fff]{1,2}|老[\u3400-\u9fff]|阿[\u3400-\u9fff])\s*(?:[，,:：]|你(?:来|帮|把|负责))")
    events = []
    wait_seen = negated_wait = pause_seen = no_reply_seen = False
    for index, text in enumerate(texts):
        blockers = []
        for match in WAIT.finditer(text):
            if NEGATION_BEFORE_WAIT.search(text[max(0, match.start()-8):match.start()]):
                negated_wait = True
            else:
                wait_seen = True
                blockers.append(match.span())
                events.append((index, match.end(), 1, "wait"))
        for pattern, state, priority in ((PAUSE, "pause", 2), (NO_REPLY, "no_reply", 3), (GO, "go", 4)):
            for match in pattern.finditer(text):
                pause_seen |= state == "pause"
                no_reply_seen |= state == "no_reply"
                if state in {"pause", "no_reply"}:
                    blockers.append(match.span())
                events.append((index, match.end(), priority, state))
        for match in REQUEST.finditer(text):
            if any(start < match.end() and match.start() < end for start, end in blockers):
                continue
            if re.search(r"(?:不用|不必|无需|不要|别)$", text[max(0, match.start()-4):match.start()]):
                continue
            events.append((index, match.end(), 0, "request"))
    final = max(events)[-1] if events else "none"
    history = sample["context"]
    last = history[-1] if history else None
    last_bot = next((message for message in reversed(history) if message["role"] == "bot"), None)
    named = next((message for message in members if nickname in message["text"]), None)
    return [
        any(direct.search(text) for text in texts),
        any(to_bot.search(text) for text in texts),
        any(match.group(1) != nickname for text in texts for match in other.finditer(text)),
        any(reported.search(text) or re.search(r"转述|引用|原话|转发", text) for text in texts),
        any(LITERAL.search(text) for text in texts),
        any(QUESTION.search(text) for text in texts),
        any(ACTION.search(text) for text in texts),
        any(FOLLOWUP.search(text) for text in texts),
        any(ACK.search(text) for text in texts), wait_seen, negated_wait,
        pause_seen, no_reply_seen,
        *(final == state for state in ("none", "wait", "pause", "no_reply", "go", "request")),
        last is not None and last["role"] == "bot",
        last is not None and last["role"] == "member" and named is not None
        and named["speaker_id"] == last["speaker_id"],
        last_bot is not None and bool(QUESTION.search(last_bot["text"])),
        len({message["speaker_id"] for message in members}) > 1,
    ]


def _overlap(sample, nickname):
    members = _member_messages(sample)
    current = set(gram for message in members for gram in _topic_grams(message["text"], nickname))
    history = sample["context"]
    last_bot = next((message for message in reversed(history) if message["role"] == "bot"), None)
    sources = ([last_bot] if last_bot else [],
               [message for message in history if message["role"] == "member"],
               history[-1:], history[-3:], history[-6:])
    result = []
    for source in sources:
        counts = Counter(gram for message in source for gram in _topic_grams(message["text"], nickname))
        state, frequency = "missing_history", None
        if source:
            if not current:
                state = "current_empty"
            elif not counts:
                state = "history_empty"
            else:
                matches = current & counts.keys()
                coverage = len(matches) / len(current)
                state = "zero" if not matches else "low" if coverage < 0.5 else "high"
                frequency = max((counts[token] for token in matches), default=0)
        result.extend(state == value for value in OVERLAP_STATES)
        result.extend((frequency == 0, frequency == 1, frequency is not None and frequency >= 2))
    speakers = {message["speaker_id"] for message in members}
    last_member = next((message for message in reversed(history) if message["role"] == "member"), None)
    result.extend((not current,
                   any(message["speaker_id"] in speakers for message in history if message["role"] == "member"),
                   last_member is not None and bool(members) and last_member["speaker_id"] == members[0]["speaker_id"]))
    return result
