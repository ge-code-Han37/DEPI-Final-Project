"""Account, conversation and well-being storage for the SANO web app.

A small SQLite database (standard library only) keeps:

* users and password hashes (PBKDF2-SHA256, per-user salt),
* login sessions (opaque tokens, HttpOnly cookie handled by sano.web),
* one row per conversation and one row per message, scoped to its owner,
* daily mood check-ins used by the dashboard.

Every query is parameterised and every conversation/message lookup filters by
``user_id`` so one account can never read another account's history.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config

SESSION_DAYS = 30
PBKDF2_ROUNDS = 200_000

TOPIC_KEYWORDS = {
    "Anxiety": ("anxiety", "anxious", "panic", "worry", "قلق", "توتر", "هلع", "خوف"),
    "Low mood": ("depress", "sad", "empty", "hopeless", "اكتئاب", "حزن", "زهق", "مكتئب"),
    "Sleep": ("sleep", "insomnia", "night", "نوم", "أرق", "اسهر", "سهر"),
    "Work & study": ("work", "deadline", "exam", "study", "شغل", "امتحان", "دراسة", "مذاكرة"),
    "Relationships": ("family", "friend", "partner", "relationship", "أهل", "صحاب", "علاقة", "مراتي", "جوزي"),
    "Stress": ("stress", "overwhelm", "pressure", "ضغط", "مضغوط", "مخنوق"),
    "Grief & loss": ("grief", "loss", "died", "فقد", "وفاة", "مات"),
    "Self-worth": ("worthless", "confidence", "failure", "قيمة", "ثقة", "فاشل"),
    "Loneliness": ("lonely", "alone", "وحدة", "لوحدي"),
}


def _now():
    return datetime.now(timezone.utc)


def _iso(moment=None):
    return (moment or _now()).replace(microsecond=0).isoformat()


def _day(value):
    if isinstance(value, datetime):
        value = value.isoformat()
    return (value or "")[:10]


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ROUNDS
    )
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt}${digest.hex()}"


def verify_password(password, stored):
    try:
        algorithm, rounds, salt, digest = (stored or "").split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        expected = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(rounds)
        ).hex()
        return hmac.compare_digest(expected, digest)
    except (ValueError, TypeError):
        return False


def _token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _default_path():
    return Path(
        os.environ.get("SANO_DB_PATH")
        or (config.PROJECT_ROOT / "data" / "sano.db")
    )


class Store:
    def __init__(self, path=None):
        self.path = Path(path) if path else _default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    # ------------------------------------------------------------- plumbing
    def _migrate(self):
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL DEFAULT '[]',
                    safety TEXT NOT NULL DEFAULT 'safe',
                    llm_status TEXT NOT NULL DEFAULT '',
                    latency_s REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS moods (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    mood TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profiles (
                    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                    areas TEXT NOT NULL DEFAULT '[]',
                    moods TEXT NOT NULL DEFAULT '[]',
                    goals TEXT NOT NULL DEFAULT '[]',
                    first_step TEXT NOT NULL DEFAULT '',
                    completed_at TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS password_resets (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_reset_user
                    ON password_resets(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_conv_user
                    ON conversations(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_msg_conv
                    ON messages(conversation_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_moods_user
                    ON moods(user_id, created_at);
                """
            )

    def close(self):
        with self._lock:
            self._conn.close()

    # ---------------------------------------------------------------- users
    def create_user(self, name, email, password):
        email = email.strip().lower()
        user_id = uuid.uuid4().hex
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO users(id, name, email, password_hash, created_at)"
                " VALUES(?,?,?,?,?)",
                (user_id, name.strip(), email, hash_password(password), _iso()),
            )
        return self.get_user(user_id)

    def get_user(self, user_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE id=?", (user_id,)
            ).fetchone()
        return self._public_user(row)

    def get_user_by_email(self, email):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE email=?", (email.strip().lower(),)
            ).fetchone()
        return row

    def email_exists(self, email):
        return self.get_user_by_email(email) is not None

    @staticmethod
    def _public_user(row):
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "created_at": row["created_at"],
        }

    def authenticate(self, email, password):
        row = self.get_user_by_email(email)
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return self._public_user(row)

    # ------------------------------------------------------------- sessions
    def create_session(self, user_id, days=SESSION_DAYS):
        token = secrets.token_urlsafe(32)
        expires = _now() + timedelta(days=days)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions(token, user_id, created_at, expires_at)"
                " VALUES(?,?,?,?)",
                (token, user_id, _iso(), _iso(expires)),
            )
        return token, expires

    def user_for_token(self, token):
        if not token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT s.expires_at, u.* FROM sessions s JOIN users u"
                " ON u.id = s.user_id WHERE s.token=?",
                (token,),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] < _iso():
            self.delete_session(token)
            return None
        return self._public_user(row)

    def delete_session(self, token):
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sessions WHERE token=?", (token,))

    def delete_user_sessions(self, user_id):
        """Sign a user out everywhere (used after a password reset)."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))

    # ------------------------------------------------------- password resets
    def set_password(self, user_id, password):
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET password_hash=? WHERE id=?",
                (hash_password(password), user_id),
            )
        self.delete_user_sessions(user_id)

    def create_reset(self, email, ttl_minutes=30):
        """Mint a single-use reset token; returns (token, user) or None."""
        row = self.get_user_by_email(email)
        if row is None:
            return None
        token = secrets.token_urlsafe(32)
        expires = _now() + timedelta(minutes=ttl_minutes)
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM password_resets WHERE user_id=? AND used_at IS NULL",
                (row["id"],),
            )
            self._conn.execute(
                "DELETE FROM password_resets WHERE expires_at < ?", (_iso(),)
            )
            self._conn.execute(
                "INSERT INTO password_resets(token_hash, user_id, created_at,"
                " expires_at) VALUES(?,?,?,?)",
                (_token_hash(token), row["id"], _iso(), _iso(expires)),
            )
        return token, self._public_user(row)

    def consume_reset(self, token, password):
        """Redeem a reset token and set the new password (single use)."""
        if not token:
            return None
        digest = _token_hash(token)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM password_resets WHERE token_hash=?",
                (digest,),
            ).fetchone()
        if row is None or row["used_at"] is not None:
            return None
        if row["expires_at"] < _iso():
            return None
        user = self.get_user(row["user_id"])
        if user is None:
            return None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE password_resets SET used_at=? WHERE token_hash=?"
                " AND used_at IS NULL",
                (_iso(), digest),
            )
        if cursor.rowcount != 1:
            return None
        self.set_password(user["id"], password)
        return user

    # -------------------------------------------------------------- profiles
    @staticmethod
    def _decode_list(value):
        try:
            data = json.loads(value or "[]")
        except ValueError:
            return []
        return [str(item) for item in data] if isinstance(data, list) else []

    def get_profile(self, user_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM profiles WHERE user_id=?", (user_id,)
            ).fetchone()
        if row is None:
            return {
                "areas": [], "moods": [], "goals": [],
                "first_step": "", "completed_at": None,
                "onboarding_complete": False,
            }
        return {
            "areas": self._decode_list(row["areas"]),
            "moods": self._decode_list(row["moods"]),
            "goals": self._decode_list(row["goals"]),
            "first_step": row["first_step"] or "",
            "completed_at": row["completed_at"],
            "onboarding_complete": bool(row["completed_at"]),
        }

    def save_profile(self, user_id, areas=None, moods=None, goals=None,
                     first_step=None, complete=False):
        """Merge the supplied onboarding fields into the user's profile."""
        current = self.get_profile(user_id)
        if areas is not None:
            current["areas"] = list(areas)
        if moods is not None:
            current["moods"] = list(moods)
        if goals is not None:
            current["goals"] = list(goals)
        if first_step is not None:
            current["first_step"] = str(first_step)
        completed = current["completed_at"]
        if complete and not completed:
            completed = _iso()
        now = _iso()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO profiles(user_id, areas, moods, goals, first_step,"
                " completed_at, updated_at) VALUES(?,?,?,?,?,?,?)"
                " ON CONFLICT(user_id) DO UPDATE SET areas=excluded.areas,"
                " moods=excluded.moods, goals=excluded.goals,"
                " first_step=excluded.first_step,"
                " completed_at=COALESCE(profiles.completed_at, excluded.completed_at),"
                " updated_at=excluded.updated_at",
                (
                    user_id,
                    json.dumps(current["areas"], ensure_ascii=False),
                    json.dumps(current["moods"], ensure_ascii=False),
                    json.dumps(current["goals"], ensure_ascii=False),
                    current["first_step"],
                    completed,
                    now,
                ),
            )
        return self.get_profile(user_id)

    # -------------------------------------------------------- conversations
    def create_conversation(self, user_id, title="New conversation"):
        conv_id = uuid.uuid4().hex
        now = _iso()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO conversations(id, user_id, title, created_at, updated_at)"
                " VALUES(?,?,?,?,?)",
                (conv_id, user_id, title.strip() or "New conversation", now, now),
            )
        return self.get_conversation(user_id, conv_id)

    def get_conversation(self, user_id, conv_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE id=? AND user_id=?",
                (conv_id, user_id),
            ).fetchone()
        if row is None:
            return None
        with self._lock:
            count = self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id=?",
                (conv_id,),
            ).fetchone()[0]
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": count,
        }

    def list_conversations(self, user_id, limit=100):
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m"
                " WHERE m.conversation_id = c.id) AS message_count,"
                " (SELECT content FROM messages m WHERE m.conversation_id = c.id"
                "  ORDER BY created_at DESC LIMIT 1) AS last_message"
                " FROM conversations c WHERE c.user_id=?"
                " ORDER BY c.updated_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": r["message_count"],
                "preview": (r["last_message"] or "")[:140],
            }
            for r in rows
        ]

    def delete_conversation(self, user_id, conv_id):
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM conversations WHERE id=? AND user_id=?",
                (conv_id, user_id),
            )
        return cur.rowcount > 0

    def touch_conversation(self, user_id, conv_id, title=None):
        with self._lock, self._conn:
            if title:
                self._conn.execute(
                    "UPDATE conversations SET updated_at=?, title=?"
                    " WHERE id=? AND user_id=?",
                    (_iso(), title, conv_id, user_id),
                )
            else:
                self._conn.execute(
                    "UPDATE conversations SET updated_at=?"
                    " WHERE id=? AND user_id=?",
                    (_iso(), conv_id, user_id),
                )

    # -------------------------------------------------------------- messages
    def add_message(self, user_id, conv_id, role, content, sources=None,
                    safety="safe", llm_status="", latency_s=0.0):
        if self.get_conversation(user_id, conv_id) is None:
            raise KeyError("conversation not found")
        message_id = uuid.uuid4().hex
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO messages(id, conversation_id, role, content, sources,"
                " safety, llm_status, latency_s, created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    message_id, conv_id, role, content,
                    json.dumps(sources or [], ensure_ascii=False),
                    safety or "safe", llm_status or "", float(latency_s or 0),
                    _iso(),
                ),
            )
        return {
            "id": message_id,
            "conversation_id": conv_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "safety": safety or "safe",
            "llm_status": llm_status or "",
            "latency_s": latency_s or 0,
            "created_at": _iso(),
        }

    def get_messages(self, user_id, conv_id, limit=400):
        if self.get_conversation(user_id, conv_id) is None:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id=?"
                " ORDER BY created_at, rowid LIMIT ?",
                (conv_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            try:
                sources = json.loads(r["sources"])
            except ValueError:
                sources = []
            out.append({
                "id": r["id"],
                "conversation_id": r["conversation_id"],
                "role": r["role"],
                "content": r["content"],
                "sources": sources,
                "safety": r["safety"],
                "llm_status": r["llm_status"],
                "latency_s": r["latency_s"],
                "created_at": r["created_at"],
            })
        return out

    def recent_history(self, user_id, conv_id, limit=8):
        """The last messages as prompt history: role/content only."""
        messages = self.get_messages(user_id, conv_id) or []
        return [{"role": m["role"], "content": m["content"]} for m in messages[-limit:]]

    def recent_cross_chat_memory(self, user_id, exclude_conv_id=None,
                                 max_convos=4, max_msgs_per_convo=3):
        """Background from the user's own earlier messages, newest chat first.

        Only what the user wrote is used (not Sano's replies), the opening
        message(s) that describe the concern plus the latest one that shows
        where it ended. This is context for the model, never shown to the user.
        """
        convos = self.list_conversations(user_id, limit=max_convos + 3) or []
        snippets = []
        for conv in convos:
            cid = conv.get("id")
            if not cid or cid == exclude_conv_id:
                continue
            msgs = self.get_messages(user_id, cid) or []
            mine = [" ".join((m.get("content") or "").split())[:140]
                    for m in msgs if m.get("role") == "user"]
            mine = [t for t in mine if t]
            if len(mine) > max_msgs_per_convo:
                head = max_msgs_per_convo - 1
                mine = mine[:head] + mine[-1:]
            if mine:
                title = " ".join((conv.get("title") or "").split())[:50]
                header = f"[{title}] " if title else ""
                snippets.append(header + " / ".join(mine))
            if len(snippets) >= max_convos:
                break
        return "\n".join(snippets)

    # ---------------------------------------------------------------- moods
    def add_mood(self, user_id, mood, score, note=""):
        entry = {
            "id": uuid.uuid4().hex,
            "mood": str(mood)[:40],
            "score": max(0, min(100, int(score))),
            "note": str(note)[:500],
            "created_at": _iso(),
        }
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO moods(id, user_id, mood, score, note, created_at)"
                " VALUES(?,?,?,?,?,?)",
                (entry["id"], user_id, entry["mood"], entry["score"],
                 entry["note"], entry["created_at"]),
            )
        return entry

    def list_moods(self, user_id, limit=120):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM moods WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------------- stats
    def stats(self, user_id, days=30):
        with self._lock:
            conversations = self._conn.execute(
                "SELECT COUNT(*) FROM conversations WHERE user_id=?", (user_id,)
            ).fetchone()[0]
            messages = self._conn.execute(
                "SELECT COUNT(*) FROM messages m JOIN conversations c"
                " ON c.id = m.conversation_id WHERE c.user_id=? AND m.role='user'",
                (user_id,),
            ).fetchone()[0]
            first = self._conn.execute(
                "SELECT MIN(created_at) FROM conversations WHERE user_id=?",
                (user_id,),
            ).fetchone()[0]
            recent_rows = self._conn.execute(
                "SELECT m.content, m.created_at, m.role FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.user_id=? AND m.created_at >= ?"
                " ORDER BY m.created_at DESC LIMIT 600",
                (user_id, _iso(_now() - timedelta(days=days))),
            ).fetchall()
            latest_messages = self._conn.execute(
                "SELECT m.content, m.created_at, m.role FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.user_id=? ORDER BY m.created_at DESC LIMIT 400",
                (user_id,),
            ).fetchall()
            mood_rows = self._conn.execute(
                "SELECT score, mood, created_at FROM moods WHERE user_id=?"
                " ORDER BY created_at",
                (user_id,),
            ).fetchall()
            active_rows = self._conn.execute(
                "SELECT DISTINCT substr(m.created_at, 1, 10) AS day FROM messages m"
                " JOIN conversations c ON c.id = m.conversation_id"
                " WHERE c.user_id=? ORDER BY day DESC LIMIT 400",
                (user_id,),
            ).fetchall()

        active_days = [r["day"] for r in active_rows]
        by_day = {}
        for row in recent_rows:
            key = _day(row["created_at"])
            by_day.setdefault(key, {"date": key, "messages": 0})
            if row["role"] == "user":
                by_day[key]["messages"] += 1
        for row in mood_rows:
            key = _day(row["created_at"])
            entry = by_day.setdefault(key, {"date": key, "messages": 0})
            entry["mood"] = row["score"]

        series = []
        for offset in range(days - 1, -1, -1):
            key = _day(_now() - timedelta(days=offset))
            entry = by_day.get(key, {"date": key, "messages": 0})
            entry.setdefault("mood", None)
            series.append(entry)

        moods = [r["score"] for r in mood_rows]
        recent_moods = moods[-7:]
        previous_moods = moods[-14:-7]
        tone = round(sum(recent_moods) / len(recent_moods)) if recent_moods else None
        previous_tone = (
            round(sum(previous_moods) / len(previous_moods)) if previous_moods else None
        )
        stress = 100 - tone if tone is not None else None

        text_blob = " ".join(
            (r["content"] or "").lower()
            for r in latest_messages if r["role"] == "user"
        )
        topics = []
        for label, keywords in TOPIC_KEYWORDS.items():
            hits = sum(text_blob.count(word) for word in keywords)
            if hits:
                topics.append({"label": label, "count": hits})
        topics.sort(key=lambda t: t["count"], reverse=True)
        total_hits = sum(t["count"] for t in topics) or 1
        topics = [
            {**t, "pct": round(100 * t["count"] / total_hits)} for t in topics[:6]
        ]

        member_since = (first or _iso())[:10]
        return {
            "conversations": conversations,
            "messages": messages,
            "care_days": len(active_days),
            "streak": _streak(active_days),
            "active_today": _day(_iso()) in active_days,
            "member_since": member_since,
            "tone": tone,
            "previous_tone": previous_tone,
            "stress": stress,
            "mood_entries": len(moods),
            "series": series,
            "topics": topics,
            "recent_moods": [
                {"mood": r["mood"], "score": r["score"],
                 "created_at": r["created_at"]}
                for r in list(reversed(mood_rows))[:7]
            ],
        }

    def export_user(self, user_id):
        user = self.get_user(user_id)
        conversations = self.list_conversations(user_id, limit=500)
        for conv in conversations:
            conv["messages"] = self.get_messages(user_id, conv["id"]) or []
        return {
            "exported_at": _iso(),
            "user": user,
            "moods": self.list_moods(user_id, limit=1000),
            "stats": self.stats(user_id, days=90),
            "conversations": conversations,
        }


def _streak(active_days):
    """Consecutive days with activity ending today or yesterday."""
    if not active_days:
        return 0
    days = set(active_days)
    today = _now().date()
    cursor = today
    if today.isoformat() not in days:
        cursor = today - timedelta(days=1)
        if cursor.isoformat() not in days:
            return 0
    count = 0
    while cursor.isoformat() in days:
        count += 1
        cursor -= timedelta(days=1)
    return count