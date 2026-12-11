/* Shared helpers for the SANO web screens. */
window.Sano = (function () {
  async function api(path, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body && typeof opts.body !== "string") {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const res = await fetch(path, opts);
    let data = null;
    try { data = await res.json(); } catch (e) { data = {}; }
    if (!res.ok) {
      const err = new Error((data && data.error) || ("Request failed (" + res.status + ")"));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  /* Escaped text with paragraphs, lists and **bold** support. */
  function formatText(text) {
    const safe = esc(text);
    const blocks = safe.split(/\n{2,}/);
    return blocks.map(function (block) {
      const lines = block.split("\n").filter(Boolean);
      const isList = lines.length && lines.every(function (l) { return /^\s*[-*•]\s+/.test(l); });
      const inline = function (value) {
        return value.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      };
      if (isList) {
        return '<ul dir="auto">' + lines.map(function (l) {
          return "<li>" + inline(l.replace(/^\s*[-*•]\s+/, "")) + "</li>";
        }).join("") + "</ul>";
      }
      return '<p dir="auto">' + inline(block.replace(/\n/g, "<br>")) + "</p>";
    }).join("");
  }

  function initials(name) {
    return String(name || "S").trim().split(/\s+/).slice(0, 2)
      .map(function (p) { return p.charAt(0).toUpperCase(); }).join("");
  }

  function greeting() {
    const h = new Date().getHours();
    const ar = (document.documentElement.getAttribute('lang') === 'ar');
    if (h < 5) return ar ? "طاب ليلك" : "Good night";
    if (h < 12) return ar ? "صباح الخير" : "Good morning";
    if (h < 17) return ar ? "مساء الخير" : "Good afternoon";
    return ar ? "مساء الخير" : "Good evening";
  }

  function timeAgo(iso) {
    if (!iso) return "";
    const then = new Date(iso).getTime();
    const diff = Math.max(0, Date.now() - then);
    const mins = Math.round(diff / 60000);
    if (mins < 1) return "Just now";
    if (mins < 60) return mins + "m ago";
    const hours = Math.round(mins / 60);
    if (hours < 24) return hours + "h ago";
    const days = Math.round(hours / 24);
    if (days < 7) return days + "d ago";
    return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function dayGroup(iso) {
    const ar = (document.documentElement.getAttribute('lang') === 'ar');
    const date = new Date(iso);
    const today = new Date();
    const start = new Date(today.getFullYear(), today.getMonth(), today.getDate());
    const then = new Date(date.getFullYear(), date.getMonth(), date.getDate());
    const diff = Math.round((start - then) / 86400000);
    if (diff <= 0) return ar ? "اليوم" : "Today";
    if (diff === 1) return ar ? "أمس" : "Yesterday";
    if (diff < 7) return ar ? "آخر 7 أيام" : "Previous 7 Days";
    return date.toLocaleDateString(ar ? 'ar' : undefined, { month: "long", year: "numeric" });
  }

  function time(iso) {
    return new Date(iso).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  }

  function toast(message) {
    let el = document.getElementById("sano-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "sano-toast";
      el.className = "fixed bottom-6 left-1/2 -translate-x-1/2 z-[100] px-5 py-3 rounded-full " +
        "bg-primary text-on-primary font-label-lg text-label-lg shadow-modal transition-opacity duration-200";
      el.style.opacity = "0";
      document.body.appendChild(el);
    }
    el.textContent = message;
    el.style.opacity = "1";
    clearTimeout(el._timer);
    el._timer = setTimeout(function () { el.style.opacity = "0"; }, 2600);
  }

  function lang() { return (document.documentElement.getAttribute('lang') || 'en'); }
  function isAr() { return lang() === 'ar'; }
  function t(en, ar) { return isAr() ? ar : en; }
  function redirect(path) { window.location.href = path; }

  async function requireUser() {
    try {
      const data = await api("/api/me");
      return data.user;
    } catch (err) {
      if (err.status === 401) { redirect("/signin"); return null; }
      throw err;
    }
  }

  function trend(current, previous) {
    if (current == null || previous == null) return "";
    const delta = Math.round(current - previous);
    if (delta === 0) return "Stable";
    return (delta > 0 ? "+" : "") + delta + " pts";
  }

  return { api, esc, formatText, initials, greeting, timeAgo, dayGroup, time, toast, redirect, requireUser, trend, lang, isAr, t };
})();
