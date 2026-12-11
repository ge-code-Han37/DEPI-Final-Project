/* SANO shared front-end helpers */
(function () {
  const API = "";
  const LANG_KEY = "sano_lang";

  function getLang() {
    try {
      const saved = (localStorage.getItem(LANG_KEY) || "").toLowerCase();
      if (saved === "ar" || saved === "en") return saved;
    } catch (_) {}
    const nav = (navigator.language || "en").toLowerCase();
    return nav.startsWith("ar") ? "ar" : "en";
  }

  function setLang(lang) {
    const clean = lang === "ar" ? "ar" : "en";
    try { localStorage.setItem(LANG_KEY, clean); } catch (_) {}
    document.documentElement.lang = clean;
    document.documentElement.dir = clean === "ar" ? "rtl" : "ltr";
    return clean;
  }

  function isAr() { return getLang() === "ar"; }

  const STRINGS = {
    en: {
      appName: "SANO",
      tagline: "Mental health support & self-reflection",
      navChat: "Chat",
      navCheckin: "Check-in",
      navHistory: "History",
      navAbout: "How SANO works",
      newChat: "New chat",
      clearChat: "Clear chat",
      history: "Recent chats",
      noChats: "No conversations yet.",
      send: "Send",
      placeholder: "Write what is on your mind…",
      disclaimer: "SANO is a supportive AI assistant, not a doctor or therapist. It does not diagnose or prescribe. In an emergency or if you feel unsafe, contact local emergency services or someone you trust.",
      crisisTitle: "Immediate support is available",
      crisisBody: "You do not have to carry this alone. Please reach out to someone you trust or contact local emergency services right now.",
      egyptLine: "Egypt mental health support / emergency: 123 (Ambulance) · 08008880700 / 16328 (Mental Health)",
      intlLine: "International crisis lines: findahelpline.com or your local emergency number",
      sourceNote: "Based on SANO's knowledge base",
      sourcesLabel: "Sources",
      openSources: "View sources",
      hideSources: "Hide sources",
      severityTitle: "Self-report severity summary",
      severityNote: "From your answers to the 42-item questionnaire — a severity band, not a medical diagnosis.",
      moodCheck: "Daily check-in",
      saveCheckin: "Save check-in",
      savedCheckin: "Check-in saved",
      trend7: "7-day mood trend",
      noCheckins: "No check-ins recorded yet. Log how today feels to see your trend.",
      today: "Today",
      yesterday: "Yesterday",
      earlier: "Earlier",
      untitled: "New conversation",
      deleteChat: "Delete",
      deleted: "Conversation removed",
      cleared: "Chat cleared",
      errGeneric: "Something went wrong. Please try again.",
      errNetwork: "Could not reach the server. Check that the backend is running.",
      errEmpty: "Please write a message first.",
      thinking: "Thinking…",
      emptyTitle: "How are you holding up today?",
      emptyBody: "You can talk through what is weighing on you, explore anxiety, low mood, sleep, or stress, or ask a general mental health question.",
      prompts: [
        "I have been feeling overwhelmed and can't sleep properly lately.",
        "I feel drained and unmotivated at work or study.",
        "What helps calm racing thoughts before bed?",
        "I just want to talk through something heavy."
      ],
      bandNormal: "Normal",
      bandMild: "Mild",
      bandModerate: "Moderate",
      bandSevere: "Severe",
      bandExtremelySevere: "Extremely severe",
      scaleDepression: "Depression",
      scaleAnxiety: "Anxiety",
      scaleStress: "Stress",
      aboutTitle: "How SANO works",
      aboutIntro: "SANO is a conversational support assistant designed to help you reflect, explore patterns in mood, stress, sleep, or worry, and learn evidence-informed coping ideas.",
      aboutLimitsTitle: "What SANO cannot do",
      aboutLimits: [
        "Diagnose mental health conditions or interpret clinical tests.",
        "Recommend, start, stop, or adjust medications or doses.",
        "Replace a licensed therapist, doctor, or crisis service."
      ],
      aboutPrivacyTitle: "Conversations & check-ins",
      aboutPrivacy: "Your chats and daily check-ins are stored locally so you can revisit them or clear them whenever you like.",
      aboutCrisisTitle: "If you are in distress or at risk",
      aboutCrisis: "If you are thinking about harming yourself or feel in immediate danger, please stop relying on chat and reach out to a trusted person, local emergency services, or a crisis line right away.",
      startChatting: "Start a conversation",
      openCheckin: "Open check-in"
    },
    ar: {
      appName: "سانو",
      tagline: "مساحة داعمة للفضفضة والتأمل النفسي",
      navChat: "المحادثة",
      navCheckin: "المتابعة اليومية",
      navHistory: "السجل",
      navAbout: "عن سانو",
      newChat: "محادثة جديدة",
      clearChat: "مسح المحادثة",
      history: "المحادثات الأخيرة",
      noChats: "لا توجد محادثات بعد.",
      send: "إرسال",
      placeholder: "اكتب اللي حاسس بيه أو شاغل بالك…",
      disclaimer: "سانو مساعد داعم بالذكاء الاصطناعي وليس طبيباً أو معالجاً نفسياً، ولا يقدّم تشخيصاً أو وصفة دوائية. في الحالات الطارئة أو إذا شعرت بعدم الأمان، تواصل مع الطوارئ المحلية أو شخص تثق به.",
      crisisTitle: "الدعم الفوري متاح الآن",
      crisisBody: "لست مضطراً لتحمل هذا وحدك. يُرجى التواصل فوراً مع شخص تثق به أو الاتصال بخدمات الطوارئ المحلية.",
      egyptLine: "الدعم النفسي والطوارئ في مصر: 123 (الإسعاف) · 08008880700 / 16328 (الصحة النفسية)",
      intlLine: "خطوط المساعدة الدولية: findahelpline.com أو رقم الطوارئ المحلي في بلدك",
      sourceNote: "مستند إلى قاعدة المعرفة في سانو",
      sourcesLabel: "المصادر",
      openSources: "عرض المصادر",
      hideSources: "إخفاء المصادر",
      severityTitle: "ملخص تقدير الشدة من الاستبيان",
      severityNote: "بناءً على إجاباتك عن الأسئلة الـ 42 — تقدير لمستوى الشدة وليس تشخيصاً طبياً.",
      moodCheck: "تسجيل حالة اليوم",
      saveCheckin: "حفظ التسجيل",
      savedCheckin: "تم حفظ تسجيل اليوم",
      trend7: "مؤشر المزاج خلال 7 أيام",
      noCheckins: "لا توجد تسجيلات بعد. سجّل إحساسك اليوم لمتابعة المؤشر.",
      today: "اليوم",
      yesterday: "أمس",
      earlier: "سابقاً",
      untitled: "محادثة جديدة",
      deleteChat: "حذف",
      deleted: "تم حذف المحادثة",
      cleared: "تم مسح المحادثة",
      errGeneric: "حدث خطأ ما. حاول مرة أخرى.",
      errNetwork: "تعذر الوصول إلى الخادم. تأكد من تشغيل الخادم الخلفي.",
      errEmpty: "من فضلك اكتب رسالة أولاً.",
      thinking: "جاري التفكير…",
      emptyTitle: "عامل إيه النهاردة؟",
      emptyBody: "تقدر تحكي عن اللي مضايقك أو تفضفض بخصوص القلق، الحزن، النوم، أو الضغط، أو تسأل سؤال عام عن الصحة النفسية.",
      prompts: [
        "بقالي فترة حاسس بضغط كبير ومش عارف أنام كويس.",
        "حاسس بهبوط ومفيش دافع في الشغل أو المذاكرة.",
        "إيه اللي ممكن يهدّي الأفكار الكتير قبل النوم؟",
        "محتاج بس أحكي عن حاجة تقيلة جوايا."
      ],
      bandNormal: "طبيعي",
      bandMild: "خفيف",
      bandModerate: "متوسط",
      bandSevere: "شديد",
      bandExtremelySevere: "شديد جداً",
      scaleDepression: "الاكتئاب",
      scaleAnxiety: "القلق",
      scaleStress: "التوتر",
      aboutTitle: "كيف يعمل سانو",
      aboutIntro: "سانو مساعد حواري داعم لمساعدتك على التأمل وفهم أنماط المزاج أو التوتر أو النوم أو القلق، والتعرف على أفكار عملية مبنية على أسس معرفية.",
      aboutLimitsTitle: "ما الذي لا يقدّمه سانو",
      aboutLimits: [
        "تشخيص الحالات النفسية أو تفسير الفحوصات الطبية.",
        "اقتراح أو بدء أو إيقاف أو تعديل الأدوية أو جرعاتها.",
        "البديل عن الطبيب أو المعالج النفسي المختص أو خدمات الطوارئ."
      ],
      aboutPrivacyTitle: "المحادثات والتسجيلات اليومية",
      aboutPrivacy: "تُحفظ محادثاتك وتسجيلاتك اليومية محلياً لتتمكن من الرجوع إليها أو مسحها في أي وقت.",
      aboutCrisisTitle: "إذا كنت تمر بأزمة أو تشعر بالخطر",
      aboutCrisis: "إذا راودتك أفكار حول إيذاء نفسك أو شعرت بخطر فوري، يُرجى عدم الاكتفاء بالمحادثة والتواصل فوراً مع شخص تثق به أو مع الطوارئ أو خط مساندة.",
      startChatting: "ابدأ محادثة",
      openCheckin: "افتح المتابعة اليومية"
    }
  };

  function t(key) {
    const lang = getLang();
    return (STRINGS[lang] && STRINGS[lang][key]) ?? STRINGS.en[key] ?? key;
  }

  function hasArabic(text) {
    return /[\u0600-\u06FF]/.test(String(text || ""));
  }

  function cleanArabicPunctuation(text) {
    return String(text == null ? "" : text)
      .replace(/\r\n/g, "\n")
      .split("\n")
      .map(function (line) {
        if (/^\s*[-*•]\s+/.test(line)) {
          return line.replace(/^(\s*[-*•]\s+)[.,،؛:]+(?=\S)/, "$1");
        }
        return line.replace(/^\s*[.,،؛:]+(?=\s*[\u0600-\u06FFA-Za-z0-9])/, "");
      })
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function textDir(text) {
    const cleaned = cleanArabicPunctuation(text);
    if (hasArabic(cleaned)) return "rtl";
    if (/[A-Za-z]/.test(cleaned)) return "ltr";
    return getLang() === "ar" ? "rtl" : "ltr";
  }

  setLang(getLang());

  async function api(path, opts = {}) {
    const isFormData = typeof FormData !== "undefined" && opts.body instanceof FormData;
    const isPlainObj =
      opts.body !== null &&
      typeof opts.body === "object" &&
      !isFormData &&
      !(opts.body instanceof URLSearchParams) &&
      !(opts.body instanceof Blob) &&
      !ArrayBuffer.isView(opts.body) &&
      !(opts.body instanceof ArrayBuffer);

    const headers = Object.assign(
      isFormData ? {} : { "Content-Type": "application/json" },
      opts.headers || {}
    );
    const body = isPlainObj ? JSON.stringify(opts.body) : opts.body;

    let res;
    try {
      res = await fetch(API + path, Object.assign({}, opts, { headers, body }));
    } catch (_) {
      const err = new Error(t("errNetwork"));
      err.code = "network";
      throw err;
    }
    let data = null;
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) {
      const msg = (data && data.error && data.error.message) || t("errGeneric");
      const err = new Error(msg);
      err.status = res.status;
      err.code = data && data.error && data.error.code;
      throw err;
    }
    return data;
  }

  function esc(s) {
    return cleanArabicPunctuation(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatText(raw) {
    const cleaned = cleanArabicPunctuation(raw);
    if (!cleaned) return "";
    const paragraphs = cleaned.split(/\n{2,}/);
    return paragraphs.map((block) => {
      const lines = block.split("\n");
      const listItems = lines.filter((l) => /^\s*[-*•]\s+/.test(l));
      if (listItems.length === lines.length && listItems.length > 0) {
        const items = listItems.map((l) => `<li>${inlineFormat(l.replace(/^\s*[-*•]\s+/, ""))}</li>`).join("");
        return `<ul>${items}</ul>`;
      }
      return `<p>${lines.map(inlineFormat).join("<br>")}</p>`;
    }).join("");
  }

  function inlineFormat(line) {
    return esc(line)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function initials(name) {
    const parts = String(name || "S").trim().split(/\s+/);
    return ((parts[0] && parts[0][0]) || "") + ((parts[1] && parts[1][0]) || parts[0]?.[1] || "");
  }

  function greeting(name) {
    const h = new Date().getHours();
    const clean = name ? ` ${name}` : "";
    if (isAr()) {
      if (h < 12) return `صباح الخير${clean}`;
      if (h < 18) return `مساء الخير${clean}`;
      return `مساء النور${clean}`;
    }
    if (h < 12) return `Good morning${clean}`;
    if (h < 18) return `Good afternoon${clean}`;
    return `Good evening${clean}`;
  }

  function parseTs(ts) {
    if (!ts) return null;
    const d = new Date(ts.includes("T") ? ts : ts.replace(" ", "T") + "Z");
    return Number.isNaN(d.getTime()) ? new Date(ts) : d;
  }

  function timeAgo(ts) {
    const d = parseTs(ts);
    if (!d) return "";
    const sec = Math.max(0, Math.floor((Date.now() - d.getTime()) / 1000));
    if (isAr()) {
      if (sec < 45) return "الآن";
      const min = Math.floor(sec / 60);
      if (min < 60) return `منذ ${min} د`;
      const hr = Math.floor(min / 60);
      if (hr < 24) return `منذ ${hr} س`;
      const day = Math.floor(hr / 24);
      return `منذ ${day} ي`;
    }
    if (sec < 45) return "just now";
    const min = Math.floor(sec / 60);
    if (min < 60) return `${min}m ago`;
    const hr = Math.floor(min / 60);
    if (hr < 24) return `${hr}h ago`;
    const day = Math.floor(hr / 24);
    return `${day}d ago`;
  }

  function dayGroup(ts) {
    const d = parseTs(ts);
    if (!d) return t("earlier");
    const now = new Date();
    const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const yestStart = new Date(todayStart.getTime() - 86400000);
    if (d >= todayStart) return t("today");
    if (d >= yestStart) return t("yesterday");
    return t("earlier");
  }

  function time(ts) {
    const d = parseTs(ts);
    if (!d) return "";
    return d.toLocaleTimeString(isAr() ? "ar-EG" : [], { hour: "2-digit", minute: "2-digit" });
  }

  function toast(msg, isError = false) {
    const cleanMsg = cleanArabicPunctuation(msg);
    let el = document.getElementById("sano-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "sano-toast";
      el.className = "toast";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      document.body.appendChild(el);
    }
    el.dir = textDir(cleanMsg);
    el.textContent = cleanMsg;
    el.classList.toggle("error", Boolean(isError));
    el.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function redirect(url) {
    window.location.replace(url);
  }

  async function requireUser() {
    return { id: "local", name: isAr() ? "صديق سانو" : "Friend" };
  }

  function trend(values) {
    if (!values || values.length < 2) return "";
    const diff = values[values.length - 1] - values[0];
    if (isAr()) {
      if (diff >= 1) return "تحسّن ملحوظ";
      if (diff <= -1) return "انخفاض طفيف";
      return "مستقر";
    }
    if (diff >= 1) return "Trending up";
    if (diff <= -1) return "Trending down";
    return "Steady";
  }

  window.Sano = {
    api, esc, formatText, cleanArabicPunctuation, hasArabic, textDir,
    initials, greeting, timeAgo, dayGroup, time,
    toast, redirect, requireUser, trend,
    lang: getLang, setLang, isAr, t
  };
})();
