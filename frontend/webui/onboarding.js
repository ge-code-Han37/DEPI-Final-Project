/* Shared data + helpers for the three Sano onboarding steps. */
window.SanoOnboarding = (function () {
  const AREAS = [
    { id: "stress", icon: "air", title: "Managing Stress & Pressure", tag: "Somatic & CBT breathwork",
      desc: "Grounding exercises, workday cognitive decompression, and somatic nervous system regulation." },
    { id: "anxiety", icon: "waves", title: "Anxiety & Overthinking", tag: "Cognitive re-anchoring",
      desc: "Calming cognitive spirals, guided thought untangling, and proactive heart-rate resets." },
    { id: "low-mood", icon: "wb_sunny", title: "Low Mood & Energy", tag: "Low-effort warmth",
      desc: "Gentle morning anchors, micro-journaling, and quiet, low-friction compassionate presence." },
    { id: "rumination", icon: "laptop_chromebook", title: "Work-Life Rumination", tag: "Evening boundary ritual",
      desc: "Setting mental boundaries, unwinding from rapid alerts, and intentional evening detachment." },
    { id: "transitions", icon: "explore", title: "Navigating Life Shifts", tag: "Values alignment",
      desc: "Relationship changes, career crossroads, relocation, and rediscovering authentic purpose." },
    { id: "sleep", icon: "bedtime", title: "Sleep Quality & Rest", tag: "Parasympathetic pacing",
      desc: "Bedtime neuro-decompression, 4-7-8 breathing soundscapes, and nighttime mind-clearing." },
    { id: "open-space", icon: "forum", title: "Open Space to Talk", tag: "No structure needed", wide: true,
      desc: "A non-judgmental, pressure-free sounding board. No structured prompts required—simply share whatever is unfolding right now in your internal world." }
  ];

  const MOODS = [
    { id: "calm", icon: "water_drop", title: "Calm & Grounded", desc: "Steady, present, balanced" },
    { id: "overwhelmed", icon: "cyclone", title: "Overwhelmed", desc: "A lot arriving at once, racing mind" },
    { id: "anxious", icon: "air", title: "Anxious & On Edge", desc: "Restless tension, physical tightness" },
    { id: "fatigued", icon: "battery_low", title: "Fatigued / Drained", desc: "Low reserves, heavy energy" },
    { id: "clarity", icon: "filter_vintage", title: "Seeking Clarity", desc: "In transition, contemplative" },
    { id: "unsure", icon: "psychology_alt", title: "Not Sure", desc: "Hard to describe, just taking it slow" }
  ];

  const GOALS = [
    { id: "wind-down", title: "Evening Cognitive Wind-Down",
      desc: "Relieve late-night work rumination before sleep with soothing decompressive prompts." },
    { id: "breathwork", title: "Somatic & Breathwork Micro-Practices",
      desc: "Quick 3-min vagal nerve resets during stressful moments to restore biological calm." },
    { id: "patterns", title: "Spotting Triggers & Patterns",
      desc: "AI-guided reflection on weekly stressors, identifying hidden cognitive patterns without judgment." },
    { id: "self-talk", title: "Building Compassionate Self-Talk",
      desc: "Gentle reframing of self-criticism and impostor feelings into sustaining self-acceptance." },
    { id: "vent", title: "Safe, Unhurried Space to Vent", wide: true,
      desc: "Expressing thoughts openly whenever you need, free of unsolicited advice or the fear of being misunderstood." }
  ];

  const FIRST_STEPS = {
    winddown: { icon: "bedtime", title: "3-Minute Evening Wind-Down", badge: "Recommended",
      desc: "Gentle guided somatic breathing and light prompt to release daytime tensions before sleep.",
      meta: "Paced session · Audio or Text" },
    open: { icon: "all_inclusive", title: "Open Conversational Space",
      desc: "Speak freely without any set agenda. Share anything that is on your mind today.",
      meta: "Self-directed exploration" }
  };

  function byId(list, id) {
    for (let i = 0; i < list.length; i++) { if (list[i].id === id) return list[i]; }
    return null;
  }

  function stepNav(active) {
    const steps = [
      ["support", "1. Areas of Support"],
      ["emotional", "2. Emotional Pulse"],
      ["ready", "3. Sanctuary Ready"]
    ];
    return steps.map(function (step, index) {
      const on = step[0] === active;
      return (index ? '<span class="material-symbols-outlined text-[14px] text-outline-variant">chevron_right</span>' : "") +
        '<a class="' + (on
          ? "px-space-md py-space-xs rounded-full bg-secondary-container text-on-secondary-fixed-variant font-semibold"
          : "px-space-md py-space-xs rounded-full text-on-surface-variant hover:text-on-surface font-label-md text-label-md") +
        ' transition-colors" href="/onboarding/' + step[0] + '"' +
        (on ? ' aria-current="page"' : "") + '>' + step[1] + "</a>";
    }).join("");
  }

  function initials(name) {
    return String(name || "S").trim().split(/\s+/).slice(0, 2)
      .map(function (part) { return part.charAt(0).toUpperCase(); }).join("");
  }

  function save(payload) {
    return Sano.api("/api/onboarding", { method: "POST", body: payload });
  }

  async function load() {
    try {
      return await Sano.api("/api/me");
    } catch (err) {
      if (err.status === 401) { Sano.redirect("/signin"); return null; }
      throw err;
    }
  }

  function wireChrome(user) {
    const name = document.getElementById("nav-name");
    if (name) name.textContent = initials(user.name);
    const skip = document.getElementById("skip-onboarding");
    if (skip) {
      skip.addEventListener("click", async function (event) {
        event.preventDefault();
        skip.textContent = "Skipping…";
        try { await save({ complete: true }); } catch (err) {}
        Sano.redirect("/chat");
      });
    }
  }

  return {
    AREAS, MOODS, GOALS, FIRST_STEPS, byId, stepNav, initials, save, load, wireChrome
  };
})();
