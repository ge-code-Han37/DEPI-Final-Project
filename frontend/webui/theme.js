/* SANO design tokens — shared by every screen (matches sano_system/DESIGN.md) */
tailwind.config = {
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        "surface": "#f3fbfc",
        "surface-dim": "#d4dbdc",
        "surface-bright": "#f3fbfc",
        "surface-container-lowest": "#ffffff",
        "surface-container-low": "#edf5f6",
        "surface-container": "#e7eff0",
        "surface-container-high": "#e2eaea",
        "surface-container-highest": "#dce4e5",
        "on-surface": "#151d1e",
        "on-surface-variant": "#404847",
        "inverse-surface": "#2a3233",
        "inverse-on-surface": "#eaf2f3",
        "outline": "#707977",
        "outline-variant": "#bfc8c6",
        "surface-tint": "#336761",
        "primary": "#003632",
        "on-primary": "#ffffff",
        "primary-container": "#164e49",
        "on-primary-container": "#89beb7",
        "inverse-primary": "#9bd1ca",
        "secondary": "#476554",
        "on-secondary": "#ffffff",
        "secondary-container": "#c6e8d2",
        "on-secondary-container": "#4b6958",
        "tertiary": "#302f3a",
        "on-tertiary": "#ffffff",
        "tertiary-container": "#464551",
        "on-tertiary-container": "#b6b2c2",
        "error": "#ba1a1a",
        "on-error": "#ffffff",
        "error-container": "#ffdad6",
        "on-error-container": "#93000a",
        "primary-fixed": "#b7ede6",
        "primary-fixed-dim": "#9bd1ca",
        "on-primary-fixed": "#00201d",
        "on-primary-fixed-variant": "#174f4a",
        "secondary-fixed": "#c9ead5",
        "secondary-fixed-dim": "#adceb9",
        "on-secondary-fixed": "#032113",
        "on-secondary-fixed-variant": "#304d3d",
        "tertiary-fixed": "#e4e0f0",
        "tertiary-fixed-dim": "#c8c4d4",
        "on-tertiary-fixed": "#1b1a25",
        "on-tertiary-fixed-variant": "#474552",
        "background": "#f3fbfc",
        "on-background": "#151d1e",
        "surface-variant": "#dce4e5"
      },
      fontFamily: {
        sans: ["Plus Jakarta Sans", "system-ui", "sans-serif"]
      },
      fontSize: {
        "display-lg": ["3.5rem", { lineHeight: "4.25rem", fontWeight: "700", letterSpacing: "-0.025em" }],
        "display-lg-mobile": ["2.25rem", { lineHeight: "2.75rem", fontWeight: "700", letterSpacing: "-0.02em" }],
        "headline-lg": ["2rem", { lineHeight: "2.5rem", fontWeight: "600", letterSpacing: "-0.015em" }],
        "headline-lg-mobile": ["1.5rem", { lineHeight: "2rem", fontWeight: "600" }],
        "headline-md": ["1.5rem", { lineHeight: "2rem", fontWeight: "600" }],
        "headline-sm": ["1.25rem", { lineHeight: "1.75rem", fontWeight: "600" }],
        "body-lg": ["1.125rem", { lineHeight: "1.75rem" }],
        "body-md": ["1rem", { lineHeight: "1.5rem" }],
        "body-sm": ["0.875rem", { lineHeight: "1.25rem" }],
        "label-lg": ["0.875rem", { lineHeight: "1.25rem", fontWeight: "600", letterSpacing: "0.01em" }],
        "label-md": ["0.75rem", { lineHeight: "1rem", fontWeight: "600", letterSpacing: "0.02em" }],
        "label-sm": ["0.6875rem", { lineHeight: "0.875rem", fontWeight: "500", letterSpacing: "0.03em" }]
      },
      borderRadius: { DEFAULT: "1rem", md: "1.5rem", lg: "2rem", xl: "3rem", full: "9999px" },
      spacing: {
        gutter: "1.5rem",
        "gutter-mobile": "1rem",
        margin: "2.5rem",
        "margin-mobile": "1.25rem",
        "space-xs": "0.25rem",
        "space-sm": "0.5rem",
        "space-md": "1rem",
        "space-lg": "1.5rem",
        "space-xl": "2.5rem"
      },
      boxShadow: {
        soft: "0 4px 20px -2px rgba(22,78,73,0.05), 0 1px 3px 0 rgba(22,78,73,0.02)",
        lift: "0 12px 28px -4px rgba(22,78,73,0.08), 0 4px 8px -2px rgba(22,78,73,0.03)",
        modal: "0 24px 48px -12px rgba(16,59,57,0.16)"
      }
    }
  }
};

/* Theme + language toggles (shared across all pages) */
(function () {
  const root = document.documentElement;
  function getTheme() { return localStorage.getItem('sano.theme') || 'light'; }
  function getLang() { return localStorage.getItem('sano.lang') || 'en'; }

  function applyTheme(theme) {
    if (theme === 'dark') root.classList.add('dark'); else root.classList.remove('dark');
    localStorage.setItem('sano.theme', theme);
    const icon = document.getElementById('theme-icon');
    if (icon) icon.textContent = theme === 'dark' ? 'light_mode' : 'dark_mode';
  }

  function applyLang(lang) {
    root.setAttribute('lang', lang);
    root.setAttribute('dir', lang === 'ar' ? 'rtl' : 'ltr');
    localStorage.setItem('sano.lang', lang);
    const btn = document.getElementById('lang-toggle');
    if (btn) btn.textContent = lang === 'ar' ? 'EN' : 'AR';
    // swap text via data-ar / data-en
    document.querySelectorAll('[data-ar]').forEach(function (el) {
      if (!el.dataset.en) el.dataset.en = el.textContent;
      el.textContent = lang === 'ar' ? el.dataset.ar : el.dataset.en;
    });
    document.querySelectorAll('[data-ar-placeholder]').forEach(function (el) {
      if (!el.dataset.enPlaceholder) el.dataset.enPlaceholder = el.getAttribute('placeholder');
      el.setAttribute('placeholder', lang === 'ar' ? el.dataset.arPlaceholder : el.dataset.enPlaceholder);
    });
    try { window.dispatchEvent(new CustomEvent('sano:langchange', { detail: { lang: lang } })); } catch (e) {}
  }

  // inject dark-mode overrides
  const darkStyle = document.createElement('style');
  darkStyle.textContent = `
    html.dark body { background-color: #0b1a1a !important; color: #eaf2f3 !important; }
    html.dark .bg-surface, html.dark .bg-background { background-color: #0b1a1a !important; }
    html.dark .bg-surface-container-lowest { background-color: #132626 !important; }
    html.dark .bg-surface-container-low { background-color: #102020 !important; }
    html.dark .bg-surface-container { background-color: #162d2d !important; }
    html.dark .bg-surface-container-high { background-color: #1c3636 !important; }
    html.dark .bg-surface-container-highest { background-color: #224040 !important; }
    html.dark .text-on-surface { color: #eaf2f3 !important; }
    html.dark .text-on-surface-variant { color: #bfc8c6 !important; }
    html.dark .text-primary { color: #9bd1ca !important; }
    html.dark .text-secondary { color: #adceb9 !important; }
    html.dark img[src*="logo.png"].w-auto { filter: brightness(0) saturate(100%) invert(68%) sepia(20%) saturate(600%) hue-rotate(125deg) brightness(100%) contrast(92%); }
    html.dark .border-surface-variant, html.dark .border-surface-container { border-color: #2a4a4a !important; }
    html.dark ::-webkit-scrollbar-thumb { background: rgba(155,209,202,.2); }
  `;
  document.head.appendChild(darkStyle);

  // apply on load
  applyTheme(getTheme());
  function runLang() { applyLang(getLang()); wire(); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', runLang);
  else runLang();

  // wire buttons (may be added later; retry on DOM ready)
  function wire() {
    const t = document.getElementById('theme-toggle');
    if (t && !t.dataset.wired) {
      t.dataset.wired = '1';
      t.addEventListener('click', function () { applyTheme(getTheme() === 'dark' ? 'light' : 'dark'); });
    }
    const l = document.getElementById('lang-toggle');
    if (l && !l.dataset.wired) {
      l.dataset.wired = '1';
      l.addEventListener('click', function () { applyLang(getLang() === 'ar' ? 'en' : 'ar'); });
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire);
  else wire();
  // re-wire after dynamic content
  setTimeout(wire, 500);
})();

/* Small shared layer: scrollbars + a few reusable classes */
(function () {
  const style = document.createElement("style");
  style.textContent = `
    ::-webkit-scrollbar{width:8px;height:8px}
    ::-webkit-scrollbar-thumb{background:rgba(22,78,73,.14);border-radius:99px}
    ::-webkit-scrollbar-track{background:transparent}
    html{scroll-behavior:smooth}
    .no-scrollbar::-webkit-scrollbar{display:none}
    .typing-dot{width:7px;height:7px;border-radius:99px;background:#476554;animation:sano-bounce 1s infinite}
    .typing-dot:nth-child(2){animation-delay:.15s}
    .typing-dot:nth-child(3){animation-delay:.3s}
    @keyframes sano-bounce{0%,80%,100%{transform:translateY(0);opacity:.45}40%{transform:translateY(-4px);opacity:1}}
    .sano-msg p{margin:0 0 .7rem}
    .sano-msg p:last-child{margin-bottom:0}
    .sano-msg ul{margin:.25rem 0 .7rem;padding-inline-start:1.25rem;list-style:disc}
    .sano-msg li{margin-bottom:.25rem}
    .sano-fade{animation:sano-fade .25s ease-out both}
    @keyframes sano-fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
    .sano-widget-panel{transform-origin:bottom right;transition:opacity .18s ease,transform .18s ease}
    .sano-widget-panel[hidden]{display:block;opacity:0;transform:translateY(10px) scale(.97);pointer-events:none}
  `;
  document.head.appendChild(style);
})();
