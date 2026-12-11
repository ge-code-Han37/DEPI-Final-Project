/* Floating Sano chatbot shared by the marketing pages and the dashboard. */
(function () {
  if (!window.Sano || document.getElementById('sano-widget')) return;

  const host = document.createElement('div');
  host.id = 'sano-widget';
  host.innerHTML = `
    <button id="sano-widget-toggle" aria-label="Chat with Sano"
      class="fixed bottom-6 right-6 z-[90] w-16 h-16 rounded-full bg-primary text-on-primary shadow-modal
             hover:bg-primary-container transition-all active:scale-95 flex items-center justify-center">
      <span class="material-symbols-outlined text-[28px]" style="font-variation-settings:'FILL' 1;">spa</span>
    </button>
    <section id="sano-widget-panel" hidden
      class="sano-widget-panel fixed bottom-24 right-6 z-[90] w-[380px] max-w-[calc(100vw-3rem)] h-[560px] max-h-[calc(100vh-8rem)]
             bg-surface-container-lowest rounded-3xl shadow-modal flex flex-col overflow-hidden border border-outline-variant/30">
      <header class="px-5 py-4 bg-surface-container-low flex items-center gap-3 shrink-0">
        <div class="w-10 h-10 rounded-2xl bg-secondary-container flex items-center justify-center text-primary">
          <span class="material-symbols-outlined text-[22px]" style="font-variation-settings:'FILL' 1;">spa</span>
        </div>
        <div class="flex-1 min-w-0">
          <div class="font-label-lg text-label-lg text-on-surface font-semibold">Sano</div>
          <div class="font-label-sm text-label-sm text-on-surface-variant flex items-center gap-1.5">
            <span class="w-1.5 h-1.5 rounded-full bg-secondary"></span> Private companion
          </div>
        </div>
        <button id="sano-widget-close" aria-label="Close chat"
          class="p-1.5 rounded-full hover:bg-surface-container text-on-surface-variant hover:text-on-surface transition-colors">
          <span class="material-symbols-outlined text-[20px]">close</span>
        </button>
      </header>
      <div id="sano-widget-log" class="flex-1 overflow-y-auto px-4 py-5 space-y-4 bg-surface-container-lowest"></div>
      <div class="px-4 pb-4 pt-2 bg-surface-container-lowest shrink-0">
        <div class="rounded-2xl bg-surface-container-low focus-within:bg-white focus-within:shadow-soft transition-all p-2 flex items-end gap-2">
          <textarea id="sano-widget-input" rows="1" placeholder="Message Sano…"
            class="flex-1 bg-transparent resize-none focus:outline-none px-2 py-2 font-body-sm text-body-sm text-on-surface placeholder:text-on-surface-variant max-h-24"></textarea>
          <button id="sano-widget-send" aria-label="Send message"
            class="w-9 h-9 shrink-0 rounded-full bg-primary text-on-primary flex items-center justify-center hover:bg-primary-container transition-colors">
            <span class="material-symbols-outlined text-[18px]">arrow_upward</span>
          </button>
        </div>
        <p class="text-center font-label-sm text-label-sm text-outline mt-2">Sano offers support, not medical diagnosis.</p>
      </div>
    </section>`;
  document.body.appendChild(host);

  const panel = document.getElementById('sano-widget-panel');
  const log = document.getElementById('sano-widget-log');
  const input = document.getElementById('sano-widget-input');
  const sendBtn = document.getElementById('sano-widget-send');
  let busy = false;
  let greeted = false;

  function open() {
    panel.hidden = false;
    panel.style.opacity = '1';
    panel.style.transform = 'none';
    panel.style.pointerEvents = 'auto';
    input.focus();
    if (!greeted) {
      greeted = true;
      addBot("Hi, I'm Sano. This is a quiet, private space. What's on your mind today?");
    }
  }
  function close() {
    panel.hidden = true;
    panel.style.opacity = '0';
    panel.style.transform = 'translateY(10px) scale(.97)';
    panel.style.pointerEvents = 'none';
  }

  function bubble(role, html) {
    const row = document.createElement('div');
    row.className = 'sano-fade flex ' + (role === 'user' ? 'justify-end' : 'justify-start');
    const inner = role === 'user'
      ? `<div class="max-w-[85%] bg-primary text-on-primary rounded-3xl rounded-tr-md px-4 py-3 font-body-sm text-body-sm leading-relaxed whitespace-pre-wrap"></div>`
      : `<div class="max-w-[90%] flex gap-2">
           <div class="w-7 h-7 rounded-xl bg-secondary-container flex items-center justify-center shrink-0 mt-0.5">
             <span class="material-symbols-outlined text-[15px] text-primary" style="font-variation-settings:'FILL' 1;">spa</span>
           </div>
           <div class="bg-surface-container-low text-on-surface rounded-3xl rounded-tl-md px-4 py-3 font-body-sm text-body-sm leading-relaxed sano-msg"></div>
         </div>`;
    row.innerHTML = inner;
    if (role === 'user') {
      row.firstElementChild.textContent = html;
    } else {
      row.querySelector('.sano-msg').innerHTML = html;
    }
    log.appendChild(row);
    log.scrollTop = log.scrollHeight;
    return row;
  }

  function addBot(text) { bubble('assistant', Sano.formatText(text)); }
  function addUser(text) { bubble('user', text); }

  function typing() {
    const row = bubble('assistant', '<span class="flex gap-1 py-1"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></span>');
    row.id = 'sano-widget-typing';
    return row;
  }

  async function send() {
    const text = input.value.trim();
    if (!text || busy) return;
    busy = true;
    input.value = '';
    input.style.height = 'auto';
    addUser(text);
    const pending = typing();
    try {
      const data = await Sano.api('/api/chat', {
        method: 'POST',
        body: { message: text, conversation_id: localStorage.getItem('sano.widget.conversation') || '' }
      });
      localStorage.setItem('sano.widget.conversation', data.conversation_id);
      pending.remove();
      addBot(data.reply.content);
      if (data.crisis) {
        Sano.toast('If you are in immediate danger, please call your local emergency line.');
      }
    } catch (err) {
      pending.remove();
      if (err.status === 401) {
        addBot('To keep your conversation private and saved, please sign in first. I will take you there now.');
        setTimeout(function () { window.location.href = '/signin'; }, 900);
      } else {
        addBot('I could not reach the service just now. Please try again in a moment.');
      }
    } finally {
      busy = false;
      input.focus();
    }
  }

  document.getElementById('sano-widget-toggle').addEventListener('click', function () {
    if (panel.hidden) open(); else close();
  });
  document.getElementById('sano-widget-close').addEventListener('click', close);
  sendBtn.addEventListener('click', send);
  input.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send(); }
  });
  input.addEventListener('input', function () {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 96) + 'px';
  });
})();
