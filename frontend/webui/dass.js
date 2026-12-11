/* DASS-42 questionnaire for the Sano chat.
 *
 * Collects the 42 answers (1..4, in item order Q1..Q42) and hands the array to
 * the callback; the chat posts it as `responses` and the backend scores it
 * (ai/scoring.py). English items are from the DASS codebook. The Arabic text
 * below is a DRAFT translation: replace ITEMS_AR with the validated Arabic
 * DASS-42 wording before real use.
 */
(function () {
  var ITEMS_EN = [
    "I found myself getting upset by quite trivial things.",
    "I was aware of dryness of my mouth.",
    "I couldn't seem to experience any positive feeling at all.",
    "I experienced breathing difficulty (eg, excessively rapid breathing, breathlessness in the absence of physical exertion).",
    "I just couldn't seem to get going.",
    "I tended to over-react to situations.",
    "I had a feeling of shakiness (eg, legs going to give way).",
    "I found it difficult to relax.",
    "I found myself in situations that made me so anxious I was most relieved when they ended.",
    "I felt that I had nothing to look forward to.",
    "I found myself getting upset rather easily.",
    "I felt that I was using a lot of nervous energy.",
    "I felt sad and depressed.",
    "I found myself getting impatient when I was delayed in any way (eg, elevators, traffic lights, being kept waiting).",
    "I had a feeling of faintness.",
    "I felt that I had lost interest in just about everything.",
    "I felt I wasn't worth much as a person.",
    "I felt that I was rather touchy.",
    "I perspired noticeably (eg, hands sweaty) in the absence of high temperatures or physical exertion.",
    "I felt scared without any good reason.",
    "I felt that life wasn't worthwhile.",
    "I found it hard to wind down.",
    "I had difficulty in swallowing.",
    "I couldn't seem to get any enjoyment out of the things I did.",
    "I was aware of the action of my heart in the absence of physical exertion (eg, sense of heart rate increase, heart missing a beat).",
    "I felt down-hearted and blue.",
    "I found that I was very irritable.",
    "I felt I was close to panic.",
    "I found it hard to calm down after something upset me.",
    "I feared that I would be \"thrown\" by some trivial but unfamiliar task.",
    "I was unable to become enthusiastic about anything.",
    "I found it difficult to tolerate interruptions to what I was doing.",
    "I was in a state of nervous tension.",
    "I felt I was pretty worthless.",
    "I was intolerant of anything that kept me from getting on with what I was doing.",
    "I felt terrified.",
    "I could see nothing in the future to be hopeful about.",
    "I felt that life was meaningless.",
    "I found myself getting agitated.",
    "I was worried about situations in which I might panic and make a fool of myself.",
    "I experienced trembling (eg, in the hands).",
    "I found it difficult to work up the initiative to do things."
  ];

  // DRAFT Arabic translation (not the validated instrument wording).
  var ITEMS_AR = [
    "وجدت نفسي أنزعج بسبب أمور تافهة.",
    "لاحظت جفافًا في فمي.",
    "لم أستطع أن أشعر بأي شعور إيجابي على الإطلاق.",
    "عانيت من صعوبة في التنفس (مثل التنفس السريع جدًا أو ضيق النفس دون بذل مجهود بدني).",
    "لم أستطع أن أبدأ في فعل أي شيء.",
    "بالغت في ردّ فعلي تجاه المواقف.",
    "شعرت برجفة (مثل ارتخاء الساقين).",
    "وجدت صعوبة في الاسترخاء.",
    "وجدت نفسي في مواقف سببت لي قلقًا شديدًا لدرجة أنني ارتحت كثيرًا عندما انتهت.",
    "شعرت أنه ليس لدي ما أتطلع إليه.",
    "وجدت نفسي أنزعج بسهولة.",
    "شعرت أنني أستهلك قدرًا كبيرًا من الطاقة العصبية.",
    "شعرت بالحزن والاكتئاب.",
    "وجدت نفسي أفقد صبري عند أي تأخير (مثل المصاعد وإشارات المرور والانتظار).",
    "شعرت بدوخة وكأنني على وشك الإغماء.",
    "شعرت أنني فقدت الاهتمام بكل شيء تقريبًا.",
    "شعرت أنني لا أساوي الكثير كإنسان.",
    "شعرت أنني حساس جدًا لأي كلمة أو موقف.",
    "تعرقت بشكل ملحوظ (مثل تعرق اليدين) دون ارتفاع في الحرارة أو بذل مجهود بدني.",
    "شعرت بالخوف دون سبب وجيه.",
    "شعرت أن الحياة لا تستحق العناء.",
    "وجدت صعوبة في تهدئة نفسي.",
    "واجهت صعوبة في البلع.",
    "لم أستطع أن أستمتع بأي شيء قمت به.",
    "شعرت بنبضات قلبي دون بذل مجهود بدني (مثل تسارع النبض أو فقدان نبضة).",
    "شعرت بالضيق والحزن.",
    "وجدت أنني أغضب بسهولة شديدة.",
    "شعرت أنني على وشك الإصابة بنوبة ذعر.",
    "وجدت صعوبة في تهدئة نفسي بعد أن يزعجني شيء ما.",
    "خشيت أن أرتبك بسبب مهمة تافهة لكنها غير مألوفة.",
    "لم أستطع أن أتحمس لأي شيء.",
    "وجدت صعوبة في تحمّل ما يقاطعني أثناء قيامي بعمل ما.",
    "كنت في حالة توتر عصبي.",
    "شعرت أنني بلا قيمة تقريبًا.",
    "لم أتحمل أي شيء يمنعني من إكمال ما أقوم به.",
    "شعرت بالرعب.",
    "لم أجد في المستقبل ما يدعو إلى الأمل.",
    "شعرت أن الحياة بلا معنى.",
    "شعرت بالاضطراب والانفعال.",
    "قلقت من مواقف قد أصاب فيها بالذعر وأحرج نفسي.",
    "شعرت برعشة (مثل رعشة اليدين).",
    "وجدت صعوبة في تحفيز نفسي للقيام بالأشياء."
  ];

  var SCALE_EN = [
    "Did not apply to me at all",
    "Applied to me to some degree, or some of the time",
    "Applied to me to a considerable degree, or a good part of the time",
    "Applied to me very much, or most of the time"
  ];
  var SCALE_AR = [
    "لم ينطبق عليّ إطلاقًا",
    "انطبق عليّ إلى حدّ ما، أو في بعض الأوقات",
    "انطبق عليّ بدرجة كبيرة، أو في جزء كبير من الوقت",
    "انطبق عليّ بشدة، أو معظم الوقت"
  ];

  var TOTAL = 42;
  var answers = [];
  var index = 0;
  var overlay = null;
  var onSubmit = null;
  var submitting = false;

  function resetAnswers() {
    answers = [];
    for (var i = 0; i < TOTAL; i++) answers.push(0);
    index = 0;
  }
  resetAnswers();

  function isAr() { return !!(window.Sano && Sano.isAr && Sano.isAr()); }
  function tr(en, ar) { return isAr() ? ar : en; }
  function answeredCount() {
    var n = 0;
    for (var i = 0; i < TOTAL; i++) if (answers[i]) n++;
    return n;
  }
  function firstUnanswered() {
    for (var i = 0; i < TOTAL; i++) if (!answers[i]) return i;
    return TOTAL - 1;
  }

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function close() {
    if (overlay) { overlay.remove(); overlay = null; }
    document.removeEventListener('keydown', onKey);
  }

  function onKey(event) {
    if (!overlay) return;
    if (event.key === 'Escape') { close(); return; }
    if (submitting) return;
    if (event.key >= '1' && event.key <= '4') choose(parseInt(event.key, 10));
  }

  function choose(value) {
    answers[index] = value;
    if (index < TOTAL - 1) index += 1;
    render();
  }

  function submit() {
    if (submitting || answeredCount() < TOTAL) return;
    submitting = true;
    var payload = answers.slice();
    var done = typeof onSubmit === 'function' ? onSubmit(payload) : true;
    close();
    Promise.resolve(done).then(function (ok) {
      submitting = false;
      if (ok !== false) resetAnswers();
    }, function () { submitting = false; });
  }

  function render() {
    if (!overlay) return;
    var ar = isAr();
    overlay.setAttribute('dir', ar ? 'rtl' : 'ltr');
    var card = overlay.firstChild;
    card.innerHTML = '';

    var head = el('div', 'flex items-start justify-between gap-3');
    var titleWrap = el('div');
    titleWrap.appendChild(el('div', 'font-label-lg text-label-lg font-semibold text-on-surface', 'DASS-42'));
    titleWrap.appendChild(el('div', 'font-label-sm text-label-sm text-on-surface-variant mt-1',
      tr('Think about the past week. There are no right or wrong answers.',
         'فكّر/ي في الأسبوع الماضي. لا توجد إجابات صحيحة أو خاطئة.')));
    head.appendChild(titleWrap);
    var closeBtn = el('button', 'p-1.5 rounded-full hover:bg-surface-container text-on-surface-variant hover:text-on-surface transition-colors');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', tr('Close', 'إغلاق'));
    closeBtn.appendChild(el('span', 'material-symbols-outlined text-[20px]', 'close'));
    closeBtn.addEventListener('click', close);
    head.appendChild(closeBtn);
    card.appendChild(head);

    var pct = Math.round((answeredCount() / TOTAL) * 100);
    var progress = el('div', 'mt-5');
    progress.appendChild(el('div', 'font-label-sm text-label-sm text-on-surface-variant mb-2',
      tr('Question ' + (index + 1) + ' of ' + TOTAL, 'السؤال ' + (index + 1) + ' من ' + TOTAL)));
    var bar = el('div', 'h-1.5 rounded-full bg-surface-container overflow-hidden');
    var fill = el('div', 'h-full bg-primary transition-all');
    fill.style.width = pct + '%';
    bar.appendChild(fill);
    progress.appendChild(bar);
    card.appendChild(progress);

    var q = el('p', 'mt-6 mb-5 font-body-lg text-body-lg text-on-surface leading-relaxed',
      (ar ? ITEMS_AR : ITEMS_EN)[index]);
    q.setAttribute('dir', 'auto');
    card.appendChild(q);

    var scale = ar ? SCALE_AR : SCALE_EN;
    var list = el('div', 'flex flex-col gap-2');
    for (var i = 0; i < 4; i++) {
      (function (value) {
        var selected = answers[index] === value;
        var btn = el('button', 'w-full text-start px-4 py-3 rounded-2xl border transition-colors font-body-sm text-body-sm ' +
          (selected
            ? 'bg-primary text-on-primary border-primary'
            : 'bg-surface-container-low text-on-surface border-outline-variant/40 hover:bg-surface-container'));
        btn.type = 'button';
        btn.setAttribute('data-value', String(value));
        btn.textContent = value + '.  ' + scale[value - 1];
        btn.addEventListener('click', function () { choose(value); });
        list.appendChild(btn);
      })(i + 1);
    }
    card.appendChild(list);

    var nav = el('div', 'mt-6 flex items-center justify-between gap-3');
    var back = el('button', 'px-4 py-2 rounded-full text-on-surface-variant hover:bg-surface-container transition-colors font-label-md text-label-md',
      tr('Back', 'السابق'));
    back.type = 'button';
    back.disabled = index === 0;
    back.style.opacity = index === 0 ? '0.4' : '1';
    back.addEventListener('click', function () { if (index > 0) { index -= 1; render(); } });
    nav.appendChild(back);

    if (answeredCount() === TOTAL) {
      var send = el('button', 'px-5 py-2.5 rounded-full bg-primary text-on-primary hover:bg-primary-container transition-colors font-label-md text-label-md',
        tr('See my results', 'اعرض نتائجي'));
      send.type = 'button';
      send.setAttribute('data-action', 'submit');
      send.addEventListener('click', submit);
      nav.appendChild(send);
    } else if (answers[index] && index < TOTAL - 1) {
      var next = el('button', 'px-4 py-2 rounded-full text-primary hover:bg-surface-container transition-colors font-label-md text-label-md',
        tr('Next', 'التالي'));
      next.type = 'button';
      next.addEventListener('click', function () { index += 1; render(); });
      nav.appendChild(next);
    }
    card.appendChild(nav);

    card.appendChild(el('p', 'mt-4 font-label-sm text-label-sm text-outline',
      tr('A self-report questionnaire, not a diagnosis. Your answers are used only to show your scores.',
         'استبيان تقييم ذاتي وليس تشخيصًا. تُستخدم إجاباتك فقط لعرض نتائجك.')));
  }

  function open(callback) {
    if (overlay) return;
    onSubmit = callback;
    index = firstUnanswered();
    overlay = el('div', 'fixed inset-0 z-[120] flex items-center justify-center p-4 bg-black/40');
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'DASS-42');
    var card = el('div', 'w-full max-w-xl max-h-[90vh] overflow-y-auto bg-surface-container-lowest rounded-3xl shadow-modal p-6 border border-outline-variant/30');
    overlay.appendChild(card);
    overlay.addEventListener('click', function (event) { if (event.target === overlay) close(); });
    document.body.appendChild(overlay);
    document.addEventListener('keydown', onKey);
    render();
  }

  window.SanoDass = { open: open, close: close, _items: { en: ITEMS_EN, ar: ITEMS_AR } };
})();
