// Reading-modes probe (run by tests/test_browser_mobile.py through `playwright-cli run-code`; __BASE__ is the app
// URL, __REGISTERED__ a registered research photograph and __UNREGISTERED__ a synthetic test image (absolute paths).
// Returns JSON: viewport -> {primary, menu, research, image, text, separation, resized}.
//
// T4 (two reading modes), at phone, tablet and desktop width, in ONE session per width, the way a person uses it
// (real clicks on links a person can see: on screen and not inside a collapsed, aria-hidden navigation item):
//
// * primary:    before the research menu is opened, the only top-level entries are Image Mode (/, the default
//               page) and Text Mode (/text); the "Research & Review" menu is shown; no research page is a
//               top-level entry;
// * menu:       "Research & Review" (a dropdown on tablet / desktop, a section of the sidebar on a phone) lists the
//               nine research pages and Inscription review, in order;
// * research:   each of those ten entries, reached by opening the menu and clicking it: its URL, a heading, the
//               view-mode switch, no exception;
// * image:      Image Mode has an uploader and no text box; a registered research photograph and an unregistered
//               image each give the whole result layout (state badge, A-D in order), no overflow at 100 / 200 % text;
// * text:       Text Mode has a text box and no uploader; the entered text comes back exactly in A, its unclear
//               portions are listed in D, the whole A-D layout shows, no overflow;
// * separation: an Image Mode result never appears on Text Mode, a Text Mode result never on Image Mode, and neither
//               reading page carries the research view-mode switch;
// * resized:    (tablet / desktop) after the window is narrowed into the phone layout and widened again, Image Mode,
//               Text Mode and the menu are still top-level entries (regression: the island navigation used to stay
//               collapsed into "12 more").
// Read-only: the uploads are only read (nothing is registered or saved), the text is only interpreted.
async page => {
  const BASE = '__BASE__';
  const REGISTERED = '__REGISTERED__';
  const UNREGISTERED = '__UNREGISTERED__';
  const TEXT = 'ka[UNCLEAR LETTER]ṉ [ALTERNATIVE: pa / ma] [UNCLEAR WORD]';
  const RESEARCH = [['Overview', '/overview'], ['Analysis', '/analysis'], ['Annotation', '/annotation'],
                    ['Dataset', '/dataset'], ['Evidence', '/evidence'], ['Workflow', '/workflow'],
                    ['Learning', '/learning'], ['Review', '/review'], ['Blind review', '/blind-review'],
                    ['Inscription review', '/inscription-review'],
                    ['About', '/about']];
  const NAV = '[data-testid="stTopNavLink"], [data-testid="stTopNavDropdownLink"], [data-testid="stSidebarNavLink"]';
  const browser = page.context().browser();
  const VIEWPORTS = [[390, 844, true], [768, 1024, true], [1280, 800, false]];
  const idle = async p => {
    let quiet = 0;
    for (let i = 0; i < 900 && quiet < 4; i++) {
      await p.waitForTimeout(250);
      const busy = await p.evaluate(() => !!document.querySelector('[data-testid="stStatusWidget"], [data-stale="true"]'));
      quiet = busy ? 0 : quiet + 1;
    }
  };
  const setScale = async (p, pct) => {
    for (const f of p.frames()) {
      try {
        await f.evaluate(s => {
          let st = document.getElementById('etp-test-scale');
          if (!st) { st = document.createElement('style'); st.id = 'etp-test-scale'; (document.head || document.documentElement).appendChild(st); }
          st.textContent = `html { font-size: ${16 * s / 100}px !important; }`;
        }, pct);
      } catch (e) { /* frame detached */ }
    }
    await p.waitForTimeout(600);
  };
  const overflow = async p => {
    const m = await p.evaluate(() => {
      const main = document.querySelector('[data-testid="stMain"]');
      return Math.max(main ? main.scrollWidth - main.clientWidth : -1,
                      document.scrollingElement.scrollWidth - document.documentElement.clientWidth);
    });
    let frame = 0;
    for (const f of p.frames()) {
      if (f === p.mainFrame()) continue;
      try { frame = Math.max(frame, await f.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)); }
      catch (e) { /* frame detached */ }
    }
    return Math.max(m, frame);
  };
  const scales = async p => {
    const o = {};
    for (const s of [100, 200]) { await setScale(p, s); o[`${s}%`] = await overflow(p); }
    await setScale(p, 100);
    return o;
  };
  // what is on the page now: inputs, the result layout, the view switch, errors
  const state = p => p.evaluate(() => {
    const cards = [...document.querySelectorAll('section.etp-card[aria-label]')];
    const card = prefix => cards.find(c => c.getAttribute('aria-label').startsWith(prefix));
    const a = card('A. '), d = card('D. ');
    const badge = document.querySelector('.etp-dataset-line');
    return {
      path: location.pathname,
      title: (document.querySelector('h1.etp-page-title') || {}).textContent || null,
      heading: !!document.querySelector('h1, h2, .etp-title-bar'),
      uploader: document.querySelectorAll('[data-testid="stFileUploader"]').length,
      textbox: document.querySelectorAll('[data-testid="stTextArea"] textarea').length,
      view_switch: document.querySelectorAll('.st-key-etp_mode_switch').length,
      exception: document.querySelectorAll('[data-testid="stException"]').length,
      sections: cards.map(c => c.getAttribute('aria-label')),
      state_badge: badge ? badge.textContent.trim() : null,
      a_text: a && a.querySelector('.etp-reading') ? a.querySelector('.etp-reading').textContent : null,
      a_body: a ? a.textContent.trim().slice(0, 800) : null,
      b_body: card('B. ') ? card('B. ').textContent.trim() : null,
      c_body: card('C. ') ? card('C. ').textContent.trim() : null,
      d_items: d ? [...d.querySelectorAll('li')].map(li => li.textContent.trim()) : null,
      d_body: d ? d.textContent.trim().slice(0, 800) : null,
    };
  });
  // navigation entries a person can see now, in document order, with the section each belongs to
  const shownNav = p => p.evaluate(nav => {
    const seen = el => { const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && r.right > 0 && r.left < innerWidth && r.bottom > 0 && r.top < innerHeight
             && !el.closest('[aria-hidden="true"]') && getComputedStyle(el).visibility !== 'hidden'; };
    let section = '';
    const out = [];
    for (const el of document.querySelectorAll(`[data-testid="stNavSectionHeader"], ${nav}`)) {
      if (el.dataset.testid === 'stNavSectionHeader') {       // its label (not the expand icon's ligature)
        section = (el.querySelector('p') || el).textContent.trim(); continue; }
      if (!seen(el)) continue;
      const sec = el.dataset.testid === 'stTopNavDropdownLink' ? 'Research & Review'
                : el.dataset.testid === 'stTopNavLink' ? '' : section;
      out.push({ text: el.innerText.trim(), path: new URL(el.href).pathname, section: sec, kind: el.dataset.testid });
    }
    const triggers = [...document.querySelectorAll('[data-testid="stTopNavSection"]')].filter(seen).map(b => b.innerText.trim());
    return { links: out, menu_triggers: triggers };
  }, NAV);
  let MOBILE = false;                            // the phone layout: navigation in the sidebar, not the top bar
  const sidebarOpen = async p => {               // a phone: the navigation sits in the (collapsed) sidebar
    if (!MOBILE) return false;                   // (on wider screens a sidebar holds page content, not navigation)
    if (await p.evaluate(() => (document.querySelector('[data-testid="stSidebar"]') || {}).ariaExpanded === 'true')) return true;
    const btn = p.locator('[data-testid="stExpandSidebarButton"]');
    if (await btn.count() && await btn.first().isVisible()) { await btn.first().click(); await p.waitForTimeout(800); return true; }
    return false;
  };
  const openMenu = async p => {                  // click "Research & Review" the way a person would
    if (await sidebarOpen(p)) return 'sidebar';
    if ((await shownNav(p)).links.some(l => l.section === 'Research & Review')) return 'already open';
    const i = await p.evaluate(() => [...document.querySelectorAll('[data-testid="stTopNavSection"]')]
      .findIndex(b => b.innerText.trim() === 'Research & Review' && !b.closest('[aria-hidden="true"]')));
    if (i < 0) return null;
    await p.locator('[data-testid="stTopNavSection"]').nth(i).click();
    await p.waitForTimeout(800);
    return 'dropdown';
  };
  const clickShown = async (p, path) => {        // real click on a navigation link a person can see
    const i = await p.evaluate(([nav, path]) => [...document.querySelectorAll(nav)].findIndex(a => {
      const r = a.getBoundingClientRect();
      return new URL(a.href).pathname === path && r.width > 0 && r.height > 0 && r.right > 0 && r.left < innerWidth
             && !a.closest('[aria-hidden="true"]');
    }), [NAV, path]);
    if (i < 0) return false;
    await p.locator(NAV).nth(i).click();
    return true;
  };
  const go = async (p, path, viaMenu) => {      // through the app's own navigation only
    const menu = viaMenu ? await openMenu(p) : (await sidebarOpen(p) ? 'sidebar' : null);
    const clicked = await clickShown(p, path);
    let sidebar_left_open = null;
    if (clicked) {
      await p.waitForURL(u => u.pathname === path, { timeout: 60000 });
      await p.locator('h1, h2, .etp-title-bar, [data-testid="stException"]').first().waitFor({ timeout: 180000 });
      await idle(p);
      // Streamlit leaves the phone sidebar open after a navigation click; a person closes it with its « button
      sidebar_left_open = MOBILE && await p.evaluate(() => (document.querySelector('[data-testid="stSidebar"]') || {}).ariaExpanded === 'true');
      if (sidebar_left_open) {                    // the « button shows when the sidebar header is hovered / touched
        await p.locator('[data-testid="stSidebarHeader"]').first().hover();
        await p.locator('[data-testid="stSidebarCollapseButton"] button').first().click({ timeout: 15000 });
        await p.waitForTimeout(800);
      }
    }
    return { menu, clicked, sidebar_left_open };
  };
  const upload = async (p, file) => {
    await p.locator('[data-testid="stFileUploader"] input[type="file"]').setInputFiles(file);
    await p.waitForFunction(() => { const d = document.querySelector('section.etp-card[aria-label^="D. "]');
      return d && !document.querySelector('[data-stale="true"]'); }, null, { timeout: 300000 });
    await idle(p);
    const s = await state(p);
    s.overflow = await scales(p);
    return s;
  };

  const out = {};
  for (const [w, h, mobile] of VIEWPORTS) {
    const vp = `${w}x${h}`;
    const r = out[vp] = { research: {}, separation: {} };
    const ctx = await browser.newContext({ viewport: { width: w, height: h }, isMobile: mobile, hasTouch: mobile,
                                           deviceScaleFactor: mobile ? 3 : 1 });
    const p = await ctx.newPage();
    await p.goto(BASE + '/');
    await p.locator('h1.etp-page-title').first().waitFor({ timeout: 180000 });
    await idle(p);
    MOBILE = await p.evaluate(() => !document.querySelector('[data-testid="stTopNavLink"]'));   // no top bar: phone layout
    r.layout = MOBILE ? 'sidebar' : 'top bar';
    r.primary = { default_page: await state(p) };
    if (MOBILE) r.primary.sidebar = await sidebarOpen(p);
    Object.assign(r.primary, await shownNav(p));
    // the Research & Review menu
    r.menu = { opened: await openMenu(p) };
    Object.assign(r.menu, await shownNav(p));
    await p.keyboard.press('Escape');
    await p.waitForTimeout(300);
    // each research entry, through the menu
    for (const [name, path] of RESEARCH) {
      const nav = await go(p, path, true);
      r.research[name] = { ...nav, ...(nav.clicked ? await state(p) : {}) };
    }
    // Image Mode, through the navigation
    r.image = { nav: await go(p, '/', false) };
    r.image.empty = await state(p);
    r.image.registered = await upload(p, REGISTERED);
    r.image.unregistered = await upload(p, UNREGISTERED);
    // Text Mode, through the navigation, with an Image Mode result in this session
    r.text = { nav: await go(p, '/text', false) };
    r.separation.text_page_after_image_result = await state(p);
    await p.locator('[data-testid="stTextArea"] textarea').first().fill(TEXT);
    await p.getByRole('button', { name: 'Read', exact: true }).click();
    await p.locator('section.etp-card[aria-label^="D. "]').first().waitFor({ timeout: 180000 });
    await idle(p);
    r.text.input = TEXT;
    r.text.result = await state(p);
    r.text.result.overflow = await scales(p);
    // back to Image Mode, with a Text Mode result in this session
    r.separation.nav_back = await go(p, '/', false);
    r.separation.image_page_after_text_result = await state(p);
    if (w >= 768) {                                // narrow into the phone layout, then widen again
      await p.setViewportSize({ width: 600, height: h });
      await p.waitForTimeout(1500);
      await p.setViewportSize({ width: w, height: h });
      await p.waitForTimeout(2000);
      r.resized = await shownNav(p);
    }
    await ctx.close();
  }
  return JSON.stringify(out);
}
