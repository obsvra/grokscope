(function () {
  const KEY = 'grokscope-theme';
  const mq = window.matchMedia('(prefers-color-scheme: dark)');

  function currentTheme() {
    const saved = localStorage.getItem(KEY);
    if (saved === 'light' || saved === 'dark') return saved;
    return mq.matches ? 'dark' : 'light';
  }

  function applyTheme(theme, persist) {
    const root = document.documentElement;
    root.dataset.theme = theme;
    root.classList.toggle('light', theme === 'light');
    root.classList.toggle('dark', theme === 'dark');
    if (persist) localStorage.setItem(KEY, theme);
    const btn = document.getElementById('gs-theme-toggle');
    if (btn) btn.textContent = theme === 'dark' ? 'Switch to Light' : 'Switch to Dark';
    window.dispatchEvent(new Event('themechange'));
  }

  function injectBar() {
    if (document.getElementById('gs-topbar')) return;
    const isIndex = /(?:^|\/)(?:index\.html)?$/.test(location.pathname);
    const bar = document.createElement('div');
    bar.id = 'gs-topbar';
    bar.className = 'gs-topbar';

    const left = document.createElement('div');
    left.style.display = 'flex';
    left.style.alignItems = 'center';
    left.style.gap = '12px';
    left.style.minWidth = '0';

    if (isIndex) {
      const brand = document.createElement('span');
      brand.style.fontWeight = '700';
      brand.style.fontFamily = 'ui-monospace, SFMono-Regular, Menlo, monospace';
      brand.textContent = 'grokscope';
      left.appendChild(brand);
    } else {
      const back = document.createElement('a');
      back.href = 'index.html';
      back.textContent = '← grokscope';
      left.appendChild(back);

      const sep = document.createElement('span');
      sep.style.color = 'var(--muted-foreground)';
      sep.textContent = '/';
      left.appendChild(sep);

      const title = document.createElement('span');
      title.style.color = 'var(--muted-foreground)';
      title.style.overflow = 'hidden';
      title.style.textOverflow = 'ellipsis';
      title.style.whiteSpace = 'nowrap';
      title.textContent = document.title.replace(/^Grokking Lab — /, '');
      left.appendChild(title);
    }

    const btn = document.createElement('button');
    btn.id = 'gs-theme-toggle';
    btn.type = 'button';
    btn.className = 'gs-theme-btn';
    btn.addEventListener('click', function () {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      applyTheme(next, true);
    });

    bar.appendChild(left);
    bar.appendChild(btn);
    document.body.insertBefore(bar, document.body.firstChild);
    applyTheme(currentTheme(), false);
  }

  mq.addEventListener('change', function () {
    if (!localStorage.getItem(KEY)) applyTheme(currentTheme(), false);
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', injectBar);
  } else {
    injectBar();
  }
  window.addEventListener('load', function () {
    window.dispatchEvent(new Event('themechange'));
  });
})();
