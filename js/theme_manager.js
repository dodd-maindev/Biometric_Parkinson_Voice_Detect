/**
 * Theme Manager for Light / Dark Mode
 */
class ThemeManager {
  static THEME_KEY = 'parkinson_dashboard_theme';

  constructor(onThemeChange) {
    this.onThemeChange = onThemeChange;
    this.currentTheme = localStorage.getItem(ThemeManager.THEME_KEY) || 'dark';
    this.applyTheme(this.currentTheme);
    this.bindEvents();
  }

  bindEvents() {
    const toggleBtn = document.getElementById('themeToggleBtn');
    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        const nextTheme = this.currentTheme === 'dark' ? 'light' : 'dark';
        this.applyTheme(nextTheme);
      });
    }
  }

  applyTheme(theme) {
    this.currentTheme = theme;
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(ThemeManager.THEME_KEY, theme);
    this.updateIcon(theme);
    if (typeof this.onThemeChange === 'function') {
      this.onThemeChange(theme);
    }
  }

  updateIcon(theme) {
    const iconContainer = document.getElementById('themeIcon');
    if (!iconContainer) return;
    if (theme === 'dark') {
      // Sun icon for switching to light
      iconContainer.innerHTML = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>';
    } else {
      // Moon icon for switching to dark
      iconContainer.innerHTML = '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>';
    }
  }

  isDark() {
    return this.currentTheme === 'dark';
  }
}

window.ThemeManager = ThemeManager;
