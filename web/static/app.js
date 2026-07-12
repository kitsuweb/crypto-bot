const tg = window.Telegram?.WebApp;
let tickerSnapshot = {};
let isRequestPending = false;
let currentTab = "status";
let pnlChartInstance = null;
let debugState = {
  statusAt: "--",
  tickersAt: "--",
  statusOk: false,
  tickersOk: false,
};

function renderSentiment(sentiment) {
  if (!sentiment || typeof sentiment !== "object") return;
  const longPct = Number(sentiment.long_pct ?? 0);
  const shortPct = Number(sentiment.short_pct ?? 0);
  const neutralPct = Number(sentiment.neutral_pct ?? 0);
  const track = document.querySelector(".sentiment-track");
  if (!track) return;
  const [elLong, elShort, elNeutral] = track.querySelectorAll(".sentiment-seg");
  if (elLong) elLong.style.width = `${Math.max(0, longPct)}%`;
  if (elShort) elShort.style.width = `${Math.max(0, shortPct)}%`;
  if (elNeutral) elNeutral.style.width = `${Math.max(0, neutralPct)}%`;
  const pl = document.querySelector(".sentiment-pct-long");
  const ps = document.querySelector(".sentiment-pct-short");
  const pn = document.querySelector(".sentiment-pct-neutral");
  if (pl) pl.textContent = `${fmtNum(longPct, 1)}%`;
  if (ps) ps.textContent = `${fmtNum(shortPct, 1)}%`;
  if (pn) pn.textContent = `${fmtNum(neutralPct, 1)}%`;
}

function marketBadgeClass(signal) {
  const u = String(signal || "WAIT").toUpperCase();
  if (u === "LONG") return "market-badge market-badge--long";
  if (u === "SHORT") return "market-badge market-badge--short";
  return "market-badge market-badge--wait";
}

function trendDotClass(trend) {
  const t = String(trend || "flat").toLowerCase();
  if (t === "up") return "market-trend market-trend--up";
  if (t === "down") return "market-trend market-trend--down";
  return "market-trend market-trend--flat";
}

function renderMarkets(marketsData) {
  const root = document.getElementById("markets-list");
  if (!root) return;
  const list = Array.isArray(marketsData) ? marketsData : [];
  root.innerHTML = "";

  for (const m of list) {
    const symbolId = String(m.symbol_id || m.symbol || "");
    const label = String(m.symbol || symbolId);
    const base = baseFromSymbol(symbolId || label);
    const letter = (base.slice(0, 1).toUpperCase() || "?").slice(0, 1);
    const priceTxt =
      m.price != null && Number.isFinite(Number(m.price))
        ? fmtPrice(Number(m.price))
        : "—";
    const sig = String(m.signal || "WAIT").toUpperCase();
    const trend = String(m.trend || "flat").toLowerCase();
    const enabled = Boolean(m.enabled);
    const trendHint =
      trend === "up" ? "24h up" : trend === "down" ? "24h down" : "24h flat";

    const row = document.createElement("div");
    row.className = "market-row";
    row.setAttribute("role", "listitem");

    const left = document.createElement("div");
    left.className = "market-row-left";
    const av = document.createElement("div");
    av.className = "market-avatar";
    av.textContent = letter;
    const blk = document.createElement("div");
    blk.className = "market-ticker-block";
    const t1 = document.createElement("div");
    t1.className = "market-ticker";
    t1.textContent = label;
    const t2 = document.createElement("div");
    t2.className = "market-sub";
    t2.textContent = trendHint;
    blk.append(t1, t2);
    left.append(av, blk);

    const mid = document.createElement("div");
    mid.className = "market-row-mid";
    const px = document.createElement("span");
    px.className = "market-price-mono";
    px.textContent = priceTxt;
    mid.appendChild(px);

    const right = document.createElement("div");
    right.className = "market-row-right";
    const dot = document.createElement("span");
    dot.className = trendDotClass(trend);
    dot.title = trendHint;
    const badge = document.createElement("span");
    badge.className = marketBadgeClass(sig);
    badge.textContent = sig;
    const lab = document.createElement("label");
    lab.className = "market-toggle";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "toggle";
    cb.checked = enabled;
    cb.setAttribute("aria-label", `Торговать ${label}`);
    cb.addEventListener("change", async () => {
      const want = cb.checked;
      const ok = await withRequestLock(
        async () => {
          cb.disabled = true;
          await apiPost("/api/toggle_coin", { symbol: symbolId, status: want });
          haptic("light");
          return true;
        },
        () => {
          cb.checked = !want;
          haptic("warn");
        }
      );
      if (!ok) return;
      try {
        await refresh();
        await loadMarkets();
      } catch (_) {
        cb.checked = !want;
        haptic("warn");
        showAlert("Не удалось обновить whitelist");
      } finally {
        cb.disabled = false;
      }
    });
    lab.appendChild(cb);
    right.append(dot, badge, lab);

    row.append(left, mid, right);
    root.appendChild(row);
  }
}

async function loadMarkets() {
  try {
    const raw = await apiGet("/api/markets");
    const list = Array.isArray(raw) ? raw : [];
    renderMarkets(list);
  } catch (e) {
    console.error("markets load failed", e);
    renderMarkets([]);
  }
}

function haptic(type) {
  try {
    if (type === "light" && tg?.HapticFeedback) tg.HapticFeedback.impactOccurred("light");
    else if (type === "warn" && tg?.HapticFeedback) tg.HapticFeedback.notificationOccurred("warning");
    else if (type === "ok" && tg?.HapticFeedback) tg.HapticFeedback.notificationOccurred("success");
  } catch (_) {}
}

async function apiGet(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

async function apiPost(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

function fmtNum(n, d = 2) {
  return Number(n || 0).toFixed(d);
}

function fmtPrice(n) {
  const v = Number(n || 0);
  if (!Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (v >= 1) return v.toLocaleString("en-US", { maximumFractionDigits: 4 });
  return v.toLocaleString("en-US", { maximumFractionDigits: 6 });
}

function baseFromSymbol(sym) {
  return String(sym).split("/")[0] || "?";
}

function showAlert(msg) {
  if (tg?.showAlert) tg.showAlert(msg);
  else alert(msg);
}

const chartGlowPlugin = {
  id: "chartGlow",
  beforeDatasetDraw(chart, args) {
    if (args.index !== 0) return;
    const { ctx } = chart;
    ctx.save();
    ctx.shadowBlur = 15;
    ctx.shadowColor = "rgba(16, 185, 129, 0.5)";
  },
  afterDatasetDraw(chart, args) {
    if (args.index !== 0) return;
    chart.ctx.restore();
  },
};

function initChart(labels, data) {
  const canvas = document.getElementById("pnlChart");
  if (!canvas || !window.Chart) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const lineColor = "#10b981";
  const fillGradient = ctx.createLinearGradient(0, 0, 0, canvas.height || 300);
  fillGradient.addColorStop(0, "rgba(16, 185, 129, 0.20)");
  fillGradient.addColorStop(1, "rgba(16, 185, 129, 0.00)");

  const chartConfig = {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          data,
          borderColor: lineColor,
          backgroundColor: fillGradient,
          fill: true,
          tension: 0.4,
          borderWidth: 2,
          pointRadius: 0,
          pointHoverRadius: 4,
          hitRadius: 10,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "rgba(18, 18, 18, 0.95)",
          borderColor: "#333",
          borderWidth: 1,
          titleColor: "#e0e0e0",
          bodyColor: "#e0e0e0",
        },
      },
      scales: {
        x: {
          display: false,
          ticks: { display: false },
          grid: { display: false, drawTicks: false, drawBorder: false },
          border: { display: false },
        },
        y: {
          display: false,
          ticks: { display: false },
          grid: { display: false, drawTicks: false, drawBorder: false },
          border: { display: false },
        },
      },
    },
    plugins: [chartGlowPlugin],
  };

  if (pnlChartInstance) {
    pnlChartInstance.data.labels = labels;
    pnlChartInstance.data.datasets[0].data = data;
    pnlChartInstance.data.datasets[0].borderColor = lineColor;
    pnlChartInstance.data.datasets[0].backgroundColor = fillGradient;
    pnlChartInstance.data.datasets[0].borderWidth = 2;
    pnlChartInstance.update();
  } else {
    pnlChartInstance = new window.Chart(ctx, chartConfig);
  }
}

async function withRequestLock(action, onLocked) {
  if (isRequestPending) {
    if (typeof onLocked === "function") onLocked();
    return null;
  }
  isRequestPending = true;
  try {
    return await action();
  } finally {
    isRequestPending = false;
  }
}

function setActiveTab(name) {
  currentTab = name;
  const tabs = ["status", "markets", "stats", "logs"];
  for (const tabName of tabs) {
    const el = document.getElementById(`tab-${tabName}`);
    if (!el) continue;
    const on = tabName === name;
    el.style.display = on ? "block" : "none";
    el.classList.toggle("panel--active", on);
  }

  document.querySelectorAll(".nav-item").forEach((btn) => {
    const on = btn.getAttribute("data-nav") === name;
    btn.classList.toggle("nav-item--active", on);
    if (on) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  if (name === "stats") {
    loadStats();
  } else if (name === "markets") {
    refresh();
  }
}

async function loadStats() {
  try {
    const payload = await apiGet("/api/stats");
    const winrate = Number(payload?.winrate ?? 0);
    const trades = Number(payload?.total_trades ?? 0);
    const netPnl = Number(payload?.net_pnl ?? 0);
    const curve = Array.isArray(payload?.pnl_curve) ? payload.pnl_curve : [];
    const labelsFromCurve = curve.map((p) => p?.x ?? "");
    const dataFromCurve = curve.map((p) => Number(p?.y ?? 0));
    let labels = labelsFromCurve.length
      ? labelsFromCurve
      : Array.isArray(payload?.chart_labels)
        ? payload.chart_labels
        : [];
    let data = dataFromCurve.length
      ? dataFromCurve
      : Array.isArray(payload?.chart_data)
        ? payload.chart_data
        : [];
    if (!labels.length || !data.length) {
      labels = ["—"];
      data = [0];
    }

    const winrateEl = document.getElementById("stat-winrate");
    const tradesEl = document.getElementById("stat-trades");
    const pnlEl = document.getElementById("stat-net-pnl");
    if (winrateEl) {
      winrateEl.textContent = `${fmtNum(winrate, 1)}%`;
      winrateEl.classList.remove("profit", "loss", "green");
      if (trades <= 0) {
        winrateEl.classList.remove("profit", "loss");
      } else {
        winrateEl.classList.add(winrate >= 50 ? "profit" : "loss");
      }
    }
    if (tradesEl) tradesEl.textContent = String(Math.round(trades));
    if (pnlEl) {
      pnlEl.textContent = `${netPnl >= 0 ? "+" : ""}$${fmtNum(netPnl, 2)}`;
      pnlEl.classList.remove("profit", "loss", "green");
      pnlEl.classList.add(netPnl >= 0 ? "profit" : "loss");
    }

    initChart(labels, data);
  } catch (e) {
    console.error("stats update failed", e);
  }
}

function renderStatus(data) {
  const positions = Array.isArray(data.open_positions)
    ? data.open_positions
    : Array.isArray(data.positions)
      ? data.positions
      : [];
  const positionsCount = positions.length || Number(data.open_positions_count ?? 0);

  const balEl = document.getElementById("balance");
  const balValue = fmtNum(data.balance, 2);
  if (balEl) {
    balEl.innerHTML = `<span class="balance-amount">${balValue}</span><span class="balance-currency">USDT</span>`;
  }

  const pnl = Number(data.daily_pnl || 0);
  const pnlText = `${pnl >= 0 ? "+" : ""}${fmtNum(pnl, 4)} USDT`;
  const pnlEl = document.getElementById("dailyPnl");
  const pnlClass = `pnl-value ${pnl >= 0 ? "pnl-value--profit" : "pnl-value--loss"}`;
  if (pnlEl) {
    pnlEl.textContent = `Дневной PnL · ${pnlText}`;
    pnlEl.className = pnlClass;
  }

  const lead = positions[0] || null;
  const activeCard = document.getElementById("active-position-card");
  const activeLogo = document.getElementById("activeCoinLogo");
  const activeSymbol = document.getElementById("activeSymbol");
  const activeMode = document.getElementById("activeMode");
  const activePnl = document.getElementById("activePnl");
  const activeSize = document.getElementById("activeSize");
  const activeEntry = document.getElementById("activeEntry");
  const activeMark = document.getElementById("activeMark");
  if (activeCard) activeCard.style.display = lead ? "block" : "none";
  if (lead) {
    const symbol = String(lead.symbol || "—");
    const base = baseFromSymbol(symbol);
    const sideRaw = String(lead.side || "").toLowerCase();
    const side = sideRaw === "long" ? "LONG" : sideRaw === "short" ? "SHORT" : "PERP";
    const pnlRaw = lead.pnl_usdt ?? lead.unrealized_pnl ?? lead.pnl ?? 0;
    const pnlPos = Number(pnlRaw || 0);
    const qty = Number(lead.qty ?? lead.size ?? lead.position_size ?? 0);
    const entry = Number(lead.entry_price ?? 0);
    const mark = Number(lead.mark_price ?? lead.last_price ?? 0);
    if (activeLogo) activeLogo.textContent = base.slice(0, 1).toUpperCase();
    if (activeSymbol) activeSymbol.textContent = symbol;
    if (activeMode) activeMode.textContent = `${side} · Perpetual`;
    if (activePnl) {
      activePnl.textContent = `${pnlPos >= 0 ? "+" : ""}${fmtNum(pnlPos, 2)} USDT`;
      activePnl.classList.remove("profit", "loss");
      activePnl.classList.add(pnlPos >= 0 ? "profit" : "loss");
    }
    if (activeSize) activeSize.textContent = fmtNum(qty, 4);
    if (activeEntry) activeEntry.textContent = fmtNum(entry, 4);
    if (activeMark) activeMark.textContent = fmtNum(mark, 4);
  }

  const pillPos = document.getElementById("pillPos");
  if (pillPos) pillPos.textContent = String(positionsCount);

  const macro = Boolean(data.macro_filter_enabled);
  const pillMacro = document.getElementById("pillMacro");
  if (pillMacro) {
    pillMacro.innerHTML = `MACRO: <strong>${macro ? "ON" : "OFF"}</strong>`;
  }

  const paused = Boolean(data.is_paused ?? data.trading_paused);
  const killBtn = document.getElementById("killswitch-btn");
  if (killBtn) {
    killBtn.textContent = paused ? "RESUME TRADING" : "PAUSE BOT";
    killBtn.classList.toggle("noir-btn--paused", paused);
  }

  const riskInput = document.getElementById("risk-input");
  const currentRisk = Number(data.current_risk_pct ?? 5);
  if (riskInput && Number.isFinite(currentRisk) && !riskInput.matches(":focus")) {
    riskInput.placeholder = String(currentRisk);
  }
  const leverageInput = document.getElementById("leverage-input");
  const currentLeverage = Number(data.current_leverage ?? 10);
  if (leverageInput && Number.isFinite(currentLeverage) && !leverageInput.matches(":focus")) {
    leverageInput.placeholder = String(currentLeverage);
  }
  renderPositions(positions);
}

async function updateLogs() {
  const root = document.getElementById("log-container");
  if (!root) return;
  try {
    const payload = await apiGet("/api/logs");
    const lines = Array.isArray(payload?.lines) ? payload.lines : [];
    root.textContent = lines.length ? lines.join("\n") : "Система запущена\nОжидание данных...";
    root.scrollTop = root.scrollHeight;
  } catch (_) {
    root.textContent = "Система запущена\nОжидание данных...";
  }
}

function renderPositions(rows) {
  const root = document.getElementById("positionsBody");
  if (!root) return;

  const list = Array.isArray(rows) ? rows : [];
  if (!list.length) {
    root.innerHTML = '<p class="empty-hint">Нет активных позиций</p>';
    return;
  }

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

  let html =
    '<table class="positions-table"><thead><tr><th>Ticker</th><th>Type</th><th>Entry</th><th>Current PnL</th></tr></thead><tbody>';

  for (const p of list) {
    const sideRaw = String(p.side || "").toLowerCase();
    const side = sideRaw === "long" ? "LONG" : sideRaw === "short" ? "SHORT" : "—";
    const entry = fmtNum(p.entry_price ?? 0, 4);
    const pnlRaw = p.pnl_usdt ?? p.unrealized_pnl ?? p.pnl ?? p.roi_pct ?? 0;
    const pnl = Number(pnlRaw || 0);
    const pnlCls = pnl >= 0 ? "pct-change pct-change--up" : "pct-change pct-change--down";
    const pnlText =
      p.pnl_usdt != null || p.unrealized_pnl != null || p.pnl != null
        ? `${pnl >= 0 ? "+" : ""}${fmtNum(pnl, 4)} USDT`
        : `${pnl >= 0 ? "+" : ""}${fmtNum(pnl, 2)}%`;

    html += `<tr><td>${esc(p.symbol)}</td><td>${side}</td><td>${entry}</td><td><span class="${pnlCls}">${esc(
      pnlText
    )}</span></td></tr>`;
  }

  html += "</tbody></table>";
  root.innerHTML = html;
}

function updateHeartbeat() {
  const el = document.getElementById("app-heartbeat");
  if (!el) return;
  let icon = "🟡";
  if (debugState.statusOk && debugState.tickersOk) icon = "🟢";
  else if (!debugState.statusOk && !debugState.tickersOk) icon = "🔴";
  el.textContent = `${icon} API: ${debugState.statusAt} | Tickers: ${debugState.tickersAt}`;
}

async function refresh() {
  try {
    const data = await apiGet("/api/status");
    renderSentiment(data.sentiment);
    renderStatus(data);
    if (currentTab === "markets") {
      const statusMarkets = Array.isArray(data.watchlist) ? data.watchlist : [];
      renderMarkets(statusMarkets);
    }
    if (currentTab === "logs") {
      await updateLogs();
    }
    debugState.statusAt = new Date().toLocaleTimeString();
    debugState.statusOk = true;
    updateHeartbeat();
  } catch (e) {
    console.error("status update failed", e);
    debugState.statusOk = false;
    updateHeartbeat();
  }
}

async function fetchTickers() {
  try {
    const payload = await apiGet("/api/tickers");
    const data = payload && typeof payload === "object" ? payload.data : null;
    if (data && typeof data === "object") tickerSnapshot = data;
    debugState.tickersAt = new Date().toLocaleTimeString();
    debugState.tickersOk = true;
    updateHeartbeat();
  } catch (e) {
    console.error("tickers update failed", e);
    debugState.tickersOk = false;
    updateHeartbeat();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  if (tg) {
    try {
      tg.ready();
      tg.expand();
    } catch (_) {}
  }

  const avatar = document.getElementById("headerAvatar");
  const firstName = tg?.initDataUnsafe?.user?.first_name;
  if (avatar && firstName) avatar.textContent = String(firstName).charAt(0).toUpperCase();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tabName = btn.getAttribute("data-nav");
      if (tabName) {
        setActiveTab(tabName);
        if (tabName === "logs") {
          updateLogs();
        }
        haptic("light");
      }
    });
  });

  const btnClose = document.getElementById("btnClose");
  if (btnClose) {
    btnClose.addEventListener("click", () => {
      haptic("light");
      if (tg?.close) tg.close();
    });
  }

  const btnMenu = document.getElementById("btnMenu");
  if (btnMenu) {
    btnMenu.addEventListener("click", () => {
      haptic("light");
      showAlert("Bybit Quant Control");
    });
  }

  const qaHistory = document.getElementById("qaHistory");
  if (qaHistory) qaHistory.addEventListener("click", () => showAlert("История ордеров доступна в Telegram-боте."));

  const qaKeys = document.getElementById("qaKeys");
  if (qaKeys) qaKeys.addEventListener("click", () => showAlert("API-ключи задаются на сервере (.env)."));

  const applyRiskBtn = document.getElementById("apply-risk-btn");
  const riskInput = document.getElementById("risk-input");
  if (applyRiskBtn && riskInput) {
    applyRiskBtn.addEventListener("click", async () => {
      const riskValue = Number(riskInput.value);
      if (!Number.isFinite(riskValue) || riskValue < 1 || riskValue > 100) {
        showAlert("Risk % должен быть от 1 до 100");
        haptic("warn");
        return;
      }
      const lockResult = await withRequestLock(
        async () => {
          applyRiskBtn.disabled = true;
          const payload = await apiPost("/api/set_risk", { risk_pct: riskValue });
          const updatedRisk = Number(payload?.current_risk_pct ?? riskValue);
          riskInput.value = "";
          riskInput.placeholder = String(updatedRisk);
          applyRiskBtn.textContent = "OK";
          applyRiskBtn.classList.add("btn-success");
          haptic("ok");
          return true;
        },
        () => haptic("warn")
      );
      if (!lockResult) return;
      setTimeout(() => {
        applyRiskBtn.textContent = "SET";
        applyRiskBtn.classList.remove("btn-success");
        applyRiskBtn.disabled = false;
      }, 1500);
      await refresh();
    });
  }

  const applyLeverageBtn = document.getElementById("apply-leverage-btn");
  const leverageInput = document.getElementById("leverage-input");
  if (applyLeverageBtn && leverageInput) {
    applyLeverageBtn.addEventListener("click", async () => {
      const levValue = Number(leverageInput.value);
      if (!Number.isFinite(levValue) || levValue <= 0) {
        showAlert("Leverage должен быть больше 0");
        haptic("warn");
        return;
      }
      const lockResult = await withRequestLock(
        async () => {
          applyLeverageBtn.disabled = true;
          const payload = await apiPost("/api/set_leverage", { leverage: Math.round(levValue) });
          const updatedLev = Number(payload?.current_leverage ?? levValue);
          leverageInput.value = "";
          leverageInput.placeholder = String(updatedLev);
          applyLeverageBtn.textContent = "OK";
          applyLeverageBtn.classList.add("btn-success");
          haptic("ok");
          return true;
        },
        () => haptic("warn")
      );
      if (!lockResult) return;
      setTimeout(() => {
        applyLeverageBtn.textContent = "SET";
        applyLeverageBtn.classList.remove("btn-success");
        applyLeverageBtn.disabled = false;
      }, 1500);
      await refresh();
    });
  }

  const killBtn = document.getElementById("killswitch-btn");
  if (killBtn) {
    killBtn.addEventListener("click", async () => {
      const lockResult = await withRequestLock(
        async () => {
          killBtn.classList.add("loading");
          const payload = await apiPost("/api/toggle_pause", {});
          const paused = Boolean(payload?.is_paused);
          killBtn.textContent = paused ? "RESUME TRADING" : "PAUSE BOT";
          killBtn.classList.toggle("noir-btn--paused", paused);
          haptic("ok");
          return true;
        },
        () => haptic("warn")
      );
      if (!lockResult) return;
      try {
        await refresh();
      } catch (_) {
        showAlert("Не удалось переключить паузу");
      } finally {
        killBtn.classList.remove("loading");
      }
    });
  }

  renderMarkets([]);
  setActiveTab("status");
  updateHeartbeat();

  async function pulseMarketData() {
    try {
      await fetchTickers();
      await refresh();
      if (currentTab === "stats") {
        await loadStats();
      }
    } catch (e) {
      console.error("pulseMarketData failed", e);
    }
  }

  pulseMarketData();
  setInterval(pulseMarketData, 10000);
});
