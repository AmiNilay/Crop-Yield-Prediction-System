(() => {
  const DATA = window.SITE_DATA;
  const $ = (id) => document.getElementById(id);
  const TICKS = 80;
  const pick = { crop: "RICE", state: "Punjab", season: "KHARIF" };
  // Which plant to draw. Anything not listed is a grain.
  const PLANTS = {
    SUNFLOWER: "flower", "RAPESEED &MUSTARD": "flower", SESAMUM: "flower",
    POTATO: "bush", ONION: "bush", GROUNDNUT: "bush", GRAM: "bush", URAD: "bush",
    "MOONG(GREEN GRAM)": "bush", "ARHAR/TUR": "bush", "DRY CHILLIES": "bush",
  };
  let shot = 0;
  let lang = "en";

  // English for marked elements is read from the page itself.
  const marked = [...document.querySelectorAll("[data-t]")];
  marked.forEach((el) => { I18N.en[el.dataset.t] = el.textContent; });

  const t = (key) => I18N[lang][key] ?? I18N.en[key];
  const name = (kind, value) => I18N[lang][kind][value] ?? value.replace(/ And /g, " and ");
  const locale = () => (lang === "bn" ? "bn-IN" : lang === "hi" ? "hi-IN" : "en-IN");
  const num = (v, digits = 1) =>
    v.toLocaleString(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const fill = (text, values) => text.replace(/\{(\w+)\}/g, (_, k) => values[k]);

  function options(field, kind, values) {
    if (!values.includes(pick[field])) pick[field] = values[0];
    const list = values.map((v) => [v, name(kind, v)]).sort((a, b) => a[1].localeCompare(b[1], lang));
    $(field).replaceChildren(...list.map(([v, label]) => new Option(label, v, false, v === pick[field])));
  }

  function showEstimate() {
    options("crop", "crops", Object.keys(DATA.combos));
    options("state", "states", Object.keys(DATA.combos[pick.crop]));
    options("season", "seasons", Object.keys(DATA.combos[pick.crop][pick.state]));

    $("field").dataset.season = pick.season;
    $("field").dataset.plant = PLANTS[pick.crop] ?? "grain";

    const [low, mid, high, estimate, n] = DATA.combos[pick.crop][pick.state][pick.season];
    const top = Math.max(high, estimate) * 1.15;
    const max = top > 100 ? Math.ceil(top / 20) * 20 : top > 20 ? Math.ceil(top / 5) * 5 : Math.ceil(top);
    $("estimate").textContent = num(estimate);
    $("scaleMin").textContent = num(0, 0);
    $("scaleMax").textContent = num(max, 0);
    [...$("row").querySelectorAll("i")].forEach((tick, i) => {
      const value = ((i + 0.5) / TICKS) * max;
      tick.className = value >= low && value <= high ? "in" : "";
    });
    $("row").querySelector("b").style.left = `${(estimate / max) * 100}%`;
    $("context").textContent = fill(t("context"), {
      low: num(low), mid: num(mid), high: num(high), n: num(n, 0),
      crop: lang === "en" ? name("crops", pick.crop).toLowerCase() : name("crops", pick.crop),
      mae: num(DATA.crops[pick.crop].mae),
    });
  }

  function showAccuracy() {
    $("r2Text").textContent = fill(t("r2Text"), {
      r2: num(DATA.overall.r2, 2), base: num(DATA.overall.baseline_r2, 2),
    });
    const rows = Object.entries(DATA.crops)
      .map(([crop, m]) => ({ crop, ...m, share: m.mae / m.mean_yield }))
      .sort((a, b) => a.share - b.share);
    const widest = rows[rows.length - 1].share;
    $("missRows").replaceChildren(...rows.map((r) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = name("crops", r.crop);
      tr.append(th);
      tr.insertCell().textContent = num(r.mean_yield);
      tr.insertCell().textContent = num(r.mae);
      const meter = document.createElement("div");
      meter.className = "meter";
      const bar = document.createElement("i");
      bar.style.width = `${(r.share / widest) * 70}%`;
      meter.append(bar, `${num(r.share * 100, 0)}%`);
      tr.insertCell().append(meter);
      return tr;
    }));
  }

  const shotButtons = [...document.querySelectorAll("[data-shot]")];
  function showShot() {
    const src = `screenshots/${shotButtons[shot].dataset.shot}.jpg`;
    shotButtons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === shot)));
    $("shot").src = src;
    $("shotLink").href = src;
    $("shot").alt = t(`shot${shot + 1}`);
    $("shotText").textContent = t(`shot${shot + 1}`);
  }

  function setLanguage(next) {
    lang = I18N[next] ? next : "en";
    document.documentElement.lang = lang;
    try { localStorage.setItem("lang", lang); } catch { /* storage may be blocked */ }
    marked.forEach((el) => { el.textContent = t(el.dataset.t); });
    document.querySelectorAll("[data-lang]").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    showEstimate();
    showAccuracy();
    showShot();
  }

  $("row").append(...Array.from({ length: TICKS }, () => document.createElement("i")), document.createElement("b"));
  ["crop", "state", "season"].forEach((field) =>
    $(field).addEventListener("change", (e) => { pick[field] = e.target.value; showEstimate(); }));
  shotButtons.forEach((b, i) => b.addEventListener("click", () => { shot = i; showShot(); }));
  document.querySelectorAll("[data-lang]").forEach((b) =>
    b.addEventListener("click", () => setLanguage(b.dataset.lang)));

  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch { /* storage may be blocked */ }
  setLanguage(new URLSearchParams(location.search).get("lang") || saved || "en");
})();
