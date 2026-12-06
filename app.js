(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const data = window.NEDRA_WELLS;
  if (!data || !data.wells.length) {
    byId("profile-summary").textContent = "Не удалось открыть данные разреза. Результаты доступны в Excel.";
    return;
  }

  const {wells, meta} = data;
  const [cropX, cropY] = meta.profileCrop;
  const [scanWidth, scanHeight] = meta.profileSize;
  const scanWindow = byId("scan-window");
  const plane = byId("scan-plane");
  const markers = byId("markers");
  const intervalOptions = byId("interval-options");
  const wellButtons = new Map();
  const markerButtons = new Map();
  const decimal = (places) => new Intl.NumberFormat("ru-RU", {
    useGrouping: false,
    minimumFractionDigits: places,
    maximumFractionDigits: places
  });
  const metres = decimal(2);
  const grade = decimal(3);
  let selectedWell;

  function button(className, label, action) {
    const element = document.createElement("button");
    element.type = "button";
    element.className = className;
    element.setAttribute("aria-label", label);
    element.addEventListener("click", action);
    return element;
  }

  function fitScan() {
    const {clientWidth: width, clientHeight: height} = scanWindow;
    if (!selectedWell || !width || !height) return;
    const scale = Math.max(width / scanWidth, height / scanHeight);
    const scaledWidth = scanWidth * scale;
    const scaledHeight = scanHeight * scale;
    const centred = width / 2 - (selectedWell.mouth[0] - cropX) * scale;
    plane.style.width = scaledWidth + "px";
    plane.style.height = scaledHeight + "px";
    plane.style.left = Math.max(width - scaledWidth, Math.min(0, centred)) + "px";
    plane.style.top = (height - scaledHeight) / 2 + "px";
  }

  function svgShape(name, attrs) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, value));
    return element;
  }

  function drawInterval(well, interval) {
    const [mouthX, mouthY] = well.mouth;
    const [bottomX, bottomY] = well.bottom;
    const xAtY = (y) => mouthX + (bottomX - mouthX) * (y - mouthY) / (bottomY - mouthY) - cropX;
    const topX = xAtY(interval.roofY);
    const endX = xAtY(interval.floorY);
    const topY = interval.roofY - cropY;
    const endY = interval.floorY - cropY;
    const segment = [
      "M", topX, topY, "L", endX, endY,
      "M", topX - 18, topY, "h", 36,
      "M", endX - 18, endY, "h", 36
    ].join(" ");
    const path = (d, stroke, weight) => svgShape("path", {
      d, stroke, fill: "none", "stroke-width": weight, "vector-effect": "non-scaling-stroke"
    });
    const mouth = svgShape("circle", {
      cx: mouthX - cropX, cy: mouthY - cropY, r: 16,
      stroke: "#116a58", fill: "#f1f8eccc", "stroke-width": 2, "vector-effect": "non-scaling-stroke"
    });
    markers.replaceChildren(mouth, path(segment, "#fff", 6), path(segment, "#08654f", 3));
  }

  function selectInterval(index) {
    const item = selectedWell.intervals[index];
    Array.from(intervalOptions.children).forEach((option, i) => {
      option.setAttribute("aria-pressed", String(i === index));
    });
    byId("roof").textContent = metres.format(item.roof);
    byId("floor").textContent = metres.format(item.floor);
    byId("calculation").textContent = "Из абсолютной высоты устья вычитаем глубину по подписи. Для кровли получается " +
      metres.format(selectedWell.collar) + " − " + metres.format(item.top) + " = " +
      metres.format(item.roof) + " м.";
    drawInterval(selectedWell, item);
  }

  function intervalButton(item, index) {
    const from = metres.format(item.top);
    const to = metres.format(item.bottom);
    const amount = grade.format(item.grade);
    const option = button("interval-option", "От " + from + " до " + to +
      " м, содержание " + amount + " процента", () => selectInterval(index));
    const depths = document.createElement("span");
    depths.className = "pair";
    depths.textContent = from + " — " + to;
    const assay = document.createElement("span");
    assay.className = "grade";
    const dot = document.createElement("i");
    dot.className = item.category === ">=0.01" ? "grade-dot rich" : "grade-dot";
    dot.title = item.category === ">=0.01" ? "Содержание ≥ 0,01 %" : "Содержание < 0,01 %";
    dot.setAttribute("aria-hidden", "true");
    assay.append(dot, amount);
    option.append(depths, assay);
    return option;
  }

  function selectWell(well) {
    selectedWell = well;
    wells.forEach((candidate) => {
      const active = String(well === candidate);
      wellButtons.get(candidate).setAttribute("aria-pressed", active);
      markerButtons.get(candidate).setAttribute("aria-pressed", active);
    });
    byId("well-heading").textContent = "Скважина № " + well.number;
    byId("collar").textContent = metres.format(well.collar) + " м";
    byId("water").textContent = metres.format(well.water) + " м";
    byId("label-link").href = well.labels;
    byId("label-image").src = well.labels;
    byId("label-image").alt = "Глубины и содержания по скважине " + well.number + " на исходном листе.";
    intervalOptions.replaceChildren(...well.intervals.map(intervalButton));
    const preferred = well.intervals.findIndex((entry) => entry.grade >= 0.01);
    selectInterval(Math.max(0, preferred));
    fitScan();
  }

  markers.setAttribute("viewBox", [0, 0, scanWidth, scanHeight].join(" "));
  wells.forEach((well) => {
    const label = "Скважина " + well.number;
    const select = () => selectWell(well);
    const choice = button("well-choice", label, select);
    choice.textContent = well.number;
    wellButtons.set(well, choice);
    byId("well-options").append(choice);
    const hit = button("hit-shaft", label, select);
    hit.style.left = well.x + "%";
    hit.tabIndex = -1;
    markerButtons.set(well, hit);
    byId("shaft-buttons").append(hit);
  });
  const count = wells.reduce((total, well) => total + well.intervals.length, 0);
  byId("profile-summary").textContent = wells.length + " скважины · " + count + " интервалов";
  selectWell(wells.find((well) => well.number === "8302") || wells[0]);
  if ("ResizeObserver" in window) {
    new ResizeObserver(fitScan).observe(scanWindow);
  } else {
    window.addEventListener("resize", fitScan);
  }

  const dialog = byId("model-dialog");
  const openModel = () => {
    if (typeof dialog.showModal === "function") {
      dialog.showModal();
      byId("close-model").focus();
    } else {
      window.location.assign("assets/model-8302.webp");
    }
  };
  byId("open-model").addEventListener("click", openModel);
  byId("model-preview").addEventListener("click", openModel);
  byId("close-model").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
})();
