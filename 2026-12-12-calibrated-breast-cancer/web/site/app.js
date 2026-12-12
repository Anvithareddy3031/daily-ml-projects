(function () {
  function probabilityMalignant(model, x) {
    var z = model.intercept;
    for (var i = 0; i < x.length; i++) z += model.coef[i] * (x[i] - model.mean[i]) / model.scale[i];
    return 1 - 1 / (1 + Math.exp(-z));
  }
  if (typeof module !== "undefined") { module.exports = probabilityMalignant; return; }

  var $ = function (id) { return document.getElementById(id); };
  var values = [], current = 0;
  var fmt = function (v) { return v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toFixed(4); };
  var pretty = function (s) { return s.charAt(0).toUpperCase() + s.slice(1); };

  function update() {
    var p = probabilityMalignant(MODEL, values), pct = p * 100;
    $("pct").textContent = (pct > 99.9 ? ">99.9" : pct < 0.1 ? "<0.1" : pct.toFixed(1)) + "%";
    var verdict = p >= 0.5 ? "Model says: malignant" : "Model says: benign";
    if (p > 0.2 && p < 0.8) verdict += " (uncertain)";
    $("verdict").textContent = verdict;
    var mid = p > 0.2 && p < 0.8;
    $("result").classList.toggle("mid", mid);
    $("result").classList.toggle("bad", !mid && p >= 0.5);
    $("fill").style.width = pct + "%";
  }

  function control(i, slider) {
    var row = document.createElement("label");
    row.className = "field";
    var name = document.createElement("span");
    name.textContent = pretty(MODEL.names[i]);
    var input = document.createElement("input");
    input.type = slider ? "range" : "number";
    input.min = MODEL.min[i];
    input.max = MODEL.max[i];
    input.step = slider ? (MODEL.max[i] - MODEL.min[i]) / 500 : "any";
    input.dataset.i = i;
    var out = document.createElement("output");
    input.addEventListener("input", function () {
      var v = parseFloat(input.value);
      if (isNaN(v)) return;
      values[i] = v;
      sync(input);
      $("truth").textContent = "You changed a measurement, so there is no recorded diagnosis for these values.";
      mark(-1);
      update();
    });
    row.append(name, input);
    if (slider) row.append(out);
    return row;
  }

  function sync(source) {
    document.querySelectorAll("input[data-i]").forEach(function (el) {
      var i = +el.dataset.i;
      if (el !== source) el.value = el.type === "number" ? +values[i].toFixed(5) : values[i];
      if (el.type === "range") el.parentNode.querySelector("output").textContent = fmt(values[i]);
    });
  }

  function mark(k) {
    document.querySelectorAll("#examples button").forEach(function (b, j) {
      b.setAttribute("aria-pressed", j === k);
    });
  }

  function load(k) {
    current = k;
    values = MODEL.examples[k].values.slice();
    sync(null);
    mark(k);
    $("truth").textContent = "A real record from the dataset. Recorded diagnosis: " + MODEL.examples[k].truth + ".";
    update();
  }

  MODEL.examples.forEach(function (ex, k) {
    var b = document.createElement("button");
    b.type = "button";
    b.textContent = ex.label;
    b.addEventListener("click", function () { load(k); });
    $("examples").append(b);
  });
  MODEL.top.forEach(function (i) { $("sliders").append(control(i, true)); });
  MODEL.names.forEach(function (_, i) { $("all").append(control(i, false)); });
  Object.keys(MODEL.metrics).forEach(function (name) {
    var m = MODEL.metrics[name], tr = document.createElement("tr");
    [pretty(name), (m.accuracy * 100).toFixed(1) + "%", m.auc.toFixed(3), m.brier.toFixed(3), m.ece.toFixed(3)]
      .forEach(function (text) { var td = document.createElement("td"); td.textContent = text; tr.append(td); });
    if (name === "logistic regression") tr.className = "used";
    $("rows").append(tr);
  });
  load(0);
})();
