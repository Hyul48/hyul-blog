(() => {
  const root = document.getElementById("fourier-limit-demo");
  if (!root) return;

  const slider = root.querySelector("#fourier-period");
  const periodValue = root.querySelector("#fourier-period-value");
  const readout = root.querySelector("#fourier-limit-readout");
  const playButton = root.querySelector("#fourier-period-play");
  const timeCanvas = root.querySelector(".fourier-limit-time-chart");
  const timeContext = timeCanvas.getContext("2d");
  const frequencyCanvas = root.querySelector(".fourier-limit-frequency-chart");
  const context = frequencyCanvas.getContext("2d");
  const omegaMax = 18;
  const timeMax = 10;
  let playing = false;
  let lastStep = 0;

  function spectrum(omega) {
    return Math.abs(omega) < 1e-10 ? 2 : 2 * Math.sin(omega) / omega;
  }

  function prepareCanvas(canvas, drawingContext) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    drawingContext.setTransform(ratio, 0, 0, ratio, 0, 0);
    drawingContext.fillStyle = "#fff";
    drawingContext.fillRect(0, 0, width, height);
    return { width, height };
  }

  function drawTimeDomain(period) {
    const { width, height } = prepareCanvas(timeCanvas, timeContext);
    const margin = { left: 38, right: 12, top: 16, bottom: 32 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const xPixel = time => margin.left + (time + timeMax) * plotWidth / (2 * timeMax);
    const yPixel = value => margin.top + (1.3 - value) * plotHeight / 1.6;
    const zeroY = yPixel(0);

    timeContext.font = "12px system-ui, sans-serif";
    timeContext.textAlign = "center";
    timeContext.textBaseline = "top";
    timeContext.strokeStyle = "#e5e7eb";
    timeContext.fillStyle = "#374151";
    for (let time = -10; time <= 10; time += 5) {
      const x = xPixel(time);
      timeContext.beginPath();
      timeContext.moveTo(x, margin.top);
      timeContext.lineTo(x, margin.top + plotHeight);
      timeContext.stroke();
      timeContext.fillText(String(time), x, margin.top + plotHeight + 7);
    }

    timeContext.textAlign = "right";
    timeContext.textBaseline = "middle";
    for (let value = 0; value <= 1; value += 0.5) {
      const y = yPixel(value);
      timeContext.beginPath();
      timeContext.moveTo(margin.left, y);
      timeContext.lineTo(margin.left + plotWidth, y);
      timeContext.stroke();
      timeContext.fillText(value.toFixed(1), margin.left - 6, y);
    }

    timeContext.strokeStyle = "#6b7280";
    timeContext.beginPath();
    timeContext.moveTo(margin.left, zeroY);
    timeContext.lineTo(margin.left + plotWidth, zeroY);
    timeContext.stroke();

    timeContext.setLineDash([5, 4]);
    timeContext.strokeStyle = "#9ca3af";
    for (const boundary of [-period / 2, period / 2]) {
      if (boundary < -timeMax || boundary > timeMax) continue;
      const x = xPixel(boundary);
      timeContext.beginPath();
      timeContext.moveTo(x, margin.top);
      timeContext.lineTo(x, margin.top + plotHeight);
      timeContext.stroke();
    }
    timeContext.setLineDash([]);

    const firstPulse = Math.ceil((-timeMax - 1) / period);
    const lastPulse = Math.floor((timeMax + 1) / period);
    for (let index = firstPulse; index <= lastPulse; index++) {
      const center = index * period;
      const left = Math.max(-timeMax, center - 1);
      const right = Math.min(timeMax, center + 1);
      const x = xPixel(left);
      const pulseWidth = xPixel(right) - x;
      timeContext.fillStyle = index === 0 ? "#2563eb" : "rgba(37, 99, 235, 0.3)";
      timeContext.fillRect(x, yPixel(1), pulseWidth, zeroY - yPixel(1));
      timeContext.strokeStyle = index === 0 ? "#1d4ed8" : "rgba(37, 99, 235, 0.7)";
      timeContext.strokeRect(x, yPixel(1), pulseWidth, zeroY - yPixel(1));
    }

    timeContext.fillStyle = "#374151";
    timeContext.textAlign = "right";
    timeContext.textBaseline = "bottom";
    timeContext.fillText("t", margin.left + plotWidth, height - 2);
  }

  function draw() {
    const period = Number(slider.value);
    drawTimeDomain(period);
    const { width, height } = prepareCanvas(frequencyCanvas, context);

    const margin = { left: 48, right: 16, top: 16, bottom: 34 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const yMin = -0.5;
    const yMax = 2.25;
    const xPixel = omega => margin.left + (omega + omegaMax) * plotWidth / (2 * omegaMax);
    const yPixel = value => margin.top + (yMax - value) * plotHeight / (yMax - yMin);
    const zeroY = yPixel(0);
    const deltaOmega = 2 * Math.PI / period;
    const maxK = Math.floor(omegaMax / deltaOmega);
    let sum = 0;

    context.font = "12px system-ui, sans-serif";
    context.textAlign = "center";
    context.textBaseline = "top";
    context.strokeStyle = "#e5e7eb";
    context.fillStyle = "#374151";
    for (let omega = -15; omega <= 15; omega += 5) {
      const x = xPixel(omega);
      context.beginPath();
      context.moveTo(x, margin.top);
      context.lineTo(x, margin.top + plotHeight);
      context.stroke();
      context.fillText(String(omega), x, margin.top + plotHeight + 7);
    }

    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let value = 0; value <= 2; value += 0.5) {
      const y = yPixel(value);
      context.beginPath();
      context.moveTo(margin.left, y);
      context.lineTo(margin.left + plotWidth, y);
      context.stroke();
      context.fillText(value.toFixed(1), margin.left - 7, y);
    }

    context.strokeStyle = "#6b7280";
    context.beginPath();
    context.moveTo(margin.left, zeroY);
    context.lineTo(margin.left + plotWidth, zeroY);
    context.stroke();

    context.fillStyle = "rgba(37, 99, 235, 0.22)";
    context.strokeStyle = "rgba(37, 99, 235, 0.65)";
    for (let k = -maxK; k <= maxK; k++) {
      const omega = k * deltaOmega;
      const value = spectrum(omega);
      const left = xPixel(omega - deltaOmega / 2);
      const right = xPixel(omega + deltaOmega / 2);
      const top = Math.min(zeroY, yPixel(value));
      const barHeight = Math.abs(yPixel(value) - zeroY);
      context.fillRect(left, top, Math.max(1, right - left), barHeight);
      context.strokeRect(left, top, Math.max(1, right - left), barHeight);
      sum += value * deltaOmega / (2 * Math.PI);
    }

    context.strokeStyle = "#1d4ed8";
    context.lineWidth = 2;
    context.beginPath();
    for (let pixel = 0; pixel <= plotWidth; pixel++) {
      const omega = (pixel / plotWidth) * 2 * omegaMax - omegaMax;
      const y = yPixel(spectrum(omega));
      if (pixel === 0) context.moveTo(margin.left + pixel, y);
      else context.lineTo(margin.left + pixel, y);
    }
    context.stroke();
    context.lineWidth = 1;

    periodValue.value = period.toFixed(1);
    readout.textContent =
      `Δω = ${deltaOmega.toFixed(3)} rad/s · c₀ = ${(2 / period).toFixed(3)} · ` +
      `표시 범위의 Riemann 합 ≈ ${sum.toFixed(3)} (전체 적분값은 1)`;
  }

  function animate(timestamp) {
    if (!playing) return;
    if (timestamp - lastStep > 70) {
      lastStep = timestamp;
      const next = Number(slider.value) + 0.1;
      if (next >= Number(slider.max)) {
        slider.value = slider.max;
        playing = false;
        playButton.textContent = "다시 재생";
      } else {
        slider.value = next.toFixed(1);
      }
      draw();
    }
    if (playing) window.requestAnimationFrame(animate);
  }

  slider.addEventListener("input", draw);
  playButton.addEventListener("click", () => {
    if (playing) {
      playing = false;
      playButton.textContent = "자동 증가";
      return;
    }
    if (Number(slider.value) >= Number(slider.max)) slider.value = slider.min;
    playing = true;
    playButton.textContent = "일시정지";
    window.requestAnimationFrame(animate);
  });
  window.addEventListener("resize", draw);
  draw();
})();
