// 只在预览时换算为 CSS 尺寸。上传原文件和放置参数，避免在浏览器重复采样。
const $ = id => document.getElementById(id);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export async function editOutpaint(ref) {
  const dialog = $("outpaint"), stage = $("outStage"), frame = $("outFrame");
  const tile = $("outTile"), image = $("outImage"), zoom = $("outScale");
  const width = $("outW"), height = $("outH"), saved = ref.outpaint;
  image.src = ref.url;
  try {
    await image.decode();
  } catch {
    throw new Error("无法打开扩图原图，请尝试 PNG 或 JPEG。");
  }
  const iw = image.naturalWidth, ih = image.naturalHeight;
  let W = saved?.width ?? ($("width").checkValidity() ? +$("width").value : 1920);
  let H = saved?.height ?? ($("height").checkValidity() ? +$("height").value : 1080);
  let x, y, w, h, scale, drag;
  const fit = () => Math.min(W / iw, H / ih);
  const valid = () => width.checkValidity() && height.checkValidity();
  const events = new AbortController();
  const on = (el, type, handler) => el.addEventListener(type, handler, { signal: events.signal });

  function layout() {
    const unit = Math.min((stage.clientWidth - 32) / W, (stage.clientHeight - 32) / H);
    frame.style.width = W * unit + "px";
    frame.style.height = H * unit + "px";
  }

  function render() {
    Object.assign(tile.style, {
      left: 100 * x / W + "%", top: 100 * y / H + "%",
      width: 100 * w / W + "%", height: 100 * h / H + "%"
    });
    zoom.value = scale;
    $("outPixels").textContent = w + " × " + h;
    $("outPosition").textContent = x + ", " + y;
    $("outPercent").textContent = +(scale * 100).toFixed(1) + "%";
    const error = !valid() ? "请输入 256–4096 之间的整数宽高。" :
      w === W && h === H ? "原图已占满画布，请缩小原图或增加画布尺寸。" : "";
    $("outApply").disabled = !!error;
    $("outHint").classList.toggle("invalid", !!error);
    $("outHint").textContent = error || "棋盘格区域将由模型补全。方向键微调位置，按住 Shift 每次移动 10 像素。";
  }

  function move(left, top) {
    x = clamp(Math.round(left), 0, W - w);
    y = clamp(Math.round(top), 0, H - h);
    render();
  }

  // ax、ay 为图内锚点比例。滑块固定中心，滚轮固定光标，拖角固定对角。
  function resize(value, cx, cy, ax = .5, ay = .5) {
    scale = clamp(value, +zoom.min, fit());
    w = Math.max(1, Math.round(iw * scale));
    h = Math.max(1, Math.round(ih * scale));
    move(cx - w * ax, cy - h * ay);
  }

  function limits() {
    zoom.min = Math.min(fit(), Math.max(16 / Math.max(iw, ih), .5 / Math.min(iw, ih)), 1);
    zoom.max = fit();
    $("outOriginal").disabled = fit() < 1;
    layout();
  }

  function changeSize() {
    if (!valid()) return render();
    const cx = (x + w / 2) / W, cy = (y + h / 2) / H;
    const fraction = scale / fit();
    W = +width.value;
    H = +height.value;
    limits();
    resize(fraction * fit(), cx * W, cy * H);
  }

  on(width, "input", changeSize);
  on(height, "input", changeSize);
  on($("outSwap"), "click", () => {
    [width.value, height.value] = [height.value, width.value];
    changeSize();
  });
  on($("outCenter"), "click", () => move((W - w) / 2, (H - h) / 2));
  on($("outOriginal"), "click", () => resize(1, W / 2, H / 2));
  on($("outFit"), "click", () => resize(fit(), W / 2, H / 2));
  on(zoom, "input", () => resize(+zoom.value, x + w / 2, y + h / 2));
  on(tile, "keydown", e => {
    const delta = { ArrowUp: [0,-1], ArrowDown: [0,1], ArrowLeft: [-1,0], ArrowRight: [1,0] }[e.key];
    if (!delta) return;
    e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    move(x + delta[0] * step, y + delta[1] * step);
  });
  on(frame, "wheel", e => {
    e.preventDefault();
    const rect = tile.getBoundingClientRect();
    const a = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const b = clamp((e.clientY - rect.top) / rect.height, 0, 1);
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1);
    resize(scale * Math.exp(-delta * .0015), x + a * w, y + b * h, a, b);
  });

  on(tile, "pointerdown", e => {
    if (!e.isPrimary || e.button !== 0) return;
    tile.focus({ preventScroll: true });
    tile.setPointerCapture(e.pointerId);
    drag = { x, y, w, h, scale, left: e.clientX, top: e.clientY, corner: e.target.dataset.corner };
  });
  on(tile, "lostpointercapture", () => { drag = null; });
  on(tile, "pointermove", e => {
    if (!drag || !tile.hasPointerCapture(e.pointerId)) return;
    const rect = frame.getBoundingClientRect();
    const dx = (e.clientX - drag.left) * W / rect.width;
    const dy = (e.clientY - drag.top) * H / rect.height;
    if (!drag.corner) return move(drag.x + dx, drag.y + dy);
    const west = drag.corner.endsWith("w"), north = drag.corner.startsWith("n");
    const ax = west ? 1 : 0, ay = north ? 1 : 0;
    const cx = drag.x + ax * drag.w, cy = drag.y + ay * drag.h;
    const ds = ((west ? -dx : dx) * iw + (north ? -dy : dy) * ih) / (iw * iw + ih * ih);
    const max = Math.min((west ? cx : W - cx) / iw, (north ? cy : H - cy) / ih);
    resize(Math.min(max, drag.scale + ds), cx, cy, ax, ay);
  });

  width.value = W;
  height.value = H;
  $("outRemove").hidden = !saved;
  on($("outRemove"), "click", () => dialog.close("remove"));
  on($("outApply"), "click", () => dialog.close("apply"));
  dialog.returnValue = "";
  dialog.showModal();
  const observer = new ResizeObserver(layout);
  observer.observe(stage);
  try {
    limits();
    if (saved) resize(saved.scale, saved.x, saved.y, 0, 0);
    else {
      const fits = iw <= W && ih <= H && (iw < W || ih < H);
      resize(fits ? 1 : fit() * .8, W / 2, H / 2);
    }
    await new Promise(resolve => dialog.addEventListener("close", resolve, { once: true }));
    if (dialog.returnValue === "remove") return { outpaint: null };
    if (dialog.returnValue !== "apply") return null;
    return { outpaint: { width: W, height: H, x, y, image_width: w, image_height: h, scale } };
  } finally {
    events.abort();
    observer.disconnect();
    image.removeAttribute("src");
  }
}
