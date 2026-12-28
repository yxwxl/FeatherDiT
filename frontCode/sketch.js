// 原图只作底层预览。笔迹在独立画布上绘制，橡皮擦不会改变原图。
const $ = id => document.getElementById(id);
const dialog = $("drawing"), canvas = $("sketch"), image = $("sketchBase");
const ctx = canvas.getContext("2d");

async function png(sheet, name) {
  const blob = await new Promise(resolve => sheet.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("画板保存失败，请尝试较小的图片。");
  return new File([blob], name + ".png", { type: "image/png" });
}

async function exportMask(canvas, image) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  // 缩略图单独保存，绿色预览不会随原图发给模型。
  const preview = document.createElement("canvas");
  const scale = Math.min(1, 480 / Math.max(width, height));
  preview.width = Math.round(width * scale);
  preview.height = Math.round(height * scale);
  const thumb = preview.getContext("2d");
  thumb.drawImage(image, 0, 0, preview.width, preview.height);
  thumb.globalAlpha = .55;
  thumb.drawImage(canvas, 0, 0, preview.width, preview.height);

  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, width, height);
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, width, height);
  return { width, height, file: await png(canvas, "遮罩"), preview: await png(preview, "选区") };
}

function segment(ctx, line, from, to) {
  ctx.globalCompositeOperation = line.erase ? "destination-out" : "source-over";
  ctx.strokeStyle = line.color;
  ctx.lineWidth = line.width;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();
}

// 示例恢复与手动画板共用同一套笔迹回放、橡皮擦和导出逻辑。
function replay(ctx, lines) {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  for (const line of lines) {
    line.points.forEach((p, i) => segment(ctx, line, line.points[i - 1] || p, p));
  }
}

async function finishDrawing(canvas, image, original, lines, masked) {
  let file = original, mask = null;
  if (masked && lines.length) {
    mask = await exportMask(canvas, image);
  } else if (lines.length) {
    const ctx = canvas.getContext("2d");
    ctx.globalCompositeOperation = "destination-over";
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    file = await png(canvas, "涂鸦");
  }
  return { original, lines, file, mask };
}

function sizeCanvas(canvas, image) {
  const scale = Math.min(1, 4096 / Math.max(image.naturalWidth, image.naturalHeight));
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
  return scale;
}

export async function restoreDrawing(original, lines, masked) {
  if (!lines?.length) return { file: original };
  const base = new Image(), sheet = document.createElement("canvas");
  base.src = URL.createObjectURL(original);
  try {
    await base.decode();
    sizeCanvas(sheet, base);
    replay(sheet.getContext("2d"), lines);
    return await finishDrawing(sheet, base, original, lines, masked);
  } finally {
    URL.revokeObjectURL(base.src);
    sheet.width = sheet.height = 1;
  }
}

function point(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * canvas.width / rect.width,
    y: (e.clientY - rect.top) * canvas.height / rect.height
  };
}

export async function editImage(ref, otherMask) {
  const original = ref.original || ref.file;
  image.src = URL.createObjectURL(original);
  try {
    await image.decode();
  } catch {
    throw new Error("无法打开参考图，请尝试 PNG 或 JPEG。");
  } finally {
    URL.revokeObjectURL(image.src);
  }

  const { naturalWidth: w, naturalHeight: h } = image;
  const scale = sizeCanvas(canvas, image);
  $("baseSize").textContent = w + " × " + h;
  const limit = otherMask ? "请先清空另一张底图的遮罩。" :
    (scale < 1 || Math.min(w, h) < 256) ? "强制遮罩要求原图宽高均在 256–4096 像素内。" : "";
  $("maskMode").disabled = !!limit;
  $("maskMode").title = limit;

  // 两个模式分开暂存，应用时只提交当前模式。取消时不修改已有笔迹。
  const ink = ref.mask ? [] : [...(ref.lines || [])];
  const area = ref.mask ? [...ref.lines] : [];
  const maskHint = "涂满要修改的区域。绿色仅供预览，未涂处保留原图，输出锁定为原尺寸。";
  let masked, lines, drawing, erase;
  function controls() {
    $("undo").disabled = $("clearInk").disabled = !lines.length;
    $("saveInk").disabled = masked && !lines.length && !ref.mask;
    $("saveInk").textContent = ref.mask && (!masked || !lines.length) ? "解除遮罩并应用" : "应用";
  }

  function redraw() {
    replay(ctx, lines);
    controls();
  }

  function selectMode(useMask) {
    masked = useMask;
    lines = masked ? area : ink;
    drawing = null;
    erase = false;
    $("eraser").setAttribute("aria-pressed", false);
    $("inkMode").setAttribute("aria-pressed", !masked);
    $("maskMode").setAttribute("aria-pressed", masked);
    $("color").hidden = masked;
    $("stroke").value = masked ? 32 : 6;
    $("brushHint").textContent = masked
      ? maskHint
      : "用彩色笔迹标记位置，并在提示词中说明如何修改。" + limit;
    canvas.classList.toggle("masked", masked);
    redraw();
  }

  $("inkMode").onclick = () => selectMode(false);
  $("maskMode").onclick = () => selectMode(true);
  $("eraser").onclick = () => {
    erase = !erase;
    $("eraser").setAttribute("aria-pressed", erase);
  };
  canvas.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0 || (erase && !lines.length)) return;
    if (masked) $("brushHint").textContent = maskHint;
    canvas.setPointerCapture(e.pointerId);
    const p = point(e);
    drawing = {
      color: masked ? "#b1ff47" : $("color").value, erase,
      width: +$("stroke").value * canvas.width / canvas.getBoundingClientRect().width,
      points: [p]
    };
    lines.push(drawing);
    segment(ctx, drawing, p, p);
    controls();
  };
  canvas.onpointermove = e => {
    if (!drawing || !canvas.hasPointerCapture(e.pointerId)) return;
    const p = point(e);
    segment(ctx, drawing, drawing.points.at(-1), p);
    drawing.points.push(p);
  };
  canvas.onlostpointercapture = () => { drawing = null; };
  $("undo").onclick = () => {
    lines.pop();
    if (masked) $("brushHint").textContent = maskHint;
    redraw();
  };
  $("clearInk").onclick = () => { lines.length = 0; selectMode(masked); };
  $("saveInk").onclick = () => {
    // 橡皮擦可能已擦净全部选区，但撤销记录仍非空。与后端使用同一阈值。
    if (masked && lines.some(line => line.erase)) {
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      let i = 3;
      while (i < data.length && data[i] < 128) i += 4;
      if (i >= data.length) {
        $("brushHint").textContent = "选区已擦空。请关闭橡皮擦重新涂抹，或点击清空重置画笔。";
        return;
      }
    }
    dialog.close("apply");
  };
  selectMode(!!ref.mask);
  dialog.returnValue = "";
  dialog.showModal();
  await new Promise(resolve => dialog.addEventListener("close", resolve, { once: true }));

  try {
    if (dialog.returnValue !== "apply") return null;
    return await finishDrawing(canvas, image, original, lines, masked);
  } finally {
    canvas.onpointerdown = canvas.onpointermove = canvas.onlostpointercapture = null;
    for (const id of ["inkMode", "maskMode", "eraser", "undo", "clearInk", "saveInk"]) $(id).onclick = null;
    canvas.width = canvas.height = 1;
    image.removeAttribute("src");
  }
}
