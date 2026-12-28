import { references, place } from "./references.js?v=6";
import { listExamples, loadExample, saveExample, deleteExample, imageFile } from "./examples.js?v=7";

const $ = id => document.getElementById(id);
const editor = $("editor");
const promptBox = $("prompt");
const gallery = $("gallery");
const viewer = $("viewer");
const sizes = $("sizes");
let running = false, completed = 0, notice, lockedSize, outpaint;
let changing = false, river, selected, inspiration = 0;
const examples = [];
const defaultHint = promptBox.dataset.hint;
const refs = references(message, () => running || changing, lockSize);

function message(text = "", success = false) {
  clearTimeout(notice);
  const node = $(success ? "notice" : "error");
  $("error").hidden = $("notice").hidden = true;
  node.textContent = text;
  node.hidden = !text;
  if (text) notice = setTimeout(() => message(), 6000);
}

async function connect() {
  if (running) return;
  const state = $("connection");
  state.disabled = true;
  try {
    const response = await fetch("/status", { cache: "no-store" });
    if (!response.ok) throw new Error("服务状态读取失败");
    const { image_limits: limits } = await response.json();
    const mp = pixels => (pixels / 1e6).toFixed(2) + " MP";
    $("budget").textContent = "拖放或粘贴图片 · 单图 " + mp(limits.max_pixels_per_image) +
      " · 合计上限 " + mp(limits.max_total_pixels);
    $("limitInfo").textContent = "单图最多 " + limits.max_pixels_per_image.toLocaleString() +
      " 像素，超出自动缩小。缩放后所有参考图合计最多 " + limits.max_total_pixels.toLocaleString() + " 像素。";
    state.className = "plain online";
    state.querySelector("span").textContent = "本地服务在线";
  } catch (error) {
    state.className = "plain offline";
    state.querySelector("span").textContent = "未连接 · 重试";
    console.error(error);
  } finally {
    state.disabled = false;
  }
}

// 画幅预设按短边计算，手动输入保留精确像素。
const ratios = ["1:1", "4:3", "3:4", "16:9", "9:16"];
let preset = 1080, ratio = "16:9";

// 遮罩跟随底图，扩图跟随独立画布。两者都不覆盖主页面的普通生成尺寸。
function lockSize(ref) {
  outpaint = ref?.outpaint;
  lockedSize = outpaint || ref?.mask;
  const button = $("sizeBtn");
  button.disabled = running || !!ref?.mask;
  button.classList.toggle("locked", !!lockedSize);
  button.title = outpaint ? "点击调整扩图画布和原图位置" : ref?.mask ? "清空遮罩后可调整尺寸" : "";
  promptBox.dataset.hint = outpaint ? "描述希望延伸的画面，留空将自动延续原图…" : defaultHint;
  $("width").disabled = $("height").disabled = !!lockedSize;
  if (lockedSize) toggleSizes(false);
  markOptions();
}

function markOptions() {
  if (lockedSize) {
    $("summary").textContent = (outpaint ? "扩图 · " : "遮罩 · ") + lockedSize.width + " × " + lockedSize.height;
    $("pixels").textContent = "";
    return;
  }
  for (const button of $("presets").children) {
    button.setAttribute("aria-pressed", Number(button.value) === preset);
  }
  for (const button of $("ratios").children) {
    button.setAttribute("aria-pressed", button.value === ratio);
  }
  const w = $("width").valueAsNumber, h = $("height").valueAsNumber;
  $("pixels").textContent = w && h ? w + " × " + h : "";
  $("summary").textContent = preset ? preset + "p · " + ratio : (w && h ? w + " × " + h : "自定义");
  $("sizeNote").textContent = w && h ? (w * h / 1e6).toFixed(2) + " MP" : "256 – 4096 px";
}

function resize() {
  const [x, y] = ratio.split(":").map(Number);
  const short = preset || Math.min(+$("width").value, +$("height").value);
  const unit = Math.min(Math.max(256, short) / Math.min(x, y), 4096 / Math.max(x, y));
  $("width").value = Math.round(unit * x);
  $("height").value = Math.round(unit * y);
  markOptions();
}

for (const p of [768, 1080, 1440, 2160, 0]) {
  const b = document.createElement("button");
  b.type = "button";
  b.value = p;
  b.textContent = p ? p + "p" : "自定义";
  b.onclick = () => {
    preset = p;
    if (p) {
      ratio ||= "16:9";
      resize();
    } else {
      markOptions();
      $("width").select();
    }
  };
  $("presets").append(b);
}
for (const r of ratios) {
  const b = document.createElement("button");
  const shape = document.createElement("i");
  const [x, y] = r.split(":").map(Number);
  const scale = 21 / Math.max(x, y);
  shape.style.width = Math.round(scale * x) + "px";
  shape.style.height = Math.round(scale * y) + "px";
  b.type = "button";
  b.value = r;
  b.append(shape, r);
  b.onclick = () => { ratio = r; resize(); };
  $("ratios").append(b);
}
for (const id of ["width", "height"]) {
  $(id).oninput = () => { preset = 0; ratio = ""; markOptions(); };
}
$("swapBtn").onclick = () => {
  const tmp = $("width").value;
  $("width").value = $("height").value;
  $("height").value = tmp;
  ratio = ratio.split(":").reverse().join(":");
  markOptions();
};


function toggleSizes(open) {
  $("sizeBtn").setAttribute("aria-expanded", open);
  if (open) place(sizes, $("sizeBtn").getBoundingClientRect());
  else sizes.hidden = true;
}
$("sizeBtn").onclick = () => outpaint ? refs.arrange() : toggleSizes(sizes.hidden);
document.addEventListener("pointerdown", e => {
  if (!e.target.closest("#sizes, #sizeBtn")) toggleSizes(false);
});
window.addEventListener("resize", () => toggleSizes(false));

// 临时作品只存在于本页，明确保存后才把原图和编辑参数写入本地示例库。
function updateArrows() {
  $("back").disabled = gallery.scrollLeft <= 1;
  $("forward").disabled = gallery.scrollLeft + gallery.clientWidth >= gallery.scrollWidth - 1;
}

function moveGallery(direction) {
  if (!gallery.firstElementChild) return;
  const gap = parseFloat(getComputedStyle(gallery).columnGap);
  const width = gallery.firstElementChild.getBoundingClientRect().width;
  gallery.scrollBy({ left: direction * (width + gap), behavior: "smooth" });
}

function enlarge(item) {
  viewer.classList.remove("zoom");
  viewer.querySelector("img").src = item.url;
  viewer.querySelector("h3").textContent = item.title;
  viewer.querySelector("small").textContent = item.meta;
  const download = viewer.querySelector("a");
  download.href = item.url;
  download.download = item.title + ".png";
  viewer.showModal();
  viewer.querySelector(".full").scrollTo(0, 0);
}

function settings() {
  return {
    width: lockedSize?.width ?? +$("width").value,
    height: lockedSize?.height ?? +$("height").value,
    preset: lockedSize ? 0 : preset, ratio: lockedSize ? "" : ratio
  };
}

async function applyWork(item) {
  if (running || changing || refs.editing()) return;
  changing = editor.inert = true;
  try {
    // 示例还原原始素材与笔迹。生成作品只引用成图，旧的图片编号统一指向它。
    const recipe = item.id ? await loadExample(item, river) : {
      ...item,
      files: [item.output],
      prompt: item.prompt.replace(/<image\d+>/gi, "<image1>")
    };
    refs.clear();
    preset = recipe.preset || 0;
    ratio = recipe.ratio || "";
    $("width").value = recipe.width;
    $("height").value = recipe.height;
    if (recipe.files.length) refs.add(recipe.files);
    refs.writePrompt(recipe.prompt);
    selected = recipe;
    markOptions();
    toggleSizes(false);
    message(recipe.id === "ferry" ? "已载入去船遮罩，请检查船和倒影的位置，点击参考图可调整。" : "已载入「" + item.title + "」", true);
  } catch (err) {
    message(err.message);
  } finally {
    changing = editor.inert = false;
    promptBox.focus({ preventScroll: true });
  }
}

async function manage(item, card) {
  if (running || changing || refs.editing()) return;
  const remove = !!item.id;
  if (!remove && !item.prompt) return message("请先填写提示词。");
  if (!remove && !item.url && !editor.checkValidity()) return message("请先设置有效的生成尺寸。");
  const dialog = $("exampleDialog"), name = $("exampleName");
  name.disabled = name.hidden = remove;
  name.value = remove ? "" : item.title || item.prompt.replace(/<image\d+>/gi, "").trim().slice(0, 14);
  dialog.querySelector("h2").textContent = remove ? "移除示例" : "保存示例";
  dialog.querySelector("p").textContent = remove
    ? "确认从示例库移除「" + item.title + "」？此操作无法撤销。"
    : item.width + " × " + item.height + " · " + item.files.length + " 张参考图 · 提示词和笔迹将保存到本机";
  $("confirmExample").textContent = remove ? "确认移除" : "保存";
  dialog.returnValue = "";
  dialog.showModal();
  if (!remove) name.select();
  await new Promise(resolve => dialog.addEventListener("close", resolve, { once: true }));
  if (dialog.returnValue !== "confirm") return;
  changing = true;
  try {
    if (remove) {
      await deleteExample(item.id);
      examples.splice(examples.indexOf(item), 1);
      card.remove();
      message("示例已移除", true);
    } else {
      const saved = await saveExample(name.value.trim(), item);
      addWork(saved);
      gallery.lastElementChild.scrollIntoView({ block: "nearest", inline: "end" });
      message("已保存「" + saved.title + "」", true);
    }
    refreshGallery();
  } catch (err) {
    message(err.message);
  } finally { changing = false; }
}

function refreshGallery() {
  $("inspire").disabled = running || !examples.length;
  $("total").textContent = gallery.childElementCount;
  updateArrows();
}

function updateFerry(work) {
  // 预览、下载和一键参考始终指向同一张本页生成的底图。
  river = work;
  const item = examples.find(example => example.id === "ferry");
  const card = gallery.querySelector('[data-example="ferry"]');
  if (!item || !card) return;
  item.url = work.url;
  item.meta = work.width + " × " + work.height;
  card.querySelector(".cover img").src = item.url;
  card.querySelector("a").href = item.url;
  const meta = card.querySelector("small");
  meta.title = meta.textContent = item.meta;
}

function addWork(item) {
  const card = $("work").content.firstElementChild.cloneNode(true);
  const image = card.querySelector("img");
  const meta = card.querySelector("small");
  const download = card.querySelector("a");
  card.classList.toggle("example", !!item.id);
  if (item.id) card.dataset.example = item.id;
  card.querySelector("h3").textContent = item.title;
  card.querySelector(".tag").textContent = item.id ? "示例 · " + item.kind : "已生成";
  image.alt = item.title;
  item.meta = item.width + " × " + item.height + (item.timing ? " · " + item.timing : item.preset ? " · " + item.preset + "p" : "");
  meta.textContent = meta.title = item.meta;
  const cover = card.querySelector(".cover");
  if (item.url) {
    image.src = item.url;
    image.loading = "lazy";
    download.href = item.url;
    download.download = item.title + ".png";
    cover.onclick = () => enlarge(item);
    if (item.id === "kitten") {
      const inset = new Image();
      inset.src = "/examples/window.png";
      inset.alt = "小猫参考图";
      inset.className = "kittenInset";
      cover.append(inset);
    }
  } else {
    const excerpt = document.createElement("span");
    excerpt.textContent = item.prompt;
    image.replaceWith(excerpt);
    cover.classList.add("textCover");
    cover.title = "套用文字示例";
    cover.onclick = () => applyWork(item);
    download.hidden = card.querySelector(".useRef").hidden = true;
  }
  const action = card.querySelector(".manageExample");
  action.textContent = item.id ? "×" : "+";
  action.title = item.id ? "移除示例" : "将本次生成保存为示例";
  action.setAttribute("aria-label", action.title);
  action.onclick = () => manage(item, card);
  const usePrompt = card.querySelector(".usePrompt");
  if (!item.id) usePrompt.title = "用这张成图替换参考图，并载入提示词和尺寸";
  usePrompt.onclick = () => applyWork(item);
  card.querySelector(".useRef").onclick = async () => {
    if (running || changing) return;
    try {
      const file = item.output || await imageFile(item.url, item.title + ".png");
      if (!running && !changing) refs.add([file]);
    } catch (err) { message(err.message); }
  };
  if (item.id) {
    examples.push(item);
    gallery.append(card);
  } else {
    gallery.prepend(card);
    gallery.scrollLeft = 0;
  }
  refreshGallery();
}

$("saveExample").onclick = () => manage({ ...settings(), prompt: refs.text(), files: refs.snapshot() });
refreshGallery();
listExamples().then(items => items.forEach(addWork)).catch(err => message(err.message));

gallery.onscroll = updateArrows;
window.addEventListener("resize", updateArrows);
$("back").onclick = () => moveGallery(-1);
$("forward").onclick = () => moveGallery(1);
viewer.querySelector("img").onclick = () => viewer.classList.toggle("zoom");
$("helpBtn").onclick = () => $("guide").showModal();
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector(".dismiss").onclick = () => dialog.close();
  dialog.onclick = e => {
    if (e.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (e.clientX < bounds.left || e.clientX > bounds.right ||
        e.clientY < bounds.top || e.clientY > bounds.bottom) dialog.close();
  };
}

// 单请求执行，保留上次作品直到新图片成功解码。
function logResult(result, elapsed) {
  const s = result.stats;
  console.group("极低显存推理 · " + result.width + " × " + result.height);
  console.log("提示词", result.prompt);
  console.log("参考图尺寸", result.input_sizes, "推理尺寸", s.inference_size, "输入 Token", s.tokens);
  if (s.outpaint) console.log("扩图", s.outpaint, s.mask);
  else if (s.mask) console.log("强制遮罩", s.mask);
  console.table([
    ["Qwen-VL", s.total_ms, s.peak_vram_mb],
    ["VAE 编码", s.vae.encode_ms, s.vae.encode_peak_vram_mb],
    ["DiT", s.dit.total_ms, s.dit.peak_vram_mb],
    ["VAE 解码", s.vae.decode_ms, s.vae.decode_peak_vram_mb],
    ["PNG 编码", s.png_ms, null],
    ["显存清理", s.cleanup_ms, null],
    ["服务总计", s.pipeline_ms, s.pipeline_peak_vram_mb],
    ["客户端请求", elapsed, null]
  ].map(([阶段, 耗时_ms, 峰值_MiB]) => ({ 阶段, 耗时_ms, 峰值_MiB })));
  console.table(Object.entries(s.cleanup).map(([阶段, v]) => ({
    阶段, 清理前预留_MiB: v.before.reserved_mib, 清理后预留_MiB: v.after.reserved_mib,
    清理后活跃_MiB: v.after.allocated_mib, 释放_MiB: v.released_mib, 清理_ms: v.elapsed_ms
  })));
  console.log("完整统计", s);
  console.groupEnd();
}

function busy(value) {
  running = value;
  $("busy").hidden = !value;
  $("submit").disabled = editor.querySelector(".compose").inert = value;
  $("inspire").disabled = value || !examples.length;
  $("saveExample").disabled = $("resetBtn").disabled = $("insert").disabled = value;
  $("sizeBtn").disabled = value || (!!lockedSize && !outpaint);
  for (const b of gallery.querySelectorAll(".useRef, .usePrompt, .manageExample")) b.disabled = value;
  $("submit").querySelector("span").textContent = value ? "生成中…" : "生成图片";
}

editor.onsubmit = async event => {
  event.preventDefault();
  if (running || changing) return;
  if (refs.editing()) return message("正在保存画板，请稍后再生成。");
  if (!editor.checkValidity()) {
    toggleSizes(true);
    editor.reportValidity();
    return;
  }
  const prompt = refs.text(), files = refs.snapshot(), options = settings();
  if (!prompt && !outpaint) {
    promptBox.focus();
    return message("请填写提示词。");
  }
  const data = new FormData();
  data.set("prompt", prompt);
  for (const id of ["width", "height"]) data.set(id, options[id]);
  data.set("exact_size", "1");
  if (outpaint) {
    data.set("mode", "outpaint");
    for (const key of ["x", "y", "image_width", "image_height"]) data.set(key, outpaint[key]);
  }
  files.forEach(({ file, mask }, i) => {
    data.append("images", file);
    if (mask) {
      data.set("mask", mask.file);
      data.set("mask_index", i + 1);
    }
  });
  refs.dismiss();
  toggleSizes(false);
  message();
  busy(true);
  const start = performance.now();
  const tick = () => { $("elapsed").textContent = ((performance.now() - start) / 1000).toFixed(1) + " s"; };
  tick();
  const timer = setInterval(tick, 200);
  try {
    const response = await fetch("/create_image", { method: "POST", body: data });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("生成失败（HTTP " + response.status + "），请查看服务日志。");
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "生成失败");
    if (outpaint && !result.stats?.outpaint) throw new Error("服务未启用扩图，请重启 Flask。");
    if (lockedSize && !result.stats?.mask) throw new Error("服务未启用强制遮罩，请重启 Flask。");
    const elapsed = Math.round(performance.now() - start);
    logResult(result, elapsed);
    const raw = atob(result.image.base64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; ++i) bytes[i] = raw.charCodeAt(i);
    const title = "作品 " + String(completed + 1).padStart(2, "0");
    const output = new File([bytes], title + ".png", { type: "image/png" });
    const url = URL.createObjectURL(output);
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
    } catch {
      URL.revokeObjectURL(url);
      throw new Error("生成结果无法解码。");
    }
    completed++;
    // output 与卡片预览共用同一份 PNG。files 仅用于保存可复现的示例。
    const work = {
      ...options,
      title, url, output, files, prompt: result.prompt,
      timing: (elapsed / 1000).toFixed(2) + " s · " + Math.round(result.stats.pipeline_peak_vram_mb) + " MiB"
    };
    if (selected?.id === "river" && !files.length && selected.prompt === prompt) updateFerry(work);
    addWork(work);
  } catch (error) {
    message(error.message === "Failed to fetch" ? "连接中断，请检查本地服务。" : error.message);
    console.error("生成失败", error);
  } finally {
    clearInterval(timer);
    busy(false);
  }
};

$("inspire").onclick = () => {
  if (examples.length) applyWork(examples[inspiration++ % examples.length]);
};
$("resetBtn").onclick = () => {
  if (changing) return;
  selected = null;
  refs.clear();
  refs.writePrompt("");
  preset = 1080;
  ratio = "16:9";
  resize();
  message();
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape") toggleSizes(false);
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !event.isComposing &&
      !running && !changing && !document.querySelector("dialog[open]")) {
    event.preventDefault();
    editor.requestSubmit();
  }
});
$("connection").onclick = connect;
resize();
connect();
