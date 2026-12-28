import { editImage } from "./sketch.js?v=6";
import { editOutpaint } from "./outpaint.js?v=4";

const $ = id => document.getElementById(id);
const box = $("prompt"), menu = $("picker"), panel = $("refMenu");
const files = [];
let serial = 0, saved, trigger, active, uploadAction, focused = 0;
let onEditChange, editing = false;
const spacer = "\u200b";

// 弹层脱离可滚动的输入区，优先贴近光标，空间不足则向上展开。
export function place(node, rect, above = false) {
  node.hidden = false;
  const gap = 8;
  const { offsetWidth: w, offsetHeight: h } = node;
  const top = above || rect.bottom + gap + h > innerHeight ? rect.top - gap - h : rect.bottom + gap;
  node.style.top = Math.max(gap, Math.min(top, innerHeight - h - gap)) + "px";
  node.style.left = Math.max(gap, Math.min(rect.left, innerWidth - w - gap)) + "px";
}

function caret() {
  const sel = getSelection();
  if (sel.rangeCount && box.contains(sel.anchorNode) && box.contains(sel.focusNode)) {
    saved = sel.getRangeAt(0).cloneRange();
  }
  if (!saved || !box.contains(saved.commonAncestorContainer)) {
    saved = document.createRange();
    saved.selectNodeContents(box);
    saved.collapse(false);
  }
  return saved.cloneRange();
}

// 引用保存独立 ID，只有提交给 Flask 时才换算为上传序号。
function chip(ref) {
  const tag = document.createElement("span");
  tag.contentEditable = "false";
  tag.className = "mention";
  tag.dataset.ref = ref.id;
  tag.title = "点击更换引用";
  const img = new Image();
  img.src = ref.url;
  img.alt = "";
  tag.append(img, "图片" + (files.indexOf(ref) + 1));
  return tag;
}

function serialize(node, display = false) {
  if (node.nodeType === Node.TEXT_NODE) return node.data.replaceAll(spacer, "");
  if (node.nodeName === "BR") return "\n";
  if (node.dataset?.ref) {
    const index = files.findIndex(ref => ref.id === node.dataset.ref);
    if (index < 0) return "";
    return display ? "图片" + (index + 1) : "<image" + (index + 1) + ">";
  }
  let text = "";
  for (const child of node.childNodes) {
    if (["DIV", "P"].includes(child.nodeName) && text && !text.endsWith("\n")) text += "\n";
    text += serialize(child, display);
  }
  return text;
}

function update() {
  const value = serialize(box, true).trim();
  box.dataset.empty = !value;
  $("count").textContent = value.length + " 字";
}

function insert(range, node) {
  box.focus({ preventScroll: true });
  range.deleteContents();
  const tail = document.createTextNode(spacer);
  const part = document.createDocumentFragment();
  part.append(node, tail);
  range.insertNode(part);
  range.setStart(tail, 1);
  range.collapse(true);
  const sel = getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
  saved = range.cloneRange();
  update();
}

function writePrompt(text) {
  box.replaceChildren();
  let cursor = 0;
  for (const m of text.matchAll(/<image([0-9]+)>/gi)) {
    const ref = files[Number(m[1]) - 1];
    if (!ref) continue;
    box.append(text.slice(cursor, m.index), chip(ref), spacer);
    cursor = m.index + m[0].length;
  }
  box.append(text.slice(cursor));
  saved = null;
  box.scrollTop = 0;
  update();
}

function dismiss() {
  menu.hidden = panel.hidden = true;
  $("insert").setAttribute("aria-expanded", "false");
  box.removeAttribute("aria-activedescendant");
  $("refs").querySelector('[aria-expanded="true"]')?.setAttribute("aria-expanded", "false");
  active = trigger = null;
}

function render() {
  dismiss();
  onEditChange(files.find(ref => ref.mask || ref.outpaint));
  $("refs").replaceChildren();
  files.forEach((ref, i) => {
    const card = document.createElement("div");
    card.className = "ref";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "thumb";
    button.setAttribute("aria-expanded", "false");
    const mode = ref.outpaint ? "扩图" : ref.mask ? "遮罩" : "";
    button.classList.toggle("masked", !!mode);
    button.title = mode ? "已启用" + mode + "，点击编辑或解除" : "预览、引用、涂鸦或遮罩";
    const img = new Image();
    img.src = ref.url;
    img.alt = ref.file.name;
    const label = document.createElement("span");
    label.textContent = "图片" + (i + 1) + (mode ? " · " + mode : "");
    button.append(img, label);
    button.onclick = () => {
      const open = active !== ref;
      dismiss();
      if (!open) return;
      active = ref;
      button.setAttribute("aria-expanded", "true");
      panel.querySelector("img").src = ref.url;
      panel.querySelector(".tag").textContent = label.textContent;
      const rect = button.getBoundingClientRect();
      place(panel, rect, rect.top > 240);
    };
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.title = "移除图片" + (i + 1);
    remove.textContent = "×";
    remove.onclick = () => {
      URL.revokeObjectURL(ref.url);
      files.splice(i, 1);
      render();
    };
    card.append(button, remove);
    $("refs").append(card);
  });
  for (const tag of box.querySelectorAll(".mention")) {
    const ref = files.find(item => item.id === tag.dataset.ref);
    if (ref) tag.replaceWith(chip(ref));
    else tag.remove();
  }
  update();
}

function clear() {
  for (const item of files) URL.revokeObjectURL(item.url);
  files.length = 0;
  render();
}

function setFile(ref, file) {
  if (ref.url) URL.revokeObjectURL(ref.url);
  ref.file = file;
  ref.url = URL.createObjectURL(ref.mask?.preview || file);
}

function appendImages(images) {
  const added = images.map(entry => {
    // 复用历史作品时，同时还原遮罩与可撤销的笔迹。
    const ref = entry instanceof File ? { file: entry } : { ...entry };
    ref.id = String(++serial);
    setFile(ref, ref.file);
    return ref;
  });
  files.push(...added);
  render();
  $("drop").scrollLeft = $("drop").scrollWidth;
  return added;
}

function highlight(index) {
  const options = Array.from(menu.children);
  focused = (index + options.length) % options.length;
  options.forEach((b, i) => b.setAttribute("aria-selected", i === focused));
  box.setAttribute("aria-activedescendant", options[focused].id);
  options[focused].scrollIntoView({ block: "nearest" });
}

function openPicker(range, anchor) {
  dismiss();
  trigger = range;
  menu.replaceChildren();
  const options = files.length ? files : [null];
  options.forEach((ref, i) => {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "option";
    option.id = "choice-" + i;
    option.setAttribute("role", "option");
    if (ref) {
      const img = new Image();
      img.src = ref.url;
      img.alt = "";
      const label = document.createElement("span");
      const info = document.createElement("small");
      info.textContent = ref.file.name;
      label.append("图片" + (i + 1), info);
      option.append(img, label);
    } else {
      option.textContent = "＋ 上传参考图并引用";
    }
    option.onpointerenter = () => highlight(i);
    option.onmousedown = event => event.preventDefault();
    option.onclick = () => {
      dismiss();
      if (ref) insert(range, chip(ref));
      else choose({ range });
    };
    menu.append(option);
  });
  $("insert").setAttribute("aria-expanded", "true");
  place(menu, anchor.width || anchor.height ? anchor : box.getBoundingClientRect());
  highlight(0);
}

function choose(action = {}) {
  uploadAction = action;
  $("upload").multiple = !action.replace;
  $("upload").click();
}

export function references(message, running, editChanged) {
  onEditChange = editChanged;
  function add(images) {
    if (files.some(ref => ref.outpaint)) {
      message("扩图只支持一张图片。请先解除扩图，或直接替换底图。");
      return [];
    }
    return appendImages(images);
  }
  function upload(list, action = {}) {
    if (running()) return;
    const images = Array.from(list).filter(file => file.type.startsWith("image/"));
    if (!images.length) return message("请选择图片文件。");
    if (action.replace) {
      if (editing) return message("正在保存画板，请稍后再替换图片。");
      delete action.replace.original;
      delete action.replace.lines;
      delete action.replace.mask;
      delete action.replace.outpaint;
      setFile(action.replace, images[0]);
      render();
    } else {
      const [first] = add(images);
      if (!first) return;
      if (action.range) insert(action.range, chip(first));
    }
    message();
  }

  $("addRef").onclick = () => choose();
  $("upload").onchange = e => {
    upload(e.target.files, uploadAction);
    e.target.value = "";
  };
  $("replace").onclick = () => { choose({ replace: active }); dismiss(); };
  $("cite").onclick = () => { insert(caret(), chip(active)); dismiss(); };
  async function edit(ref, extend) {
    if (editing || running()) return;
    dismiss();
    if (extend && files.length !== 1) return message("扩图只支持一张图片，请先移除其他参考图。");
    if (extend && (ref.mask || ref.lines?.length)) return message("请先清空涂鸦或遮罩并应用，再进行扩图。");
    if (!extend && ref.outpaint) return message("请先在扩图窗口解除扩图。");
    editing = true;
    try {
      const otherMask = files.some(item => item !== ref && item.mask);
      const result = extend ? await editOutpaint(ref) : await editImage(ref, otherMask);
      if (result && files.includes(ref) && (!extend || files.length === 1)) {
        Object.assign(ref, result);
        if (result.file) setFile(ref, result.file);
        render();
        message();
      }
    } catch (err) {
      message(err.message);
    } finally {
      editing = false;
    }
  }
  $("paint").onclick = () => edit(active, false);
  // 暂停扩图，待恢复 index.html 中的入口和画布后启用。
  // $("extend").onclick = () => edit(active, true);

  const editor = $("editor");
  editor.ondragover = e => {
    e.preventDefault();
    if (!running() && e.dataTransfer.types.includes("Files")) editor.classList.add("over");
  };
  editor.ondragleave = e => {
    if (!editor.contains(e.relatedTarget)) editor.classList.remove("over");
  };
  editor.ondrop = e => {
    e.preventDefault();
    editor.classList.remove("over");
    if (e.dataTransfer.files.length) upload(e.dataTransfer.files);
  };
  document.addEventListener("paste", e => {
    if (running() || document.querySelector("dialog[open]")) return;
    if (e.clipboardData.files.length) {
      e.preventDefault();
      upload(e.clipboardData.files);
    } else if (box.contains(e.target)) {
      e.preventDefault();
      dismiss();
      insert(caret(), e.clipboardData.getData("text/plain"));
    }
  });

  document.addEventListener("selectionchange", () => {
    if (document.activeElement === box) caret();
  });
  box.oncompositionend = box.oninput = e => {
    update();
    message();
    dismiss();
    if (e.isComposing) return;
    const range = caret();
    const node = range.startContainer;
    const offset = range.startOffset;
    if (!range.collapsed || node.nodeType !== Node.TEXT_NODE || !offset) return;
    if (/[@＠]/.test(node.data[offset - 1])) {
      range.setStart(node, offset - 1);
      openPicker(range, range.getBoundingClientRect());
    }
  };
  box.onclick = e => {
    const tag = e.target.closest(".mention");
    dismiss();
    if (tag) {
      const range = document.createRange();
      range.selectNode(tag);
      openPicker(range, tag.getBoundingClientRect());
    }
  };
  box.onbeforeinput = e => {
    if (e.inputType === "insertParagraph" || e.inputType === "insertLineBreak") {
      e.preventDefault();
      dismiss();
      insert(caret(), "\n");
    } else if (e.inputType === "deleteContentBackward") {
      // 光标紧贴引用时，一次退格删除整张图片标签，不留空的缩略图。
      const range = caret();
      const node = range.startContainer;
      if (!range.collapsed) return;
      const offset = range.startOffset;
      if (node.nodeType === Node.TEXT_NODE && node.data.slice(0, offset).replaceAll(spacer, "")) return;
      let prev = node === box ? box.childNodes[offset - 1] : node.previousSibling;
      while (prev?.nodeType === Node.TEXT_NODE && !prev.data.replaceAll(spacer, "")) prev = prev.previousSibling;
      if (prev?.dataset?.ref) {
        e.preventDefault();
        prev.remove();
        dismiss();
        update();
      }
    }
  };
  $("insert").onmousedown = e => e.preventDefault();
  $("insert").onclick = () => {
    if (!menu.hidden) return dismiss();
    const range = caret();
    box.focus({ preventScroll: true });
    openPicker(range, $("insert").getBoundingClientRect());
  };
  document.addEventListener("keydown", e => {
    if (e.isComposing) return;
    if (e.key === "Escape") dismiss();
    if (!trigger) return;
    if (["ArrowUp", "ArrowDown", "Enter"].includes(e.key)) {
      e.preventDefault();
      e.stopImmediatePropagation();
      if (e.key === "Enter") menu.children[focused].click();
      else highlight(focused + (e.key === "ArrowUp" ? -1 : 1));
    } else if (["ArrowLeft", "ArrowRight", "Tab"].includes(e.key)) dismiss();
  });
  document.addEventListener("pointerdown", e => {
    if (!e.target.closest("#picker, #refMenu, #insert, .thumb")) dismiss();
  });
  window.addEventListener("resize", dismiss);
  $("drop").onscroll = () => { if (active) dismiss(); };
  return {
    add, clear, dismiss, writePrompt,
    text: () => serialize(box).trim(),
    editing: () => editing,
    arrange: () => edit(files[0], true),
    snapshot: () => files.map(({ file, original, mask, lines, outpaint }) => ({ file, original, mask, lines, outpaint }))
  };
}
