import { restoreDrawing } from "./sketch.js?v=6";

const base = "/api/examples";

async function api(path = "", options = {}) {
  const response = await fetch(base + path, { cache: "no-store", ...options });
  if (response.status === 204) return;
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) throw new Error(result?.error || "无法访问示例库，请检查 Flask 服务。");
  return result;
}

export async function listExamples() {
  return (await api()).examples;
}

export function deleteExample(id) {
  return api("/" + id, { method: "DELETE" });
}

export async function imageFile(url, name) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("示例图片读取失败，请刷新后重试。");
  const blob = await response.blob();
  return new File([blob], name, { type: blob.type });
}

export async function saveExample(title, item) {
  const data = new FormData();
  data.set("title", title);
  for (const key of ["prompt", "width", "height", "preset", "ratio"]) data.set(key, item[key]);
  const edits = item.files.map(ref => {
    data.append("images", ref.original || ref.file);
    return { lines: ref.lines || [], masked: !!ref.mask };
  });
  data.set("edits", new Blob([JSON.stringify(edits)], { type: "application/json" }), "edits.json");
  if (item.url) data.set("cover", await imageFile(item.url, "作品.png"));
  return api("", { method: "POST", body: data });
}

// 第二条示例默认用原有渡轮素材。本页生成了第一条后，按实际输出尺寸映射预设笔迹。
function fitStrokes(lines, sx, sy) {
  return lines.map(line => ({
    ...line, width: line.width * Math.min(sx, sy),
    points: line.points.map(p => ({ x: p.x * sx, y: p.y * sy }))
  }));
}

export async function loadExample(item, river) {
  const recipe = await api("/" + item.id);
  const files = [];
  for (const ref of recipe.refs) {
    if (recipe.id === "ferry" && river) {
      ref.url = river.url;
      ref.lines = fitStrokes(ref.lines, river.width / recipe.width, river.height / recipe.height);
      recipe.width = river.width;
      recipe.height = river.height;
    }
    const original = await imageFile(ref.url, ref.name);
    files.push(await restoreDrawing(original, ref.lines, ref.masked));
  }
  return { ...recipe, files };
}
