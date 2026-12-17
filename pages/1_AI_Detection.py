from pathlib import Path
import ast
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="AI Detection | Dental AI", page_icon="🔎", layout="wide")

css_path = ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

MODEL_CANDIDATES = [
    ROOT / "models" / "best.onnx",
    ROOT / "best_caries_model.onnx",
]
model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)


@st.cache_resource
def load_session(path_str: str):
    return ort.InferenceSession(path_str, providers=["CPUExecutionProvider"])


def parse_class_names(session: ort.InferenceSession) -> dict[int, str]:
    meta = session.get_modelmeta().custom_metadata_map or {}
    raw_names = meta.get("names", "")
    parsed: dict[int, str] = {}
    if raw_names:
        try:
            obj = ast.literal_eval(raw_names)
            if isinstance(obj, dict):
                parsed = {int(k): str(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                parsed = {i: str(v) for i, v in enumerate(obj)}
        except Exception:
            pass
    if not parsed:
        parsed = {0: "caries"}
    return {k: ("caries" if v.lower() == "item" else v) for k, v in parsed.items()}


def letterbox(image: Image.Image, target_w: int, target_h: int):
    orig_w, orig_h = image.size
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        ious = compute_iou(boxes[idx], boxes[order[1:]])
        order = order[1:][ious <= iou_thr]
    return keep


def run_onnx(image: Image.Image, session: ort.InferenceSession, conf_thr: float, iou_thr: float):
    inp = session.get_inputs()[0]
    shape = inp.shape
    target_h = int(shape[2]) if isinstance(shape[2], int) else 640
    target_w = int(shape[3]) if isinstance(shape[3], int) else 640

    canvas, scale, pad_x, pad_y = letterbox(image, target_w, target_h)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]

    raw = session.run(None, {inp.name: tensor})[0]
    preds = np.squeeze(raw, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T

    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    if cls_scores.size and (cls_scores.min() < 0.0 or cls_scores.max() > 1.0):
        cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))

    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]
    max_raw_conf = float(confs.max()) if confs.size else 0.0

    mask = confs >= conf_thr
    if not np.any(mask):
        return [], max_raw_conf

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = (cx - bw / 2.0 - pad_x) / scale
    y1 = (cy - bh / 2.0 - pad_y) / scale
    x2 = (cx + bw / 2.0 - pad_x) / scale
    y2 = (cy + bh / 2.0 - pad_y) / scale

    orig_w, orig_h = image.size
    xyxy = np.stack(
        [
            np.clip(x1, 0, orig_w),
            np.clip(y1, 0, orig_h),
            np.clip(x2, 0, orig_w),
            np.clip(y2, 0, orig_h),
        ],
        axis=1,
    )

    keep = nms(xyxy, confs, iou_thr)
    names = parse_class_names(session)
    detections = []
    for i in keep:
        cid = int(cls_ids[i])
        detections.append(
            {
                "label": names.get(cid, "caries"),
                "conf": float(confs[i]),
                "box": [float(v) for v in xyxy[i]],
            }
        )
    return detections, max_raw_conf


st.markdown('<div class="eyebrow">🔎 STEP 03 · RUNNING INFERENCE</div>', unsafe_allow_html=True)
st.title("AI Detection")
st.markdown(
    '<p class="page-lead">Загрузи цветной внутриротовой снимок зубов крупным планом и проверь области, найденные моделью YOLOv8s-p2 (ONNX).</p>',
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
conf_thr = c1.slider("Порог confidence", min_value=0.005, max_value=0.90, value=0.015, step=0.005, format="%.3f")
iou_thr = c2.slider("Порог IoU (NMS)", min_value=0.10, max_value=0.80, value=0.45, step=0.05)

uploaded = st.file_uploader("Загрузи цветное фото зубов (PNG, JPG, JPEG, BMP)", type=["png", "jpg", "jpeg", "bmp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="soft-card"><div class="card-kicker">INPUT IMAGE</div><h3>Исходный снимок</h3></div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

    with right:
        st.markdown('<div class="soft-card"><div class="card-kicker">MODEL OUTPUT</div><h3>Результат анализа</h3></div>', unsafe_allow_html=True)
        if model_path is None:
            st.error("Файл модели не найден. Положите best.onnx в папку models/.")
        else:
            try:
                session = load_session(str(model_path))
                detections, max_raw_conf = run_onnx(image, session, conf_thr, iou_thr)
                annotated = image.copy()
                draw = ImageDraw.Draw(annotated)
                for det in detections:
                    x1, y1, x2, y2 = det["box"]
                    draw.rectangle([x1, y1, x2, y2], outline=(239, 68, 68), width=4)
                    draw.text((x1 + 4, max(0.0, y1 - 16)), f"{det['label']} {det['conf']:.3f}", fill=(239, 68, 68))

                st.image(annotated, use_container_width=True)
                st.caption(f"Максимальный raw confidence по снимку: {max_raw_conf:.4f}")
                if detections:
                    st.success(f"Инференс завершён ({model_path.name}). Найдено областей: {len(detections)}")
                    rows = [
                        {
                            "Класс": d["label"],
                            "Confidence": round(d["conf"], 4),
                            "x1": round(d["box"][0], 1),
                            "y1": round(d["box"][1], 1),
                            "x2": round(d["box"][2], 1),
                            "y2": round(d["box"][3], 1),
                        }
                        for d in detections
                    ]
                    st.dataframe(rows, use_container_width=True, hide_index=True)
                else:
                    st.info("При текущем пороге области не найдены — попробуйте снизить confidence.")
            except Exception as e:
                st.error(f"Не удалось выполнить inference: {e}")
else:
    st.markdown(
        """
        <div class="upload-hint">
          <div class="upload-tooth">🦷</div>
          <h3>Твой снимок ждёт своего AI-помощника</h3>
          <p>Поддерживаются PNG, JPG, JPEG и BMP. Лучше всего работают внутриротовые фото зубного ряда при ровном освещении.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="disclaimer"><b>Медицинское предупреждение:</b> модель предназначена для исследований и обучения. Не используй её вывод как диагноз или основание для лечения.</div>',
    unsafe_allow_html=True,
)
