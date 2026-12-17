from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Results | Dental AI", page_icon="📊", layout="wide")

css_path = ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

MODEL_CANDIDATES = [
    ROOT / "models" / "best.onnx",
    ROOT / "best_caries_model.onnx",
]
model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)

st.markdown('<div class="eyebrow">📊 STEP 04 · VISUALIZE RESULTS</div>', unsafe_allow_html=True)
st.title("Results & Metrics")
st.markdown(
    '<p class="page-lead">Сравнение эталонной разметки с предсказаниями YOLOv8s-p2 (ONNX) '
    'и просмотр ключевых метрик без общей картинки-заглушки.</p>',
    unsafe_allow_html=True,
)

cards = st.columns(4)
card_specs = [
    ("🦷", "Модель", "YOLOv8s-p2", "mint"),
    ("📐", "Вход", "640 × 640", "peach"),
    ("🎯", "Выход", "1 × 5 × 34000", "lavender"),
    ("⚡", "Статус", model_path.name if model_path else "Не найдена", "pink"),
]
for col, (icon, label, value, color) in zip(cards, card_specs):
    with col:
        st.markdown(
            f'<div class="step-card {color}"><div class="step-top"><span>{label}</span><b>{icon}</b></div><h3>{value}</h3></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-heading">Метрики валидации <span>из results.csv Ultralytics</span></div>', unsafe_allow_html=True)
metrics_csv = st.file_uploader("Загрузи results.csv для отображения фактических метрик", type=["csv"])

map50 = "—"
map5095 = "—"
precision = "—"
recall = "—"
metric_df = None

if metrics_csv is not None:
    df = pd.read_csv(metrics_csv)
    df.columns = [c.strip() for c in df.columns]
    if not df.empty:
        last = df.iloc[-1]
        for col_name in df.columns:
            low = col_name.lower()
            if "map50-95" in low:
                map5095 = f"{float(last[col_name]):.3f}"
            elif "map50" in low:
                map50 = f"{float(last[col_name]):.3f}"
            elif "precision" in low:
                precision = f"{float(last[col_name]):.3f}"
            elif "recall" in low:
                recall = f"{float(last[col_name]):.3f}"
        wanted = [
            c for c in df.columns
            if any(k in c.lower() for k in ("map50", "precision", "recall"))
        ]
        if wanted:
            idx_col = "epoch" if "epoch" in df.columns else None
            metric_df = df.set_index(idx_col)[wanted] if idx_col else df[wanted]

m1, m2, m3, m4 = st.columns(4)
m1.metric("mAP50", map50)
m2.metric("mAP50-95", map5095)
m3.metric("Precision", precision)
m4.metric("Recall", recall)

if metric_df is not None:
    st.line_chart(metric_df, use_container_width=True)

st.markdown('<div class="section-heading">Сравнение <span>Ground Truth и Prediction</span></div>', unsafe_allow_html=True)
left, right = st.columns(2, gap="large")
with left:
    gt_file = st.file_uploader("Снимок с эталонной разметкой (Ground Truth)", type=["png", "jpg", "jpeg"], key="gt")
    if gt_file is not None:
        st.image(gt_file, caption="Ground Truth", use_container_width=True)
    else:
        st.markdown(
            '<div class="soft-card"><div class="card-kicker">GROUND TRUTH</div>'
            '<h3>Эталонная разметка</h3>'
            '<p>Загрузи размеченный снимок из валидационной выборки, чтобы сопоставить его с выходом модели.</p></div>',
            unsafe_allow_html=True,
        )
with right:
    pred_file = st.file_uploader("Снимок с предсказанием модели (Prediction)", type=["png", "jpg", "jpeg"], key="pred")
    if pred_file is not None:
        st.image(pred_file, caption="Prediction (YOLOv8s-p2)", use_container_width=True)
    else:
        st.markdown(
            '<div class="soft-card"><div class="card-kicker">PREDICTION</div>'
            '<h3>Выход YOLOv8s-p2</h3>'
            '<p>Загрузи результат из раздела AI Detection или валидации Ultralytics для сравнения рядом.</p></div>',
            unsafe_allow_html=True,
        )
