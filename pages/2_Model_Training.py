from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Model Training | Dental AI", page_icon="🧠", layout="wide")

css_path = ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown('<div class="eyebrow">🧠 STEP 02 · MODEL & ONNX EXPORT</div>', unsafe_allow_html=True)
st.title("Model Training")
st.markdown(
    '<p class="page-lead">Архитектура YOLOv8s-p2 для поиска кариеса на обычных снимках зубов '
    'и её экспорт в формат ONNX Runtime.</p>',
    unsafe_allow_html=True,
)

a, b, c, d = st.columns(4)
a.metric("Architecture", "YOLOv8s-p2")
b.metric("Parameters", "10.6M (91 layer)")
c.metric("Input / Output", "640×640 / 1×5×34000")
d.metric("Export", "ONNX opset 18 (41.3 MB)")

st.markdown('<div class="section-heading">Пайплайн подготовки <span>основные этапы</span></div>', unsafe_allow_html=True)
cols = st.columns(4)
stages = [
    ("🗂️", "Dataset", "Внутриротовые фото зубов крупным планом"),
    ("🦷", "Annotation", "Разметка областей кариеса в формате YOLO"),
    ("🧠", "YOLOv8s-p2", "Дополнительный P2-слой и 34 000 якорей"),
    ("⚡", "ONNX Export", "Конвертация best_caries_model.pt → best.onnx"),
]
for col, (icon, title, desc) in zip(cols, stages):
    with col:
        st.markdown(
            f'<div class="step-card mint"><div class="big-emoji">{icon}</div><h3>{title}</h3><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-heading">Кривые обучения <span>встроенный график без Plotly</span></div>', unsafe_allow_html=True)
log_csv = st.file_uploader("Загрузи CSV-лог обучения Ultralytics (results.csv), если есть", type=["csv"])

if log_csv is not None:
    raw_df = pd.read_csv(log_csv)
    raw_df.columns = [col.strip() for col in raw_df.columns]
    epoch_col = "epoch" if "epoch" in raw_df.columns else None
    loss_cols = [col for col in raw_df.columns if "loss" in col.lower()]
    if loss_cols:
        chart_df = raw_df.set_index(epoch_col)[loss_cols] if epoch_col else raw_df[loss_cols]
        st.line_chart(chart_df, use_container_width=True)
        st.caption("Отображены реальные значения потерь из загруженного CSV-файла.")
    else:
        st.warning("В загруженном CSV не найдены колонки со словом 'loss'.")
        st.dataframe(raw_df.head(20), use_container_width=True)
else:
    epochs = list(range(1, 21))
    demo_df = pd.DataFrame(
        {
            "Epoch": epochs,
            "Train loss": [round(1.8 / (1 + i * 0.18) + 0.05, 4) for i in range(20)],
            "Validation loss": [round(1.95 / (1 + i * 0.15) + 0.09, 4) for i in range(20)],
        }
    ).set_index("Epoch")
    st.line_chart(demo_df, use_container_width=True)
    st.caption("График иллюстративный. Чтобы увидеть фактическое обучение, загрузи results.csv выше.")
