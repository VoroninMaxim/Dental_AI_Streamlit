import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Dental Cavity Detection AI",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"

def load_css():
    css_path = ASSETS / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

load_css()

with st.sidebar:
    st.markdown("""
    <div class="side-brand">
      <div class="tooth-logo">🦷</div>
      <div><div class="brand-name">Dental AI</div><div class="brand-sub">Cavity detection lab</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    st.page_link("app.py", label="Главная", icon="🏠")
    st.page_link("pages/1_AI_Detection.py", label="AI Detection", icon="🔎")
    st.page_link("pages/2_Model_Training.py", label="Model Training", icon="🧠")
    st.page_link("pages/3_Results.py", label="Results & Metrics", icon="📊")
    st.markdown("---")
    st.markdown('<div class="side-note">✨ Маленькими шагами — к большим открытиям в dental AI.</div>', unsafe_allow_html=True)

st.markdown('<div class="eyebrow">🦷 YOUR FRIENDLY DENTAL AI LAB</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Dental Cavity<br><span>Detection AI</span></div>', unsafe_allow_html=True)
st.markdown('<p class="hero-copy">Интеллектуальное обнаружение кариеса на стоматологических снимках<br>с помощью RT-DETR — просто, наглядно и понятно.</p>', unsafe_allow_html=True)

c1, c2 = st.columns([1.12, 0.88], gap="large")
with c1:
    st.markdown("""
    <div class="hero-panel mint-panel">
      <div class="sticker">✨ AI powered</div>
      <div class="hero-panel-title">Учим AI видеть<br>здоровую улыбку!</div>
      <p>Загрузи рентгеновский снимок, изучи этапы обучения модели и сравни предсказания с разметкой.</p>
      <div class="hero-tags"><span>RT-DETR</span><span>PyTorch</span><span>Computer Vision</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_AI_Detection.py", label="Перейти к анализу снимка →", icon="🔎")
with c2:
    image_path = ASSETS / "dental_ai_illustration.png"
    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
    else:
        st.markdown('<div class="fallback-art">🦷 ✨ 🧠</div>', unsafe_allow_html=True)

st.markdown('<div class="section-heading">Путешествие проекта <span>от снимка до результата</span></div>', unsafe_allow_html=True)
steps = st.columns(4)
step_data = [
    ("01", "Подготовка", "Настраиваем Python, PyTorch и окружение.", "🛠️", "mint"),
    ("02", "Обучение", "Обучаем RT-DETR на dental dataset.", "🧠", "peach"),
    ("03", "Inference", "Проверяем модель на новых снимках.", "🔬", "lavender"),
    ("04", "Результаты", "Сравниваем Ground Truth и Prediction.", "📈", "pink"),
]
for col, (num, title, desc, emoji, color) in zip(steps, step_data):
    with col:
        st.markdown(f"""
        <div class="step-card {color}">
          <div class="step-top"><span>{num}</span><b>{emoji}</b></div>
          <h3>{title}</h3><p>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
  <b>Важно:</b> это исследовательский учебный интерфейс. Результаты модели не являются медицинским диагнозом
  и не должны использоваться вместо заключения стоматолога.
</div>
""", unsafe_allow_html=True)
