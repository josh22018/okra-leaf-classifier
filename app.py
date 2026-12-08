"""Streamlit app for okra leaf disease classification.

Run:  streamlit run app.py
"""

import base64
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

import chatbot
import history
import rag
import numpy as np
from gradcam import grad_cam
from model import CARE_INFO, CLASS_INFO, GUIDE_INFO, build_model, eval_transform, get_device

ARTIFACTS = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS / "okra_model.pt"
METRICS_PATH = ARTIFACTS / "metrics.json"
OOD_PATH = ARTIFACTS / "ood.json"
DATA_DIR = Path(__file__).parent.parent / "Okra Leaf Bangladesh" / "Root"
CONF_MIN = 0.6

st.set_page_config(page_title="Okra Leaf Classifier", page_icon="🌿", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
header[data-testid="stHeader"] {display: none;}
.block-container {max-width: 1100px; padding-top: 5.5rem; padding-bottom: 5rem;}
/* keep content solid while Streamlit reruns, so clicks do not flash */
[data-stale="true"] {opacity: 1 !important; transition: none !important;}

/* same frame and navbar position everywhere */
.stApp::after {content: ""; position: fixed; inset: 1rem; border: 3px solid rgba(255,255,255,.7);
    border-radius: 14px; pointer-events: none; z-index: 1001;}
.st-key-nav {position: fixed; top: 2.2rem; left: 3.2rem; right: 3.2rem; width: auto !important; z-index: 1000;
    background: rgba(244,241,222,.72); backdrop-filter: blur(10px); border-radius: 999px;
    padding: .45rem .6rem .45rem 1.4rem;}
.st-key-nav p, .st-key-nav button {color: #17301f;}
.st-key-nav .brand {font-family: Georgia, serif; font-size: 1.25rem; white-space: nowrap;}
.st-key-nav button {transition: transform .15s ease;}
.st-key-nav button:hover {transform: translateY(-2px);}
.st-key-nav [data-testid="stBaseButton-tertiary"]:hover p {color: #e2522b;}
.st-key-nav_cta button {background: #fff; border: 0; border-radius: 999px; font-weight: 700;}

.title {font-size: 2.6rem; font-weight: 800; line-height: 1.15;}
.subtitle {opacity: .75; margin-bottom: .6rem;}
.badge {display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .8rem;
        font-weight: 600; color: #fff;}
.diag {font-size: 1.7rem; font-weight: 700; margin: .2rem 0 .4rem;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}

[class*="st-key-card_"], [data-testid="stMetric"], [data-testid="stExpander"] details {
    background: rgba(23,42,29,.72); border-color: rgba(255,255,255,.18) !important;
    transition: transform .2s ease, box-shadow .2s ease;}
[class*="st-key-card_"]:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-4px); box-shadow: 0 12px 28px rgba(0,0,0,.35);}
[data-testid="stImage"] img {transition: transform .25s ease;}
[data-testid="stImage"] img:hover {transform: scale(1.02);}
.stButton button, .stDownloadButton button {transition: transform .15s ease, box-shadow .15s ease;}
.stButton button:hover {box-shadow: 0 6px 16px rgba(0,0,0,.3);}

.st-key-fab {position: fixed; right: 2.4rem; bottom: 2.4rem; width: auto !important; z-index: 1002;}
.st-key-fab button {width: 3.8rem; height: 3.8rem; border-radius: 50%; animation: pulse 2.4s infinite;}
.st-key-fab button span {font-size: 1.7rem;}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(226,82,43,.6);} 70% {box-shadow: 0 0 0 16px rgba(226,82,43,0);}
    100% {box-shadow: 0 0 0 0 rgba(226,82,43,0);}}

.headline {color: #fff; font-size: clamp(2.2rem, 4.6vw, 3.8rem); line-height: 1.12; font-weight: 800;
           max-width: 640px;}
.lede {padding-top: 1rem; color: #fff; opacity: .9; max-width: 480px; font-size: 1.05rem;}
.st-key-copy {position: fixed; left: 3.4rem; bottom: 3.6rem; width: min(700px, 85vw) !important;}
.st-key-hero_actions button {border-radius: 999px; padding: .7rem 1.6rem; font-weight: 700;}
.st-key-hero_how button {background: transparent; color: #fff; border: 1.5px solid rgba(255,255,255,.75);}

@media (max-width: 900px) {
    .st-key-nav {position: static; border-radius: 18px;}
    .block-container {padding-top: 2rem;}
    .st-key-copy {position: static;}
}
@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
</style>
""", unsafe_allow_html=True)

SEVERITY = {0: ("Healthy", "#2e7d32"), 1: ("Mild", "#f9a825"), 2: ("Moderate", "#ef6c00"), 3: ("Serious", "#c62828")}


@st.cache_resource
def load_model():
    device = get_device()
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = build_model(len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["class_names"], device


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


@st.cache_data
def load_ood():
    if not OOD_PATH.exists():
        return None
    o = json.loads(OOD_PATH.read_text())
    return np.array(o["centroids"]), o["threshold"]


@st.cache_data(show_spinner=False, max_entries=64)
def heatmap(image: Image.Image, class_index: int):
    model, _, device = load_model()
    return grad_cam(model, image, device, class_index)[0]


@st.cache_data(show_spinner=False, max_entries=64)
def predict(image: Image.Image):
    model, class_names, device = load_model()
    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = torch.flatten(model.avgpool(model.features(x)), 1)[0].cpu().numpy()
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    ood = load_ood()
    dist = None
    if ood is not None:
        dist = float(1 - (ood[0] @ (feat / np.linalg.norm(feat))).max())
    df = pd.DataFrame({
        "class": class_names,
        "label": [CLASS_INFO.get(c, (c, ""))[0] for c in class_names],
        "probability": probs,
    }).sort_values("probability", ascending=False).reset_index(drop=True)
    df.attrs["dist"] = dist
    df.attrs["not_okra"] = bool(ood is not None and dist > ood[1])
    return df


def verdict(result) -> str:
    if result.attrs.get("not_okra"):
        return "not_okra"
    return "unsure" if result.iloc[0]["probability"] < CONF_MIN else "ok"


def ask_about(scan):
    st.session_state.last_scan = scan
    st.session_state.page = "chat"


def show_prediction(image: Image.Image, caption: str = "", show_cam: bool = True, scope: str = "c",
                    save: bool = False, plot: str = ""):
    image = image.convert("RGB")  # plain PIL image, so Streamlit can cache on it
    result = predict(image)
    top = result.iloc[0]
    status = verdict(result)
    label, desc = CLASS_INFO.get(top["class"], (top["class"], ""))
    sev, tips = CARE_INFO.get(top["class"], (1, []))
    sev_name, sev_color = SEVERITY[sev]
    if status == "not_okra":
        sev_name, sev_color = "Not an okra leaf?", "#6d6d6d"
    elif status == "unsure":
        sev_name, sev_color = "Unsure", "#6d6d6d"

    cam_img = None
    if show_cam and status != "not_okra":
        cam_img = heatmap(image, load_model()[1].index(top["class"]))

    with st.container(border=True, key=f"card_result_{scope}_{caption}"):
        col_img, col_res = st.columns([1, 1.4], gap="large")
        with col_img:
            if cam_img is not None:
                view = st.segmented_control("View", ["Original", "Heatmap"], default="Original",
                                            key=f"view_{scope}_{caption}", label_visibility="collapsed")
                st.image(cam_img if view == "Heatmap" else image, caption=caption, width="stretch")
                if view == "Heatmap":
                    st.caption("Warmer areas influenced the prediction most.")
            else:
                st.image(image, caption=caption, width="stretch")
        with col_res:
            st.markdown(f'<span class="badge" style="background:{sev_color}">{sev_name}</span>',
                        unsafe_allow_html=True)
            if status == "not_okra":
                st.markdown('<div class="diag">No diagnosis</div>', unsafe_allow_html=True)
                st.warning("This does not look like an okra leaf, so the model's guess would not be reliable. "
                           "Retake the photo with a single okra leaf filling most of the frame.")
            else:
                title = label if status == "ok" else f"Possibly {label}"
                st.markdown(f'<div class="diag">{title}</div>', unsafe_allow_html=True)
                st.write(desc)
                st.progress(float(top["probability"]), text=f"Confidence {top['probability']:.1%}")
                if status == "unsure":
                    st.warning("Low confidence. Try a clearer, closer photo of a single leaf.")
                st.markdown("**What to do**")
                st.markdown("\n".join(f"- {t}" for t in tips))
            with st.expander("All probabilities"):
                st.bar_chart(result.set_index("label")["probability"], horizontal=True, height=220)

    if save:
        st.session_state.last_scan = {
            "diagnosis": "Not an okra leaf?" if status == "not_okra" else label,
            "confidence": float(top["probability"]), "status": status}
        st.button("Ask AI about this result", key=f"ask_{scope}_{caption}", on_click=ask_about,
                  args=(dict(st.session_state.last_scan),))
        history.add(image, plot, caption, top["class"], label, float(top["probability"]), status)
    return result


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

metrics = load_metrics()

HERO_PATH = Path(__file__).parent / "assets" / "hero.jpg"


def go(page: str):
    st.session_state.page = page


def navbar():
    current = st.session_state.get("page", "home")
    st.markdown(f"<style>.st-key-nav_{current} p {{font-weight: 800; border-bottom: 2px solid #e2522b;}}</style>",
                unsafe_allow_html=True)
    with st.container(key="nav", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        st.markdown('<span class="brand">🌿 Okra Leaf Doctor</span>', unsafe_allow_html=True, width="content")
        with st.container(horizontal=True, width="content"):
            for key, text in [("home", "Home"), ("how", "How it works"), ("history", "History"),
                              ("guide", "Okra guide"), ("chat", "Ask AI"), ("model", "About the model")]:
                st.button(text, key=f"nav_{key}", type="tertiary", on_click=go, args=(key,))
        st.button("Scan a leaf ↗", key="nav_cta", on_click=go, args=("scan",))


@st.cache_data
def hero_data_url() -> str:
    if not HERO_PATH.exists():
        return ""
    return f', url("data:image/jpeg;base64,{base64.b64encode(HERO_PATH.read_bytes()).decode()}")'


def backdrop(page: str):
    """Leaf background and entrance animation. The keyframe name changes per page so it replays."""
    shade = ("90deg, rgba(8,32,16,.82), rgba(8,32,16,.2)" if page == "home"
             else "180deg, rgba(10,24,15,.9), rgba(10,24,15,.95)")
    mask = "" if page == "home" else """
    .stApp::before {content: ""; position: fixed; top: 0; left: 0; right: 0; height: 7rem; z-index: 999;
        background: linear-gradient(#142319 75%, transparent); pointer-events: none;}
    .st-key-nav {background: #e9e6d2 !important;}"""
    st.markdown(f"""<style>{mask}
    .stApp {{background: linear-gradient({shade}){hero_data_url()} center / cover fixed;}}
    @keyframes rise-{page} {{from {{opacity: 0; transform: translateY(22px);}} to {{opacity: 1; transform: none;}}}}
    .title, .subtitle, .st-key-copy, [data-testid="stColumn"], [data-testid="stChatMessage"],
    [class*="st-key-card_result"] {{animation: rise-{page} .55s ease both;}}
    [data-testid="stColumn"]:nth-child(2) {{animation-delay: .08s;}}
    [data-testid="stColumn"]:nth-child(3) {{animation-delay: .16s;}}
    [data-testid="stColumn"]:nth-child(4) {{animation-delay: .24s;}}
    </style>""", unsafe_allow_html=True)


def home():
    with st.container(key="copy"):
        st.markdown('''<div class="headline" role="heading" aria-level="1">Healthier Okra Starts with Smart Diagnosis</div>
<p class="lede">Photograph a leaf and get a likely diagnosis with care steps.</p>''', unsafe_allow_html=True)
        with st.container(key="hero_actions", horizontal=True):
            st.button("Scan a leaf", type="primary", on_click=go, args=("scan",))
            st.button("How it works", key="hero_how", on_click=go, args=("how",))


def page_header(title: str, subtitle: str):
    st.markdown(f'<div class="title" role="heading" aria-level="1">{title}</div>'
                f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


def card(title: str, items):
    with st.container(border=True, height="stretch", key=f"card_{title.replace(' ', '_')}"):
        st.markdown(f"**{title}**")
        st.markdown(items if isinstance(items, str) else "\n".join(f"- {t}" for t in items))


page = st.session_state.setdefault("page", "home")
backdrop(page)
navbar()
if page != "chat":
    with st.container(key="fab"):
        st.button("", icon=":material/chat:", type="primary", help="Ask AI", on_click=go, args=("chat",))
if page == "home":
    home()
    st.stop()

if page == "how":
    page_header("How it works", "From photo to care steps in three steps.")
    for col, (title, text) in zip(st.columns(3), [
        ("1. Take a photo", "One okra leaf, in good light, filling most of the frame."),
        ("2. Get a diagnosis", "The model checks it against 6 leaf conditions and shows its confidence."),
        ("3. Act on it", "Follow the care steps. For serious cases, confirm with an agriculture expert."),
    ]):
        with col.container(border=True, height="stretch", key=f"card_how_{title[0]}"):
            st.subheader(title)
            st.write(text)
    st.button("Scan a leaf", key="how_scan", type="primary", on_click=go, args=("scan",))

if page == "scan":
    page_header("Scan a leaf", "Upload one or more photos, or use your camera.")
    left, right = st.columns([2, 1], gap="medium")
    with left.container(border=True, height="stretch", key="card_upload"):
        uploads = st.file_uploader("Okra leaf photos", type=["jpg", "jpeg", "png"],
                                   accept_multiple_files=True)
        camera = st.camera_input("Take a photo", label_visibility="collapsed") \
            if st.toggle("Use camera") else None
        plot = st.text_input("Plot / plant label (optional)", placeholder="e.g. Plot A, row 3",
                             help="Saved with each scan in History.")
        use_cam = st.toggle("Show heatmap of what the model looked at", value=True)
    with right:
        card("For a good result", ["One leaf per photo", "Daylight, no harsh shadows",
                                   "Leaf fills most of the frame", "Keep the photo sharp"])
    images = [(Image.open(f), f.name) for f in uploads or []]
    if camera:
        images.append((Image.open(camera), "camera"))
    summary = st.container()
    rows = []
    for img, name in images:
        res = show_prediction(img, name, use_cam, "c", save=True, plot=plot.strip())
        rows.append({"file": name,
                     "diagnosis": "Not an okra leaf?" if verdict(res) == "not_okra" else res.iloc[0]["label"],
                     "confidence": round(float(res.iloc[0]["probability"]), 4)})
    if len(rows) > 1:
        with summary:
            st.subheader("Batch summary")
            df = pd.DataFrame(rows)
            healthy = (df["diagnosis"] == CLASS_INFO["Fresh"][0]).sum()
            m1, m2, m3 = st.columns(3)
            m1.metric("Leaves", len(df), border=True)
            m2.metric("Healthy", f"{healthy} ({healthy / len(df):.0%})", border=True)
            m3.metric("Needs attention", int((~df["diagnosis"].isin(
                [CLASS_INFO["Fresh"][0], "Not an okra leaf?"])).sum()), border=True)
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("Download results (CSV)", df.to_csv(index=False), "okra_results.csv", "text/csv")

if page == "history":
    page_header("Scan history", "Every leaf you scan is saved on this computer.")
    hdf = history.load()
    if hdf.empty:
        st.info("No scans yet. Scan a leaf and it will appear here.")
        st.button("Scan a leaf", key="hist_scan", type="primary", on_click=go, args=("scan",))
    else:
        hdf = hdf.iloc[::-1].reset_index(drop=True)
        hdf["label"] = hdf["label"].astype(object).fillna("")
        f1, f2, f3 = st.columns([1.2, 1.2, 1])
        diag = f1.multiselect("Diagnosis", sorted(hdf["diagnosis"].unique()))
        plots = f2.multiselect("Plot / plant", sorted(x for x in hdf["label"].unique() if x))
        only_flag = f3.toggle("Needs attention only")
        view = hdf
        if diag:
            view = view[view["diagnosis"].isin(diag)]
        if plots:
            view = view[view["label"].isin(plots)]
        if only_flag:
            view = view[(view["class"] != "Fresh") & (view["status"] != "not_okra")]
        m1, m2, m3 = st.columns(3)
        valid = hdf[hdf["status"] != "not_okra"]
        m1.metric("Total scans", len(hdf), border=True)
        m2.metric("Healthy", f"{(valid['class'] == 'Fresh').mean():.0%}" if len(valid) else "n/a", border=True)
        m3.metric("Most common issue", (valid[valid["class"] != "Fresh"]["diagnosis"].mode().iat[0]
                                        if (valid["class"] != "Fresh").any() else "None"), border=True)
        if len(valid):
            st.bar_chart(valid["diagnosis"].value_counts(), height=200)
        st.caption(f"Showing {len(view)} of {len(hdf)} scans")
        for i in range(0, min(len(view), 60), 4):
            cols = st.columns(4)
            for col, (_, r) in zip(cols, view.iloc[i:i + 4].iterrows()):
                with col.container(border=True, height="stretch", key=f"card_h_{r['id']}"):
                    tp = history.thumb_path(r["id"])
                    if tp.exists():
                        st.image(str(tp), width="stretch")
                    name = "Not okra?" if r["status"] == "not_okra" else r["diagnosis"]
                    st.markdown(f"**{name}**  \n{r['confidence']:.0%} · {r['time']}"
                                + (f"  \n{r['label']}" if r["label"] else ""))
        d1, d2 = st.columns([1, 1])
        d1.download_button("Download history (CSV)", hdf.drop(columns=["id"]).to_csv(index=False),
                           "okra_history.csv", "text/csv")
        with d2.popover("Clear all history"):
            st.write(f"This permanently deletes all {len(hdf)} saved scans.")
            if st.button("Delete everything", type="primary"):
                history.delete(list(history.load()["id"]))
                st.rerun()

if page == "guide":
    page_header("Okra guide", "About the plant, and how its leaf problems start.")
    for col, doc, heading in zip(st.columns(2), ["about_okra.md", "how_diseases_are_caused.md"],
                                 ["About the okra plant", "How diseases are caused"]):
        with col.expander(heading):
            st.markdown((rag.KNOWLEDGE_DIR / doc).read_text().split("\n", 2)[2].replace("## ", "##### "))
    pick = st.pills("Disease", list(CLASS_INFO), format_func=lambda c: CLASS_INFO[c][0], default="Fresh",
                    label_visibility="collapsed") or "Fresh"
    lab, desc = CLASS_INFO[pick]
    sev, tips = CARE_INFO[pick]
    cause, symptoms, prevention = GUIDE_INFO[pick]
    sn, sc = SEVERITY[sev]
    st.markdown(f'<span class="badge" style="background:{sc}">{sn}</span>', unsafe_allow_html=True)
    st.subheader(lab)
    st.write(desc)
    g1, g2 = st.columns(2)
    with g1:
        card("Cause", cause)
    with g2:
        card("Symptoms", symptoms)
    g3, g4 = st.columns(2)
    with g3:
        card("Treatment", tips)
    with g4:
        card("Prevention", prevention)
    examples = sorted(p for p in DATA_DIR.rglob("*.jpg") if p.parent.name == pick)[:6] if DATA_DIR.exists() else []
    if examples:
        st.markdown("**Example photos from the dataset**")
        cols = st.columns(3)
        for i, p in enumerate(examples):
            cols[i % 3].image(str(p), width="stretch")

if page == "chat":
    page_header("Ask AI", "Answers draw on the app's okra documents and your latest scan.")
    messages = st.session_state.setdefault("messages", [])
    docs = st.session_state.setdefault("user_docs", {})
    scan = st.session_state.get("last_scan")

    with st.expander("Upload documents"):
        for f in st.file_uploader("PDF, TXT or MD, kept for this session",
                                  type=["pdf", "txt", "md"], accept_multiple_files=True) or []:
            if f.name not in docs:
                try:
                    docs[f.name] = rag.chunk(f.name, rag.read_document(f.name, f))
                except Exception as e:
                    st.error(f"Could not read {f.name}: {e}")
    chunks = rag.load_chunks() + [c for d in docs.values() for c in d]

    if not chatbot.setting("GROQ_API_KEY"):
        st.warning("Add your Groq API key to turn on chat: copy `.streamlit/secrets.toml.example` to "
                   "`.streamlit/secrets.toml`, paste the key there, then reload this page.")
        st.stop()
    st.caption("Your questions, the scan result and matching document text are sent to Groq. Photos are not."
               + (f" Latest scan: **{scan['diagnosis']}**." if scan else ""))

    for m in messages:
        st.chat_message(m["role"]).markdown(m["content"])
    suggestion = None
    if not messages:
        suggestion = st.pills("Try asking", ["What should I do about my last scan?" if scan
                                             else "How do I spot yellow vein mosaic virus?",
                                             "How can I control whiteflies?"])
    question = st.chat_input("Ask about okra diseases or care") or suggestion
    if question:
        st.chat_message("user").markdown(question)
        messages.append({"role": "user", "content": question})
        query = question + (f" {scan['diagnosis']}" if scan else "")
        passages = rag.search(query, chunks)
        with st.chat_message("assistant"):
            try:
                answer = st.write_stream(chatbot.stream_reply(chatbot.build_messages(messages, passages, scan)))
                messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                messages.pop()
                st.error(f"Groq request failed: {e}")
    if messages and st.button("Clear chat"):
        messages.clear()
        st.rerun()

if page == "model":
    page_header("About the model", "EfficientNet-B0 trained on the Okra Leaf Bangladesh dataset.")
    tab_metrics, tab_samples = st.tabs(["Model performance", "Try test samples"])
    use_cam = True

    with tab_samples:
        # saved paths are from the training machine; look them up under the current dataset folder
        samples = [(DATA_DIR / p.split("/Root/")[-1], y) for p, y in (metrics or {}).get("test_samples", [])]
        samples = [(p, y) for p, y in samples if p.exists()]
        if not samples:
            st.info("Held-out test images are not available on this machine.")
        else:
            class_names = metrics["class_names"]
            choice = st.selectbox("True class", class_names,
                                  format_func=lambda c: CLASS_INFO.get(c, (c,))[0])
            pool = [p for p, y in samples if class_names[y] == choice]
            idx = st.slider("Sample", 0, len(pool) - 1, 0) if len(pool) > 1 else 0
            st.caption("These images were never seen during training.")
            res = show_prediction(Image.open(pool[idx]), Path(pool[idx]).name, use_cam, "s")
            ok = res.iloc[0]["class"] == choice
            (st.success if ok else st.error)("Correct" if ok else "Incorrect: model disagreed with the true label")

    with tab_metrics:
        if not metrics:
            st.info("metrics.json not found.")
        else:
            names = metrics["class_names"]
            labels = [CLASS_INFO.get(c, (c,))[0] for c in names]

            c1, c2, c3 = st.columns(3)
            c1.metric("Test accuracy", f"{metrics['test_acc']:.1%}", border=True)
            c2.metric("Macro F1", f"{metrics['report']['macro avg']['f1-score']:.3f}", border=True)
            s = metrics["split_sizes"]
            c3.metric("Train / Val / Test", f"{s['train']} / {s['val']} / {s['test']}", border=True)

            hist = pd.DataFrame(metrics["history"]).set_index("epoch")
            left, right = st.columns(2)
            left.subheader("Accuracy")
            left.line_chart(hist[["train_acc", "val_acc"]])
            right.subheader("Loss")
            right.line_chart(hist[["train_loss", "val_loss"]])

            st.subheader("Per-class report (test set)")
            rep = pd.DataFrame({lab: metrics["report"][n] for n, lab in zip(names, labels)}).T
            rep["support"] = rep["support"].astype(int)
            st.dataframe(rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                                           "f1-score": "{:.3f}"}), width="stretch")

            st.subheader("Confusion matrix (rows = true, columns = predicted)")
            cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
            st.dataframe(cm.style.background_gradient(cmap="Greens"), width="stretch")

            st.subheader("Dataset class distribution")
            st.bar_chart(pd.Series({CLASS_INFO.get(c, (c,))[0]: n
                                    for c, n in metrics["class_counts"].items()}))
