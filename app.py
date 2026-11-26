"""
app.py — Sepsis Erken Uyarı Paneli (Streamlit).  Run:  streamlit run app.py

Tab 1 (Hasta izleme): a test patient's data is streamed hour by hour; the risk score is computed
every hour, the alarm rule is applied, alarms and their explanations are stored in SQLite.
Tab 2 (Model performansı): patient-level metrics on the whole test cohort for the current
threshold and rule, the early-warning / false-alarm trade-off and the final test results.
Research prototype; not for clinical use.
"""
import json
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import SepsisSystem, DISPLAY_NAMES, alarm_series, alarm_starts, load_patients
import database as db
from performance import (batch_risks, patient_outcomes, summary, threshold_curve, subgroup_table,
                         patient_attributes, CATEGORIES, FINAL_TEST, MODEL_COMPARISON)

st.set_page_config(page_title="Sepsis Erken Uyarı Paneli", page_icon="🩺", layout="wide")

STATUS_LABELS = {"pending": "bekliyor", "appropriate": "yerinde", "unnecessary": "gereksiz"}


# ---------------------------------------------------------------- cached loaders
@st.cache_resource
def get_system():
    return SepsisSystem()

@st.cache_resource
def get_db():
    return db.connect()

@st.cache_data
def load_raw():
    return load_patients()

@st.cache_data
def patient_table():
    raw = load_raw()
    t = raw.groupby("patient_id").agg(hospital=("hosp_set", "first"), hours=("ICULOS", "size"),
                                      septic=("SepsisLabel", "max")).reset_index()
    return t.sort_values("patient_id").reset_index(drop=True)

@st.cache_data
def compute_patient(pid):
    system = get_system()
    raw = load_raw().query("patient_id == @pid").sort_values("ICULOS").reset_index(drop=True)
    X = system.preprocess(raw).values
    return raw, X, system.risk(X)

@st.cache_resource(show_spinner="Test kümesindeki tüm hastalar için risk hesaplanıyor (bir kez)…")
def cohort_risks():
    return batch_risks(get_system())

@st.cache_data(show_spinner=False)
def cohort_outcomes(threshold, k):
    ids, risks, labels = cohort_risks()
    return patient_outcomes(ids, risks, labels, threshold, k)

@st.cache_data(show_spinner="Eşik eğrisi hesaplanıyor…")
def cohort_curve(k):
    ids, risks, labels = cohort_risks()
    return threshold_curve(ids, risks, labels, k)

@st.cache_data(show_spinner="Alt grup analizi hesaplanıyor…")
def cohort_subgroups(threshold, k):
    ids, risks, labels = cohort_risks()
    return subgroup_table(ids, risks, labels, cohort_outcomes(threshold, k), patient_attributes(load_raw()))


system, con = get_system(), get_db()
MODEL_ID = system.config["source_model"]
db.add_model(con, MODEL_ID, "TCN (5 blok, 63 saat)", json.dumps(system.config), None)

# ---------------------------------------------------------------- sidebar: settings
with st.sidebar:
    st.header("Ayarlar")
    eval_mode = st.toggle("Değerlendirme modu", value=True,
                          help="Gerçek sepsis bilgisini gösterir. Klinik kullanımda bu bilgi bilinmez.")
    st.caption(f"Model: **{MODEL_ID}** (TCN, son 63 saat)")
    threshold_choice = st.radio("Alarm eşiği", ["Saatlerin %10'u (varsayılan)", "Saatlerin %5'i", "Elle"], index=0)
    if threshold_choice.startswith("Saatlerin %10"):
        threshold = system.config["threshold_10pct"]
    elif threshold_choice.startswith("Saatlerin %5"):
        threshold = system.config["threshold_5pct"]
    else:
        threshold = st.slider("Eşik", 0.005, 0.30, float(system.config["threshold_10pct"]), 0.005, format="%.3f")
    k = st.select_slider("Art arda saat (alarm kuralı)", [1, 2, 3], value=system.config["consecutive_hours"])

    patients = patient_table()
    if eval_mode:
        outcomes = cohort_outcomes(threshold, k).set_index("patient_id")
        counts = outcomes["category"].value_counts()
        options = ["Tüm hastalar"] + [f"{c} ({counts.get(c, 0)})" for c in CATEGORIES]
        group = st.selectbox("Örnek hasta grubu", options,
                             help="Hastalar, seçili eşik ve kuralla test kümesindeki sonuçlarına göre gruplanır.")
        if group != "Tüm hastalar":
            chosen_category = group.rsplit(" (", 1)[0]
            patients = patients[patients.patient_id.map(outcomes["category"]) == chosen_category]
    label = lambda r: f"{r.patient_id} · Hastane {r.hospital} · {r.hours} saat" + (" · sepsis" if eval_mode and r.septic else "")
    choices = {label(r): r.patient_id for r in patients.itertuples()}
    if not choices:
        st.info("Bu grupta hasta yok.")
        st.stop()
    labels_list = list(choices)
    if st.session_state.get("patient_label") not in labels_list:
        st.session_state.patient_label = labels_list[0]
    if st.button("🎲 Bu gruptan rastgele hasta", width="stretch"):
        st.session_state.patient_label = labels_list[np.random.randint(len(labels_list))]
    pid = choices[st.selectbox("Hasta", labels_list, key="patient_label")]
    speed = st.select_slider("Akış hızı (saat / sn)", [1, 2, 5, 10, 20], value=5)

raw, X, p = compute_patient(pid)
T = len(p)

if st.session_state.get("pid") != pid:                  # new patient: reset the stream
    st.session_state.update(pid=pid, t=0, playing=False, selected_alarm=None)
first = raw.iloc[0]
db.add_patient(con, pid, first.get("hosp_set"), float(first.get("Age", np.nan)),
              int(first["Gender"]) if "Gender" in raw and pd.notna(first["Gender"]) else None,
              int(raw["SepsisLabel"].max()))

with st.sidebar:
    c1, c2, c3 = st.columns(3)
    if c1.button("▶ Başla", width="stretch"):
        st.session_state.playing = True
    if c2.button("⏸ Dur", width="stretch"):
        st.session_state.playing = False
    if c3.button("⏭ Son", width="stretch"):
        st.session_state.update(t=T - 1, playing=False)
    st.session_state.t = st.slider("Saat", 0, T - 1, st.session_state.t)
    st.warning("Araştırma prototipidir; klinik kullanım için değildir.")

t = st.session_state.t

# ---------------------------------------------------------------- alarms up to hour t
alarm = alarm_series(p[:t + 1], threshold, k)
starts = alarm_starts(alarm)
for h in starts:                                   # store new alarms with their explanation
    pred_id = db.save_prediction(con, pid, MODEL_ID, h, p[h])
    if not db.has_alarm(con, pred_id):
        db.save_alarm(con, pred_id, threshold, k, system.explain(X, h))
db.save_prediction(con, pid, MODEL_ID, t, p[t])

labels_arr = raw["SepsisLabel"].values
label_start = int(np.argmax(labels_arr)) if labels_arr.max() > 0 else None
onset = label_start + 6 if label_start is not None else None

st.title("Sepsis Erken Uyarı Paneli")
monitor_tab, perf_tab = st.tabs(["🩺 Hasta izleme", "📊 Model performansı (test kümesi)"])

# ================================================================ tab 1: patient monitoring
with monitor_tab:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Güncel risk", f"{p[t]:.3f}", f"{p[t] - p[t - 1]:+.3f}" if t else None, delta_color="inverse")
    m2.metric("Yoğun bakımdaki saat", f"{t + 1} / {T}")
    m3.metric("Alarm durumu", "🔴 AÇIK" if alarm[t] else "🟢 Yok")
    m4.metric("Bu hastadaki alarm sayısı", len(starts))

    hours = np.arange(t + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours.tolist(), y=p[:t + 1].astype(float).tolist(), mode="lines+markers",
                             name="Risk skoru", line=dict(width=2.5), marker=dict(size=4)))
    fig.add_hline(y=threshold, line_dash="dash", line_color="orange", annotation_text="eşik", annotation_position="top left")
    if starts:
        fig.add_trace(go.Scatter(x=starts, y=p[starts].astype(float).tolist(), mode="markers", name="Alarm",
                                 marker=dict(color="red", size=12, symbol="diamond")))
    if eval_mode and onset is not None:
        fig.add_vrect(x0=label_start, x1=T - 1, fillcolor="red", opacity=0.08, line_width=0,
                      annotation_text="etiket = 1", annotation_position="top left")
        if onset <= T - 1:
            fig.add_vline(x=onset, line_dash="dot", line_color="gray",
                          annotation_text="klinik sepsis", annotation_position="bottom left")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(range=[0, T - 1], title="Saat"),
                      yaxis=dict(range=[0, float(max(threshold * 2, float(np.nanmax(p)) * 1.1))], autorange=False, title="Risk"),
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    vitals = [(c, a) for c, a in [("HR", "Nabız (atım/dk)"), ("MAP", "Ort. arter basıncı (mmHg)"),
                                  ("Resp", "Solunum (/dk)"), ("Temp", "Ateş (°C)")] if c in raw][:3]
    for col, (c, title) in zip(st.columns(len(vitals)), vitals):
        y = raw[c].astype(float).values
        shown = [None if np.isnan(v) else float(v) for v in y[:t + 1]]
        f = go.Figure(go.Scatter(x=hours.tolist(), y=shown, mode="lines+markers", marker=dict(size=4),
                                 connectgaps=False, line=dict(width=1.5)))
        valid = y[~np.isnan(y)]
        y_range = [float(valid.min()) * 0.95, float(valid.max()) * 1.05] if len(valid) else None
        f.update_layout(title=title, height=200, margin=dict(l=10, r=10, t=35, b=10), xaxis=dict(range=[0, T - 1]),
                        yaxis=dict(range=y_range, autorange=y_range is None))
        col.plotly_chart(f, width="stretch")

    left, right = st.columns([1.2, 1])
    history = [a for a in db.alarm_history(con, pid) if a["hour"] <= t]
    with right:
        st.subheader("Alarm geçmişi")
        if not history:
            st.info("Henüz alarm yok.")
        for a in history:
            with st.container(border=True):
                st.markdown(f"**Saat {a['hour']}** · risk {a['risk_score']:.3f} · durum: *{STATUS_LABELS[a['status']]}*")
                b1, b2, b3 = st.columns(3)
                if b1.button("Açıklama", key=f"a{a['alarm_id']}"):
                    st.session_state.selected_alarm = a["alarm_id"]
                if b2.button("✔ Yerinde", key=f"y{a['alarm_id']}"):
                    db.review_alarm(con, a["alarm_id"], "appropriate"); st.rerun()
                if b3.button("✖ Gereksiz", key=f"g{a['alarm_id']}"):
                    db.review_alarm(con, a["alarm_id"], "unnecessary"); st.rerun()

    with left:
        st.subheader("Alarm açıklaması (SHAP)")
        alarm_ids = [a["alarm_id"] for a in history]
        selected = st.session_state.selected_alarm if st.session_state.selected_alarm in alarm_ids else (alarm_ids[0] if alarm_ids else None)
        if selected is None:
            st.info("Alarm oluştuğunda riski artıran ve azaltan değişkenler burada gösterilir.")
        else:
            a = next(x for x in history if x["alarm_id"] == selected)
            d = pd.DataFrame(db.alarm_explanation(con, selected)).iloc[::-1]
            d["name"] = d["variable"].map(DISPLAY_NAMES).fillna(d["variable"])
            f = go.Figure(go.Bar(x=d["shap_value"].astype(float).tolist(), y=d["name"].tolist(), orientation="h",
                                 marker_color=["#C44E52" if v > 0 else "#4C72B0" for v in d["shap_value"]]))
            f.update_layout(title=f"Saat {a['hour']} alarmı · kırmızı: riski artıran, mavi: azaltan",
                            height=320, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Katkı (logit)")
            st.plotly_chart(f, width="stretch")
            if eval_mode and onset is not None:
                lead = onset - a["hour"]
                if lead > 12:
                    note = "hedef pencereden (4–12 saat) erken; sepsise özgü olmayan genel bir ağırlık uyarısı olabilir"
                elif lead >= 4:
                    note = "hedef pencerede (4–12 saat önce) ✅"
                elif lead >= 0:
                    note = "geç uyarı (4 saatten az önce)"
                else:
                    note = "klinik sepsisten sonra"
                st.caption(f"Değerlendirme: bu alarm klinik sepsisten **{abs(lead)} saat {'önce' if lead >= 0 else 'sonra'}** → {note}.")

    with st.expander("Geri bildirim özeti (tüm hastalar)"):
        fb = db.feedback_summary(con)
        if not fb:
            st.write("Henüz alarm yok.")
        else:
            reviewed = fb.get("appropriate", 0) + fb.get("unnecessary", 0)
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Toplam alarm", sum(fb.values()))
            f2.metric("Bekleyen", fb.get("pending", 0))
            f3.metric("Yerinde", fb.get("appropriate", 0))
            f4.metric("Gereksiz", fb.get("unnecessary", 0))
            if reviewed:
                st.caption(f"Klinisyene göre yerinde alarm oranı: %{100 * fb.get('appropriate', 0) / reviewed:.0f} "
                           f"({reviewed} değerlendirilmiş alarm)")

# ================================================================ tab 2: model performance
with perf_tab:
    cohort = cohort_outcomes(threshold, k)
    s = summary(cohort)
    st.caption(f"Kenar çubuğundaki ayarlarla (eşik {threshold:.4f}, art arda {k} saat) {s['n_patients']} test hastası "
               f"üzerinde hesaplanır. Sepsis hastası: {s['n_septic']}, değerlendirilebilir: {s['n_evaluable']} "
               "(ilk kayıttan itibaren sepsis olanlar hariç).")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Yakalanan sepsis", f"%{s['caught_pct']:.1f}")
    p2.metric("≥4 saat önce alarm", f"%{s['early4_pct']:.1f}")
    p3.metric("4–12 saat penceresinde", f"%{s['window_pct']:.1f}")
    p4.metric("Yanlış alarmlı sağlıklı hasta", f"%{s['false_alarm_pct']:.1f}")
    p5.metric("Alarm / 100 hasta-gün", f"{s['alarms_per_100_days']:.1f}")

    g1, g2 = st.columns([1, 1.2])
    with g1:
        counts = cohort["category"].value_counts().reindex(CATEGORIES, fill_value=0)
        colors = ["#55A868", "#DD8452", "#CCB974", "#C44E52", "#8C8C8C", "#E377C2", "#4C72B0"]
        f = go.Figure(go.Bar(x=counts.values.tolist(), y=counts.index.tolist(), orientation="h", marker_color=colors,
                             text=counts.values.tolist(), textposition="outside", cliponaxis=False))
        f.update_layout(title="Hastaların sonuca göre dağılımı", height=360, margin=dict(l=10, r=40, t=40, b=10),
                        yaxis=dict(autorange="reversed"),
                        xaxis=dict(title="Hasta sayısı", range=[0, float(counts.max()) * 1.15]))
        st.plotly_chart(f, width="stretch")
        st.caption("Bu grupları kenar çubuğundaki **Örnek hasta grubu** listesinden seçip tek tek inceleyebilirsin.")
    with g2:
        curve = cohort_curve(k)
        f = go.Figure()
        f.add_trace(go.Scatter(x=curve["false_alarm_pct"].tolist(), y=curve["early4_pct"].tolist(), mode="lines+markers",
                               name=f"{k} saat art arda", marker=dict(size=5),
                               customdata=curve[["threshold", "hour_alarm_pct"]].values.tolist(),
                               hovertemplate="eşik %{customdata[0]:.4f}<br>saatlerin %%{customdata[1]:.1f}'inde risk eşik üstü"
                                             "<br>yanlış alarm %%{x:.1f}<br>≥4 saat önce %%{y:.1f}<extra></extra>"))
        f.add_trace(go.Scatter(x=[s["false_alarm_pct"]], y=[s["early4_pct"]], mode="markers", name="Seçili ayar",
                               marker=dict(color="red", size=14, symbol="diamond")))
        f.add_shape(type="rect", x0=0, x1=20, y0=50, y1=100, fillcolor="green", opacity=0.12,
                    line=dict(color="green", width=1, dash="dot"), layer="below")
        f.add_annotation(x=10, y=97, text="başarı ölçütü", showarrow=False, font=dict(color="#55A868", size=12))
        f.update_layout(title="Erken uyarı ile yanlış alarm arasındaki denge", height=360,
                        margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Yanlış alarmlı sağlıklı hasta (%)",
                        yaxis=dict(title="Sepsisten ≥4 saat önce alarm (%)", range=[0, 100]),
                        xaxis=dict(rangemode="tozero"), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(f, width="stretch")
        st.caption("Yeşil kutu 2. ara rapordaki başarı ölçütüdür (≥%50 erken uyarı, ≤%20 yanlış alarm). "
                   "Eşiği düşürmek daha çok hastayı yakalar ama yanlış alarmı artırır.")

    st.subheader("Alt grup analizi")
    st.caption("Aynı model, eşik ve kural tüm gruplara uygulanır. AUROC ve AUPRC saat düzeyinde, alarm ölçütleri hasta "
               "düzeyindedir. Hata çubukları %95 Wilson güven aralığıdır; küçük gruplarda aralık geniştir ve farklar "
               "dikkatli yorumlanmalıdır. AUPRC, gruptaki pozitif saat oranından etkilenir.")
    sub = cohort_subgroups(threshold, k)
    groups = sub[sub["Grup"] != "Tümü"]
    names = groups["Alt grup"].tolist()
    f = go.Figure()
    for col, lo, hi, label, color in [("≥4 saat önce alarm (%)", "early4_lo", "early4_hi", "Sepsisten ≥4 saat önce alarm", "#55A868"),
                                      ("Yanlış alarm (%)", "false_alarm_lo", "false_alarm_hi", "Yanlış alarmlı sağlıklı hasta", "#C44E52")]:
        f.add_trace(go.Bar(name=label, x=names, y=groups[col].tolist(), marker_color=color,
                           error_y=dict(type="data", symmetric=False,
                                        array=(groups[hi] - groups[col]).tolist(),
                                        arrayminus=(groups[col] - groups[lo]).tolist())))
    overall = sub.iloc[0]
    f.add_hline(y=float(overall["≥4 saat önce alarm (%)"]), line_dash="dot", line_color="#55A868")
    f.add_hline(y=float(overall["Yanlış alarm (%)"]), line_dash="dot", line_color="#C44E52")
    f.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="%",
                    yaxis=dict(range=[0, 100]), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(f, width="stretch")
    st.caption("Noktalı çizgiler tüm test hastalarının değeridir.")
    view = sub.copy()
    with_ci = lambda v, lo, hi: "—" if pd.isna(v) else f"{v:.1f} [{lo:.0f}–{hi:.0f}]"
    view["≥4 saat önce alarm (%)"] = list(map(with_ci, sub["≥4 saat önce alarm (%)"], sub.early4_lo, sub.early4_hi))
    view["Yanlış alarm (%)"] = list(map(with_ci, sub["Yanlış alarm (%)"], sub.false_alarm_lo, sub.false_alarm_hi))
    for c, fmt in [("AUROC", "{:.3f}"), ("AUPRC", "{:.3f}"), ("Pozitif saat (%)", "{:.1f}"), ("Alarm / 100 hasta-gün", "{:.1f}")]:
        view[c] = view[c].map(lambda v: "—" if pd.isna(v) else fmt.format(v))
    st.dataframe(view.drop(columns=["Grup", "early4_lo", "early4_hi", "false_alarm_lo", "false_alarm_hi"]),
                 hide_index=True, width="stretch")

    st.subheader("Nihai test sonuçları")
    st.caption("Notebook 05_final_test: ana model, doğrulama kümesinden seçilen %10 eşik ve 3 saat art arda kuralı. "
               "%95 güven aralıkları 1000 bootstrap örneğinden. Test kümesi yalnızca bir kez kullanılmıştır.")
    t1, t2 = st.columns([1.1, 1])
    final_view = FINAL_TEST.copy()
    for col in final_view.columns[1:]:
        final_view[col] = [f"{v:.3f}" if i < 3 else f"{v:.1f}" for i, v in enumerate(final_view[col])]
    comparison_view = MODEL_COMPARISON.copy()
    for col in comparison_view.columns[1:3]:
        comparison_view[col] = comparison_view[col].map("{:.3f}".format)
    t1.dataframe(final_view, hide_index=True, width="stretch")
    t2.dataframe(comparison_view, hide_index=True, width="stretch")
    st.info("Sonuçlar modelin eğitildiği iki hastaneye aittir. Hastaneler arası testte, eğitimde görülmeyen bir hastanede "
            "AUPRC'nin %34–51 düştüğü gözlenmiştir; model yeni bir hastanede yerel veriyle yeniden değerlendirilmeden kullanılmamalıdır.")

# ---------------------------------------------------------------- streaming
if st.session_state.playing:
    if t < T - 1:
        time.sleep(1 / speed)
        st.session_state.t = t + 1
        st.rerun()
    else:
        st.session_state.playing = False