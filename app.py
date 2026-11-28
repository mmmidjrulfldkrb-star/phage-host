import types


"""قراءة FASTA، استخراج الخصائص، وبيانات اصطناعية موسومة (ليست بيانات علمية حقيقية)."""
import itertools, math, random
from collections import Counter
import pandas as pd

K3 = ["".join(p) for p in itertools.product("ACGT", repeat=3)]
MIN_LEN = 1000
FEATURES = ["cos_3mer", "gc_diff", "l1_3mer"]  # كلها measured: محسوبة من التسلسل فعليًا

def parse_fasta(text: str) -> dict:
    seqs, name = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            name = line[1:].split()[0]; seqs[name] = []
        elif name is None:
            raise ValueError("FASTA غير صالح: لا يوجد سطر عنوان (>)")
        else:
            seqs[name].append(line.upper())
    out = {n: "".join(s) for n, s in seqs.items()}
    if not out:
        raise ValueError("لا توجد تسلسلات")
    for n, s in out.items():
        bad = set(s) - set("ACGTN")
        if bad:
            raise ValueError(f"أحرف غير صالحة في {n}: {sorted(bad)}")
    return out

def profile(seq):
    c = Counter(seq[i:i+3] for i in range(len(seq) - 2))
    t = sum(c[k] for k in K3) or 1
    return [c[k] / t for k in K3]

def gc(seq):
    return (seq.count("G") + seq.count("C")) / max(len(seq), 1)

def pair_features(phage_seq, host_seq):
    a, b = profile(phage_seq), profile(host_seq)
    dot = sum(x * y for x, y in zip(a, b))
    cos = dot / (math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b)) or 1)
    return [cos, abs(gc(phage_seq) - gc(host_seq)), sum(abs(x - y) for x, y in zip(a, b))]

def _sample(bias, n, rng):
    return "".join(rng.choices(K3, weights=bias, k=n // 3))

def make_synthetic(seed=0, n_fam=5, hosts_per_fam=3, phages_per_host=6, length=3000):
    """تسلسلات مولّدة بانحياز ثلاثيات خاص بكل عائلة. اصطناعية بالكامل."""
    rng = random.Random(seed)
    fam_bias = {f"F{i}": [rng.random() ** 2 + .02 for _ in K3] for i in range(n_fam)}
    hosts, phages, rows = {}, {}, []
    for f, b in fam_bias.items():
        for h in range(hosts_per_fam):
            hb = [x * (0.8 + 0.4 * rng.random()) for x in b]
            hosts[f"SYN_{f}_H{h}"] = (f, _sample(hb, length, rng), hb)
    for hid, (fam, _, hb) in hosts.items():
        for p in range(phages_per_host):
            own = [rng.random() + .02 for _ in K3]
            mix = [0.6 * x + 0.4 * y for x, y in zip(hb, own)]
            pid = f"SYN_P_{hid}_{p}"
            phages[pid] = _sample(mix, length, rng)
            rows.append((pid, hid, 1))
    for pid, hid, _ in list(rows):
        other = rng.choice([h for h in hosts if hosts[h][0] != hosts[hid][0]])
        rows.append((pid, other, 0))
    recs = [dict(phage=p, host=h, family=hosts[h][0], label=y,
                 **dict(zip(FEATURES, pair_features(phages[p], hosts[h][1])))) for p, h, y in rows]
    return pd.DataFrame(recs), phages, {h: v[1] for h, v in hosts.items()}

"""إطار تنظيم الأدلة على مراحل العدوى. لا يستنتج وظيفة من وجود جين؛ الأدلة تُدخل مع مصدرها."""
STAGES = ["Recognition & Attachment", "Genome Entry", "Host Defense Context",
          "Replication", "Productive Infection Evidence"]
STATUSES = ["لا توجد بيانات متاحة", "معلومات غير كافية", "أدلة داعمة متوفرة",
            "أدلة متعارضة", "أدلة تجريبية منشورة"]
SOURCE_TYPES = ["—", "مؤشر جيني/حاسوبي", "ورقة منشورة (تجريبي)", "قاعدة بيانات"]

def default_evidence():
    return {s: dict(status=STATUSES[0], source_type="—", source="") for s in STAGES}

def validate(ev):
    errs = []
    for s, e in ev.items():
        if e["status"] in STATUSES[2:] and not e["source"].strip():
            errs.append(f"{s}: يجب ذكر المصدر")
        if e["status"] == STATUSES[4] and e["source_type"] != SOURCE_TYPES[2]:
            errs.append(f"{s}: «أدلة تجريبية» تتطلب نوع المصدر «ورقة منشورة (تجريبي)»")
    return errs

def summary(ev):
    return dict(missing=[s for s, e in ev.items() if e["status"] in STATUSES[:2]],
                conflicting=[s for s, e in ev.items() if e["status"] == STATUSES[3]],
                has_experimental_final=ev[STAGES[-1]]["status"] == STATUSES[4])

import json, sqlite3, datetime
def _c(path="analyses.db"):
    c = sqlite3.connect(path)
    c.execute("create table if not exists analyses(id integer primary key, ts text, phage text, host text, mode text, model text, result text)")
    return c
def save(phage, host, mode, model, result, path="analyses.db"):
    with _c(path) as c:
        c.execute("insert into analyses(ts,phage,host,mode,model,result) values(?,?,?,?,?,?)",
                  (datetime.datetime.now().isoformat(timespec="seconds"), phage, host, mode, model, json.dumps(result, ensure_ascii=False)))
def history(path="analyses.db"):
    with _c(path) as c:
        return c.execute("select ts,phage,host,mode,model,result from analyses order by id desc").fetchall()

db = types.SimpleNamespace(save=save, history=history)


"""نموذج أساسي قابل للتفسير + بدائل + تقييم يمنع تسرب العائلات + معايرة."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

MODELS = {  # إضافة نموذج جديد = سطر واحد هنا
    "Logistic Regression (baseline)": lambda: LogisticRegression(max_iter=2000),
    "Random Forest": lambda: RandomForestClassifier(200, random_state=0),
}

def split_by_family(df, seed=0):
    """التقسيم حسب العائلة: لا تظهر عائلة في التدريب والاختبار معًا."""
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(df, groups=df["family"]))
    return df.iloc[tr], df.iloc[te]

def train_eval(df, name, seed=0):
    tr, te = split_by_family(df, seed)
    m = CalibratedClassifierCV(MODELS[name](), method="sigmoid", cv=3)
    m.fit(tr[FEATURES], tr["label"])
    p = m.predict_proba(te[FEATURES])[:, 1]
    y = te["label"].values
    fp, mp = calibration_curve(y, p, n_bins=5)
    pred = (p >= .5).astype(int)
    metrics = dict(AUROC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                   F1=f1_score(y, pred), Brier=brier_score_loss(y, p),
                   Accuracy=float((pred == y).mean()), n_train=len(tr), n_test=len(te),
                   test_families=sorted(te["family"].unique()),
                   confusion=confusion_matrix(y, pred).tolist(), calib=(mp.tolist(), fp.tolist()))
    err = te.assign(prob=p, pred=pred)[lambda d: d.pred != d.label]
    return m, metrics, err

def predict(model, phage_seq, host_seq):
    """يمتنع عن التنبؤ عند نقص البيانات بدل إعطاء رقم غير موثوق."""
    if len(phage_seq) < MIN_LEN or len(host_seq) < MIN_LEN:
        return dict(status="insufficient", reason=f"التسلسل أقصر من {MIN_LEN} قاعدة: البيانات غير كافية لإصدار تنبؤ موثوق")
    if (phage_seq.count("N") + host_seq.count("N")) / (len(phage_seq) + len(host_seq)) > .05:
        return dict(status="insufficient", reason="نسبة كبيرة من القواعد غير المحددة (N)")
    x = np.array([pair_features(phage_seq, host_seq)])
    return dict(status="ok", prob=float(model.predict_proba(x)[0, 1]), features=dict(zip(FEATURES, map(float, x[0]))))

import pandas as pd, plotly.graph_objects as go, streamlit as st

st.set_page_config(page_title="توافق العاثيات والبكتيريا", layout="wide")
st.markdown("""<style>
html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox {direction: rtl; text-align: right;}
h1, h2, h3 {color:#0B2A5B;} .stTabs [data-baseweb="tab"] {color:#0B2A5B;}
.demo {background:#FFF4E5;border:1px solid #F0B35A;padding:10px;border-radius:8px;color:#7A4A00;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def synth(): return make_synthetic()
@st.cache_resource
def trained(name):
    df, _, _ = synth(); return train_eval(df, name)

df, phages, hosts = synth()
st.title("نظام توقّع التوافق بين العاثيات والبكتيريا")
st.markdown('<div class="demo">⚠️ <b>وضع تجريبي:</b> جميع البيانات المدمجة <b>اصطناعية</b> مولّدة برمجيًا، '
            'والنتائج لا تمثل أي معرفة بيولوجية حقيقية. النموذج لم يُدرَّب على بيانات منشورة بعد.</div>', unsafe_allow_html=True)

tabs = st.tabs(["الرئيسية", "الإدخال", "النتائج", "مراحل العدوى", "مقارنة النماذج", "المراجع والمنهجية"])
s = st.session_state
s.setdefault("evidence", default_evidence())

with tabs[0]:
    c = st.columns(3)
    c[0].metric("مصادر البيانات الخارجية", "غير متصلة")
    c[1].metric("وضع البيانات", "اصطناعي (تجريبي)")
    c[2].metric("النموذج الافتراضي", "Logistic Regression")
    st.write("منصة بحثية أولية: تنبؤ + تنظيم أدلة مراحل العدوى + عدم اليقين. "
             "التنبؤ الحاسوبي ليس إثباتًا بيولوجيًا، والفرضية البحثية قيد الاختبار ولم تُثبت جدواها.")
    st.subheader("التحليلات السابقة")
    h = db.history()
    st.dataframe(pd.DataFrame(h, columns=["الوقت", "العاثية", "العائل", "المصدر", "النموذج", "النتيجة"]) if h else pd.DataFrame())

with tabs[1]:
    src = st.radio("مصدر الإدخال", ["عينة تجريبية اصطناعية", "ملف FASTA (عاثية + بكتيريا)"], horizontal=True)
    model_name = st.selectbox("النموذج (Model)", list(MODELS))
    ph_seq = host_seq = None; ph_id = host_id = ""
    if src.startswith("عينة"):
        ph_id = st.selectbox("العاثية (Phage)", list(phages)); host_id = st.selectbox("البكتيريا (Host)", list(hosts))
        ph_seq, host_seq, mode = phages[ph_id], hosts[host_id], "synthetic"
    else:
        up = st.file_uploader("ملف FASTA بتسلسلين: الأول عاثية والثاني بكتيريا", type=["fa", "fasta", "fna", "txt"])
        mode = "user_fasta"
        if up:
            try:
                seqs = parse_fasta(up.getvalue().decode()); ids = list(seqs)
                if len(ids) != 2: st.error("يجب أن يحتوي الملف على تسلسلين بالضبط")
                else: ph_id, host_id = ids; ph_seq, host_seq = seqs[ph_id], seqs[host_id]; st.success(f"قُرئ: {ph_id} ({len(ph_seq)}) / {host_id} ({len(host_seq)})")
            except Exception as e: st.error(str(e))
    st.caption(f"الحد الأدنى للتسلسل {MIN_LEN} قاعدة. الجينوم الكامل الحقيقي يحتاج نموذجًا مُدرَّبًا على بيانات حقيقية؛ النموذج الحالي اصطناعي.")
    if st.button("بدء التحليل", disabled=ph_seq is None):
        with st.spinner("التحقق وحساب الخصائص وتشغيل النموذج..."):
            model, _, _ = trained(model_name)
            res = predict(model, ph_seq, host_seq)
        s.result = dict(res=res, phage=ph_id, host=host_id, mode=mode, model=model_name)
        db.save(ph_id, host_id, mode, model_name, res); st.success("اكتمل التحليل، انتقل إلى تبويب النتائج.")

with tabs[2]:
    r = s.get("result")
    if not r: st.info("لم يُجرَ تحليل بعد.")
    else:
        res = r["res"]
        if r["mode"] == "synthetic": st.markdown('<div class="demo">نتيجة على بيانات اصطناعية: ليست نتيجة علمية.</div>', unsafe_allow_html=True)
        if res["status"] == "insufficient": st.warning("البيانات غير كافية لإصدار تنبؤ موثوق: " + res["reason"])
        else:
            _, m, _ = trained(r["model"])
            st.metric("الاحتمال المعاير (على بيانات اصطناعية)", f"{res['prob']:.2f}")
            st.caption(f"المعايرة سيغمويد على مجموعة تدريب اصطناعية؛ Brier على الاختبار = {m['Brier']:.3f}. لا تُفسَّر كاحتمال عدوى حقيقي.")
            if r["mode"] == "user_fasta": st.warning("تسلسلك خارج توزيع بيانات التدريب الاصطناعية؛ الدرجة غير موثوقة.")
            st.write("الخصائص المقيسة (measured):"); st.json(res["features"])
            st.write("**ناقص/غير متاح:** أدلة تجريبية، مستقبلات، أنظمة دفاع، تصنيف حيوي (لم تُدخل).")

with tabs[3]:
    st.info("هذه المراحل إطار لتنظيم الأدلة، وليست إثباتًا لحدوث كل مرحلة. وجود جين لا يعني وظيفة مثبتة. "
            "الأدلة هنا تُدخل يدويًا مع مصدرها؛ التطبيق لا يستنتجها.")
    for st_name in STAGES:
        e = s.evidence[st_name]; a, b, c = st.columns([2, 2, 3])
        e["status"] = a.selectbox(st_name, STATUSES, STATUSES.index(e["status"]), key="s" + st_name)
        e["source_type"] = b.selectbox("نوع المصدر", SOURCE_TYPES, SOURCE_TYPES.index(e["source_type"]), key="t" + st_name)
        e["source"] = c.text_input("المصدر (DOI/PMID/رابط)", e["source"], key="r" + st_name)
    for er in validate(s.evidence): st.error(er)
    sm = summary(s.evidence)
    st.write("مراحل ناقصة:", sm["missing"] or "—"); st.write("مراحل متعارضة:", sm["conflicting"] or "—")
    if not sm["has_experimental_final"]: st.warning("لا يوجد دليل تجريبي منشور على عدوى منتجة؛ أي تنبؤ هنا حاسوبي فقط.")

with tabs[4]:
    rows = []
    for n in MODELS:
        _, m, _ = trained(n); rows.append(dict(النموذج=n, AUROC=m["AUROC"], AUPRC=m["AUPRC"], F1=m["F1"], Brier=m["Brier"], Accuracy=m["Accuracy"]))
    st.dataframe(pd.DataFrame(rows).round(3))
    _, m, err = trained(list(MODELS)[0])
    st.caption(f"تقسيم حسب العائلة (لا تسرب): تدريب {m['n_train']} / اختبار {m['n_test']}، عائلات الاختبار {m['test_families']}. بيانات اصطناعية.")
    x, y = m["calib"]
    fig = go.Figure([go.Scatter(x=x, y=y, mode="lines+markers", name="النموذج"), go.Scatter(x=[0, 1], y=[0, 1], name="مثالي", line=dict(dash="dash"))])
    fig.update_layout(title="منحنى المعايرة", xaxis_title="الاحتمال المتوقع", yaxis_title="النسبة الفعلية", height=320)
    st.plotly_chart(fig, use_container_width=True)
    st.write("مصفوفة الالتباس:", m["confusion"]); st.write("أخطاء الاختبار:"); st.dataframe(err)
    st.warning("الأدوات الخارجية (iPHoP, CHERRY, PBIP) لم تُشغَّل، ولذلك لا تُعرض لها أي نتائج.")

with tabs[5]:
    st.markdown("""**البيانات:** مولّدة برمجيًا (`core/data.py::make_synthetic`) بانحياز ثلاثيات قواعد خاص بكل عائلة، مع بذرة ثابتة.  
**الخصائص:** تشابه ثلاثيات القواعد (cosine وL1) وفرق GC، وكلها محسوبة من التسلسل.  
**النماذج:** Logistic Regression (أساسي) وRandom Forest، مع معايرة sigmoid.  
**الحدود:** لا بيانات حقيقية بعد، ولا مراجعة أدبيات مكتملة، والفجوة البحثية غير مثبتة. للتحقق التجريبي مؤسسة مؤهلة فقط.  
**المطلوب لاحقًا:** مجموعة أزواج مؤكدة تجريبيًا من NCBI/ENA/Europe PMC مع توثيق (قاعدة، رابط، معرف، تاريخ، ترخيص).""")
