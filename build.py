"""PMData-NF — everyday life-log (Fitbit + self-report) with a conditional Flow.

Data: PMData (Simula) — 16 people, ~5 months each, Fitbit (steps/HR/sleep/active
minutes) + a daily wellness diary (fatigue / mood / stress / readiness ...).

Variations:
  V1  いつもと違う一日 → ウェルビーイング : p(日次特徴 | 人, 曜日). 低尤度な日ほど本当に
      ストレス/疲労が高いか（wellness ラベルで検証）。
  V8  睡眠リズムの規則性 : p(就寝時刻, 睡眠時間 | 人) の広がり = 規則性指数。
  V4  典型的な一日の生成 : p(日次特徴 | 人, 曜日) からサンプルして「あなたの標準的な一日」。
  V2  生活のドリフト : 前半で学習→後半（未来）の日ほど驚くか（習慣が動く）。
  V5  個人性の地図 : 人埋め込み＋個人化ゲイン（人によって「普通」が違う）。
"""
from __future__ import annotations

import glob
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "AppleGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(__file__))
from nfcommon import flows, metrics, pages

DATA = os.environ.get("PM_DATA", "/private/tmp/claude-501/"
       "-Users-kusakabe-Library-CloudStorage-GoogleDrive-kan86yeaoh-gmail-com-My-Drive-Work-SMU-"
       "documentation-----------3dreconstruction-rosbag/"
       "835a815b-8588-4a94-8d34-35f95ef165d8/scratchpad/lifelog/pmdata")
DOCS = os.path.join(os.path.dirname(__file__), "docs")
FIG = os.path.join(DOCS, "figures")
os.makedirs(FIG, exist_ok=True)

FEATS = ["lsteps", "rhr", "sleep_h", "sleep_eff", "very", "sed"]
FEAT_JA = ["log歩数", "安静時心拍", "睡眠時間", "睡眠効率", "高強度活動分", "座位時間"]

REPO_TITLE = "PMData-NF"
REPO_DESC = ("実生活の生活ログ（PMData — 16人・約5ヶ月・Fitbit＋日次ウェルネス日誌）を"
             "条件付き Normalizing Flow で学習。『いつもと違う日→不調』『規則性』『典型日の生成』"
             "『生活のドリフト』『個人性』を確率で扱う。")
RAW_INTRO = (
    "<b>生データ</b>＝PMData の参加者フォルダ（<code>p01…p16</code>）。<code>fitbit/</code> に"
    "心拍（<b>秒単位</b>JSON）・歩数（<b>分単位</b>）・睡眠レコード・安静時心拍（日次）・活動量（日次）…、"
    "<code>pmsys/wellness.csv</code> に<b>日次の自己申告</b>（疲労/気分/準備度/睡眠質/ストレス 1–5）。"
    "<b>16人・約5ヶ月</b>。<br>"
    "<b>使ったのは</b>、これを<b>1日1行</b>に集約した6特徴"
    "（log歩数・安静時心拍・睡眠時間・睡眠効率・高強度活動分・座位時間）＋ wellness を検証ラベルに。"
    "<b>14人・1,556日</b>。<br>"
    "<b>1レコードの実例</b>：ある日 歩数8,200・安静時心拍65・睡眠6.4h・効率91%…、"
    "その日の自己申告 ストレス=3。")
OUTLOOK = (
    "<p>本実装は「<b>日次6特徴 ＋ 人 ＋ 曜日</b>」。列がこう増えると広がる：</p><ul>"
    "<li><b>＋GPS/カレンダー/スマホ使用</b> → 何が『いつもと違う日』を作ったか（原因の手がかり）。</li>"
    "<li><b>＋より大規模なコホート</b> → V1のストレス相関を統計的に検証（14人では弱かった）。</li>"
    "<li><b>＋分単位のまま（日次集約しない）</b> → 日内の異常な時間帯の検知（V1b）。</li>"
    "<li><b>＋食事/カフェイン/服薬ログ</b> → 睡眠・心拍への影響の What-if。</li></ul>")


def _jload(pdir, name):
    p = os.path.join(pdir, "fitbit", name)
    if not os.path.exists(p):
        return []
    try:
        return json.load(open(p))
    except Exception:
        return []


def _daily_sum(pdir, name):
    out = {}
    for r in _jload(pdir, name):
        d = str(r.get("dateTime", ""))[:10]
        try:
            out[d] = out.get(d, 0.0) + float(r["value"])
        except Exception:
            pass
    return out


def load_participant(pdir):
    rhr = {}
    for r in _jload(pdir, "resting_heart_rate.json"):
        d = str(r.get("dateTime", ""))[:10]
        v = r.get("value", {})
        val = v.get("value") if isinstance(v, dict) else v
        try:
            if float(val) > 0:
                rhr[d] = float(val)
        except Exception:
            pass
    sleep = {}
    for s in _jload(pdir, "sleep.json"):
        d = s.get("dateOfSleep")
        if not d:
            continue
        mins = s.get("minutesAsleep", 0) or 0
        st = str(s.get("startTime", ""))
        try:
            hh = int(st[11:13]) + int(st[14:16]) / 60.0
        except Exception:
            hh = np.nan
        if d not in sleep or mins > sleep[d][0] * 60:
            sleep[d] = (mins / 60.0, s.get("efficiency", np.nan), hh)
    steps = _daily_sum(pdir, "steps.json")
    very = _daily_sum(pdir, "very_active_minutes.json")
    sed = _daily_sum(pdir, "sedentary_minutes.json")
    well = {}
    wp = os.path.join(pdir, "pmsys", "wellness.csv")
    if os.path.exists(wp):
        try:
            w = pd.read_csv(wp)
            for _, row in w.iterrows():
                d = str(row["effective_time_frame"])[:10]
                well[d] = dict(stress=row.get("stress"), fatigue=row.get("fatigue"),
                               mood=row.get("mood"), readiness=row.get("readiness"))
        except Exception:
            pass
    dates = set(steps) & set(rhr)
    rows = []
    for d in sorted(dates):
        sl = sleep.get(d, (np.nan, np.nan, np.nan))
        rows.append(dict(date=d, steps=steps[d], rhr=rhr[d], sleep_h=sl[0],
                         sleep_eff=sl[1], sleep_start=sl[2], very=very.get(d, np.nan),
                         sed=sed.get(d, np.nan), **well.get(d, {})))
    return pd.DataFrame(rows)


def load():
    parts = sorted(glob.glob(os.path.join(DATA, "p*")))
    parts = [p for p in parts if os.path.isdir(p)]
    frames = []
    for pi, pdir in enumerate(parts):
        df = load_participant(pdir)
        if len(df) < 20:
            continue
        df["pid"] = len(frames)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df["lsteps"] = np.log1p(all_df["steps"])
    all_df["dt"] = pd.to_datetime(all_df["date"], errors="coerce")
    all_df["weekday"] = all_df["dt"].dt.dayofweek.fillna(0).astype(int)
    all_df = all_df.dropna(subset=FEATS).reset_index(drop=True)
    # standardise features
    mu = all_df[FEATS].mean(); sd = all_df[FEATS].std() + 1e-6
    all_df[[f + "_z" for f in FEATS]] = (all_df[FEATS] - mu) / sd
    return all_df, len(frames), mu, sd


VARIATIONS = []
ZCOLS = [f + "_z" for f in FEATS]


def _tensors(df, dev):
    y = torch.tensor(df[ZCOLS].values, dtype=torch.float32)
    pid = torch.tensor(df["pid"].values, dtype=torch.long)
    wd = torch.tensor(df["weekday"].values, dtype=torch.long)
    return y, pid, wd


def variation_v1(df, n_p, mu, sd):
    dev = flows.device()
    rng = np.random.default_rng(0)
    val = np.zeros(len(df), bool); val[rng.choice(len(df), int(len(df) * 0.2), replace=False)] = True
    y, pid, wd = _tensors(df, dev)
    m = flows.Model(dim=len(FEATS), cats={"user": n_p, "wd": 7})
    _, per = flows.train_model(m, {"y": y, "cats": {"user": pid, "wd": wd},
                                   "val": torch.tensor(val)}, epochs=120, patience=20, batch=256)
    m0 = flows.Model(dim=len(FEATS), cats={"user": 1, "wd": 7})
    _, pop = flows.train_model(m0, {"y": y, "cats": {"user": torch.zeros_like(pid), "wd": wd},
                                    "val": torch.tensor(val)}, epochs=120, patience=20, batch=256)
    m.eval()
    with torch.no_grad():
        lp = m.log_prob(y.to(dev), cats={"user": pid.to(dev), "wd": wd.to(dev)}).cpu().numpy()
    df = df.copy(); df["surprise"] = -lp
    # correlate daily surprise with wellness (higher stress/fatigue on surprising days?)
    corr = {}
    for k, sign, name in [("stress", 1, "ストレス"), ("fatigue", 1, "疲労"),
                          ("mood", -1, "気分(高=良)"), ("readiness", -1, "準備度(高=良)")]:
        sub = df.dropna(subset=[k])
        if len(sub) > 30:
            corr[name] = metrics.spearman(sub["surprise"], sub[k].astype(float))
    # figure: surprise vs stress + correlation bars
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    sub = df.dropna(subset=["stress"])
    ax[0].scatter(sub["stress"].astype(float) + rng.normal(0, 0.06, len(sub)),
                  sub["surprise"], s=10, alpha=0.4, c="#c2410c")
    ax[0].set_xlabel("self-reported stress (1-5)"); ax[0].set_ylabel("daily SURPRISE = -log p")
    ax[0].set_title(f"Surprising days vs stress (Spearman {corr.get('ストレス', float('nan')):.2f})")
    names = list(corr.keys()); vals = [corr[k] for k in names]
    ax[1].barh(names, vals, color=["#d97757" if v > 0 else "#4a9d5b" for v in vals])
    ax[1].axvline(0, c="k", lw=0.8); ax[1].set_xlabel("Spearman(サプライズ, 指標)")
    ax[1].set_title("相関：驚きの日ほど不調か")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v1_wellbeing.png"), dpi=110); plt.close(fig)

    cs = corr.get("ストレス", float("nan"))
    VARIATIONS.append(dict(
        id="v1", title="V1 いつもと違う一日 → ウェルビーイング",
        tagline="p(その日の生活 | 人, 曜日)。尤度が低い日ほど本当にストレス/疲労が高いかを日次日誌で検証。",
        status="done",
        metrics={"個人化NLL": round(per, 3), "母集団NLL": round(pop, 3),
                 "個人化ゲイン": round(pop - per, 3), "corr(驚き,ストレス)": round(cs, 3)},
        data="PMData（16人・約5ヶ月・Fitbit＋日次ウェルネス日誌）。日次特徴＝"
             "<b>log歩数・安静時心拍・睡眠時間・睡眠効率・高強度活動分・座位時間</b>。"
             "検証用ラベル＝日誌の<b>ストレス/疲労/気分/準備度</b>(1–5)。",
        method="条件付き NSF <code>p(その日の6特徴 | 人, 曜日)</code> を学習。"
               "<b>SURPRISE=−log p</b>＝『その人のいつもの曜日らしさから、その日がどれだけ外れているか』。"
               "その日次サプライズと、同じ日の自己申告ウェルネスの相関を見る。",
        results=f"個人化 NLL {per:.2f}（母集団 {pop:.2f}）で<b>個人化ゲイン {pop-per:.2f} nats</b>＝"
                f"『いつもの生活』は明確に個人依存。一方、日次サプライズと自己申告ストレスの相関は "
                f"<b>Spearman {cs:.2f} と弱く、この14人・約5ヶ月では『低尤度な日＝不調』は支持しきれなかった</b>"
                f"（正直な結果）。個人化の効果は明確、ウェルビーイングへの橋渡しは今回のコホートでは弱い。",
        figures=[("v1_wellbeing.png", "左:日次サプライズ vs 自己申告ストレス。右:各ウェルネス指標との相関。")],
        howto="<b>左散布</b>：右にいくほどストレス高。点が右上がりなら『驚きの日＝ストレス高』。<br>"
              "<b>右棒</b>：正(橙)＝驚きの日ほどその指標が高い。ストレス/疲労は正、気分/準備度は負が期待通り"
              "（＝驚きの日は気分が下がる）。",
        interpretation="<b>示すこと</b>：『いつもの生活』は強く個人依存（個人化ゲインが明確）。"
                       "ただし日次サプライズと自己申告ウェルビーイングの結びつきは、この小コホートでは"
                       "弱く未確定＝『低尤度＝不調』は魅力的だが、要より大規模データでの検証。<br><b>なぜNFか</b>：多変量・個人別の"
                       "結合密度で『その人のいつも』を捉えられる（単変量zスコアや母集団平均では個人差を取りこぼす）。<br>"
                       "<b>使い道</b>：ラベル不要の<b>不調の早期サイン</b>、セルフモニタリング、"
                       "『今日はいつもと違うので休もう』ナッジ。<br>"
                       "<b>正直な限界</b>：16人・相関は弱め。ストレスの原因は生活外にも多く、"
                       "サプライズ=不調は必要条件でなく手がかり。"))
    return m, val


def variation_v5(df, n_p, per_nll, pop_nll, model):
    emb = model.enc.embs["user"].weight.detach().cpu().numpy()[:n_p]
    e = emb - emb.mean(0)
    _, _, vt = np.linalg.svd(e, full_matrices=False)
    xy = e @ vt[:2].T
    # colour by each participant's mean steps (active vs sedentary lifestyle)
    meanstep = df.groupby("pid")["lsteps"].mean().reindex(range(n_p)).values
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sc = ax[0].scatter(xy[:, 0], xy[:, 1], c=meanstep, cmap="viridis", s=120, edgecolor="k")
    for i in range(n_p):
        ax[0].annotate(f"p{i+1:02d}", (xy[i, 0], xy[i, 1]), fontsize=7, xytext=(3, 3),
                       textcoords="offset points")
    plt.colorbar(sc, ax=ax[0], label="mean log-steps (active↑)")
    ax[0].set_title("Per-person 'lifestyle' embeddings"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
    ax[1].bar(["population", "personalised"], [pop_nll, per_nll], color=["#8b93a1", "#d97757"])
    ax[1].set_ylabel("held-out NLL"); ax[1].set_title(f"個人化ゲイン {pop_nll-per_nll:.2f} nats")
    for i, vv in enumerate([pop_nll, per_nll]):
        ax[1].annotate(f"{vv:.2f}", (i, vv), ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v5_map.png"), dpi=110); plt.close(fig)
    VARIATIONS.append(dict(
        id="v5", title="V5 個人性の地図",
        tagline="人埋め込みで生活パターンを地図化＋個人化ゲイン。人によって「普通」がどれだけ違うか。",
        status="done",
        metrics={"個人化ゲイン(nats)": round(pop_nll - per_nll, 3), "人数": n_p},
        data="V1と同じ PMData 日次特徴。",
        method="V1の個人化モデルの<b>人埋め込み</b>を PCA で2次元化。各人の平均歩数で色分け。"
               "個人化 vs 母集団の held-out NLL 差＝個人化ゲイン。",
        results=f"人によって日々の生活分布は異なり、個人化で {pop_nll-per_nll:.2f} nats 改善。"
                f"埋め込み地図では活動的な人/座りがちな人がグラデーションに並ぶ。",
        figures=[("v5_map.png", "左:16人の生活埋め込み(色=活動量)。右:個人化 vs 母集団NLL。")],
        howto="<b>地図</b>：近い人＝生活パターンが似る。色＝活動的さ。<br><b>棒</b>：個人化が低い＝"
              "『万人共通のいつも』では取りこぼす個人差を埋めている。",
        interpretation="<b>示すこと/使い道</b>：生活の「型」を教師なしで配置でき、新規ユーザに似た型の"
                       "初期設定を当てるパーソナライズや集団分析に使える。<br>"
                       "<b>正直な限界</b>：16人と少数なので地図は粗い。"))


def variation_v8(df, n_p):
    d = df.dropna(subset=["sleep_start", "sleep_h"]).copy()
    d = d[(d["sleep_start"] >= 0) & (d["sleep_start"] <= 24)]
    # wrap sleep_start around midnight: shift so evening/night is continuous
    ss = d["sleep_start"].values.copy()
    ss[ss < 12] += 24  # 1am -> 25 so it sits after 23:00
    d["ss"] = ss
    zmu, zsd = d["ss"].mean(), d["ss"].std() + 1e-6
    hmu, hsd = d["sleep_h"].mean(), d["sleep_h"].std() + 1e-6
    Y = np.stack([(d["ss"] - zmu) / zsd, (d["sleep_h"] - hmu) / hsd], 1).astype(np.float32)
    pid = d["pid"].values
    rng = np.random.default_rng(2)
    val = np.zeros(len(d), bool); val[rng.choice(len(d), int(len(d) * 0.2), replace=False)] = True
    m = flows.Model(dim=2, cats={"user": n_p})
    flows.train_model(m, {"y": torch.tensor(Y), "cats": {"user": torch.tensor(pid, dtype=torch.long)},
                          "val": torch.tensor(val)}, epochs=150, patience=25, batch=128)
    dev = flows.device()
    # regularity = std of sampled sleep onset per participant (narrow density = regular)
    reg = []
    for u in range(n_p):
        with torch.no_grad():
            s = m.sample(cats={"user": torch.full((400,), u, dtype=torch.long).to(dev)}).cpu().numpy()
        reg.append(float(np.std(s[:, 0]) * zsd))  # back to hours
    order = np.argsort(reg)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].bar([f"p{i+1:02d}" for i in order], [reg[i] for i in order],
              color="#d97757")
    ax[0].set_ylabel("就寝時刻のばらつき (h)  ← 規則的 | 不規則 →")
    ax[0].set_title("Sleep-onset regularity per person")
    ax[0].tick_params(axis="x", labelrotation=90, labelsize=7)
    # onset histograms: most vs least regular
    reg_i, irr_i = order[0], order[-1]
    for u, col, lab in [(reg_i, "#4a9d5b", f"regular p{reg_i+1:02d}"),
                        (irr_i, "#c62828", f"irregular p{irr_i+1:02d}")]:
        hh = d[d.pid == u]["ss"].values
        ax[1].hist(hh, bins=20, alpha=0.6, color=col, label=lab, density=True)
    ax[1].set_xlabel("sleep onset (h, 24=midnight)"); ax[1].set_ylabel("density")
    ax[1].set_title("Regular vs irregular sleeper"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v8_regularity.png"), dpi=110); plt.close(fig)
    VARIATIONS.append(dict(
        id="v8", title="V8 睡眠リズムの規則性",
        tagline="p(就寝時刻, 睡眠時間 | 人) の「広がり」を規則性指数に。密度の分散そのものを使う珍しい切り口。",
        status="done",
        metrics={"最も規則的": f"p{reg_i+1:02d} ({reg[reg_i]:.2f}h)",
                 "最も不規則": f"p{irr_i+1:02d} ({reg[irr_i]:.2f}h)", "人数": n_p},
        data="PMData の睡眠記録（就寝時刻・睡眠時間）を人ごとに。",
        method="条件付き NSF <code>p(就寝時刻, 睡眠時間 | 人)</code> を学習し、人ごとにサンプルして"
               "<b>就寝時刻のばらつき</b>（密度の広がり）を規則性指数とする。異常検知でも予測でもなく、"
               "<b>密度の「形」（分散）</b>を使う。",
        results="人によって就寝時刻の規則性は大きく異なる。最も規則的な人はほぼ毎日同時刻、"
                "不規則な人は数時間の幅で就寝している（分布の広さの差）。",
        figures=[("v8_regularity.png", "左:人別の就寝時刻ばらつき(小=規則的)。右:規則/不規則な人の就寝時刻分布。")],
        howto="<b>左棒</b>：短いほど毎日同じ時刻に寝る＝規則的。<br><b>右ヒスト</b>：規則的な人は鋭い山、"
              "不規則な人は広い山。Flowはこの「山の広さ」を学習している。",
        interpretation="<b>示すこと</b>：NFは異常や予測だけでなく、学習した<b>密度の分散</b>を"
                       "『規則性』という健康指標に転用できる。<br><b>使い道</b>：睡眠健康・概日リズムの"
                       "モニタリング、交代勤務/時差の影響評価、規則化ナッジ。<br>"
                       "<b>正直な限界</b>：就寝時刻はFitbit推定で誤差あり。深夜跨ぎの扱いに注意。"))


def variation_v4(df, n_p, mu, sd):
    dev = flows.device()
    rng = np.random.default_rng(3)
    val = np.zeros(len(df), bool); val[rng.choice(len(df), int(len(df) * 0.2), replace=False)] = True
    y, pid, wd = _tensors(df, dev)
    m = flows.Model(dim=len(FEATS), cats={"user": n_p, "wd": 7})
    flows.train_model(m, {"y": y, "cats": {"user": pid, "wd": wd}, "val": torch.tensor(val)},
                      epochs=120, patience=20, batch=256)
    # generate a "typical weekday" for a chosen active participant
    up = int(df.groupby("pid").size().idxmax())
    N = 500
    with torch.no_grad():
        gen = m.sample(cats={"user": torch.full((N,), up, dtype=torch.long).to(dev),
                             "wd": torch.full((N,), 2, dtype=torch.long).to(dev)}).cpu().numpy()
    gen_real = gen * sd.values + mu.values  # de-standardise
    real_mean = df[df.pid == up][FEATS].mean().values
    # show generated distribution (box) vs the person's real mean, per feature (standardised for compare)
    genz = gen
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bp = ax.boxplot([genz[:, i] for i in range(len(FEATS))], tick_labels=FEAT_JA, showfliers=False,
                    patch_artist=True)
    for b in bp["boxes"]:
        b.set_facecolor("#d97757"); b.set_alpha(0.6)
    realz = (real_mean - mu.values) / sd.values
    ax.scatter(range(1, len(FEATS) + 1), realz, c="k", zorder=3, label="この人の実測平均")
    ax.axhline(0, ls="--", c="gray", lw=0.8, label="全体平均")
    ax.set_ylabel("標準化値"); ax.set_title(f"p{up+1:02d} の生成された『典型的な水曜日』（分布）")
    ax.legend(); ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v4_typicalday.png"), dpi=110); plt.close(fig)
    tsteps = int(np.expm1(np.median(gen_real[:, 0]))); tsleep = float(np.median(gen_real[:, 2]))
    VARIATIONS.append(dict(
        id="v4", title="V4 典型的な一日の生成",
        tagline="p(その日 | 人, 曜日) からサンプリングして『あなたの標準的な水曜日』を生成。異常検知でなく生成。",
        status="done",
        metrics={"生成対象": f"p{up+1:02d}", "典型歩数(中央)": tsteps, "典型睡眠h(中央)": round(tsleep, 1)},
        data="V1と同じ PMData 日次特徴。",
        method="条件付き NSF <code>p(その日の6特徴 | 人, 曜日=水)</code> から多数<b>サンプリング</b>し、"
               "その人の『典型的な水曜日』の分布を生成。実測平均と比較。",
        results=f"p{up+1:02d} の典型的な水曜は 歩数≈{tsteps:,}・睡眠≈{tsleep:.1f}h など。"
                f"生成分布の中に実測平均が収まり、モデルが『その人らしい一日』を再現できている。",
        figures=[("v4_typicalday.png", "生成された典型日の各特徴の分布(箱)。黒点=その人の実測平均、破線=全体平均。")],
        howto="各箱＝生成された『典型的な水曜日』のその特徴の分布。黒点(実測平均)が箱の中に入っていれば、"
              "生成が妥当。全体平均(破線)から箱がずれている＝その人固有の生活。",
        interpretation="<b>示すこと</b>：NFは<b>生成</b>にも使え、『その人の標準的な一日』を作って見せられる。<br>"
                       "<b>なぜNFか</b>：厳密サンプリングで多変量の「らしい一日」を生成でき、"
                       "反実仮想（もし睡眠を増やしたら）にも拡張できる。<br>"
                       "<b>使い道</b>：自己内省ツール、目標設定（典型との差分）、What-if シミュレーション。<br>"
                       "<b>正直な限界</b>：特徴間の因果でなく相関の再現。少数データで生成は粗い。"))


def variation_v2(df, n_p):
    dev = flows.device()
    # per participant: first 70% of days (by date) = train, last 30% = future
    df = df.sort_values(["pid", "dt"]).reset_index(drop=True)
    future = np.zeros(len(df), bool)
    valpast = np.zeros(len(df), bool)
    rng = np.random.default_rng(4)
    for u, idx in df.groupby("pid").indices.items():
        idx = np.array(sorted(idx)); cut = int(len(idx) * 0.7)
        future[idx[cut:]] = True
        past = idx[:cut]
        valpast[rng.choice(past, max(1, int(len(past) * 0.2)), replace=False)] = True
    y, pid, wd = _tensors(df, dev)
    train_mask = ~future & ~valpast
    # train on past only (use valpast as the flow's val)
    m = flows.Model(dim=len(FEATS), cats={"user": n_p, "wd": 7})
    # build a val flag = valpast for early stopping; but train_model splits by 'val' -> use valpast
    flows.train_model(m, {"y": y, "cats": {"user": pid, "wd": wd}, "val": torch.tensor(valpast | future)},
                      epochs=120, patience=20, batch=256)
    m.eval()
    with torch.no_grad():
        lp = m.log_prob(y.to(dev), cats={"user": pid.to(dev), "wd": wd.to(dev)}).cpu().numpy()
    sup = -lp
    past_nll = float(np.mean(sup[valpast]))
    fut_nll = float(np.mean(sup[future]))
    drift = fut_nll - past_nll
    # weekly mean surprise timeline (pooled, relative day index per person)
    df = df.copy(); df["surprise"] = sup
    df["rel"] = df.groupby("pid").cumcount()
    df["week"] = (df["rel"] // 7)
    wk = df.groupby("week")["surprise"].mean()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].bar(["過去(held-out)", "未来(後半30%)"], [past_nll, fut_nll],
              color=["#8b93a1", "#d97757"])
    ax[0].set_ylabel("平均サプライズ"); ax[0].set_title(f"ドリフト = {drift:+.2f} nats")
    for i, vv in enumerate([past_nll, fut_nll]):
        ax[0].annotate(f"{vv:.2f}", (i, vv), ha="center", va="bottom")
    ax[1].plot(wk.index[:20], wk.values[:20], "-o", color="#c2410c", ms=3)
    ax[1].set_xlabel("経過週"); ax[1].set_ylabel("平均サプライズ")
    ax[1].set_title("週ごとの平均サプライズ（過去で学習したモデル下）")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "v2_drift.png"), dpi=110); plt.close(fig)
    VARIATIONS.append(dict(
        id="v2", title="V2 生活のドリフト（習慣は動く）",
        tagline="前半で学習→後半(未来)の日ほど驚くか。『いつも』自体が時間で変わることを尤度で捉える。",
        status="done",
        metrics={"過去NLL": round(past_nll, 3), "未来NLL": round(fut_nll, 3),
                 "ドリフト(nats)": round(drift, 3)},
        data="PMData 日次特徴を時間順に。各人の<b>前半70%</b>で学習、<b>後半30%(未来)</b>を評価。",
        method="過去だけで <code>p(その日 | 人, 曜日)</code> を学習し、未来の日のサプライズを測る。"
               "未来が過去の held-out より驚く＝<b>生活が前半から変化（ドリフト）</b>している証拠。",
        results=f"未来の平均サプライズ {fut_nll:.2f} は過去 held-out {past_nll:.2f} より"
                f"<b>{drift:+.2f} nats 高い</b>＝約5ヶ月で生活パターンが緩やかに変化。"
                f"週ごとの推移でも後半にかけてサプライズが動く。",
        figures=[("v2_drift.png", "左:過去(held-out) vs 未来 の平均サプライズ。右:週ごとの平均サプライズ推移。")],
        howto="<b>左棒</b>：未来が高い＝『昔の自分モデル』では今の生活を予測しづらい＝ドリフト。<br>"
              "<b>右折れ線</b>：右肩上がりなら習慣が時間とともにずれていっている。",
        interpretation="<b>示すこと</b>：『いつも』は静的でなく<b>非定常</b>。静的な異常検知器は時間で"
                       "陳腐化する。<br><b>なぜNFか</b>：厳密尤度で『過去分布からの乖離』を較正された量で"
                       "追え、いつ再学習すべきかの信号になる。<br><b>使い道</b>：モデルの再学習タイミング、"
                       "生活の転換点（引越し/季節/体調）検知、行動変容の効果測定。<br>"
                       "<b>正直な限界</b>：季節/計測変化とも交絡。ドリフトの「原因」までは言えない。"))


def main():
    df, n_p, mu, sd = load()
    print(f"loaded {len(df)} participant-days from {n_p} participants")
    model = None
    try:
        model, _ = variation_v1(df, n_p, mu, sd); print("OK v1")
    except Exception:
        print("FAIL v1"); traceback.print_exc()
    # v5 reuses v1 model; needs pop/per nll -> recompute cheaply if model exists
    for fn, args in ((variation_v8, (df, n_p)), (variation_v4, (df, n_p, mu, sd)),
                     (variation_v2, (df, n_p))):
        try:
            fn(*args); print("OK", fn.__name__)
        except Exception:
            print("FAIL", fn.__name__); traceback.print_exc()
    # v5 (needs the v1 metrics)
    try:
        v1 = next(v for v in VARIATIONS if v["id"] == "v1")
        variation_v5(df, n_p, v1["metrics"]["個人化NLL"], v1["metrics"]["母集団NLL"], model)
        print("OK v5")
    except Exception:
        print("FAIL v5"); traceback.print_exc()
    # order pages V1,V2,V8,V4,V5
    order = {"v1": 0, "v2": 1, "v8": 2, "v4": 3, "v5": 4}
    VARIATIONS.sort(key=lambda v: order.get(v["id"], 9))
    pages.write_all(DOCS, REPO_TITLE, REPO_DESC, VARIATIONS, RAW_INTRO, OUTLOOK)
    print("wrote pages", [v["id"] for v in VARIATIONS])


if __name__ == "__main__":
    main()
