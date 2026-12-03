"""
Experiment 5 — False-Alarm Suppression & Practical Prediction Optimization Runner
Executes:
  1. Exact baseline verification against Experiment 4 (35.44% sens, 167.85 FA/hr, 1.25s lead)
  2. Probability threshold sweep + Nested Inner-LOSO threshold selection
  3. Causal temporal confirmation (k-of-n) sweep + Nested Inner-LOSO joint selection
  4. Causal cooldown & event grouping sweep
  5. Separate chronological participant-specific threshold calibration analysis (5s purge)
  6. Per-participant breakdown & 5 publication-ready figures
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model, load_daphnet_recordings, _extract_runs
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import extract_daphnet_exp5_data, apply_causal_postprocessing
from research.experiments.run_manager import resolve_run_dir, start_run, write_run_manifest
from research.experiments.shared.model_utils import extract_class_probabilities
from research.experiments.shared.paths import DAPHNET_DIR

EXP5_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP5_DIR / "experiment5_config.json"


def evaluate_per_participant(meta_df: pd.DataFrame, raw_warn: np.ndarray, k: int, n: int, cooldown_sec: float, config_label: str) -> List[dict] if False else list:
    rows = []
    for sub, sub_g in meta_df.groupby("participant_id", sort=False):
        idx = sub_g.index.to_numpy()
        res = apply_causal_postprocessing(sub_g, raw_warn[idx], k=k, n=n, cooldown_sec=cooldown_sec)
        res_clean = {k_: v for k_, v in res.items() if k_ != "lead_times_sec"}
        rows.append({"config": config_label, "participant_id": sub, **res_clean})
    return rows


def nested_inner_loso_select(
    meta_df: pd.DataFrame,
    probs_prefog: np.ndarray,
    argmax_warn: np.ndarray,
    subj_arr: np.ndarray,
    candidates: list,
    fa_caps: list,
) -> list:
    """
    Strictly leakage-free nested participant-independent selection:
    Precomputes per-participant metrics once for each candidate (since post-processing is
    strictly recording-scoped and additive across participants), then for each held-out subject i
    and cap, selects the best candidate on the other 7 subjects and evaluates on subject i.
    """
    participants = sorted(np.unique(subj_arr).tolist())
    # Precompute per-(participant, cand_idx) stats once
    sub_indices = {sub: np.where(subj_arr == sub)[0] for sub in participants}
    sub_metas = {sub: meta_df.iloc[sub_indices[sub]].reset_index(drop=True) for sub in participants}

    cache = {}
    for ci, cand in enumerate(candidates):
        rule_type, tau, k, n, cd = cand
        full_warn = argmax_warn if rule_type == "argmax" else (probs_prefog >= tau).astype(int)
        for sub in participants:
            idx = sub_indices[sub]
            cache[(sub, ci)] = apply_causal_postprocessing(sub_metas[sub], full_warn[idx], k=k, n=n, cooldown_sec=cd)

    out_rows = []
    for cap in fa_caps:
        fold_choices = []
        per_sub_rows = []

        for test_sub in participants:
            best_ci = None
            best_score = (-1.0, -1e9)
            fallback_ci = 0
            lowest_fa = 1e9

            for ci in range(len(candidates)):
                tr_warned = sum(cache[(s, ci)]["warned_episodes"] for s in participants if s != test_sub)
                tr_elig = sum(cache[(s, ci)]["eligible_episodes"] for s in participants if s != test_sub)
                tr_fa_ev = sum(cache[(s, ci)]["post_processing_fa_events"] for s in participants if s != test_sub)
                tr_exp_h = sum(cache[(s, ci)]["nonfog_exposure_hours"] for s in participants if s != test_sub)

                fa = (tr_fa_ev / tr_exp_h) if tr_exp_h > 0 else 0.0
                sens = (100.0 * tr_warned / tr_elig) if tr_elig > 0 else 0.0

                if fa < lowest_fa:
                    lowest_fa = fa
                    fallback_ci = ci
                if fa <= cap:
                    score = (sens, -fa)
                    if score > best_score:
                        best_score = score
                        best_ci = ci

            chosen_ci = best_ci if best_ci is not None else fallback_ci
            chosen = candidates[chosen_ci]
            rule_type, tau, k, n, cd = chosen
            te_res = cache[(test_sub, chosen_ci)]
            per_sub_rows.append({"participant_id": test_sub, "chosen": str(chosen), **te_res})
            fold_choices.append(f"{test_sub}:{rule_type}@{tau if tau else 'argmax'}({k}/{n},cd={cd})")

        # Aggregate nested test results across the 8 held-out folds
        tot_eps = sum(r["eligible_episodes"] for r in per_sub_rows)
        tot_warned = sum(r["warned_episodes"] for r in per_sub_rows)
        tot_missed = sum(r["missed_episodes"] for r in per_sub_rows)
        tot_coinc = sum(r["onset_coincident_only"] for r in per_sub_rows)
        tot_exp_h = sum(r["nonfog_exposure_hours"] for r in per_sub_rows)
        tot_raw_fa = sum(r["raw_nonfog_warning_windows"] for r in per_sub_rows)
        tot_post_fa = sum(r["post_processing_fa_events"] for r in per_sub_rows)
        all_leads = [lt for r in per_sub_rows for lt in r["lead_times_sec"]]

        sens_pct = round(100.0 * tot_warned / tot_eps, 2) if tot_eps > 0 else 0.0
        fa_hr = round(tot_post_fa / tot_exp_h, 2) if tot_exp_h > 0 else 0.0
        macro_sens = round(float(np.mean([r["episode_sensitivity_pct"] for r in per_sub_rows])), 2)
        macro_fa = round(float(np.mean([r["false_warnings_per_hour"] for r in per_sub_rows])), 2)

        out_rows.append({
            "target_fa_cap": cap,
            "achieved_under_cap": bool(fa_hr <= cap),
            "eligible_episodes": tot_eps,
            "warned_episodes": tot_warned,
            "missed_episodes": tot_missed,
            "onset_coincident_only": tot_coinc,
            "episode_sensitivity_pct": sens_pct,
            "macro_sensitivity_pct": macro_sens,
            "lead_time_median_sec": round(float(np.median(all_leads)), 3) if all_leads else None,
            "lead_time_mean_sec": round(float(np.mean(all_leads)), 3) if all_leads else None,
            "nonfog_exposure_hours": round(tot_exp_h, 4),
            "raw_nonfog_warning_windows": tot_raw_fa,
            "post_processing_fa_events": tot_post_fa,
            "false_warnings_per_hour": fa_hr,
            "macro_fa_per_hour": macro_fa,
            "fold_selections": " | ".join(fold_choices),
        })
    return out_rows


def partition_subject_chronological_suffix(
    sub_meta: pd.DataFrame,
    *,
    purge_samples: int = 320,
    horizon_samples: int = 192,
) -> dict:
    """
    Computes recording-aware chronological calibration prefixes (B1, B3) and a
    purged held-out test suffix using ``window_start_sample`` and Pre-FoG label-zone
    boundaries inside the cutoff recording (avoiding purge-gap overlap from
    concatenated ``window_end_sample`` coordinates).
    """
    work = sub_meta.copy().reset_index(drop=True)
    rec_order = {r: i for i, r in enumerate(sorted(work["recording_id"].unique()))}
    work["rec_ord"] = work["recording_id"].map(rec_order)

    pf_eps = work[work["actual_class"] == 1].groupby("fog_episode_id", sort=False).agg(
        recording_id=("recording_id", "first"),
        onset=("fog_onset_sample", "first"),
    ).reset_index()
    pf_eps["rec_ord"] = pf_eps["recording_id"].map(rec_order)
    pf_eps = pf_eps.sort_values(["rec_ord", "onset"]).reset_index(drop=True)

    n_eps = len(pf_eps)
    split_idx = n_eps // 2
    b1_idx = min(3, split_idx)
    if split_idx == 0 or n_eps - split_idx == 0:
        empty = np.zeros(len(work), dtype=bool)
        return {"test_mask": empty, "b1_mask": empty, "b3_mask": empty}

    b3_end_ep = pf_eps.iloc[split_idx - 1]
    b1_end_ep = pf_eps.iloc[b1_idx - 1]

    b3_rec_ord = int(b3_end_ep["rec_ord"])
    b3_onset = float(b3_end_ep["onset"])
    b1_rec_ord = int(b1_end_ep["rec_ord"])
    b1_onset = float(b1_end_ep["onset"])

    rec_ords = work["rec_ord"].to_numpy()
    w_starts = work["window_start_sample"].to_numpy(dtype=float)
    w_ends = work["window_end_sample"].to_numpy(dtype=float)
    y_cls = work["actual_class"].to_numpy(dtype=int)
    onsets = work["fog_onset_sample"].to_numpy(dtype=float)

    b3_cal_mask = (rec_ords < b3_rec_ord) | ((rec_ords == b3_rec_ord) & (w_ends <= b3_onset))
    b1_cal_mask = (rec_ords < b1_rec_ord) | ((rec_ords == b1_rec_ord) & (w_ends <= b1_onset))

    purge_end = b3_onset + float(purge_samples)
    in_cut_after_purge = (
        (rec_ords == b3_rec_ord)
        & (w_starts >= purge_end)
        & ((y_cls != 1) | ((onsets - float(horizon_samples)) >= purge_end))
    )
    test_suffix_mask = (rec_ords > b3_rec_ord) | in_cut_after_purge
    return {
        "test_mask": test_suffix_mask,
        "b1_mask": b1_cal_mask,
        "b3_mask": b3_cal_mask,
    }


def run_personalization_threshold_analysis(
    X: np.ndarray,
    y: np.ndarray,
    subj_arr: np.ndarray,
    meta_df: pd.DataFrame,
    thresholds: list,
    fa_caps: list = [50.0, 20.0],
    purge_samples: int = 320,
    horizon_samples: int = 192,
    random_state: int = 42,
) -> list:
    """
    Separate chronological participant-specific threshold calibration (5.0 s / 320-sample purge gap)
    on the exact same held-out test suffix across B0 (Global), B1 (first 3 eps), and B3 (first 50% eps).
    """
    participants = sorted(np.unique(subj_arr).tolist())
    results = []

    sub_cache = {}
    for sub in participants:
        sub_mask = (subj_arr == sub)
        other_mask = ~sub_mask
        sub_meta = meta_df.iloc[sub_mask].copy().reset_index(drop=True)
        X_sub = X[sub_mask]

        split = partition_subject_chronological_suffix(
            sub_meta, purge_samples=purge_samples, horizon_samples=horizon_samples
        )

        # Fit Global RF on other 7 subjects
        clf = build_model("RandomForest", random_state=random_state)
        clf.fit(X[other_mask], y[other_mask])
        probs_sub = extract_class_probabilities(clf, X_sub, positive_class=1)
        argmax_sub = (clf.predict(X_sub) == 1).astype(int)

        sub_cache[sub] = {
            "sub_meta": sub_meta,
            "probs": probs_sub,
            "argmax": argmax_sub,
            "test_mask": split["test_mask"],
            "b1_mask": split["b1_mask"],
            "b3_mask": split["b3_mask"],
        }

    for cap in fa_caps:
        for budget in ["B0_global", "B1_first3", "B3_first50pct"]:
            per_sub = []
            for sub in participants:
                sc = sub_cache[sub]
                te_meta = sc["sub_meta"].iloc[sc["test_mask"]].reset_index(drop=True)
                te_probs = sc["probs"][sc["test_mask"]]

                if budget == "B0_global":
                    # Fixed global threshold selected via other 7 subjects' calibration prefixes
                    best_tau = 0.50
                    best_score = (-1.0, -1e9)
                    for tau in thresholds:
                        s_list = []
                        fa_list = []
                        for o_sub in participants:
                            if o_sub == sub:
                                continue
                            osc = sub_cache[o_sub]
                            ometa = osc["sub_meta"].iloc[osc["b3_mask"]].reset_index(drop=True)
                            owarn = (osc["probs"][osc["b3_mask"]] >= tau).astype(int)
                            ores = apply_causal_postprocessing(ometa, owarn, k=2, n=2, cooldown_sec=0.0)
                            s_list.append(ores["episode_sensitivity_pct"])
                            fa_list.append(ores["false_warnings_per_hour"])
                        m_fa = float(np.mean(fa_list))
                        m_sens = float(np.mean(s_list))
                        if m_fa <= cap and (m_sens, -m_fa) > best_score:
                            best_score = (m_sens, -m_fa)
                            best_tau = tau
                    chosen_tau = best_tau
                else:
                    cal_mask = sc["b1_mask"] if budget == "B1_first3" else sc["b3_mask"]
                    cal_meta = sc["sub_meta"].iloc[cal_mask].reset_index(drop=True)
                    cal_probs = sc["probs"][cal_mask]
                    best_tau = 0.90
                    best_score = (-1.0, -1e9)
                    lowest_fa = 1e9
                    fallback_tau = 0.90
                    for tau in thresholds:
                        cwarn = (cal_probs >= tau).astype(int)
                        cres = apply_causal_postprocessing(cal_meta, cwarn, k=2, n=2, cooldown_sec=0.0)
                        if cres["false_warnings_per_hour"] < lowest_fa:
                            lowest_fa = cres["false_warnings_per_hour"]
                            fallback_tau = tau
                        if cres["false_warnings_per_hour"] <= cap:
                            sc_val = (cres["episode_sensitivity_pct"], -cres["false_warnings_per_hour"])
                            if sc_val > best_score:
                                best_score = sc_val
                                best_tau = tau
                    chosen_tau = best_tau if best_score[0] >= 0 else fallback_tau

                te_warn = (te_probs >= chosen_tau).astype(int)
                te_res = apply_causal_postprocessing(te_meta, te_warn, k=2, n=2, cooldown_sec=0.0)
                per_sub.append({"participant_id": sub, "chosen_tau": chosen_tau, **te_res})

            tot_eps = sum(r["eligible_episodes"] for r in per_sub)
            tot_warned = sum(r["warned_episodes"] for r in per_sub)
            tot_exp = sum(r["nonfog_exposure_hours"] for r in per_sub)
            tot_fa = sum(r["post_processing_fa_events"] for r in per_sub)
            all_leads = [lt for r in per_sub for lt in r["lead_times_sec"]]

            results.append({
                "target_fa_cap": cap,
                "budget": budget,
                "confirmation": "2-of-2",
                "test_suffix_episodes": tot_eps,
                "warned_episodes": tot_warned,
                "micro_sensitivity_pct": round(100.0 * tot_warned / tot_eps, 2) if tot_eps > 0 else 0.0,
                "macro_sensitivity_pct": round(float(np.mean([r["episode_sensitivity_pct"] for r in per_sub])), 2),
                "lead_time_median_sec": round(float(np.median(all_leads)), 3) if all_leads else None,
                "test_exposure_hours": round(tot_exp, 4),
                "grouped_fa_events": tot_fa,
                "micro_fa_per_hour": round(tot_fa / tot_exp, 2) if tot_exp > 0 else 0.0,
                "macro_fa_per_hour": round(float(np.mean([r["false_warnings_per_hour"] for r in per_sub])), 2),
            })
    return results


def generate_plots(df_thresh, df_conf, df_cool, df_part, lead_dict, run_dir: Path):
    # 1. Sensitivity vs FA/hr Pareto frontier
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(df_thresh[df_thresh["rule"] != "baseline_argmax"]["false_warnings_per_hour"],
            df_thresh[df_thresh["rule"] != "baseline_argmax"]["episode_sensitivity_pct"],
            "o-", label="Probability Threshold (1-of-1)", linewidth=2)
    c_arg = df_conf[df_conf["rule"] == "baseline_argmax"]
    ax.plot(c_arg["false_warnings_per_hour"], c_arg["episode_sensitivity_pct"],
            "s--", label="Temporal Confirmation (argmax)", linewidth=2)
    c_p30 = df_conf[df_conf["rule"] == "P>=0.30"]
    ax.plot(c_p30["false_warnings_per_hour"], c_p30["episode_sensitivity_pct"],
            "^-.", label="Temporal Confirmation (P>=0.30)", linewidth=2)
    base_pt = df_thresh[df_thresh["rule"] == "baseline_argmax"].iloc[0]
    ax.scatter([base_pt["false_warnings_per_hour"]], [base_pt["episode_sensitivity_pct"]],
               color="red", s=120, zorder=5, label="Exp 4 Baseline (35.4%, 167.9 FA/h)")
    for cap in [10, 20, 50, 100]:
        ax.axvline(cap, color="gray", linestyle=":", alpha=0.6)
        ax.text(cap + 2, 2, f"{cap}/h", fontsize=8, color="gray")
    ax.set_xlabel("False Warnings per Hour")
    ax.set_ylabel("Episode-Level Advance Sensitivity (%)")
    ax.set_title("Experiment 5: Episode Sensitivity vs. False-Alarm Burden")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(run_dir / "plot_sensitivity_vs_fa.png", dpi=200)
    plt.close(fig)

    # 2. Sensitivity & FA/hr vs Threshold
    sub_t = df_thresh[df_thresh["rule"] != "baseline_argmax"].copy()
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax2 = ax1.twinx()
    l1 = ax1.plot(sub_t["threshold"], sub_t["episode_sensitivity_pct"], "o-", color="#1f77b4", label="Episode Sensitivity (%)")
    l2 = ax2.plot(sub_t["threshold"], sub_t["false_warnings_per_hour"], "s--", color="#d62728", label="False Warnings / hour")
    ax1.set_xlabel("Pre-FoG Probability Threshold (τ)")
    ax1.set_ylabel("Episode Sensitivity (%)", color="#1f77b4")
    ax2.set_ylabel("False Warnings / hour", color="#d62728")
    ax1.set_title("Sensitivity and False-Alarm Rate vs. Pre-FoG Probability Threshold")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "plot_sensitivity_vs_threshold.png", dpi=200)
    plt.close(fig)

    # 3. Warning Lead-Time Distributions
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels_lt = list(lead_dict.keys())
    data_lt = [lead_dict[k] for k in labels_lt]
    ax.boxplot(data_lt, tick_labels=labels_lt, showmeans=True)
    ax.set_ylabel("Warning Lead Time Before FoG Onset (seconds)")
    ax.set_title("Warning Lead-Time Distributions Across Post-Processing Methods")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(run_dir / "plot_lead_time_distributions.png", dpi=200)
    plt.close(fig)

    # 4. Participant-Level Performance (Baseline vs Recommended)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    cfgs = df_part["config"].unique().tolist()
    subs = sorted(df_part["participant_id"].unique().tolist())
    x = np.arange(len(subs))
    w = 0.8 / max(1, len(cfgs))
    for i, c in enumerate(cfgs):
        sc = df_part[df_part["config"] == c].set_index("participant_id").reindex(subs)
        ax1.bar(x + i * w, sc["episode_sensitivity_pct"], width=w, label=c)
        ax2.bar(x + i * w, sc["false_warnings_per_hour"], width=w, label=c)
    ax1.set_xticks(x + w * (len(cfgs) - 1) / 2)
    ax1.set_xticklabels(subs)
    ax1.set_ylabel("Episode Sensitivity (%)")
    ax1.set_title("Per-Participant Episode Sensitivity")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)
    ax2.set_xticks(x + w * (len(cfgs) - 1) / 2)
    ax2.set_xticklabels(subs)
    ax2.set_ylabel("False Warnings / hour")
    ax2.set_title("Per-Participant False Warnings / hour")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "plot_participant_performance.png", dpi=200)
    plt.close(fig)

    # 5. Baseline vs Post-Processing Summary
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    summary_pts = [
        ("Exp 4 Baseline\n(argmax, 1/1)", base_pt["episode_sensitivity_pct"], base_pt["false_warnings_per_hour"]),
    ]
    for _, r in df_conf[df_conf["rule"] == "baseline_argmax"].iterrows():
        if r["confirmation"] in ("2-of-2 (consecutive)", "3-of-3 (consecutive)", "2-of-3"):
            summary_pts.append((f"argmax\n{r['confirmation']}", r["episode_sensitivity_pct"], r["false_warnings_per_hour"]))
    for _, r in df_conf[df_conf["rule"] == "P>=0.30"].iterrows():
        if r["confirmation"] in ("1-of-1 (single)", "2-of-2 (consecutive)"):
            summary_pts.append((f"P>=0.30\n{r['confirmation']}", r["episode_sensitivity_pct"], r["false_warnings_per_hour"]))
    names = [p[0] for p in summary_pts]
    sens_v = [p[1] for p in summary_pts]
    fa_v = [p[2] for p in summary_pts]
    xp = np.arange(len(names))
    ax_fa = ax.twinx()
    b1 = ax.bar(xp - 0.18, sens_v, width=0.35, color="#1f77b4", label="Episode Sensitivity (%)")
    b2 = ax_fa.bar(xp + 0.18, fa_v, width=0.35, color="#ff7f0e", label="False Warnings / hour")
    ax.set_xticks(xp)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Episode Sensitivity (%)", color="#1f77b4")
    ax_fa.set_ylabel("False Warnings / hour", color="#ff7f0e")
    ax.set_title("Baseline vs. Causal Post-Processing Performance")
    ax.legend([b1, b2], ["Episode Sensitivity (%)", "False Warnings / hour"], loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "plot_baseline_vs_postprocessing.png", dpi=200)
    plt.close(fig)


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_dir = start_run(
        EXP5_DIR,
        experiment_id="Exp5_False_Alarm_Suppression",
        config=cfg,
        entrypoint="research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark",
        inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR},
    )
    seed = int(cfg.get("random_state", 42))
    baseline_cfg = cfg.get("baseline", {})
    stride_samples = int(baseline_cfg.get("stride_samples", 16))
    horizon_samples = int(baseline_cfg.get("horizon_samples", 192))
    purge_samples = int(cfg.get("personalization_threshold_analysis", {}).get("purge_samples", 320))

    print("Extracting DAPHNET baseline (0.5 s window, 0.25 s stride, 3.0 s horizon)...", flush=True)
    X, y, subj_arr, meta_df, stats = extract_daphnet_exp5_data()
    participants = sorted(np.unique(subj_arr).tolist())

    # 8-fold LOSO Random Forest training & out-of-fold probability collection
    argmax_preds = np.zeros(len(y), dtype=int)
    probs_prefog = np.zeros(len(y), dtype=float)
    raw_fold_logs = []

    for test_sub in participants:
        test_mask = (subj_arr == test_sub)
        train_mask = ~test_mask
        clf = build_model("RandomForest", random_state=seed)
        clf.fit(X[train_mask], y[train_mask])
        argmax_preds[test_mask] = clf.predict(X[test_mask])
        probs_prefog[test_mask] = extract_class_probabilities(clf, X[test_mask], positive_class=1)

    argmax_warn = (argmax_preds == 1).astype(int)

    # Compare against documented Experiment 4 baseline (diagnostic check without blocking legitimate reruns)
    base_res = apply_causal_postprocessing(meta_df, argmax_warn, k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
    exp4_ref = baseline_cfg.get("expected_exp4_baseline", {})
    print(f"Baseline Check: eps={base_res['eligible_episodes']}, warned={base_res['warned_episodes']}, "
          f"sens={base_res['episode_sensitivity_pct']}%, lead={base_res['lead_time_median_sec']}s, "
          f"FA/hr={base_res['false_warnings_per_hour']}", flush=True)
    reg_report = {
        "expected": exp4_ref,
        "observed": {
            "eligible_episodes": base_res["eligible_episodes"],
            "warned_episodes": base_res["warned_episodes"],
            "episode_sensitivity_pct": base_res["episode_sensitivity_pct"],
            "false_warnings_per_hour": base_res["false_warnings_per_hour"],
        },
        "matches_expected": (
            base_res["eligible_episodes"] == exp4_ref.get("eligible_episodes")
            and base_res["warned_episodes"] == exp4_ref.get("warned_episodes")
            and abs(base_res["episode_sensitivity_pct"] - exp4_ref.get("episode_sensitivity_pct", -1)) < 0.05
            and abs(base_res["false_warnings_per_hour"] - exp4_ref.get("false_warnings_per_hour", -1)) < 0.1
        ) if exp4_ref else None,
    }
    reg_p = run_dir / "baseline_regression_check.json"
    reg_p.write_text(json.dumps(reg_report, indent=2), encoding="utf-8")

    # 1. Threshold Sweep
    thresh_rows = [{"rule": "baseline_argmax", "threshold": np.nan, **{k: v for k, v in base_res.items() if k != "lead_times_sec"}}]
    for tau in cfg["thresholds"]:
        w = (probs_prefog >= tau).astype(int)
        res = apply_causal_postprocessing(meta_df, w, k=1, n=1, cooldown_sec=0.0)
        thresh_rows.append({"rule": f"P>={tau:.2f}", "threshold": tau, **{k: v for k, v in res.items() if k != "lead_times_sec"}})
    df_thresh = pd.DataFrame(thresh_rows)
    df_thresh.to_csv(run_dir / "threshold_results.csv", index=False)

    # 2. Temporal Confirmation Sweep
    conf_rows = []
    for rule_name, tau in [("baseline_argmax", None), ("P>=0.25", 0.25), ("P>=0.30", 0.30), ("P>=0.35", 0.35), ("P>=0.40", 0.40), ("P>=0.50", 0.50)]:
        raw_w = argmax_warn if tau is None else (probs_prefog >= tau).astype(int)
        for tc in cfg["temporal_confirmations"]:
            res = apply_causal_postprocessing(meta_df, raw_w, k=tc["k"], n=tc["n"], cooldown_sec=0.0)
            conf_rows.append({
                "rule": rule_name,
                "threshold": tau if tau is not None else np.nan,
                "confirmation": tc["name"],
                "k": tc["k"],
                "n": tc["n"],
                **{k_: v for k_, v in res.items() if k_ != "lead_times_sec"},
            })
    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(run_dir / "temporal_confirmation_results.csv", index=False)

    # 3. Cooldown Sweep
    cool_rows = []
    cool_configs = [
        ("argmax + 1-of-1", argmax_warn, 1, 1),
        ("argmax + 2-of-2", argmax_warn, 2, 2),
        ("P>=0.30 + 2-of-2", (probs_prefog >= 0.30).astype(int), 2, 2),
        ("P>=0.35 + 2-of-3", (probs_prefog >= 0.35).astype(int), 2, 3),
    ]
    for cname, raw_w, k, n in cool_configs:
        for cd in cfg["cooldown_sec_list"]:
            res = apply_causal_postprocessing(meta_df, raw_w, k=k, n=n, cooldown_sec=cd)
            cool_rows.append({
                "base_config": cname,
                "k": k,
                "n": n,
                "cooldown_sec": cd,
                **{k_: v for k_, v in res.items() if k_ != "lead_times_sec"},
            })
    df_cool = pd.DataFrame(cool_rows)
    df_cool.to_csv(run_dir / "cooldown_results.csv", index=False)

    # 4. Nested Inner-LOSO Operating Points
    candidates = [("argmax", None, tc["k"], tc["n"], 0.0) for tc in cfg["temporal_confirmations"]]
    for tau in cfg["thresholds"]:
        for tc in cfg["temporal_confirmations"]:
            candidates.append(("prob", tau, tc["k"], tc["n"], 0.0))
    nested_rows = nested_inner_loso_select(meta_df, probs_prefog, argmax_warn, subj_arr, candidates, cfg["operating_point_fa_caps"])
    pd.DataFrame(nested_rows).to_csv(run_dir / "nested_loso_operating_points.csv", index=False)

    # 5. Participant-Specific Chronological Threshold Analysis
    pers_rows = run_personalization_threshold_analysis(
        X, y, subj_arr, meta_df, cfg["thresholds"],
        purge_samples=purge_samples, horizon_samples=horizon_samples, random_state=seed,
    )
    pd.DataFrame(pers_rows).to_csv(run_dir / "personalization_threshold_results.csv", index=False)

    # 6. Participant Breakdown & Raw Fold Results for Baseline vs Key Post-Processing
    part_rows = []
    key_configs = [
        ("Exp4_Baseline (argmax, 1/1)", argmax_warn, 1, 1, 0.0),
        ("argmax + 2-of-2", argmax_warn, 2, 2, 0.0),
        ("argmax + 2-of-3", argmax_warn, 2, 3, 0.0),
        ("P>=0.30 + 2-of-2", (probs_prefog >= 0.30).astype(int), 2, 2, 0.0),
        ("P>=0.40 + 1-of-1", (probs_prefog >= 0.40).astype(int), 1, 1, 0.0),
    ]
    lead_dict = {}
    for label, rw, k, n, cd in key_configs:
        full_res = apply_causal_postprocessing(meta_df, rw, k=k, n=n, cooldown_sec=cd)
        if full_res["lead_times_sec"]:
            lead_dict[label] = full_res["lead_times_sec"]
        for sub, sub_g in meta_df.groupby("participant_id", sort=False):
            idx = sub_g.index.to_numpy()
            sres = apply_causal_postprocessing(sub_g, rw[idx], k=k, n=n, cooldown_sec=cd)
            s_clean = {k_: v for k_, v in sres.items() if k_ != "lead_times_sec"}
            part_rows.append({"config": label, "participant_id": sub, **s_clean})
            raw_fold_logs.append({"config": label, "participant_id": sub, **sres})

    df_part = pd.DataFrame(part_rows)
    df_part.to_csv(run_dir / "participant_breakdown.csv", index=False)
    with open(run_dir / "raw_fold_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_fold_logs, f, indent=2)

    # 7. Generate Plots
    generate_plots(df_thresh, df_conf, df_cool, df_part, lead_dict, run_dir)
    saved_outputs = sorted(
        p for p in run_dir.iterdir()
        if p.is_file() and p.name not in {"manifest.json", "run_metadata.json", "config_snapshot.json"}
    )
    write_run_manifest(
        run_dir,
        experiment_id="Exp5_False_Alarm_Suppression",
        config=cfg,
        inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR},
        outputs=saved_outputs,
        stages=["extract_data", "threshold_sweep", "confirmation_sweep", "cooldown_sweep", "nested_loso", "personalization_thresholds", "plots"],
        status="completed",
        entrypoint="research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark",
    )
    print("Experiment 5 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
