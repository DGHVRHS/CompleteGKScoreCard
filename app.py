import os
import altair as alt
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import zscore

st.set_page_config(
    page_title="Complete 4-Pillar Goalkeeper Scouting Model",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-Contrast Light Theme Custom CSS
st.markdown("""
    <style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    h1, h2, h3, h4, label {
        color: #0f172a !important;
        font-family: 'Inter', sans-serif;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        padding: 14px 16px !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    div[data-testid="stMetricLabel"] > label {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #0f172a !important;
        font-weight: 700 !important;
        font-size: 1.40rem !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
        line-height: 1.25 !important;
    }
    .profile-banner {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 6px solid #0284c7;
        padding: 14px 20px;
        border-radius: 8px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .tactical-pill {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 14px;
        font-size: 0.9rem;
    }
    .pillar-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .pillar-card h5 {
        margin: 0 0 8px 0;
        font-size: 0.95rem;
        color: #0f172a !important;
    }
    .reliability-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 4px;
    }
    .radar-legend-tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-left: 8px;
        vertical-align: middle;
    }
    </style>
""", unsafe_allow_html=True)


# ==============================================================================
# TACTICAL MODEL PRESETS (PRO SOCCER & NWSL SYSTEMS)
# ==============================================================================
TACTICAL_PRESETS = {
    "Balanced Modern (Default)": {
        "weights": (35, 30, 20, 15),
        "desc": "All-around modern starter profile balancing pre-shot angle discipline, reflexes, box command, and distribution.",
    },
    "High-Line Possession (Positional Play)": {
        "weights": (20, 20, 25, 35),
        "desc": "Prioritizes pressured build-up passing, progressive distribution, and sweeping behind a high defensive line (e.g., Barcelona, Arsenal, Man City).",
    },
    "Gegenpressing / High-Transition": {
        "weights": (25, 25, 35, 15),
        "desc": "Heavy emphasis on sweeper-keeper actions outside the box (OPA), aerial claims, and smothering counter-attacks (e.g., Liverpool, high-press NWSL systems).",
    },
    "Low-Block / Counter-Attack": {
        "weights": (40, 40, 15, 5),
        "desc": "Designed for compact defensive blocks facing higher shot volume; maximizes bisector positioning, reflex shot-stopping, and rebound control.",
    },
    "Direct / Set-Piece Dominant": {
        "weights": (30, 25, 30, 15),
        "desc": "Emphasizes aerial cross-claiming dominance, box command on set pieces, and accurate long-ball distribution.",
    },
}

PAGES = [
    "🃏 Scout Card",
    "📊 Executive Scouting Dashboard",
    "🎯 Goalkeeper Deep Dive Profile",
    "📐 Tactical Risk Drivers & Model Validation",
    "🧭 Interactive Geometry Simulator",
    "📥 Export & Download Center",
]


# Initialize session state for sliders
if "selected_preset" not in st.session_state:
    st.session_state.selected_preset = "Balanced Modern (Default)"
if "w_p1" not in st.session_state:
    w1, w2, w3, w4 = TACTICAL_PRESETS["Balanced Modern (Default)"]["weights"]
    st.session_state.w_p1 = w1
    st.session_state.w_p2 = w2
    st.session_state.w_p3 = w3
    st.session_state.w_p4 = w4


def apply_preset(preset_name):
    w1, w2, w3, w4 = TACTICAL_PRESETS[preset_name]["weights"]
    st.session_state.selected_preset = preset_name
    st.session_state.w_p1 = w1
    st.session_state.w_p2 = w2
    st.session_state.w_p3 = w3
    st.session_state.w_p4 = w4


def empirical_bayes_shrink(rate_series, n_series, prior_strength=50.0):
    """Shrinks small-sample rate metrics toward the cohort exposure-weighted mean."""
    valid = rate_series.notna() & (n_series > 0)
    if not valid.any():
        return rate_series
    prior_mean = (rate_series[valid] * n_series[valid]).sum() / n_series[valid].sum()
    return (n_series * rate_series + prior_strength * prior_mean) / (n_series + prior_strength)


@st.cache_data
def load_shot_data():
    candidate_files = [
        "goalkeeper_shot_analysis_jsa.csv",
        "goalkeeper_shot_analysis_jsa_2.csv",
        "goalkeeper_shot_analysis (1).csv",
        "goalkeeper_shot_analysis.csv",
    ]
    for fname in candidate_files:
        if os.path.exists(fname):
            return pd.read_csv(fname)
    st.error("Missing shot dataset. Please place 'goalkeeper_shot_analysis_jsa.csv' in the app directory.")
    return pd.DataFrame()


@st.cache_data
def load_scout_card_data():
    if os.path.exists("goalkeeper_complete_scout_card.csv"):
        return pd.read_csv("goalkeeper_complete_scout_card.csv")
    return pd.DataFrame()


df = load_shot_data()
scout_card_raw = load_scout_card_data()
has_full_card = not scout_card_raw.empty
has_comp_col = (not df.empty) and ("competition_name" in df.columns)

ARCHETYPE_DESCRIPTIONS = {
    "Complete Elite": ("#059669", "Positive pre-shot positioning (GSAA_pos >= 0) AND positive post-shot shot-stopping."),
    "Tactical Organizer": ("#0284c7", "Suppresses shot quality via disciplined angle alignment before the strike, even with average reflex saves."),
    "Athletic Rescuer": ("#d97706", "Concedes extra positional risk via drift/depth, but compensates with elite post-shot diving and reflexes."),
    "High-Risk Target": ("#dc2626", "Below-average pre-shot spatial alignment and post-shot shot-stopping relative to baseline xG."),
}


def classify_archetype(row):
    pos_good = row["total_gsaa"] >= 0
    ref_good = row["reflex_gsaa"] >= 0
    if pos_good and ref_good:
        return "Complete Elite"
    elif pos_good and not ref_good:
        return "Tactical Organizer"
    elif not pos_good and ref_good:
        return "Athletic Rescuer"
    return "High-Risk Target"


def get_reliability_badge(shots_faced):
    if shots_faced >= 150:
        return ("High Confidence", "#dcfce7", "#166534")
    elif shots_faced >= 75:
        return ("Moderate Sample", "#fef3c7", "#92400e")
    return ("Small Sample", "#fee2e2", "#991b1b")


@st.cache_data
def compute_rankings(
    data,
    card_data,
    min_shots,
    zone_filter="All",
    comp_filter=None,
    sort_metric="overall_scout_grade",
    weights=(0.35, 0.30, 0.20, 0.15),
    use_eb_shrinkage=True,
):
    if data.empty:
        return pd.DataFrame()

    filtered_data = data.copy()
    if comp_filter and "competition_name" in filtered_data.columns:
        filtered_data = filtered_data[filtered_data["competition_name"].isin(comp_filter)]
    if zone_filter != "All":
        filtered_data = filtered_data[filtered_data["angle_zone"] == zone_filter]

    if filtered_data.empty:
        return pd.DataFrame()

    gk_stats = filtered_data.groupby("goalkeeper").agg(
        matches_played=("match_id", "nunique"),
        shots_faced=("is_goal", "count"),
        actual_goals=("is_goal", "sum"),
        total_xg_pre=("pre_shot_xg", "sum"),
        total_p_goal_pos=("model_goal_prob", "sum"),
        avg_pre_shot_xg=("pre_shot_xg", "mean"),
        avg_model_prob=("model_goal_prob", "mean"),
        avg_bisector_error=("bisector_dist", "mean"),
        avg_depth=("gk_depth", "mean"),
        avg_occlusion=("occlusion_count", "mean"),
        avg_shap_risk=("shap_bisector_impact", "mean"),
        total_gsaa=("positional_gsaa", "sum"),
        optimal_align_pct=("bisector_dist", lambda s: (s <= 0.25).mean() * 100),
        good_align_pct=("bisector_dist", lambda s: (s <= 0.50).mean() * 100),
        danger_drift_pct=("bisector_dist", lambda s: (s > 2.0).mean() * 100),
        over_ext_pct=("gk_depth", lambda s: (s > 3.0).mean() * 100),
    ).reset_index()

    filtered = gk_stats[gk_stats["shots_faced"] >= min_shots].copy()
    if filtered.empty:
        return filtered

    filtered["gsaa_per_shot"] = filtered["total_gsaa"] / filtered["shots_faced"]
    filtered["gsaa_pos_per_100"] = filtered["gsaa_per_shot"] * 100
    filtered["reflex_gsaa"] = filtered["total_p_goal_pos"] - filtered["actual_goals"]
    filtered["reflex_gsaa_per_100"] = (filtered["reflex_gsaa"] / filtered["shots_faced"]) * 100
    filtered["net_gsaa"] = filtered["total_xg_pre"] - filtered["actual_goals"]
    filtered["archetype"] = filtered.apply(classify_archetype, axis=1)

    traffic = (
        filtered_data[filtered_data["occlusion_count"] >= 2]
        .groupby("goalkeeper")["positional_gsaa"]
        .mean()
        .mul(100)
        .rename("traffic_gsaa_pos_per_100")
    )
    filtered = filtered.merge(traffic, on="goalkeeper", how="left")

    # Merge Pillar 2B, 3, and 4 from complete scout card if available
    if not card_data.empty:
        extra_cols = [
            "goalkeeper", "primary_competition", "safe_rebounds", "danger_rebounds",
            "rebound_control_pct", "cross_claim_pct", "sweeper_opa_per_match",
            "avg_def_action_dist", "pass_comp_pct", "pressured_pass_pct",
            "long_ball_acc_pct", "launch_rate_pct", "prog_passes_per_match",
            "p3_box_command_pct", "p4_distribution_pct",
        ]
        keep_cols = [c for c in extra_cols if c in card_data.columns]
        filtered = filtered.merge(card_data[keep_cols], on="goalkeeper", how="left")

    # Optional Empirical Bayes shrinkage for percentile ranking stability
    if use_eb_shrinkage:
        gsaa_pos_rank_src = empirical_bayes_shrink(filtered["gsaa_pos_per_100"], filtered["shots_faced"], 50.0)
        opt_align_rank_src = empirical_bayes_shrink(filtered["optimal_align_pct"], filtered["shots_faced"], 50.0)
        drift_rank_src = empirical_bayes_shrink(filtered["danger_drift_pct"], filtered["shots_faced"], 50.0)
        reflex_rank_src = empirical_bayes_shrink(filtered["reflex_gsaa_per_100"], filtered["shots_faced"], 50.0)
    else:
        gsaa_pos_rank_src = filtered["gsaa_pos_per_100"]
        opt_align_rank_src = filtered["optimal_align_pct"]
        drift_rank_src = filtered["danger_drift_pct"]
        reflex_rank_src = filtered["reflex_gsaa_per_100"]

    # Pillar 1 Percentile Rank
    filtered["p1_positioning_pct"] = (
        0.55 * gsaa_pos_rank_src.rank(pct=True) * 100
        + 0.25 * opt_align_rank_src.rank(pct=True) * 100
        + 0.20 * drift_rank_src.rank(pct=True, ascending=False) * 100
    )

    # Pillar 2 Percentile Rank
    if "rebound_control_pct" in filtered.columns and filtered["rebound_control_pct"].notna().any():
        if use_eb_shrinkage and {"safe_rebounds", "danger_rebounds"}.issubset(filtered.columns):
            reb_n = (filtered["safe_rebounds"] + filtered["danger_rebounds"]).fillna(0)
            reb_src = empirical_bayes_shrink(filtered["rebound_control_pct"], reb_n, 20.0).fillna(
                filtered["rebound_control_pct"].median()
            )
        else:
            reb_src = filtered["rebound_control_pct"].fillna(filtered["rebound_control_pct"].median())
        filtered["p2_shotstopping_pct"] = (
            0.75 * reflex_rank_src.rank(pct=True) * 100
            + 0.25 * reb_src.rank(pct=True) * 100
        )
    else:
        filtered["p2_shotstopping_pct"] = reflex_rank_src.rank(pct=True) * 100

    # Dynamically compute Overall Scout Grade using active tactical weights
    w1, w2, w3, w4 = weights
    if not card_data.empty and "p3_box_command_pct" in filtered.columns and "p4_distribution_pct" in filtered.columns:
        filtered["overall_scout_grade"] = (
            w1 * filtered["p1_positioning_pct"].fillna(50.0)
            + w2 * filtered["p2_shotstopping_pct"].fillna(50.0)
            + w3 * filtered["p3_box_command_pct"].fillna(50.0)
            + w4 * filtered["p4_distribution_pct"].fillna(50.0)
        )
    else:
        active_sum = w1 + w2
        if active_sum > 0:
            filtered["overall_scout_grade"] = (
                (w1 / active_sum) * filtered["p1_positioning_pct"]
                + (w2 / active_sum) * filtered["p2_shotstopping_pct"]
            )
        else:
            filtered["overall_scout_grade"] = 0.5 * filtered["p1_positioning_pct"] + 0.5 * filtered["p2_shotstopping_pct"]

    if len(filtered) >= 2:
        filtered["z_prob"] = -zscore(filtered["avg_model_prob"])
        filtered["z_bisector"] = -zscore(filtered["avg_bisector_error"])
        filtered["z_gsaa"] = zscore(filtered["gsaa_per_shot"])
        filtered["calibrated_scouting_score"] = (
            0.40 * filtered["z_prob"]
            + 0.30 * filtered["z_bisector"]
            + 0.30 * filtered["z_gsaa"]
        )
    else:
        filtered["calibrated_scouting_score"] = 0.0

    if sort_metric not in filtered.columns:
        sort_metric = "overall_scout_grade"
    return filtered.sort_values(by=sort_metric, ascending=False).reset_index(drop=True)


def render_gk_dossier_banner(row, role_tag="360° Recruitment Dossier", radar_badge=None, compact=False):
    arch = row["archetype"]
    arch_color, arch_desc = ARCHETYPE_DESCRIPTIONS[arch]
    overall_grade = row.get("overall_scout_grade", np.nan)
    rel_label, rel_bg, rel_fg = get_reliability_badge(int(row["shots_faced"]))

    badge_html = ""
    if radar_badge is not None:
        badge_text, badge_bg, badge_fg = radar_badge
        badge_html = (
            f'<span class="radar-legend-tag" style="background-color: {badge_bg}; color: {badge_fg};">'
            f"{badge_text}</span>"
        )

    desc_html = (
        f'<div style="font-size: 0.86rem; color: #334155; margin-top: 4px;">{arch_desc}</div>'
        if compact
        else f'<span style="font-size: 0.9rem; color: #334155; margin-left: 6px;">— {arch_desc}</span>'
    )

    st.markdown(f"""
        <div class="profile-banner" style="border-left-color: {arch_color};">
            <div style="flex: 1 1 240px;">
                <span style="font-size: 0.80rem; color: #475569; font-weight: 600; text-transform: uppercase;">{role_tag}</span>{badge_html}<br>
                <span style="font-size: 1.40rem; font-weight: 800; color: #0f172a;">{row['goalkeeper']}</span>
                <span style="font-size: 1.00rem; font-weight: 700; color: {arch_color}; margin-left: 8px;">[{arch}]</span>
                {desc_html}
            </div>
            <div style="text-align: right;">
                <span style="font-size: 0.78rem; color: #475569; font-weight: 600;">TACTICAL FIT GRADE</span><br>
                <span style="font-size: 1.50rem; font-weight: 800; color: #0284c7;">{overall_grade:.1f} / 100</span><br>
                <span class="reliability-badge" style="background-color: {rel_bg}; color: {rel_fg};">
                    {rel_label} · {int(row['shots_faced'])} shots
                </span>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_four_pillar_cards(row, weights, stacked=False):
    traffic_val = row.get("traffic_gsaa_pos_per_100", np.nan)
    traffic_str = f"{traffic_val:+.2f}" if pd.notna(traffic_val) else "N/A (0 occluded shots)"
    p1_html = f"""
    <div class="pillar-card" style="border-top-color: #0284c7;">
        <h5>1. Spatial Positioning ({row['p1_positioning_pct']:.0f}th pct | Wt: {weights[0]*100:.0f}%)</h5>
        <b>Total GSAA_pos:</b> {row['total_gsaa']:+.2f} ({row['gsaa_pos_per_100']:+.2f} / 100)<br>
        <b>Optimal Align (≤0.25y):</b> {row['optimal_align_pct']:.1f}%<br>
        <b>Danger Drift (>2.0y):</b> {row['danger_drift_pct']:.1f}%<br>
        <b>Mean Line Depth:</b> {row['avg_depth']:.2f} yds (Over-Ext: {row['over_ext_pct']:.1f}%)<br>
        <b>Traffic GSAA_pos / 100:</b> {traffic_str}
    </div>
    """

    reb_str = f"{row['rebound_control_pct']:.1f}%" if pd.notna(row.get("rebound_control_pct", np.nan)) else "Run full model"
    p2_html = f"""
    <div class="pillar-card" style="border-top-color: #059669;">
        <h5>2. Athletic Shot-Stopping ({row['p2_shotstopping_pct']:.0f}th pct | Wt: {weights[1]*100:.0f}%)</h5>
        <b>Post-Shot GSAA_exec:</b> {row['reflex_gsaa']:+.2f} ({row['reflex_gsaa_per_100']:+.2f} / 100)<br>
        <b>Total Net GSAA:</b> {row['net_gsaa']:+.2f}<br>
        <b>Shots Faced / Goals:</b> {int(row['shots_faced'])} / {int(row['actual_goals'])}<br>
        <b>Rebound Control %:</b> {reb_str}
    </div>
    """

    claim_str = f"{row['cross_claim_pct']:.1f}%" if pd.notna(row.get("cross_claim_pct", np.nan)) else "Run full model"
    sweep_str = f"{row['sweeper_opa_per_match']:.2f} / match" if pd.notna(row.get("sweeper_opa_per_match", np.nan)) else "Run full model"
    dist_str = f"{row['avg_def_action_dist']:.1f} yds" if pd.notna(row.get("avg_def_action_dist", np.nan)) else "Run full model"
    p3_pct = f"{row['p3_box_command_pct']:.0f}th pct" if pd.notna(row.get("p3_box_command_pct", np.nan)) else "Pending"
    p3_html = f"""
    <div class="pillar-card" style="border-top-color: #7c3aed;">
        <h5>3. Box & Space Command ({p3_pct} | Wt: {weights[2]*100:.0f}%)</h5>
        <b>Cross / Aerial Claim %:</b> {claim_str}<br>
        <b>Sweeper Actions (OPA):</b> {sweep_str}<br>
        <b>Avg Def. Action Distance:</b> {dist_str}
    </div>
    """

    press_str = f"{row['pressured_pass_pct']:.1f}%" if pd.notna(row.get("pressured_pass_pct", np.nan)) else "Run full model"
    prog_str = f"{row['prog_passes_per_match']:.2f} / match" if pd.notna(row.get("prog_passes_per_match", np.nan)) else "Run full model"
    long_str = f"{row['long_ball_acc_pct']:.1f}%" if pd.notna(row.get("long_ball_acc_pct", np.nan)) else "Run full model"
    launch_str = f"{row['launch_rate_pct']:.1f}%" if pd.notna(row.get("launch_rate_pct", np.nan)) else "Run full model"
    p4_pct = f"{row['p4_distribution_pct']:.0f}th pct" if pd.notna(row.get("p4_distribution_pct", np.nan)) else "Pending"
    p4_html = f"""
    <div class="pillar-card" style="border-top-color: #d97706;">
        <h5>4. Build-Up & Distribution ({p4_pct} | Wt: {weights[3]*100:.0f}%)</h5>
        <b>Pressured Pass %:</b> {press_str}<br>
        <b>Progressive Passes:</b> {prog_str}<br>
        <b>Long-Ball Accuracy:</b> {long_str}<br>
        <b>Open-Play Launch Rate:</b> {launch_str}
    </div>
    """

    if stacked:
        st.markdown(p1_html + p2_html + p3_html + p4_html, unsafe_allow_html=True)
    else:
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown(p1_html + p3_html, unsafe_allow_html=True)
        with p_col2:
            st.markdown(p2_html + p4_html, unsafe_allow_html=True)


def plot_four_pillar_radar(gk_row, comp_row=None):
    labels = ["1. Spatial\nPositioning", "2. Athletic\nShot-Stopping", "3. Box & Space\nCommand", "4. Build-Up &\nDistribution"]
    vals_1 = [
        gk_row.get("p1_positioning_pct", 50),
        gk_row.get("p2_shotstopping_pct", 50),
        gk_row.get("p3_box_command_pct", 50) if pd.notna(gk_row.get("p3_box_command_pct", np.nan)) else 0,
        gk_row.get("p4_distribution_pct", 50) if pd.notna(gk_row.get("p4_distribution_pct", np.nan)) else 0,
    ]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals_1 += vals_1[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.4, 5.0), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.plot(angles, vals_1, color="#0284c7", linewidth=2.4, label=gk_row["goalkeeper"])
    ax.fill(angles, vals_1, color="#0284c7", alpha=0.22)

    if comp_row is not None:
        vals_2 = [
            comp_row.get("p1_positioning_pct", 50),
            comp_row.get("p2_shotstopping_pct", 50),
            comp_row.get("p3_box_command_pct", 50) if pd.notna(comp_row.get("p3_box_command_pct", np.nan)) else 0,
            comp_row.get("p4_distribution_pct", 50) if pd.notna(comp_row.get("p4_distribution_pct", np.nan)) else 0,
        ]
        vals_2 += vals_2[:1]
        ax.plot(angles, vals_2, color="#d97706", linewidth=2.2, linestyle="--", label=comp_row["goalkeeper"])
        ax.fill(angles, vals_2, color="#d97706", alpha=0.14)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=8, color="#64748b")
    ax.set_title("4-Pillar Scout Card Percentiles (0–100)", pad=18, fontweight="bold", color="#0f172a")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), fontsize=8.5, frameon=True)
    return fig


def build_interactive_quadrant(rankings_df, spotlight_gks=None):
    cols = [
        "goalkeeper", "archetype", "gsaa_pos_per_100", "reflex_gsaa_per_100",
        "shots_faced", "matches_played", "overall_scout_grade", "net_gsaa", "optimal_align_pct",
    ]
    plot_df = rankings_df[cols].copy()
    for num_col in ["gsaa_pos_per_100", "reflex_gsaa_per_100", "overall_scout_grade", "net_gsaa", "optimal_align_pct"]:
        plot_df[num_col] = pd.to_numeric(plot_df[num_col], errors="coerce").fillna(0.0).round(2)
    plot_df["shots_faced"] = pd.to_numeric(plot_df["shots_faced"], errors="coerce").fillna(0).astype(int)
    plot_df["matches_played"] = pd.to_numeric(plot_df["matches_played"], errors="coerce").fillna(0).astype(int)

    # Give y-axis 2 additional units of headroom above and below data range
    y_min = float(plot_df["reflex_gsaa_per_100"].min()) - 2.0
    y_max = float(plot_df["reflex_gsaa_per_100"].max()) + 2.0
    y_scale = alt.Scale(domain=[y_min, y_max])

    if spotlight_gks:
        plot_df["is_spotlight"] = plot_df["goalkeeper"].isin(spotlight_gks)
    else:
        top_names = set(plot_df.head(6)["goalkeeper"])
        plot_df["is_spotlight"] = plot_df["goalkeeper"].isin(top_names)

    records = plot_df.to_dict(orient="records")
    spot_records = plot_df[plot_df["is_spotlight"]].to_dict(orient="records")

    if hasattr(alt, "selection_point"):
        archetype_sel = alt.selection_point(fields=["archetype"], bind="legend")
    else:
        archetype_sel = alt.selection_multi(fields=["archetype"], bind="legend")

    domain_order = [a for a in ARCHETYPE_DESCRIPTIONS.keys() if a in plot_df["archetype"].unique()]
    color_range = [ARCHETYPE_DESCRIPTIONS[a][0] for a in domain_order]

    vline = (
        alt.Chart(alt.Data(values=[{"x": 0.0}]))
        .mark_rule(color="#94a3b8", strokeDash=[5, 5], strokeWidth=1.4)
        .encode(x="x:Q")
    )
    hline = (
        alt.Chart(alt.Data(values=[{"y": 0.0}]))
        .mark_rule(color="#94a3b8", strokeDash=[5, 5], strokeWidth=1.4)
        .encode(y=alt.Y("y:Q", scale=y_scale))
    )

    points = (
        alt.Chart(alt.Data(values=records))
        .mark_circle(stroke="#ffffff", strokeWidth=1.2)
        .encode(
            x=alt.X(
                "gsaa_pos_per_100:Q",
                title="Pre-Shot Spatial Positioning: Positional GSAA / 100 Shots",
            ),
            y=alt.Y(
                "reflex_gsaa_per_100:Q",
                title="Post-Shot Execution: Reflex GSAA / 100 Shots",
                scale=y_scale,
            ),
            size=alt.Size(
                "shots_faced:Q",
                title="Shots Faced",
                scale=alt.Scale(range=[70, 420]),
                legend=alt.Legend(orient="bottom"),
            ),
            color=alt.Color(
                "archetype:N",
                title="Goalkeeper Archetype (Click Legend to Highlight)",
                scale=alt.Scale(domain=domain_order, range=color_range),
                legend=alt.Legend(orient="top"),
            ),
            opacity=alt.condition(archetype_sel, alt.value(0.86), alt.value(0.10)),
            tooltip=[
                alt.Tooltip("goalkeeper:N", title="Goalkeeper"),
                alt.Tooltip("archetype:N", title="Archetype"),
                alt.Tooltip("overall_scout_grade:Q", title="Tactical Fit Grade", format=".1f"),
                alt.Tooltip("gsaa_pos_per_100:Q", title="Positional GSAA / 100", format="+.2f"),
                alt.Tooltip("reflex_gsaa_per_100:Q", title="Reflex GSAA / 100", format="+.2f"),
                alt.Tooltip("net_gsaa:Q", title="Net Total GSAA", format="+.2f"),
                alt.Tooltip("optimal_align_pct:Q", title="Optimal Align %", format=".1f"),
                alt.Tooltip("shots_faced:Q", title="Shots Faced", format=","),
                alt.Tooltip("matches_played:Q", title="Matches Played", format=","),
            ],
        )
    )
    points = points.add_params(archetype_sel) if hasattr(points, "add_params") else points.add_selection(archetype_sel)

    labels = (
        alt.Chart(alt.Data(values=spot_records))
        .mark_text(align="left", baseline="middle", dx=8, dy=-6, fontSize=11, fontWeight="bold", color="#0f172a")
        .encode(
            x="gsaa_pos_per_100:Q",
            y=alt.Y("reflex_gsaa_per_100:Q", scale=y_scale),
            text="goalkeeper:N",
            opacity=alt.condition(archetype_sel, alt.value(1.0), alt.value(0.10)),
        )
    )

    chart = (
        (vline + hline + points + labels)
        .properties(
            height=470,
            title="Goalkeeper Archetype Quadrant Map (Hover Points · Click Legend · Scroll to Zoom)",
        )
        .interactive()
    )
    return chart


def plot_geometry_simulator(
    shot_x,
    shot_y,
    depth,
    drift,
    occlusion,
    shot_dist,
    shot_angle_deg,
    bisector_error,
    base_xg,
    pos_xg,
):
    fig, (ax, ax_curve) = plt.subplots(
        1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # PANEL 1: StatsBomb Half-Pitch & Angle Bisector Geometry (120 x 80)
    ax.set_facecolor("#ecfdf5")

    x_min = min(92.0, float(shot_x) - 6.0)
    ax.plot([x_min, 120.0, 120.0, x_min], [6.0, 6.0, 74.0, 74.0], color="#0f172a", linewidth=1.8)
    ax.add_patch(patches.Rectangle((102.0, 18.0), 18.0, 44.0, fill=False, edgecolor="#0f172a", linewidth=1.5))
    ax.add_patch(patches.Rectangle((114.0, 30.0), 6.0, 20.0, fill=False, edgecolor="#0f172a", linewidth=1.3))
    ax.scatter([108.0], [40.0], color="#0f172a", s=22, zorder=3)
    arc = patches.Arc((108.0, 40.0), width=20.0, height=20.0, angle=0, theta1=127, theta2=233, color="#0f172a", linewidth=1.3)
    ax.add_patch(arc)
    ax.add_patch(patches.Rectangle((120.0, 36.0), 1.8, 8.0, facecolor="#cbd5e1", edgecolor="#0f172a", linewidth=2.2, zorder=4))

    p1 = np.array([120.0, 36.0])
    p2 = np.array([120.0, 44.0])
    shot = np.array([float(shot_x), float(shot_y)])
    v1, v2 = p1 - shot, p2 - shot
    u1, u2 = v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)
    b_vec = (u1 + u2) / np.linalg.norm(u1 + u2)
    b_perp = np.array([-b_vec[1], b_vec[0]])

    bisector_goal_pt = shot + ((120.0 - shot_x) / b_vec[0]) * b_vec
    ideal_gk = shot + (((120.0 - depth) - shot_x) / b_vec[0]) * b_vec
    actual_gk = ideal_gk + drift * b_perp

    cone = patches.Polygon([shot, p1, p2], closed=True, facecolor="#0284c7", alpha=0.14, edgecolor="none", zorder=2)
    ax.add_patch(cone)
    ax.plot([shot[0], p1[0]], [shot[1], p1[1]], color="#0284c7", linestyle=":", linewidth=1.3, zorder=3)
    ax.plot([shot[0], p2[0]], [shot[1], p2[1]], color="#0284c7", linestyle=":", linewidth=1.3, zorder=3)

    ax.plot(
        [shot[0], bisector_goal_pt[0]],
        [shot[1], bisector_goal_pt[1]],
        color="#0284c7",
        linestyle="--",
        linewidth=1.8,
        label="True Angle Bisector",
        zorder=4,
    )

    if abs(drift) > 0.05:
        ax.plot(
            [ideal_gk[0], actual_gk[0]],
            [ideal_gk[1], actual_gk[1]],
            color="#dc2626",
            linestyle="-",
            linewidth=2.2,
            label=f"Lateral Drift ({drift:+.2f} yds)",
            zorder=5,
        )

    for i in range(int(occlusion)):
        frac = 0.32 + 0.14 * i
        lat_shift = (-0.55 if i % 2 == 0 else 0.55) * (1.0 + 0.15 * i)
        def_pt = shot + frac * (ideal_gk - shot) + lat_shift * b_perp
        ax.scatter(
            [def_pt[0]], [def_pt[1]],
            s=115, c="#64748b", edgecolors="#ffffff", linewidth=1.4,
            label="Occluding Defender" if i == 0 else "",
            zorder=5,
        )

    ax.scatter([shot[0]], [shot[1]], s=155, c="#0f172a", edgecolors="#ffffff", linewidth=1.6, label="Shooter", zorder=6)
    ax.scatter([ideal_gk[0]], [ideal_gk[1]], s=135, facecolors="none", edgecolors="#0284c7", linewidth=2.2, label="Optimal Bisector Spot", zorder=6)

    gk_color = "#059669" if bisector_error <= 0.25 else ("#d97706" if bisector_error <= 2.0 else "#dc2626")
    ax.scatter([actual_gk[0]], [actual_gk[1]], s=175, c=gk_color, edgecolors="#ffffff", linewidth=1.8, label="Simulated GK Position", zorder=7)

    ax.set_title(
        f"Angle: {shot_angle_deg:.1f}° | Dist: {shot_dist:.1f} yds | Bisector Error: {bisector_error:.2f} yds",
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax.set_xlim(x_min, 123.0)
    ax.set_ylim(6.0, 74.0)
    ax.set_aspect("equal")
    ax.set_xlabel("Pitch X (Yards — Goal Line at 120)", fontweight="bold", color="#0f172a")
    ax.set_ylabel("Pitch Y (Yards — Goal Center at 40)", fontweight="bold", color="#0f172a")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff")

    # PANEL 2: Exact Logistic Sensitivity Curve (-5.0 to +5.0 yds drift)
    ax_curve.set_facecolor("#f8fafc")
    drift_grid = np.linspace(-5.0, 5.0, 250)
    logit_base = (0.06 * shot_angle_deg) - (0.14 * shot_dist) - (0.12 * occlusion) + 0.25
    depth_pen = 0.10 * (max(0.0, depth - 3.0) ** 2)

    prob_grid = []
    for d_val in drift_grid:
        cand_gk = ideal_gk + d_val * b_perp
        cand_w = cand_gk - shot
        cand_err = abs(cand_w[0] * b_vec[1] - cand_w[1] * b_vec[0])
        cand_logit = logit_base + 0.25 * (cand_err ** 1.5) + depth_pen
        prob_grid.append(1.0 / (1.0 + np.exp(-cand_logit)))
    prob_grid = np.array(prob_grid)

    ax_curve.plot(drift_grid, prob_grid, color="#0284c7", linewidth=2.4, label="Simulated Positional P(Goal)")
    ax_curve.axhline(base_xg, color="#64748b", linestyle=":", linewidth=1.4, label=f"Baseline Pre-Shot xG ({base_xg:.3f})")
    ax_curve.axvspan(-0.25, 0.25, color="#059669", alpha=0.12, label="Optimal Alignment (±0.25y)")
    ax_curve.scatter(
        [drift], [pos_xg],
        color=gk_color, s=115, zorder=5, edgecolors="#ffffff", linewidth=1.5,
        label=f"Current GK ({pos_xg:.3f})",
    )

    ax_curve.set_title("Positional P(Goal) Sensitivity vs. Lateral Drift", fontweight="bold", color="#0f172a", pad=10)
    ax_curve.set_xlabel("GK Lateral Drift off Bisector (Yards)", fontweight="bold", color="#0f172a")
    ax_curve.set_ylabel("Simulated Positional P(Goal)", fontweight="bold", color="#0f172a")
    ax_curve.set_ylim(0.0, min(1.0, max(0.65, float(np.max(prob_grid)) * 1.12)))
    ax_curve.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax_curve.legend(loc="upper center", fontsize=8.0, frameon=True, facecolor="#ffffff")

    plt.tight_layout()
    return fig


# ==============================================================================
# SIDEBAR: NAVIGATION, TACTICAL MODEL PRESETS & CUSTOM WEIGHT SLIDERS
# ==============================================================================
st.sidebar.title("⚽ Navigation & Filters")
page = st.sidebar.radio("Select View:", PAGES)

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Tactical Model & Pillar Weights")
st.sidebar.caption("Click a pro soccer tactical system or fine-tune the sliders below. Weights auto-normalize to 100%.")

for p_name in TACTICAL_PRESETS.keys():
    btn_type = "primary" if st.session_state.selected_preset == p_name else "secondary"
    st.sidebar.button(
        p_name,
        key=f"btn_{p_name}",
        width="stretch",
        type=btn_type,
        on_click=apply_preset,
        args=(p_name,),
    )

with st.sidebar.expander("🎚️ Adjust Custom Pillar Weights", expanded=True):
    raw_w1 = st.slider("1. Spatial Positioning (GSAA_pos)", 0, 100, key="w_p1", step=5)
    raw_w2 = st.slider("2. Athletic Shot-Stopping", 0, 100, key="w_p2", step=5)
    raw_w3 = st.slider("3. Box & Space Command", 0, 100, key="w_p3", step=5)
    raw_w4 = st.slider("4. Build-Up & Distribution", 0, 100, key="w_p4", step=5)

raw_total = raw_w1 + raw_w2 + raw_w3 + raw_w4
if raw_total == 0:
    norm_weights = (0.25, 0.25, 0.25, 0.25)
else:
    norm_weights = (raw_w1 / raw_total, raw_w2 / raw_total, raw_w3 / raw_total, raw_w4 / raw_total)

matched_preset = "Custom Tactical Model"
matched_desc = "Custom coach/scout weight configuration."
for p_name, p_info in TACTICAL_PRESETS.items():
    if (raw_w1, raw_w2, raw_w3, raw_w4) == p_info["weights"]:
        matched_preset = p_name
        matched_desc = p_info["desc"]
        break

st.sidebar.caption(
    f"**Normalized Weights:** Pos {norm_weights[0]*100:.0f}% | Stop {norm_weights[1]*100:.0f}% | "
    f"Box {norm_weights[2]*100:.0f}% | Dist {norm_weights[3]*100:.0f}%"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filter & Statistical Settings")
min_shots = st.sidebar.slider("Minimum Shots Faced Filter:", 1, 300, 100)
zone_filter = st.sidebar.selectbox("Angle Zone Filter:", ["All", "Central", "Wide/Tight"])

comp_filter = None
if has_comp_col:
    all_comps = sorted(df["competition_name"].dropna().unique().tolist())
    comp_filter = st.sidebar.multiselect(
        "Competition / League Filter:",
        options=all_comps,
        default=all_comps,
    )

use_eb_shrinkage = st.sidebar.checkbox(
    "Stabilize Percentiles (Empirical Bayes)",
    value=True,
    help="Shrinks small-sample rate metrics toward the cohort mean (k=50 shots) before computing 0–100 percentile ranks.",
)

sort_choice = st.sidebar.selectbox(
    "Leaderboard Sort Metric:",
    options=["overall_scout_grade", "total_gsaa", "gsaa_pos_per_100", "net_gsaa", "optimal_align_pct"],
    format_func=lambda x: {
        "overall_scout_grade": "Tactical Fit Grade (0–100)",
        "total_gsaa": "Total Positional GSAA (Paper Default)",
        "gsaa_pos_per_100": "Positional GSAA / 100 Shots",
        "net_gsaa": "Net Total GSAA (Positioning + Reflexes)",
        "optimal_align_pct": "Optimal Alignment % (≤ 0.25 yds)",
    }[x],
)

if not has_full_card:
    st.sidebar.info(
        "Running in Shot-Data Mode (Pillars 1 & 2 active). Run `build_complete_gk_scout_model.py` "
        "to generate `goalkeeper_complete_scout_card.csv` and unlock Pillars 3 & 4."
    )

rankings_df = compute_rankings(
    df,
    scout_card_raw,
    min_shots,
    zone_filter=zone_filter,
    comp_filter=comp_filter,
    sort_metric=sort_choice,
    weights=norm_weights,
    use_eb_shrinkage=use_eb_shrinkage,
)

st.title("⚽ Goalkeeper Scouting Platform")
st.caption("Pre-Shot Spatial Positioning (GSAA_pos) + Shot-Stopping Execution + Box Command + Build-Up Distribution | StatsBomb Open Data")

st.markdown(f"""
    <div class="tactical-pill">
        <strong>Active Tactical Lens:</strong> {matched_preset} &nbsp;|&nbsp;
        <strong>Weights:</strong> Positioning <b>{norm_weights[0]*100:.0f}%</b> ·
        Shot-Stopping <b>{norm_weights[1]*100:.0f}%</b> ·
        Box Command <b>{norm_weights[2]*100:.0f}%</b> ·
        Distribution <b>{norm_weights[3]*100:.0f}%</b><br>
        <span style="font-size: 0.85rem; color: #334155;">{matched_desc}</span>
    </div>
""", unsafe_allow_html=True)


# ==============================================================================
# PAGE 0: COMPLETE 4-PILLAR SCOUT CARD
# ==============================================================================
if page == PAGES[0]:
    if rankings_df.empty:
        st.warning("No goalkeepers match the current shot or competition filter.")
    else:
        c_sel1, c_sel2, c_sel3 = st.columns([2, 1, 2])
        with c_sel2:
            order_mode = st.selectbox("Dropdown Order:", ["Tactical Fit Rank", "Alphabetical (A–Z)"])
        gk_list = sorted(rankings_df["goalkeeper"].unique()) if order_mode == "Alphabetical (A–Z)" else rankings_df["goalkeeper"].tolist()
        with c_sel1:
            selected_gk = st.selectbox("Select Target Goalkeeper:", gk_list)
        with c_sel3:
            compare_gk = st.selectbox("Overlay Comparison Goalkeeper (Optional):", ["None"] + [g for g in gk_list if g != selected_gk])

        gk_row = rankings_df[rankings_df["goalkeeper"] == selected_gk].iloc[0]
        comp_row = rankings_df[rankings_df["goalkeeper"] == compare_gk].iloc[0] if compare_gk != "None" else None

        if comp_row is not None:
            split_left, split_right = st.columns(2, gap="large")

            with split_left:
                render_gk_dossier_banner(
                    gk_row,
                    role_tag="Target Goalkeeper · 360° Dossier",
                    radar_badge=("Blue Solid", "#e0f2fe", "#0369a1"),
                    compact=True,
                )
                render_four_pillar_cards(gk_row, norm_weights, stacked=True)

            with split_right:
                render_gk_dossier_banner(
                    comp_row,
                    role_tag="Comparison Goalkeeper · 360° Dossier",
                    radar_badge=("Amber Dashed", "#fef3c7", "#b45309"),
                    compact=True,
                )
                render_four_pillar_cards(comp_row, norm_weights, stacked=True)

            st.markdown("---")
            _, center_radar_col, _ = st.columns([1, 1.35, 1])
            with center_radar_col:
                fig = plot_four_pillar_radar(gk_row, comp_row)
                st.pyplot(fig)
                plt.close(fig)

        else:
            render_gk_dossier_banner(gk_row, role_tag="360° Recruitment Dossier", compact=False)

            left_col, right_col = st.columns([1.15, 1.85])
            with left_col:
                fig = plot_four_pillar_radar(gk_row, None)
                st.pyplot(fig)
                plt.close(fig)

            with right_col:
                render_four_pillar_cards(gk_row, norm_weights, stacked=False)


# ==============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ==============================================================================
elif page == PAGES[1]:
    st.subheader("League Positional & Tactical Fit Leaderboard")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Shots Analyzed", f"{len(df):,}" if not df.empty else "0")
    col2.metric("Goalkeepers Evaluated", f"{len(rankings_df):,}")
    col3.metric("Optimal Alignment Rate", f"{(df['bisector_dist'] <= 0.25).mean()*100:.1f}%" if not df.empty else "N/A")
    col4.metric("Severe Drift Rate", f"{(df['bisector_dist'] > 2.0).mean()*100:.1f}%" if not df.empty else "N/A")
    col5.metric("Over-Extension Rate", f"{(df['gk_depth'] > 3.0).mean()*100:.1f}%" if not df.empty else "N/A")

    if not rankings_df.empty:
        f_col1, f_col2 = st.columns([1.3, 1.2])
        with f_col1:
            archetype_filter = st.multiselect(
                "Filter by Goalkeeper Archetype:",
                options=["Complete Elite", "Tactical Organizer", "Athletic Rescuer", "High-Risk Target"],
                default=["Complete Elite", "Tactical Organizer", "Athletic Rescuer", "High-Risk Target"],
            )

        arch_filtered_df = rankings_df[rankings_df["archetype"].isin(archetype_filter)].copy()

        with f_col2:
            available_gks = sorted(arch_filtered_df["goalkeeper"].unique().tolist())
            spotlight_gks = st.multiselect(
                "Spotlight Specific Goalkeepers (Labels & Filter):",
                options=available_gks,
                default=[],
                placeholder="Leave blank to label top 6, or pick goalkeepers...",
            )

        isolate_spotlight = False
        if spotlight_gks:
            isolate_spotlight = st.checkbox(
                f"Show only selected {len(spotlight_gks)} goalkeeper(s) on chart & leaderboard",
                value=False,
            )

        display_df = (
            arch_filtered_df[arch_filtered_df["goalkeeper"].isin(spotlight_gks)]
            if (spotlight_gks and isolate_spotlight)
            else arch_filtered_df
        )

        if not display_df.empty:
            quad_chart = build_interactive_quadrant(display_df, spotlight_gks=spotlight_gks)
            st.altair_chart(quad_chart, width="stretch")

        show_cols = [
            "goalkeeper", "archetype", "overall_scout_grade", "matches_played", "shots_faced",
            "total_gsaa", "gsaa_pos_per_100", "reflex_gsaa", "net_gsaa", "optimal_align_pct",
        ]
        if has_full_card:
            show_cols += ["cross_claim_pct", "sweeper_opa_per_match", "pressured_pass_pct"]
        show_cols = [c for c in show_cols if c in display_df.columns]

        st.dataframe(display_df[show_cols], width="stretch", hide_index=True)


# ==============================================================================
# PAGE 2: GOALKEEPER DEEP DIVE PROFILE
# ==============================================================================
elif page == PAGES[2]:
    if not rankings_df.empty:
        selected_gk = st.selectbox("Select Goalkeeper:", rankings_df["goalkeeper"].tolist())
        gk_data = df[df["goalkeeper"] == selected_gk].copy()
        if comp_filter and "competition_name" in gk_data.columns:
            gk_data = gk_data[gk_data["competition_name"].isin(comp_filter)]
        gk_rank = rankings_df[rankings_df["goalkeeper"] == selected_gk].iloc[0]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tactical Fit Grade", f"{gk_rank['overall_scout_grade']:.1f} / 100")
        m2.metric("Shots / Goals", f"{int(gk_rank['shots_faced']):,} / {int(gk_rank['actual_goals']):,}")
        m3.metric("Total GSAA_pos", f"{gk_rank['total_gsaa']:+.2f}", delta=f"{gk_rank['gsaa_pos_per_100']:+.2f} / 100")
        m4.metric("Post-Shot Reflex GSAA", f"{gk_rank['reflex_gsaa']:+.2f}", delta=f"Net: {gk_rank['net_gsaa']:+.2f}")
        m5.metric("Avg Bisector / Depth", f"{gk_rank['avg_bisector_error']:.2f}y / {gk_rank['avg_depth']:.2f}y")

        col_p1, col_p2 = st.columns([3, 2])
        with col_p1:
            fig, ax = plt.subplots(figsize=(9, 5.8))
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#f8fafc")
            ax.plot([70, 120, 120, 70, 70], [0, 0, 80, 80, 0], color="#cbd5e1", linewidth=1.5)
            ax.plot([102, 102, 120, 120], [18, 62, 62, 18], color="#cbd5e1", linestyle="--", linewidth=1.2)
            ax.plot([120, 120], [36, 44], color="#0f172a", linewidth=5, label="Goal Line")

            saves = gk_data[gk_data["is_goal"] == 0]
            goals = gk_data[gk_data["is_goal"] == 1]
            ax.scatter(saves["shot_x"], saves["shot_y"], c="#94a3b8", label=f"Non-Goal ({len(saves)})", s=38, alpha=0.45)
            ax.scatter(gk_data["gk_x"], gk_data["gk_y"], c="#059669", label="GK Position", marker="^", s=38, alpha=0.55)
            ax.scatter(goals["shot_x"], goals["shot_y"], c="#dc2626", label=f"Goal Conceded ({len(goals)})", s=85, marker="X")

            ax.set_xlim(70, 122)
            ax.set_ylim(5, 75)
            ax.set_title(f"Shot & Positioning Map: {selected_gk}", fontweight="bold")
            ax.legend(loc="upper left", fontsize=8.5)
            st.pyplot(fig)
            plt.close(fig)

        with col_p2:
            gk_zone = gk_data.groupby("angle_zone").agg(
                shots=("is_goal", "count"),
                goals=("is_goal", "sum"),
                bisector_err=("bisector_dist", "mean"),
                avg_depth=("gk_depth", "mean"),
                gsaa_pos=("positional_gsaa", "sum"),
            ).reset_index()
            gk_zone["gsaa_per_100"] = (gk_zone["gsaa_pos"] / gk_zone["shots"]) * 100
            st.markdown("##### Angle Zone Breakdown")
            st.dataframe(gk_zone, width="stretch", hide_index=True)


# ==============================================================================
# PAGE 3: TACTICAL RISK DRIVERS & MODEL VALIDATION
# ==============================================================================
elif page == PAGES[3]:
    st.subheader("Tactical Risk Drivers & Out-of-Fold Validation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC AUC (OOF)", "0.807")
    m2.metric("Log Loss (OOF)", "0.262")
    m3.metric("Brier Score (OOF)", "0.075")
    m4.metric("Depth vs GSAA_pos (r)", f"{df['gk_depth'].corr(df['positional_gsaa']):.3f}" if not df.empty else "-0.281")

    if not df.empty:
        bins = [0.00, 0.25, 0.50, 1.00, 2.00, 5.00]
        labels = ["(0.00, 0.25]", "(0.25, 0.50]", "(0.50, 1.00]", "(1.00, 2.00]", "(2.00, 5.00]"]
        df_b = df.copy()
        df_b["bisector_bin"] = pd.cut(df_b["bisector_dist"], bins=bins, labels=labels, include_lowest=True)
        bin_tbl = df_b.groupby("bisector_bin", observed=False).agg(
            shots=("is_goal", "count"),
            goals=("is_goal", "sum"),
            goal_rate_pct=("is_goal", lambda x: x.mean() * 100),
            mean_xg=("pre_shot_xg", "mean"),
            mean_p_goal=("model_goal_prob", "mean"),
            mean_shap=("shap_bisector_impact", "mean"),
        ).reset_index()
        st.dataframe(bin_tbl, width="stretch", hide_index=True)


# ==============================================================================
# PAGE 4: INTERACTIVE GEOMETRY SIMULATOR
# ==============================================================================
elif page == PAGES[4]:
    st.subheader("Interactive Angle Bisector & Positional xG Simulator")
    st.caption(
        "Real-time analytical logistic sensitivity surface for exploring how bisector drift, depth, and defender occlusion "
        "shift goal probability (illustrative coaching aid, separate from the 5-fold calibrated XGBoost model)."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        shot_x = st.slider("Shot X (Yards):", 70.0, 118.0, 105.0, step=0.5)
        shot_y = st.slider("Shot Y (Yards):", 10.0, 70.0, 30.0, step=0.5)
    with c2:
        depth = st.slider("GK Depth off Goal Line (Yards):", 0.5, 12.0, 3.0, step=0.25)
        drift = st.slider("GK Lateral Drift off Bisector (Yards):", -5.0, 5.0, 1.2, step=0.1)
    with c3:
        occlusion = st.slider("Defender Occlusion Count:", 0, 4, 1, step=1)

    p1, p2, shot = np.array([120.0, 36.0]), np.array([120.0, 44.0]), np.array([shot_x, shot_y])
    shot_dist = np.hypot(120.0 - shot_x, 40.0 - shot_y)
    v1, v2 = p1 - shot, p2 - shot
    shot_angle_deg = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)))
    u1, u2 = v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2)
    b_vec = (u1 + u2) / np.linalg.norm(u1 + u2)
    b_perp = np.array([-b_vec[1], b_vec[0]])
    ideal_gk = shot + (((120.0 - depth) - shot_x) / b_vec[0]) * b_vec
    actual_gk = ideal_gk + drift * b_perp
    w_vec = actual_gk - shot
    bisector_error = abs(w_vec[0] * b_vec[1] - w_vec[1] * b_vec[0])

    logit_base = (0.06 * shot_angle_deg) - (0.14 * shot_dist) - (0.12 * occlusion) + 0.25
    base_xg = 1.0 / (1.0 + np.exp(-logit_base))

    drift_pen = 0.25 * (bisector_error ** 1.5)
    depth_pen = 0.10 * (max(0.0, depth - 3.0) ** 2)
    logit_pos = logit_base + drift_pen + depth_pen
    pos_xg = 1.0 / (1.0 + np.exp(-logit_pos))

    xg_drift_only = 1.0 / (1.0 + np.exp(-(logit_base + drift_pen)))
    xg_depth_only = 1.0 / (1.0 + np.exp(-(logit_base + depth_pen)))
    gsaa_pos = base_xg - pos_xg
    gsaa_pos_100 = gsaa_pos * 100.0
    risk_ratio = pos_xg / max(base_xg, 1e-6)

    gk_dist_from_shooter = max(np.dot(ideal_gk - shot, b_vec), 0.5)
    cone_half_width = gk_dist_from_shooter * np.tan(np.radians(shot_angle_deg / 2.0))
    cone_full_width = 2.0 * cone_half_width
    gk_reach_half = 1.35

    def calc_cone_coverage(lat_offset):
        c_left = max(-cone_half_width, lat_offset - gk_reach_half)
        c_right = min(cone_half_width, lat_offset + gk_reach_half)
        return min(100.0, (max(0.0, c_right - c_left) / max(cone_full_width, 1e-6)) * 100.0)

    cov_actual = calc_cone_coverage(drift)
    cov_optimal = calc_cone_coverage(0.0)
    cov_diff = cov_actual - cov_optimal

    if bisector_error <= 0.25:
        align_tier = "Optimal Zone (≤0.25y)"
        align_delta_color = "normal"
    elif bisector_error <= 2.0:
        align_tier = "Moderate Drift (0.25–2.0y)"
        align_delta_color = "off"
    else:
        align_tier = "Severe Drift (>2.0y)"
        align_delta_color = "inverse"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Baseline Pre-Shot xG",
        f"{base_xg:.3f}",
        delta="Optimal Bisector (0.00y)",
        delta_color="off",
    )
    m2.metric(
        "Simulated Positional P(Goal)",
        f"{pos_xg:.3f}",
        delta=f"{gsaa_pos:+.3f} GSAA_pos",
    )
    m3.metric(
        "Positional GSAA / 100 Shots",
        f"{gsaa_pos_100:+.1f}",
        delta=f"{risk_ratio:.2f}x baseline xG",
    )
    m4.metric(
        "Bisector Alignment Error",
        f"{bisector_error:.2f} yds",
        delta=align_tier,
        delta_color=align_delta_color,
    )
    m5.metric(
        "Effective Cone Coverage",
        f"{cov_actual:.1f}%",
        delta=f"{cov_diff:+.1f}% vs. bisector",
    )

    d1, d2, d3 = st.columns(3)
    d1.metric(
        "Lateral Drift xG Impact",
        f"{(xg_drift_only - base_xg)*100:+.1f} pp",
        delta=f"Drift: {drift:+.2f} yds",
        delta_color="inverse" if abs(drift) > 0.25 else "off",
    )
    d2.metric(
        "Line Depth xG Impact",
        f"{(xg_depth_only - base_xg)*100:+.1f} pp",
        delta=f"Depth: {depth:.2f} yds (Opt ≤3.0y)",
        delta_color="inverse" if depth > 3.0 else "off",
    )
    d3.metric(
        "Shot Angle / Distance",
        f"{shot_angle_deg:.1f}° / {shot_dist:.1f} yds",
        delta=f"Occlusion: {occlusion} defender(s)",
        delta_color="off",
    )

    fig_sim = plot_geometry_simulator(
        shot_x=shot_x,
        shot_y=shot_y,
        depth=depth,
        drift=drift,
        occlusion=occlusion,
        shot_dist=shot_dist,
        shot_angle_deg=shot_angle_deg,
        bisector_error=bisector_error,
        base_xg=base_xg,
        pos_xg=pos_xg,
    )
    st.pyplot(fig_sim)
    plt.close(fig_sim)


# ==============================================================================
# PAGE 5: EXPORT CENTER
# ==============================================================================
elif page == PAGES[5]:
    st.subheader("Export Tactical-Weighted Scout Card & Datasets")
    if not rankings_df.empty:
        safe_preset = matched_preset.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")
        st.download_button(
            f"Download Scout Card CSV ({matched_preset})",
            rankings_df.to_csv(index=False),
            f"gk_scout_card_{safe_preset}.csv",
            "text/csv",
        )
        st.download_button(
            "Download Shot-Level Spatial Dataset CSV",
            df.to_csv(index=False),
            "goalkeeper_shot_analysis_jsa.csv",
            "text/csv",
        )
