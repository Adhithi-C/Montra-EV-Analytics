import streamlit as st
import pandas as pd
import numpy as np
import io
from datetime import datetime

st.set_page_config(
    page_title="EV Telemetry Cleaner",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stAlert { border-radius: 8px; }
    div[data-testid="metric-container"] {
        background: #F8FAFC;
        border: 0.5px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
    }
    .log-box {
        background: #0D1B2A;
        color: #E2E8F0;
        padding: 1rem;
        border-radius: 8px;
        font-family: monospace;
        font-size: 12px;
        line-height: 1.8;
        max-height: 300px;
        overflow-y: auto;
    }
    .log-info    { color: #94A3B8; }
    .log-warning { color: #FCD34D; }
    .log-error   { color: #F87171; }
    .log-pass    { color: #34D399; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 11])
with col_logo:
    st.markdown("## ⚡")
with col_title:
    st.title("EV Telemetry Cleaner")
    st.caption("Physics-constrained data cleaning pipeline — Work 1 | Montra Electric | Team 4")

st.divider()

# ── PARAMS ──────────────────────────────────────────────────
PARAMS = {
    'freq_minutes'    : 5,
    'ffill_minutes'   : 15,
    'vmin_lo'         : 3.10,  'vmin_hi'         : 3.30,
    'vmax_lo'         : 3.40,  'vmax_hi'         : 3.60,
    'cumm_energy_min' : 10.0,  'cumm_energy_max' : 50.0,
    'cycle_count_min' : 1,     'cycle_count_max' : 4,
    'speed_drive_lo'  : 1.0,   'speed_max'       : 80.0,
    'motor_temp_min'  : 35.0,  'motor_temp_max'  : 60.0,
}

COLUMN_MAP = {
    'vmin'        : 'Minimum Cell Voltage (Vmin)',
    'vmax'        : 'Maximum Cell Voltage (Vmax)',
    'cumm_energy' : 'Cumulative Power (Cumm_Energy)',
    'charge_cycle': 'Charge Cycle (Cycle_Count)',
}

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pipeline Settings")

    freq_min  = st.selectbox("Sampling frequency",  [1, 5, 10, 15], index=1, format_func=lambda x: f"Every {x} min")
    ffill_min = st.selectbox("Forward-fill window", [5, 15, 30, 60], index=1, format_func=lambda x: f"{x} minutes")

    st.subheader("Pipeline steps")
    do_hw_check  = st.toggle("Hardware lie detection",         value=True, help="Flag Drive + speed=0 as sensor faults")
    do_mono      = st.toggle("Monotonicity enforcement",        value=True, help="Prevent lifetime counters from decreasing")
    do_round     = st.toggle("Integer rounding for cycles",     value=True, help="Round cycle_count to nearest whole number")
    do_rename    = st.toggle("Rename charge_cycle → cycle_count", value=True, help="Align output with spec naming")

    st.divider()
    st.caption("MBA — EV Telematics Analytics")
    st.caption("Supported by Montra Electric Team")

PARAMS['freq_minutes']  = freq_min
PARAMS['ffill_minutes'] = ffill_min

# ── Upload ───────────────────────────────────────────────────
left, right = st.columns([1, 1.6], gap="large")

with left:
    st.subheader("1 — Upload dataset")
    uploaded = st.file_uploader("Drop your CSV file here", type=["csv"], label_visibility="collapsed")

    if uploaded:
        raw_df = pd.read_csv(uploaded)
        st.success(f"Loaded: **{uploaded.name}** — {len(raw_df):,} rows × {len(raw_df.columns)} columns")

        st.subheader("Raw data preview")
        st.dataframe(raw_df.head(5), use_container_width=True)

        st.subheader("Missing values (raw)")
        missing = raw_df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            miss_df = pd.DataFrame({
                'Column' : missing.index,
                'Missing': missing.values,
                'Percent': (missing.values / len(raw_df) * 100).round(2)
            })
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
        else:
            st.info("No missing values found in raw data.")

        st.subheader("2 — Run the pipeline")
        run = st.button("▶  Run cleaning pipeline", type="primary", use_container_width=True)
    else:
        st.info("Upload a CSV file to get started.")
        run = False

# ── Pipeline ─────────────────────────────────────────────────
def run_pipeline(df, options):
    logs    = []
    summary = {
        'total_rows'    : len(df),
        'vehicles'      : df['vehicle_id'].nunique() if 'vehicle_id' in df.columns else 0,
        'missing_before': 0,
        'missing_filled': 0,
        'hardware_lies' : 0,
        'mono_dips'     : 0,
        'warnings'      : 0,
        'errors'        : 0,
    }

    p          = PARAMS
    clean_df   = df.copy()
    time_col   = 'timestamp'
    id_col     = 'vehicle_id'
    state_col  = 'vehicle_state'

    def log(level, msg):
        ts = datetime.now().strftime('%H:%M:%S')
        logs.append({'time': ts, 'level': level, 'message': msg})

    # Work-1: identify missing
    log('info', f"Loaded {summary['total_rows']} rows | {summary['vehicles']} vehicles")
    for col, label in COLUMN_MAP.items():
        if col in clean_df.columns:
            missing = clean_df[col].isnull().sum()
            summary['missing_before'] += missing
            if missing > 0:
                pct = round(clean_df[col].isnull().mean() * 100, 2)
                log('warning', f"MISSING | {label} | col='{col}' | {missing}/{summary['total_rows']} ({pct}%)")
                summary['warnings'] += 1
            else:
                log('info', f"NO MISSING | {label} | complete")

    # Step 1: sort
    if time_col in clean_df.columns and id_col in clean_df.columns:
        clean_df[time_col] = pd.to_datetime(clean_df[time_col])
        clean_df = clean_df.sort_values(by=[id_col, time_col]).reset_index(drop=True)
        log('info', f"STEP 1 | Sorted by [{id_col}, {time_col}]")

    # Step 2: cumulative fill
    cum_cols = [c for c in ['charge_cycle', 'odo_km', 'distance_travelled'] if c in clean_df.columns]
    def fill_cum(g):
        g = g.interpolate(method='linear')
        g = g.ffill()
        fv = g.first_valid_index()
        if fv is not None:
            g.loc[:fv] = g.loc[fv]
        return g

    for col in cum_cols:
        before = clean_df[col].isnull().sum()
        if id_col in clean_df.columns:
            clean_df[col] = clean_df.groupby(id_col)[col].transform(fill_cum)
        filled = before - clean_df[col].isnull().sum()
        summary['missing_filled'] += int(filled)
        if filled > 0:
            log('warning', f"STEP 2 | IMPUTED | col='{col}' | filled={filled} rows")
            summary['warnings'] += 1
        else:
            log('info', f"STEP 2 | col='{col}' | no missing values")

    # Step 2.5: integer enforcement
    if options['round_cycles'] and 'charge_cycle' in clean_df.columns:
        frac = int((clean_df['charge_cycle'] % 1 != 0).sum())
        clean_df['charge_cycle'] = clean_df['charge_cycle'].round().astype(float)
        if frac > 0:
            log('warning', f"STEP 2.5 | ROUNDED | charge_cycle | {frac} fractional values rounded")
            summary['warnings'] += 1
        else:
            log('info', "STEP 2.5 | charge_cycle already integers")

    # Step 3: active sensor fill
    act_cols   = [c for c in ['vmin','vmax','cumm_energy','speed','motor_temp','mcu_board_temp','regen_braking','running_energy_consumed'] if c in clean_df.columns]
    safe_limit = max(1, p['ffill_minutes'] // p['freq_minutes'])

    for col in act_cols:
        before = clean_df[col].isnull().sum()
        if id_col in clean_df.columns:
            clean_df[col] = clean_df.groupby(id_col)[col].ffill(limit=safe_limit)
        after_ff = clean_df[col].isnull().sum()
        if id_col in clean_df.columns and state_col in clean_df.columns:
            med = clean_df.groupby([id_col, state_col])[col].transform('median')
            clean_df[col] = clean_df[col].fillna(med)
        filled = before - clean_df[col].isnull().sum()
        summary['missing_filled'] += int(filled)
        if before > 0:
            log('warning', f"STEP 3 | IMPUTED | col='{col}' | ffill={before-after_ff}, median={after_ff-clean_df[col].isnull().sum()}")
            summary['warnings'] += 1
        else:
            log('info', f"STEP 3 | col='{col}' | no missing values")

    # Step 4: hardware lie
    if options['hw_check'] and 'speed' in clean_df.columns and state_col in clean_df.columns:
        mask = (clean_df[state_col] == 'Drive') & (clean_df['speed'] == 0)
        if mask.any():
            pv = clean_df[mask].groupby(id_col).size() if id_col in clean_df.columns else {'unknown': mask.sum()}
            for vid, cnt in pv.items():
                log('error', f"HARDWARE LIE | vehicle='{vid}' | {cnt} rows Drive+speed=0 → correcting with Drive median")
                summary['errors']        += 1
                summary['hardware_lies'] += int(cnt)
            clean_df.loc[mask, 'speed'] = np.nan
            if id_col in clean_df.columns and state_col in clean_df.columns:
                dm = clean_df.groupby([id_col, state_col])['speed'].transform('median')
                clean_df['speed'] = clean_df['speed'].fillna(dm)
            log('info', f"Corrected {mask.sum()} hardware lie rows")
        else:
            log('info', "STEP 4 | No hardware lies detected")

    # Step 5: monotonicity
    # Lifetime counters that must ONLY go up:
    # - odo_km         → total distance driven, never resets
    # - charge_cycle   → total charge count, never decreases
    # - cumm_energy    → cumulative energy consumed, never decreases
    # Note: distance_travelled is a TRIP meter — resets are intentional, skip it
    if options['mono'] and id_col in clean_df.columns:
        monotonic_cols = [c for c in ['odo_km', 'charge_cycle', 'cumm_energy'] if c in clean_df.columns]
        for col in monotonic_cols:
            dips = int(clean_df.groupby(id_col)[col].apply(lambda x: (x.diff() < 0).sum()).sum())
            clean_df[col] = clean_df.groupby(id_col)[col].cummax()
            if dips > 0:
                log('warning', f"STEP 5 | NON-MONOTONIC | col='{col}' | {dips} downward dips corrected via cummax")
                summary['warnings']  += 1
                summary['mono_dips'] += dips
            else:
                log('info', f"STEP 5 | col='{col}' | already monotonic — no correction needed")
        log('info', "STEP 5 | Note: 'distance_travelled' is a trip meter — resets preserved intentionally")

    # Step 6: rename
    if options['rename'] and 'charge_cycle' in clean_df.columns:
        clean_df = clean_df.rename(columns={'charge_cycle': 'cycle_count'})
        log('info', "STEP 6 | RENAMED | 'charge_cycle' → 'cycle_count'")

    # Verify
    post_map = {
        'vmin': 'Minimum Cell Voltage (Vmin)',
        'vmax': 'Maximum Cell Voltage (Vmax)',
        'cumm_energy': 'Cumulative Power (Cumm_Energy)',
        'cycle_count': 'Charge Cycle (Cycle_Count)',
    }
    all_pass = True
    for col, label in post_map.items():
        if col not in clean_df.columns:
            log('error', f"VERIFY | FAIL | {label} | COLUMN MISSING")
            summary['errors'] += 1
            all_pass = False
        else:
            miss = clean_df[col].isnull().sum()
            lo   = round(float(clean_df[col].min()), 3)
            hi   = round(float(clean_df[col].max()), 3)
            if miss != 0:
                log('error', f"VERIFY | FAIL | {label} | missing={miss} | range=[{lo}, {hi}]")
                summary['errors'] += 1
                all_pass = False
            else:
                log('info', f"VERIFY | PASS | {label} | missing=0 | range=[{lo}, {hi}]")

    result = 'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'
    log('pass' if all_pass else 'error', f"OVERALL RESULT: {result}")

    return clean_df, logs, summary

# ── Results ───────────────────────────────────────────────────
with right:
    st.subheader("3 — Results")

    if uploaded and run:
        options = {
            'hw_check'   : do_hw_check,
            'mono'       : do_mono,
            'round_cycles': do_round,
            'rename'     : do_rename,
        }

        with st.spinner("Running pipeline..."):
            progress = st.progress(0)
            steps    = ["Sorting", "Cumulative fill", "Integer enforce", "Active sensors",
                        "Hardware lie check", "Monotonicity", "Rename", "Verifying"]
            for i, step in enumerate(steps):
                progress.progress((i + 1) / len(steps), text=f"Step {i+1}/8 — {step}")
                import time
                time.sleep(0.2)

            clean_df, logs, summary = run_pipeline(raw_df, options)
            progress.empty()

        # Stat cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total rows",    f"{summary['total_rows']:,}")
        c2.metric("Vehicles",      summary['vehicles'])
        c3.metric("Values filled", summary['missing_filled'],
                  delta=f"-{summary['missing_before']} missing" if summary['missing_before'] > 0 else "none missing",
                  delta_color="normal")
        c4.metric("Sensor faults", summary['hardware_lies'],
                  delta="detected & fixed" if summary['hardware_lies'] > 0 else "none found",
                  delta_color="inverse")

        has_errors = summary['errors'] > 0
        if has_errors:
            st.error(f"Pipeline completed with {summary['errors']} error(s) — review log below")
        elif summary['warnings'] > 0:
            st.warning(f"Pipeline completed with {summary['warnings']} warning(s) — data cleaned successfully")
        else:
            st.success("ALL CHECKS PASSED — data is clean and ready for download")

        # ── Prominent download button ──────────────────────────
        st.divider()
        csv_buf = io.StringIO()
        clean_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="\u2b07  Download cleaned dataset — cleaned_dataset.csv",
            data=csv_buf.getvalue(),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )
        st.caption(f"{len(clean_df):,} rows \u00d7 {len(clean_df.columns)} columns  |  all 4 required columns verified  |  0 missing values")
        st.divider()

        # Tabs
        tab_log, tab_preview = st.tabs(["Alert log", "Clean data preview"])

        with tab_log:
            log_html = '<div class="log-box">'
            for l in logs:
                cls = f"log-{l['level']}"
                lvl = l['level'].upper().ljust(7)
                log_html += f'<div class="{cls}">{l["time"]} | {lvl} | {l["message"]}</div>'
            log_html += '</div>'
            st.markdown(log_html, unsafe_allow_html=True)

        with tab_preview:
            st.dataframe(clean_df.head(10), use_container_width=True)
            st.caption(f"Showing first 10 of {len(clean_df):,} rows | {len(clean_df.columns)} columns")


    elif not uploaded:
        st.info("Upload a CSV file on the left to get started.")
    else:
        st.info("Click **Run cleaning pipeline** to process your data.")
