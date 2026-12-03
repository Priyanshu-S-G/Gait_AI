import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

# Ensure prototype root is in path for module imports
_PROTOTYPE_DIR = Path(__file__).resolve().parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from biomechanics.biomechanics_page import render_biomechanics_page
from replay.replay_page import render_replay_page

st.set_page_config(page_title='Gait Guard AI | Lab Prototype', page_icon='🦿', layout='wide')
st.title('🦿 Gait Guard AI')
st.caption('Wearable gait inertial signal analysis · Lab demonstration prototype')

# ---------------------------------------------------------
# CONSTANTS & DAPHNET CONFIGURATION
# ---------------------------------------------------------
DAPHNET_SAMPLING_RATE = 64  # Hz, documented by Bächlin et al. (2010)
DAPHNET_CHANNELS = [
    'time_ms',
    'ankle_fwd', 'ankle_vert', 'ankle_lat',
    'thigh_fwd', 'thigh_vert', 'thigh_lat',
    'trunk_fwd', 'trunk_vert', 'trunk_lat',
    'annotation'
]

SENSOR_PRESETS = {
    'Ankle (shank) - 3 axes [Cols 1-3]': ['ankle_fwd', 'ankle_vert', 'ankle_lat'],
    'Thigh (above knee) - 3 axes [Cols 4-6]': ['thigh_fwd', 'thigh_vert', 'thigh_lat'],
    'Trunk (hip) - 3 axes [Cols 7-9]': ['trunk_fwd', 'trunk_vert', 'trunk_lat'],
    'All 3 sensor locations - 9 axes': [
        'ankle_fwd', 'ankle_vert', 'ankle_lat',
        'thigh_fwd', 'thigh_vert', 'thigh_lat',
        'trunk_fwd', 'trunk_vert', 'trunk_lat'
    ],
    'Custom sensor selection': []
}

# ---------------------------------------------------------
# CACHED LOADERS & GENERATORS
# ---------------------------------------------------------
@st.cache_data
def make_demo(n=2400, seed=7):
    """Generates synthetic 3-axis accelerometer data (50 Hz). Purely for pipeline demonstration."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 50.0
    y = np.zeros(n, dtype=int)
    for start in range(500, n - 100, 650):
        y[start:start + 70] = 1
    x = np.sin(2 * np.pi * 1.8 * t) + 0.12 * rng.normal(size=n)
    z = 0.6 * np.sin(2 * np.pi * 1.8 * t + 0.7) + 0.12 * rng.normal(size=n)
    a = 0.4 * np.sin(2 * np.pi * 1.1 * t + 1.2) + 0.12 * rng.normal(size=n)
    for i in np.where(y == 1)[0]:
        x[i] = 0.25 * np.sin(2 * np.pi * 4.5 * t[i]) + 0.35 * rng.normal()
        z[i] = 0.18 * np.sin(2 * np.pi * 5.2 * t[i]) + 0.3 * rng.normal()
        a[i] = 0.15 * np.sin(2 * np.pi * 3.8 * t[i]) + 0.3 * rng.normal()
    return pd.DataFrame({'time_s': t, 'acc_x': x, 'acc_y': a, 'acc_z': z, 'label': y})

def locate_daphnet_directory():
    """Finds the local directory containing DAPHNET text files."""
    candidates = [
        Path(__file__).parent / "data" / "daphnet" / "dataset_fog_release" / "dataset",
        Path(__file__).parent / "data" / "daphnet" / "dataset",
        Path(__file__).parent / "data" / "daphnet",
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob("S*R*.txt")):
            return c
    return None

@st.cache_data
def scan_daphnet_recordings(data_dir_str: str):
    """Scans available DAPHNET files and reports FoG event distribution."""
    data_dir = Path(data_dir_str)
    files = sorted(list(data_dir.glob("S*R*.txt")))
    recordings_info = []
    for f in files:
        # Fast header/annotation check
        try:
            # Read only annotation column (index 10)
            ann = pd.read_csv(f, sep=r'\s+', header=None, usecols=[10]).to_numpy().ravel()
            n_samples = len(ann)
            n_unannotated = int(np.sum(ann == 0))
            n_normal = int(np.sum(ann == 1))
            n_fog = int(np.sum(ann == 2))
            # Count distinct FoG bouts
            is_fog = (ann == 2).astype(int)
            fog_bouts = int(np.sum((is_fog[1:] == 1) & (is_fog[:-1] == 0)) + (1 if is_fog[0] == 1 else 0))
            recordings_info.append({
                'filename': f.name,
                'path': str(f),
                'samples': n_samples,
                'unannotated': n_unannotated,
                'normal': n_normal,
                'fog_samples': n_fog,
                'fog_bouts': fog_bouts,
                'subject': f.stem[:3],
                'run': f.stem[3:]
            })
        except Exception:
            continue
    return recordings_info

@st.cache_data
def load_daphnet_file(file_path: str):
    """Loads a raw DAPHNET text file into a structured DataFrame."""
    df = pd.read_csv(file_path, sep=r'\s+', header=None)
    df.columns = DAPHNET_CHANNELS[:df.shape[1]]
    df['time_s'] = df['time_ms'] / 1000.0
    return df

# ---------------------------------------------------------
# FEATURE EXTRACTION & WINDOWING
# ---------------------------------------------------------
def window_features(df, signal_cols, label_col, window, step, exclude_val=None, positive_val=1):
    """
    Extracts summary features per window.
    - If exclude_val is provided (e.g. 0 in DAPHNET), drops any window containing unannotated samples.
    - Labels a window positive if ANY sample inside the window matches positive_val.
    """
    rows = []
    labels = []
    starts = []
    arr = df[signal_cols].apply(pd.to_numeric, errors='coerce').to_numpy()
    lab = pd.to_numeric(df[label_col], errors='coerce').fillna(0).to_numpy().astype(int)
    
    for start in range(0, len(df) - window + 1, step):
        seg_lab = lab[start:start + window]
        if exclude_val is not None and np.any(seg_lab == exclude_val):
            continue
        seg = arr[start:start + window]
        if not np.isfinite(seg).all():
            continue
        
        row = []
        for j in range(len(signal_cols)):
            s = seg[:, j]
            # 6 standard time-domain statistical features per channel
            row.extend([
                np.mean(s),
                np.std(s),
                np.min(s),
                np.max(s),
                np.sqrt(np.mean(s * s)),
                np.mean(np.abs(np.diff(s)))
            ])
        rows.append(row)
        labels.append(int(np.any(seg_lab == positive_val)))
        starts.append(start)
        
    return np.asarray(rows), np.asarray(labels), np.asarray(starts)

# ---------------------------------------------------------
# LEAKAGE-FREE SPLITTING
# ---------------------------------------------------------
def split_chronological(X, y, starts, test_ratio=0.3, purge_windows=2):
    """
    Splits time series chronologically and purges boundary windows to eliminate overlap leakage.
    Train windows are strictly before test windows, separated by an overlap purge gap.
    """
    n = len(y)
    split_idx = int(n * (1.0 - test_ratio))
    train_end = max(0, split_idx - purge_windows)
    test_start = split_idx
    itr = np.arange(0, train_end)
    ite = np.arange(test_start, n)
    return X[itr], X[ite], y[itr], y[ite], itr, ite

# ---------------------------------------------------------
# SIDEBAR CONTROLS & MODULE NAVIGATION
# ---------------------------------------------------------
with st.sidebar:
    st.header('Navigation')
    page = st.radio(
        'Select page',
        ['FoG Detection', 'DAPHNET Replay & Actuator', 'Biomechanics Reference'],
        index=0
    )
    st.divider()

if page == 'DAPHNET Replay & Actuator':
    render_replay_page()
    st.divider()
    st.caption('Gait Guard AI · Lab Demonstration Prototype · Research & educational use only · Not a medical device')
    st.stop()

if page == 'Biomechanics Reference':
    with st.sidebar:
        st.caption('Kinematics reference: Normal-gait lower-limb trajectories from OpenSim 4.6.')
    render_biomechanics_page()
    st.divider()
    st.caption('Gait Guard AI · Lab Demonstration Prototype · Research & educational use only · Not a medical device')
    st.stop()

daphnet_dir = locate_daphnet_directory()

with st.sidebar:
    st.header('Data source')
    source_options = ['Built-in simulated demo (Synthetic)']
    if daphnet_dir is not None:
        source_options.append('DAPHNET benchmark dataset (Real)')
    source_options.append('Upload custom CSV / TXT')
    
    source = st.radio('Choose input mode', source_options)
    st.divider()

# ---------------------------------------------------------
# DATA LOADING ACCORDING TO SOURCE
# ---------------------------------------------------------
is_synthetic = False
dataset_name = ""
dataset_description = ""
df = None
signal_cols = []
label_col = ""
time_col = ""
sample_rate = 50
exclude_val = None
positive_val = 1
split_strategy = "Contiguous chronological split (No overlap leakage)"
cross_run_test_df = None

if source == 'Built-in simulated demo (Synthetic)':
    is_synthetic = True
    dataset_name = "Built-in Simulated Demo"
    dataset_description = "Synthetic 3-axis accelerometer waveform with artificial periodic gait and toy freeze-like disturbances."
    df = make_demo()
    signal_cols = ['acc_x', 'acc_y', 'acc_z']
    label_col = 'label'
    time_col = 'time_s'
    sample_rate = 50
    exclude_val = None
    positive_val = 1
    
    with st.sidebar:
        st.subheader('Windowing & split')
        window_sec = st.slider('Window length (seconds)', 0.5, 4.0, 2.0, 0.5)
        overlap = st.slider('Window overlap (%)', 0, 90, 50, 10)
        split_strategy = st.selectbox(
            'Split strategy',
            ['Contiguous chronological split (No overlap leakage)', 'Random stratified split (Leaky baseline)']
        )

elif source == 'DAPHNET benchmark dataset (Real)':
    is_synthetic = False
    dataset_name = "DAPHNET Freezing of Gait Benchmark"
    dataset_description = "Tel Aviv Sourasky Medical Center / ETH Zurich clinical recordings (Bächlin et al., 2010). Wearable 3-axis accelerometers recorded at 64 Hz on Parkinson's disease patients."
    sample_rate = DAPHNET_SAMPLING_RATE
    exclude_val = 0   # 0: not part of experiment (sensors being installed/removed, pause, debriefing)
    positive_val = 2  # 2: freeze episode (1 is normal walking/turning)

    recordings = scan_daphnet_recordings(str(daphnet_dir))
    
    # Format options for display
    rec_display_map = {}
    for r in recordings:
        status_tag = f"{r['fog_bouts']} FoG events ({r['fog_samples']:,} samples)" if r['fog_samples'] > 0 else "0 FoG events (No freeze)"
        label = f"{r['filename']} — {r['subject']} Run {r['run']} [{status_tag}]"
        rec_display_map[label] = r

    with st.sidebar:
        st.subheader('DAPHNET recording')
        # Default to S01R01 if available
        default_idx = 0
        for i, lbl in enumerate(rec_display_map.keys()):
            if 'S01R01' in lbl:
                default_idx = i
                break
                
        selected_label = st.selectbox('Select recording', list(rec_display_map.keys()), index=default_idx)
        selected_rec = rec_display_map[selected_label]
        
        st.subheader('Sensor placement')
        preset = st.selectbox('Inertial sensor location', list(SENSOR_PRESETS.keys()), index=0)
        if preset == 'Custom sensor selection':
            avail_signals = [c for c in DAPHNET_CHANNELS if c not in ('time_ms', 'annotation')]
            signal_cols = st.multiselect('Select sensor axes', avail_signals, default=avail_signals[:3])
        else:
            signal_cols = SENSOR_PRESETS[preset]
            
        if not signal_cols:
            st.error('Select at least one sensor axis.')
            st.stop()

        st.subheader('Windowing parameters')
        window_sec = st.slider('Window length (seconds)', 0.5, 4.0, 2.0, 0.5)
        overlap = st.slider('Window overlap (%)', 0, 90, 50, 10)
        
        # Check if subject has companion runs for cross-recording split
        subject_runs = [r for r in recordings if r['subject'] == selected_rec['subject'] and r['filename'] != selected_rec['filename']]
        split_options = ['Contiguous chronological split (No overlap leakage)']
        if subject_runs:
            split_options.append('Cross-recording split (Train on this run, Test on companion run)')
        split_options.append('Random stratified split (Leaky baseline)')
        
        st.subheader('Evaluation split')
        split_strategy = st.selectbox('Split strategy', split_options)
        
        companion_rec = None
        if split_strategy == 'Cross-recording split (Train on this run, Test on companion run)':
            companion_labels = {f"{r['filename']} ({r['fog_bouts']} FoG events)": r for r in subject_runs}
            comp_choice = st.selectbox('Select companion test recording', list(companion_labels.keys()))
            companion_rec = companion_labels[comp_choice]

    df = load_daphnet_file(selected_rec['path'])
    label_col = 'annotation'
    time_col = 'time_s'
    
    if companion_rec is not None:
        cross_run_test_df = load_daphnet_file(companion_rec['path'])

else:  # Custom upload
    up = st.file_uploader('Upload CSV or whitespace-delimited TXT recording', type=['csv', 'txt'])
    if up is None:
        st.info('Upload a recorded gait sensor file. Expected: rows representing time samples, numeric sensor channels, and a label column.')
        st.stop()
    
    # Inspect content and parse
    try:
        content_preview = up.read(4096).decode('utf-8', errors='ignore')
        up.seek(0)
        sep = r'\s+' if (',' not in content_preview and '\t' not in content_preview) else (',' if ',' in content_preview else '\t')
        df = pd.read_csv(up, sep=sep, header=None if content_preview.splitlines()[0].replace(' ','').replace(',','').isdigit() else 'infer')
        if df.columns.dtype != 'object':
            df.columns = [f'col_{c}' for c in df.columns]
    except Exception as e:
        st.error(f'Could not read uploaded file: {e}')
        st.stop()

    is_synthetic = False
    dataset_name = f"Uploaded File: {up.name}"
    dataset_description = "User-supplied gait inertial recording."
    
    st.write('Preview of uploaded data', df.head(4))
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) < 2:
        st.error('Need at least one numeric sensor channel and one label column.')
        st.stop()

    with st.sidebar:
        label_col = st.selectbox('Label column', numeric, index=len(numeric) - 1)
        signal_options = [c for c in numeric if c != label_col]
        signal_cols = st.multiselect('Sensor signal channels', signal_options, default=signal_options[:min(3, len(signal_options))])
        time_candidates = [c for c in df.columns if str(c).lower() in ('time', 'time_s', 'time_ms', 'timestamp', 'seconds', 't')]
        time_col = st.selectbox('Time column', ['(row index)'] + time_candidates)
        sample_rate = st.number_input('Sampling rate (Hz)', min_value=1, max_value=2000, value=64)
        
        # Check unique labels to identify if it follows DAPHNET format (0,1,2) or standard binary (0,1)
        unique_labels = sorted(list(pd.to_numeric(df[label_col], errors='coerce').dropna().astype(int).unique()))
        st.caption(f"Detected label values in file: {unique_labels}")
        if set(unique_labels) == {0, 1, 2}:
            st.info("Detected 3-state labels (likely DAPHNET format): 0=setup/pause, 1=normal, 2=freeze.")
            exclude_val = 0
            positive_val = 2
        else:
            exclude_val = None
            positive_val = 1
            
        window_sec = st.slider('Window length (seconds)', 0.5, 4.0, 2.0, 0.5)
        overlap = st.slider('Window overlap (%)', 0, 90, 50, 10)
        split_strategy = st.selectbox(
            'Split strategy',
            ['Contiguous chronological split (No overlap leakage)', 'Random stratified split (Leaky baseline)']
        )

# ---------------------------------------------------------
# PROVENANCE & TASK DEFINITION DISPLAY
# ---------------------------------------------------------
if is_synthetic:
    st.warning(
        "⚠️ **SYNTHETIC DEMO MODE ACTIVE** — Using simulated mathematical waveforms. "
        "These data are NOT clinical recordings and cannot prove clinical efficacy or pre-onset prediction. "
        "Select 'DAPHNET benchmark dataset' in the sidebar to evaluate real Parkinson's patient data."
    )
else:
    st.success(
        f"✅ **REAL CLINICAL DATA LOADED: {dataset_name}**  \n"
        f"*{dataset_description}*  \n"
        f"**Sampling Rate:** {sample_rate} Hz | **Active Channels:** {', '.join(signal_cols)}  \n"
        f"**Ground Truth Semantics:** " + (
            "Label `0` = Excluded (unannotated/setup/pause); Label `1` = Normal walking/turns (Non-FoG, Class 0); Label `2` = Freezing episode (FoG, Class 1)."
            if exclude_val == 0 else "Binary reference labels: Class 0 = Non-FoG, Class 1 = FoG."
        )
    )

with st.expander("ℹ️ Scientific Task Definition: Concurrent FoG Detection vs Pre-Onset Prediction", expanded=False):
    st.markdown(
        """
        - **What this demonstration does (FoG Detection):** It detects whether an ongoing sliding window contains an active freezing event 
          based on the clinical video annotation.
        - **What this demonstration does NOT do (Pre-Onset Prediction):** It does **not** predict a freeze before it occurs. 
          Anticipatory pre-onset forecasting requires defining an explicit warning lead-time horizon (e.g. 1.0–3.0 s before motor arrest) 
          and shifting labels to the pre-freeze period. The standard DAPHNET annotations label active freeze events, not an anticipatory horizon.
        - **Data Leakage Notice:** When sliding windows overlap (e.g., 50% overlap), adjacent windows share raw accelerometer samples. 
          Random shuffling assigns overlapping segments to both train and test sets, artificially inflating accuracy. 
          The default **Contiguous Chronological Split** and **Cross-Recording Split** purge boundary windows to prevent this leakage.
        """
    )

# ---------------------------------------------------------
# WINDOWING & FEATURE EXTRACTION
# ---------------------------------------------------------
window = max(8, int(window_sec * sample_rate))
step = max(1, int(window * (1.0 - overlap / 100.0)))

X, y, starts = window_features(
    df, signal_cols, label_col, window, step,
    exclude_val=exclude_val, positive_val=positive_val
)

if len(X) < 10:
    st.error('Not enough valid windows generated. Check window size, overlap, or sensor selection.')
    st.stop()

if len(np.unique(y)) < 2:
    st.error(
        f"This recording contains only one class in the analyzed windows (FoG windows = {int(y.sum())} / {len(y)}). "
        "A binary classifier cannot be evaluated on a single class. "
        "Please select a recording with confirmed FoG events (e.g., S01R01, S01R02, S02R01, S03R01, S05R01)."
    )
    st.stop()

# ---------------------------------------------------------
# RECORDING OVERVIEW
# ---------------------------------------------------------
st.subheader('1. Recording & signal overview')
col_plot, col_stats = st.columns([2, 1])

with col_plot:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    if time_col == '(row index)' or time_col not in df.columns:
        xx = np.arange(len(df)) / sample_rate
        x_label = 'Time (seconds)'
    else:
        xx = pd.to_numeric(df[time_col], errors='coerce').to_numpy()
        x_label = 'Time (s)'
        
    for col in signal_cols[:min(3, len(signal_cols))]:
        ax.plot(xx, pd.to_numeric(df[col], errors='coerce'), label=col, linewidth=0.7)
        
    # Highlight raw positive regions if any
    raw_lab = pd.to_numeric(df[label_col], errors='coerce').fillna(0).to_numpy()
    fog_mask = (raw_lab == positive_val)
    if np.any(fog_mask):
        ax.fill_between(xx, ax.get_ylim()[0], ax.get_ylim()[1], where=fog_mask, color='red', alpha=0.18, label='Annotated FoG')

    ax.set_xlabel(x_label)
    ax.set_ylabel('Acceleration (mg / norm)')
    ax.legend(loc='upper right', ncol=min(4, len(signal_cols) + 1), fontsize='small')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with col_stats:
    st.metric('Total samples', f"{len(df):,}")
    if exclude_val is not None:
        unann_cnt = int(np.sum(raw_lab == exclude_val))
        st.metric('Excluded setup/pause samples', f"{unann_cnt:,} ({unann_cnt / len(df):.1%})")
    st.metric('Sensor channels used', len(signal_cols))
    st.metric('Valid windows created', f"{len(X):,}")
    st.metric('Positive (FoG) windows', f"{int(y.sum()):,} ({y.mean():.1%})")

# ---------------------------------------------------------
# MODEL TRAINING & EVALUATION (LEAKAGE-FREE)
# ---------------------------------------------------------
st.subheader('2. Baseline model evaluation (Random Forest)')

# Execute splitting strategy
purge_n = int(np.ceil(window / step))

if split_strategy == 'Cross-recording split (Train on this run, Test on companion run)' and cross_run_test_df is not None:
    Xtr, ytr, itr = X, y, np.arange(len(y))
    Xte, yte, ite_starts = window_features(
        cross_run_test_df, signal_cols, label_col, window, step,
        exclude_val=exclude_val, positive_val=positive_val
    )
    ite = np.arange(len(yte))
    starts_test = ite_starts
    st.info(f"Cross-recording split active: Trained on {len(Xtr)} windows ({int(ytr.sum())} FoG); Tested on separate recording with {len(Xte)} windows ({int(yte.sum())} FoG). Zero temporal leakage.")

elif split_strategy == 'Contiguous chronological split (No overlap leakage)':
    test_ratio = 0.30
    Xtr, Xte, ytr, yte, itr, ite = split_chronological(X, y, starts, test_ratio=test_ratio, purge_windows=purge_n)
    starts_test = starts[ite]
    st.info(
        f"Contiguous chronological split active: First {len(Xtr)} windows for Training, "
        f"last {len(Xte)} windows for Testing. Purged {purge_n} boundary windows to eliminate window-overlap leakage."
    )

else:  # Random stratified split (Leaky baseline)
    st.error(
        "⚠️ LEAKAGE WARNING: Random window splitting with overlapping windows leaks raw signal samples "
        "between train and test sets. Validation metrics shown under this mode are known to be artificially inflated."
    )
    Xtr, Xte, ytr, yte, itr, ite = train_test_split(
        X, y, np.arange(len(y)), test_size=0.25, random_state=42, stratify=y
    )
    starts_test = starts[ite]

# Check class distribution in splits
if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
    st.error(
        f"Selected split produced insufficient class representation (Train FoG: {int(ytr.sum())}/{len(ytr)}, Test FoG: {int(yte.sum())}/{len(yte)}). "
        "Freezing episodes are non-uniformly distributed across time in this recording. "
        "Try selecting 'Cross-recording split' or use a recording with continuous events (e.g., S01R01, S05R01)."
    )
    st.stop()

# Train Random Forest baseline
model = RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42, min_samples_leaf=2)
model.fit(Xtr, ytr)
pred = model.predict(Xte)
prob = model.predict_proba(Xte)[:, 1] if len(model.classes_) == 2 else np.zeros(len(Xte))

m1, m2, m3, m4 = st.columns(4)
m1.metric('Accuracy', f"{accuracy_score(yte, pred):.1%}")
m2.metric('Sensitivity / Recall', f"{recall_score(yte, pred, zero_division=0):.1%}")
m3.metric('Precision', f"{precision_score(yte, pred, zero_division=0):.1%}")
m4.metric('Test evaluation windows', f"{len(yte):,} ({int(yte.sum())} FoG)")

cm_col, info_col = st.columns([1, 1])
with cm_col:
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    fig_cm, ax_cm = plt.subplots(figsize=(3.5, 2.8))
    ConfusionMatrixDisplay(cm, display_labels=['Non-FoG', 'FoG']).plot(ax=ax_cm, colorbar=False, cmap='Blues')
    ax_cm.set_title('Test Set Confusion Matrix')
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

with info_col:
    st.markdown("#### Split integrity & methodology audit")
    st.markdown(
        f"- **Dataset Mode:** {'Synthetic Toy Data' if is_synthetic else 'Real DAPHNET Inertial Data'}  \n"
        f"- **Split Strategy:** `{split_strategy}`  \n"
        f"- **Overlap Leakage Purge:** `{purge_n} windows ({purge_n * (step / sample_rate):.2f} s gap)`  \n"
        f"- **Task Type:** Concurrent Window-Level FoG Detection  \n"
        f"- **Classifier:** Random Forest (150 trees, balanced weights, leaf $\ge$ 2)  \n"
    )

# ---------------------------------------------------------
# WINDOW-BY-WINDOW REPLAY
# ---------------------------------------------------------
st.subheader('3. Window-by-window replay')
if len(ite) > 0:
    idx = st.slider('Select test window index', 0, len(ite) - 1, 0)
    window_start_sec = starts_test[idx] / sample_rate
    risk = float(prob[idx])
    actual = int(yte[idx])
    predicted = int(pred[idx])
    
    r1, r2, r3 = st.columns(3)
    r1.metric('Model FoG probability', f"{risk:.1%}")
    r2.metric('Model decision', 'FoG detected' if predicted else 'Non-FoG walking')
    r3.metric('Clinical reference label', 'FoG event' if actual else 'Non-FoG walking')
    
    st.caption(
        f"Window start time: approx {window_start_sec:.2f} s. "
        "Replay inspects individual test windows to audit false positives and false negatives without temporal leakage."
    )

# ---------------------------------------------------------
# EXPORT PREDICTIONS
# ---------------------------------------------------------
export_df = pd.DataFrame({
    'window_start_sec': starts_test / sample_rate,
    'reference_label': yte,
    'predicted_label': pred,
    'predicted_probability': prob
})
st.download_button(
    'Download test window predictions CSV',
    export_df.to_csv(index=False).encode(),
    'gait_guard_test_predictions.csv',
    'text/csv'
)

st.divider()
st.caption('Gait Guard AI · Lab Demonstration Prototype · Research & educational use only · Not a medical device')
