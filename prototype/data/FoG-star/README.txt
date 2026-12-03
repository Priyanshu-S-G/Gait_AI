FoG-STAR Dataset – README

Title: FoG-STAR: Freezing of Gait Severity, Tasks, Activities, and Ratings
Version: 3.0

The FoG-STAR dataset provides synchronized multi-sensor inertial recordings, video-based annotations, and clinical metadata from 22 individuals with Parkinson’s disease (PD). The dataset is designed to support research on gait analysis, freezing of gait (FoG) detection, severity assessment, and the development of wearable-based monitoring algorithms.
All data are shared in standard, accessible formats and accompanied by scripts to facilitate reuse and reproducibility.

1. DATASET OVERVIEW

Participants: 22 individuals with PD
Tasks: Seven structured motor tasks, including straight walking, turning, sit-to-stand transitions, and dual-task conditions
IMUs: 4 wearable sensors placed on:
	- ankleL (Left ankle)
	- ankleR (Right ankle)
	- lower back (L3–L5 region)
	- wrist (Most-affected wrist)
Sampling rate: 60 Hz
Recorded signals (per IMU):
	- Tri-axial accelerometer (g)
	- Tri-axial gyroscope (deg/s)

Annotations derived from synchronized video (10 fps) include FoG episodes, FoG severity scores, activity labels, and task identifiers.

2. FILE STRUCTURE

2.1 sensor_data.csv
This file contains sample-level inertial data and annotations.

Variable		Description

timestamp		Sensor timestamp (ms) at 60 Hz sampling
Sensor signals		Format: [position]_[sensor]_[axis]. Positions = ankleL, ankleR, back, wrist; Sensor = acc (g), gyro (°/s); Axis = x,y,z
activity		Activity label (1–7)
fog			Binary FoG label (0 = no FoG, 1 = FoG)
fog_severity		Ordinal indicator of episode-level FoG Severity based on three established manifestations (1 = shuffling, 2 = trembling, 3 = akinesia)
subjectID		Participant identifier (1-22)
sessionID		Experimental session identifier (usually 1, but >1 if multiple recordings were needed)
taskID			Task identifier (1–7)

2.2 clinical_data.csv
Contains participant-level demographic and clinical metadata.

Variable		Description

subjectID		subject ID (1–22), matches sensor_data.csv
age			Age in years
gender			Gender(M/F)
disease_duration	Disease duration (Years since PD diagnosis)
h_y			Hoehn & Yahr stage  (0–5, higher = more advanced PD)
updrs_iii		MDS-UPDRS Part III (0–76, higher = worse motor impairment)
fog_q			Freezing of Gait Questionnaire (FoG-Q) (0–24, higher = more severe FoG)
moca			Montreal Cognitive Assessment (MoCA)  (0–30, lower = worse cognition)
fes_i			Falls Efficacy Scale–Internationa (FES-I) (16–64, higher = more fear of falling)
pdq_8			Parkinson’s Disease Questionnaire–8 (PDQ-8) (0–32, higher = poorer QoL)

2.3 FoG_Star_Analytics.ipynb
Example Python utilities for generating statistical summaries and visualizations.

2.4 fogstar_environment.yaml
Conda environment specification with the required Phyton version and libraries to execute the scripts.

3. ANNOTATION SCHEMA

All annotations were produced by expert raters using synchronized video recordings.

Activity labels (activity):
	1: Walk
	2: Sit
	3: Stand
	4: Sit-to-stand
	5: Stand-to-sit
	6: Turn-right
	7: Turn-left

FoG labels (fog):
	0: No FoG
	1: FoG

Severity labels (fog_severity):
	1: Shuffling
	2: Trembling
	3: Akinesia

Task identifier (taskID):
	1: Timed Up-and-Go
	2: Stand 1min
	3: Walk back/forth
	4: Walk+Doorway
	5: Walk+Water
	6: Walk+Count
	7: 360° turn

4. SUPPORTING SCRIPTS AND SOFTWARE ENVIRONMENT

Basic scripts are provided to support data access and visualization. They enable users to:
	- Load and visualize IMU signals
	- Plot FoG annotations aligned with sensor data
	- Compute basic descriptive statistics
	- Extract example gait features (optional templates)

All scripts are consolidated in the FoG_Star_Analytics.ipynb notebook, and a Conda environment specification is provided in fogstar_environment.yaml to ensure reproducibility.

Execution environment:
The scripts can be executed using the following environment and libraries:
	- Python 3.12.12
	- Pandas 2.2.2
	- NumPy 2.0.2
	- Matplotlib 3.10.0

5. CITATION

If you use the FoG-STAR dataset in your research, please cite:

- Borzi, L. et al.. Freezing of gait detection: The effect of sensor type, position, activities, datasets, and machine learning model. Journal of Parkinson’s Disease, 15(1), 163-181.
- Demrozi, F. et al. "A low-cost wireless body area network for human activity recognition in healthy life and medical applications." IEEE Transactions on Emerging Topics in Computing 11, no. 4 (2023): 839-850.

6. LICENSE

This dataset is released under the license indicated on the Zenodo record. Please review applicable terms before use.