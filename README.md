# 🧬 BioCell – 3D Cell Detection and Tracking During Development

**BioCell** is a computational framework designed to detect, localize, track, and analyse cells from 3D time-lapse microscopy data. The project focuses on studying cellular behaviour during development by combining image processing, deep learning, multi-frame tracking, and lineage reconstruction.

The system provides an integrated workflow for identifying cells across multiple time frames, maintaining their identities, detecting cell division events, reconstructing lineage relationships, and visualizing developmental patterns through an interactive interface.

---

## 🎯 Project Objectives

- Detect and localize cells in 3D microscopy images.
- Track individual cells across consecutive time frames.
- Maintain consistent cell identities throughout development.
- Identify cell division events and parent-daughter relationships.
- Reconstruct cell lineage structures.
- Provide interactive visualization and manual review facilities.
- Support scientific analysis and structured data export.

---

## ✨ Key Features

### 1. 3D Image Processing
- Loading and processing volumetric microscopy datasets.
- Handling time-series image data.
- Physical coordinate calibration using voxel dimensions.
- Image preprocessing and normalization.

### 2. Cell Detection
- Classical image-processing-based detection.
- Deep-learning-based 3D nucleus-centre detection.
- Detection of cell locations in volumetric images.
- Peak extraction and coordinate generation.

### 3. Multi-Frame Cell Tracking
- Candidate generation using spatial and temporal constraints.
- Multi-cue association using:
  - Spatial distance
  - Motion consistency
  - Intensity or appearance
  - Neighbourhood information
- Hungarian algorithm for optimal cell association.
- Track identity maintenance across frames.

### 4. Cell Division and Lineage Reconstruction
- Identification of cell division events.
- Parent-daughter relationship representation.
- Track ID, lineage ID, and generation management.
- Directed graph-based lineage representation.

### 5. Interactive Visualization
- Cell Explorer for inspecting individual cells.
- Lineage visualization using parent-daughter trees.
- Local family structure exploration.
- Manual review and quality-control functionality.
- Paired control and variant analysis workspace.

### 6. Scientific Analysis and Export
- Detection and tracking evaluation.
- Confidence-related information and quality-control analysis.
- Developmental comparison and lineage exploration.
- CSV and JSON export with supporting metadata.

---

## 🏗️ System Architecture

The BioCell workflow consists of the following major stages:

```text
       3D Time-Lapse Microscopy Data
                    |
                    ▼
           Data Loading (Zarr)
                    |
                    ▼
          Preprocessing & Calibration
                    |
                    ▼
              Cell Detection
             /             \
            ▼               ▼
    Classical Methods   Deep Learning
            \               /
             ▼             ▼
             3D Cell Localization
                    |
                    ▼
           Candidate Generation
                    |
                    ▼
          Multi-Cue Cost Calculation
                    |
                    ▼
            Hungarian Assignment
                    |
                    ▼
              Cell Tracking
                    |
                    ▼
             Division Detection
                    |
                    ▼
          Lineage Reconstruction
                    |
                    ▼
          Developmental Analysis
                    |
                    ▼
          Interactive Visualization
                    |
                    ▼
             CSV / JSON Export
```

---

## 🧠 Methodology

### 1. Physical Coordinate Calibration

Voxel coordinates are converted into physical coordinates using the voxel dimensions along the three axes.

\[
X=x\cdot s_x,\quad Y=y\cdot s_y,\quad Z=z\cdot s_z
\]

This ensures that spatial measurements account for differences in voxel dimensions.

### 2. Multi-Cue Association

The association cost between two cell observations is calculated using multiple factors:

\[
C_{ij}=w_dD_{ij}+w_mM_{ij}+w_iI_{ij}+w_nN_{ij}
\]

Where:
- \(D_{ij}\): Spatial distance cost
- \(M_{ij}\): Motion consistency cost
- \(I_{ij}\): Intensity or appearance cost
- \(N_{ij}\): Neighbourhood cost
- \(w_d,w_m,w_i,w_n\): Corresponding weights

### 3. Hungarian Assignment

The Hungarian algorithm is used to minimize the total association cost and establish cell correspondences between consecutive frames.

### 4. Lineage Reconstruction

Cell division is represented through parent-daughter relationships:

\[
P\rightarrow(D_1,D_2)
\]

The lineage structure is represented as a directed graph:

\[
G=(V,E)
\]

Where \(V\) represents cell observations or track entities and \(E\) represents temporal or parent-daughter relationships.

---

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| NumPy | Numerical computation |
| SciPy | Scientific computation and assignment algorithms |
| scikit-image | Image processing |
| PyTorch | Deep-learning-based detection |
| Zarr | Volumetric microscopy data storage |
| NetworkX | Lineage graph representation |
| Streamlit | Interactive web interface |
| Matplotlib | Scientific visualization |
| pytest | Automated testing |
| Git & GitHub | Version control and collaboration |

---

## 📊 Experimental Results

The learned 3D nucleus-centre detector was evaluated on reserved microscopy frames from the **C. elegans Sample18 dataset**.

The evaluation compared predicted cell centres with generated reference centres using one-to-one 3D matching.

| Evaluation Metric | Result |
|---|---:|
| Precision | 93.69% |
| Recall | 95.92% |
| F1-Score | 94.79% |

**Note:** These metrics represent cell-centre detection performance on the specified Sample18 evaluation data. They should not be interpreted as overall cell-tracking accuracy or as a biological validation result for zebrafish.

The final regression testing record documented **133 passing tests**.

---

## 🖥️ Interactive Application

The BioCell interface provides facilities for:

- Exploring detected cells.
- Inspecting cell tracks.
- Viewing parent-daughter lineage trees.
- Exploring local cell family structures.
- Reviewing and correcting analysis results.
- Comparing control and variant records.
- Exporting scientific results.

*Application screenshots can be added here.*

```text
![BioCell Interface](docs/images/biocell-interface.png)
```

---

## 📁 Project Structure

The project is organized into modular components for data processing, detection, tracking, lineage analysis, visualization, and testing.

```text
BioCell/
│
├── data/                  # Dataset and sample data
├── models/                # Trained model files
├── src/                   # Core implementation
│   ├── preprocessing/     # Image preprocessing
│   ├── detection/         # Cell detection
│   ├── tracking/          # Cell tracking and association
│   ├── lineage/           # Division and lineage analysis
│   └── analysis/          # Scientific analysis
│
├── app/                   # Interactive application
├── tests/                 # Automated tests
├── docs/                  # Documentation and figures
├── requirements.txt       # Python dependencies
└── README.md
```

*The structure above is a conceptual organization. Adjust directory names to match the actual repository.*

---

## 🚀 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/tanisha685/BioHub-biocell
cd BioCell
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run <YOUR_STREAMLIT_ENTRY_FILE>
```

Replace the entry-file placeholder with the actual Streamlit application filename in the repository.

---

## 🧪 Testing

BioCell uses automated regression tests to verify the functionality of its major components.

The test suite covers areas such as:

- Data loading and preprocessing.
- Cell detection and localization.
- Candidate generation and tracking.
- Division and lineage processing.
- Data validation and export.
- Application functionality.

Run the tests using:

```bash
pytest
```

The final project regression testing record documented 133 passing tests.

---

## 🔮 Future Scope

Potential directions for further development include:

1. **Improved Detection and Tracking:** Explore advanced deep-learning models for better performance in dense cellular regions.
2. **Confidence Calibration:** Improve uncertainty estimation for detection, tracking, and division events.
3. **Cross-Embryo Analysis:** Develop a common cell identity reference and developmental atlas.
4. **Advanced Division Analysis:** Study 3D division orientation and daughter-cell asymmetry.
5. **Developmental Abnormality Analysis:** Investigate developmental differences under genetic and environmental perturbations.
6. **Programmed Cell-Death Analysis:** Extend the system to identify programmed cell-death events.
7. **External Benchmarking:** Evaluate BioCell against established cell-tracking benchmarks and independently annotated datasets.
8. **Enhanced Visualization:** Improve 3D exploration and researcher-assisted correction workflows.

---


## 📄 License

Add the appropriate license before making the repository publicly available.
