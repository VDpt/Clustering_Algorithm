# Student Engagement Clustering — Eight Algorithms

An educational Python project that demonstrates eight clustering algorithms using a **simulated student-engagement dataset**.

> **Important:** `data/students.csv` is fictional practice data. It does not represent real students. Replace it only with lecturer-approved, anonymized data if your assignment requires real data.

## Algorithms included

| # | Algorithm | Family | Main idea |
|---|---|---|---|
| 1 | K-Means | Centroid-based | Assigns points to the nearest cluster centroid. |
| 2 | K-Medoids | Centroid/representative-based | Represents each cluster with an actual observation (medoid). |
| 3 | Agglomerative | Hierarchical | Bottom-up: repeatedly merges smaller groups. |
| 4 | Divisive (Bisecting K-Means) | Hierarchical | Top-down: repeatedly splits groups. This is a practical divisive example. |
| 5 | DBSCAN | Density-based | Finds dense regions and can label outliers as `-1`. |
| 6 | HDBSCAN | Density-based | Finds stable density-based groups across varying densities. |
| 7 | Gaussian Mixture Model (GMM) | Model/distribution-based | Models data as a mixture of Gaussian probability distributions. |
| 8 | Spectral Clustering | Graph-based | Uses similarities between observations represented as a graph. |

These families follow the clustering overview in Chapter Four, page 17.

## Project structure

```text
student-clustering-project/
├── algorithms/
│   ├── __init__.py
│   ├── common.py
│   ├── kmeans.py
│   ├── kmedoids.py
│   ├── agglomerative.py
│   ├── divisive.py
│   ├── dbscan.py
│   ├── hdbscan_model.py
│   ├── gaussian_mixture.py
│   └── spectral.py
├── data/
│   └── students.csv
├── figures/
├── results/
├── run_all.py
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10 or newer
- Internet access for installing Python packages
- VS Code or another Python editor

## 2. Setup on Windows (VS Code / PowerShell)

Open the project folder in VS Code. Open Terminal and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 3. Run all eight algorithms

From the project root:

```powershell
python run_all.py
```

Run one algorithm individually:

```powershell
python -m algorithms.kmeans
python -m algorithms.kmedoids
python -m algorithms.agglomerative
python -m algorithms.divisive
python -m algorithms.dbscan
python -m algorithms.hdbscan_model
python -m algorithms.gaussian_mixture
python -m algorithms.spectral
```

The scripts save one CSV assignment file per algorithm in `results/`. `run_all.py` also creates a comparison table and a cluster-profile summary.

## 4. Dataset description

Each row represents one fictional student record. Features:

- `attendance_rate`: attendance percentage.
- `assignment_submission_rate`: percentage of assignments submitted.
- `lms_sessions_per_week`: number of learning-management-system sessions per week.
- `assessment_average`: average assessment score.

`student_id` identifies the row and is not used as a clustering feature. The four numeric features are standardized before clustering so variables measured on different scales do not dominate distance calculations.

## 5. Understanding the output

- `cluster` is the group assigned by an algorithm.
- Cluster numbers such as `0`, `1`, and `2` are arbitrary labels; label `0` is not inherently better than label `1`.
- For DBSCAN and HDBSCAN, `-1` generally means the algorithm treated the observation as noise rather than assigning it to a cluster.
- Silhouette score is calculated only when at least two non-noise clusters exist and the score is mathematically defined. A higher score can indicate better separation, but it should not be used alone to decide which clustering is best.
- Compare cluster profiles to understand the characteristics of each group.

## 6. Important interpretation notes

1. K-Means, K-Medoids, Agglomerative, Bisecting K-Means, GMM, and Spectral Clustering use three groups/components in this demonstration. This is an illustrative setting, not proof that three is the correct number for every dataset.
2. DBSCAN and HDBSCAN use density-related parameters. Their results can change when those parameters change.
3. Bisecting K-Means is used as a practical top-down divisive method; it is not the only possible divisive hierarchical algorithm.
4. The algorithms may produce different groupings because they define a cluster differently.
5. Results from this small simulated dataset are for learning and demonstration, not for decisions about real students.

## 7. Suggested assignment discussion

When writing your report, explain for each algorithm:
- Its clustering family and basic principle.
- Whether the number of clusters must be specified in advance.
- Its main strengths and limitations.
- The groups/noise points produced on this dataset.
- How its result differs from the other algorithms.

Do not claim that the output proves a student's ability, effort, or future performance. The algorithms only group records according to the selected numerical features.
