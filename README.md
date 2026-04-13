# Mars Rover Terrain Analysis and Navigation

This repository is a starter for CSCI 4022 final project work:
- terrain feature engineering from Mars-like data
- unsupervised terrain clustering (k-means and GMM/EM)
- dimensionality reduction (PCA)
- graph-based navigation on clustered terrain

## Course Alignment
This project directly targets CSCI 4022 methods:
- Distance/similarity on terrain feature vectors
- Clustering with k-means and GMM/EM
- Dimensionality reduction with PCA
- Graph modeling for route analysis and decision support

## Milestones
- Proposal due: Tuesday, April 14, 2026
- Final submission due: Thursday, April 23, 2026

## Repository Layout
- `instructions/`: course instructions and provided PDFs
- `data/raw/`: downloaded Mars imagery or source terrain data
- `data/processed/`: derived tabular features and clean datasets
- `notebooks/1_data_generation.ipynb`: data loading and synthetic fallback generation
- `notebooks/2_pca_analysis.ipynb`: PCA analysis and explained variance
- `notebooks/3_clustering.ipynb`: k-means and GMM comparison
- `notebooks/4_navigation.ipynb`: graph build and route search demo
- `src/terrain.py`: terrain feature and dataset utilities
- `src/clustering.py`: PCA and clustering helpers
- `src/graph.py`: graph construction and pathfinding helpers
- `src/features/`: feature extraction and preprocessing code
- `src/models/`: clustering and PCA modules
- `src/navigation/`: graph construction and path scoring
- `results/plots/`: exported charts for report/video
- `results/maps/`: exported terrain and path visualizations
- `reports/`: figures, metrics, and final report artifacts
- `report.md`: report draft template (export to PDF for final submission)
- `docs/`: planning and rubric alignment notes

## Quick Start
1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run the baseline pipeline:
   - `python src/pipeline.py`

The baseline pipeline can run on synthetic data, so you can start validating methods before pulling full Mars datasets.

## Minimum Viable Results (Week 1)
- A cleaned feature table with slope/elevation/roughness/texture-like columns
- PCA visualization with explained variance
- k-means and GMM comparison table (silhouette, Davies-Bouldin)
- A terrain navigation graph with one example safest path

## Final Deliverables Checklist
- Professional written report with clear methods/results/conclusions
- Video presentation with all required speakers (if team)
- Full code/notebooks and reproducible workflow
- GitHub repository with visible contribution history

See `docs/project_kickoff.md` for a detailed task plan mapped to the proposal checklist and grading expectations.
