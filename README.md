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
- `notebooks/2_pca_analysis.ipynb`: PCA analysis and explained variance (follows standard PCA steps: standardization, covariance, eigen decomposition, projection)
- `notebooks/3_clustering.ipynb`: k-means and GMM comparison (standard clustering methods)
- `notebooks/4_navigation.ipynb`: graph build and route search demo
- `src/terrain.py`: terrain feature and dataset utilities
- `src/clustering.py`: PCA and clustering helpers
- `src/graph.py`: graph construction and pathfinding helpers
- `src/navigation/`: graph construction and path scoring
- `results/plots/`: exported charts for report/video
- `results/maps/`: exported terrain and path visualizations
- `report.md`: report draft template (export to PDF for final submission)
- `docs/`: planning and rubric alignment notes

**Outputs:**
- Plots and figures are saved to `results/plots/`.
- Maps and visualizations are saved to `results/maps/`.
- Metrics and comparison tables are saved to `results/metrics/`.

**Note:** PCA and clustering steps in this project follow standard textbook methods (see notebooks for code and equations).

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

