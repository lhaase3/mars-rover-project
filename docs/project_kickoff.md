# Project Kickoff Guide

## 1) Refined Project Question
How can terrain features from Mars rover imagery be clustered into meaningful traversal classes, and how can those classes be used to select safer navigation paths?

## 2) Scope for CSCI 4022 Fit
Core methods to implement:
- PCA for dimensionality reduction and visualization
- k-means clustering
- GMM with EM
- Graph-based route analysis over terrain cells

Stretch methods (only if time remains):
- similarity-based retrieval of terrain patches
- outlier detection for hazard zones

## 3) Data Plan
Primary options:
- NASA/JPL publicly available rover images and terrain products
- If data wrangling is heavy, start with a structured simulated grid and then swap in real features

Expected feature columns:
- elevation
- slope
- roughness
- local texture energy/contrast (from image patches)
- optional confidence/quality score

## 4) Risks and Mitigations
- Missing labels: use internal cluster metrics and domain-informed sanity checks
- Noisy image-derived features: smooth/filter and robust scaling
- Data imbalance by terrain type: stratify sampled image regions
- Time pressure: freeze to MVP by April 18 and only polish after

## 5) Proposal Checklist Mapping
1. Data/source: NASA rover imagery + derived terrain feature table
2. Origin/type: observational mission data and/or simulation for controlled comparison
3. Interest/questions: autonomous safety and traversal efficiency on Mars terrain
4. Variables/relationships: slope/roughness/elevation and difficulty correlations
5. Noise/limits: lighting, sensor variation, missingness, sampling bias
6. Prior work: MMDS and rover terrain classification literature
7. Course methods: PCA, k-means, GMM/EM, graph navigation

## 6) Week-by-Week Plan
April 13-14 (proposal window):
- finalize proposal language
- identify at least one concrete source dataset
- define first-pass schema for feature table

April 15-17:
- build preprocessing + feature extraction script
- produce first clean dataset in `data/processed/`
- run PCA and baseline clustering

April 18-20:
- tune k values/components
- compare k-means vs GMM with quantitative metrics
- create terrain graph and path-cost function

April 21-22:
- finalize plots/tables
- draft report sections and interpretations
- record presentation rehearsal

April 23:
- final QA and submission package

## 7) Report Figure Targets
- Data pipeline diagram
- PCA explained variance plot
- 2D PCA scatter colored by cluster
- Cluster summary table by feature means
- Navigation graph example with selected path
- Ablation or sensitivity chart (k or component count)

## 8) Definition of Done
- Reproducible run from raw/processed data to final plots
- Clear explanation of why selected methods answer your questions
- Honest limitations and next steps
- Submission-ready report + video + repository artifacts
