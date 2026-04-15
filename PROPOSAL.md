# Mars Rover Terrain-Aware Navigation: Project Proposal

**Student Name:** [Your Name]  
**Course:** CSCI 4022 (Advanced Data Science)  
**Project Type:** Solo / Group  
**Date Submitted:** April 14, 2026

---

## Proposal Checklist Answers

**1. What data or source will you use?**

Synthetic Mars-like terrain data generated programmatically to simulate realistic rover navigation scenarios. The dataset consists of a 100×100 grid of terrain cells, each with six engineered features: elevation (m), slope (degrees), surface roughness (0–1 scale), texture contrast (0–1 scale), dust index (proxy for traversability), and thermal inertia (0–1 scale). Each cell also includes science score (0–1, indicating scientific interest) and traversal cost (0–100, reflecting energy/risk to traverse). Total dataset size: 10,000 data points.

**2. Where do the data come from? Are they experimental or observational?**

The data are synthetically generated using procedural terrain generation techniques (Perlin noise + layered features) to create realistic yet controllable terrain. This is an **experimental simulation**, not observational data from real rover missions. The advantage is that ground truth is known: we control which clusters should matter for safe routing, and we can measure the true value of cluster-aware routing on a landscape designed to demonstrate terrain structure.

**3. Why is this project interesting to you? What questions do you hope to answer?**

Autonomous rover navigation under uncertainty is a core challenge in robotics and space exploration. The key research question is: **Can unsupervised terrain clustering improve rover safety and efficiency compared to baseline shortest-path routing?** Specifically: Do terrain clusters (discovered without labels) correspond to meaningful regions (safe/hazardous, high/low science value)? Can we use these clusters to weight a navigation graph to find routes that trade modest path cost for significantly improved safety? This project combines dimensionality reduction and clustering—core CSCI 4022 techniques—with practical graph-based pathfinding.

**4. What variables or features matter? Do you expect relationships between them?**

**Key features:**
- Terrain properties: elevation, slope, roughness, dust index → expect strong correlation (high-elevation regions tend to be rougher and dustier)
- Traversal cost: directly measured; should correlate positively with slope, roughness, and dust index
- Science score: varies by region; higher in certain geographic clusters (e.g., specific crater basins)
- Cluster membership: expected to strongly predict both traversal cost and science score; clusters should capture coherent terrain regions

**Expected relationships:**
- High elevation → high slope, roughness, and traversal cost
- Specific clusters (e.g., crater basin vs. plains) → distinct cost and science profiles
- PCA reduction should preserve enough variance (target: >70% with 2 components) to visualize clusters meaningfully

**5. What noise or limitations should we worry about?**

- **Synthetic data:** Results are not validated against real rover data; simulator assumptions may not hold in practice
- **Grid structure:** 8-neighbor connectivity and uniform cell size simplify real terrain topography and rover kinematics
- **Static environment:** no dynamic obstacles, environmental changes, or sensor uncertainty
- **Feature independence:** terrain features are generated independently; real terrain has complex correlations
- **Cost function:** traversal cost is deterministic and observable; real rovers have uncertain sensor readings and localization error
- **Assumption:** we assume that cluster-aware weighting (penalizing hazardous regions) reliably improves safety; this should be validated on new test environments

**6. What prior work or references might guide you?**

- **Terrain-aware robotics:** Mars Exploration Rover (MER) and Curiosity use terrain classification and risk assessment in path planning (NASA technical reports)
- **Clustering for segmentation:** Standard applications of k-means and GMM in image segmentation (e.g., terrain type classification) and unsupervised learning for terrain clustering
- **Graph-based pathfinding:** Dijkstra's algorithm and weighted graph search are foundational; we extend this with learned terrain weights
- **PCA and dimensionality reduction:** MMDS §7 (Principal Component Analysis) and lecture notes on variance maximization and feature interpretation
- **Course references:** CSCI 4022 lectures on clustering (k-means, GMM/EM), similarity and representations, and graph algorithms

**7. Which course methods do you plan to apply (be specific)?**

1. **Principal Component Analysis (PCA)** – Reduce 6-D terrain features to 2-D for visualization and intuition; compute explained variance ratio and loadings to interpret feature contributions
2. **K-means clustering** – Partition terrain into k clusters (k=3–7 tested); select k via silhouette coefficient and Davies-Bouldin index; compare against GMM
3. **Gaussian Mixture Models (GMM/EM)** – Soft clustering alternative to k-means; use silhouette metric to compare model quality
4. **Graph-based routing (Dijkstra shortest path)** – Build a weighted terrain graph with 8-neighbor connectivity; compute shortest paths under two weighting schemes: (a) baseline = traversal cost only, (b) cluster-aware = traversal cost + cluster-specific penalty multipliers
5. **Quantitative comparison** – Measure improvement via path cost, path length, mean traversal cost per cell, and mean science score; report percent improvements

**Key deliverables:** 
- 4 Jupyter notebooks (data generation, PCA analysis, clustering comparison, navigation + visualization)
- Quantitative results table (baseline vs. cluster-aware routing)
- 2D mission map with both routes overlaid
- Interactive 3D terrain visualization with static routes
- Animated 3D rover traversal demo
- Professional written report and presentation video

---

## Summary

This project applies core CSCI 4022 methods (PCA, clustering, graph analysis) to a well-defined rover navigation problem. The result is a comparison of baseline and cluster-aware routing strategies on synthetic but realistic Mars terrain, with quantitative metrics and professional visualizations to support conclusions about unsupervised learning's value for navigation under uncertainty.

