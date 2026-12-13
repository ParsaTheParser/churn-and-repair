# Estimating hub networks under churn and repair

Code for the numerical section of "Estimating Hub Networks Under Churn and Repair" (Parsa Shirani, supervised by Prof. Abbas Khalili, McGill University).

- hubrepair.py: the model and the repair-aware two-stage hubs weighted graphical lasso
- simulation.py: Section 5.1 (Table 1, Figures 1 and 2)
- grid.py: Section 5.2 (Table 2, Figure 3)

Requirements: numpy, scipy, pandas, networkx, matplotlib, python-igraph.

## Simulation

python simulation.py

This takes a few hours. The results are saved in 'results/'.

## Grid

The grid data are from the SoCal 28-bus dataset (Xie et al., 2025) and are not included here.

1. Clone https://github.com/caltech-netlab/digital-twin-dataset into 'data/digital-twin-dataset' and add its sample dataset.
2. Get access to the dataset from its maintainers and run 'python grid.py download'.
3. Run 'python grid.py'.

## References

- McGillivray, A., Khalili, A., and Stephens, D.A. (2020). Estimating sparse networks with hubs. Journal of Multivariate Analysis, 179:104655.
- Xie, Y., Werner, L., Chen, K., Le, T.-L., Ortega, C., and Low, S.H. (2025). A digital twin of an electrical distribution grid: SoCal 28-bus dataset. arXiv:2504.06588.
