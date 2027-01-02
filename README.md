# APLR
**Automatic Piecewise Linear Regression**

## About
APLR allows you to build predictive and interpretable regression or classification machine learning models in Python, using the Automatic Piecewise Linear Regression (APLR) methodology developed by Mathias von Ottenbreit. APLR often rivals tree-based methods in predictive accuracy, while offering smoother, more interpretable predictions.

Models can consist of two types of terms, chosen with the `term_type` parameter:
- **Splines** (`"spline"`, the default), which give smooth effects and usually far fewer terms. How smooth they are depends mostly on `spline_degrees_of_freedom`, which is chosen automatically by default. Try a lower value, for example 2, if the effects are too wiggly. If interactions are too important compared to main effects, try a lower `interaction_degrees_of_freedom_multiplier` or a higher `penalty_for_interactions`.
- **Piecewise linear terms** (`"aplr"`), as in the published article. These were the default before version 11.0.0.

Which type predicts best depends on the data. `APLRTuner` tries both by default.

## Documentation
**Resources:**
- [Presentation and guides](https://github.com/ottenbreit-data-science/aplr/tree/main/documentation)
- [Examples](https://github.com/ottenbreit-data-science/aplr/tree/main/examples)
- [Published Article](https://rdcu.be/dz7bF)

*Note: APLR has been updated with additional functionality since the article was published, including splines. See the [changelog](https://github.com/ottenbreit-data-science/aplr/blob/main/CHANGELOG.md).*

**API Reference:**
- [Regression](https://github.com/ottenbreit-data-science/aplr/blob/main/API_REFERENCE_FOR_REGRESSION.md)
- [Classification](https://github.com/ottenbreit-data-science/aplr/blob/main/API_REFERENCE_FOR_CLASSIFICATION.md)
- [Tuning](https://github.com/ottenbreit-data-science/aplr/blob/main/API_REFERENCE_FOR_APLR_TUNER.md)

## Installation
To install APLR, use the following command:

```bash
pip install aplr
```

To include dependencies for plotting, use this command instead:

```bash
pip install aplr[plots]
```

## Availability
APLR is available for Windows, most Linux distributions, and macOS.

## Sponsorship
Consider sponsoring Von Ottenbreit Data Science by clicking the **Sponsor** button on the repository. Sufficient funding will help maintain and further develop APLR.

## Contact Information
For inquiries, please email: [ottenbreitdatascience@gmail.com](mailto:ottenbreitdatascience@gmail.com)

## Citation
If you use APLR in your research, please cite the published article:

> von Ottenbreit, M., De Bin, R. Automatic piecewise linear regression. *Comput Stat* 39, 1867–1907 (2024). https://doi.org/10.1007/s00180-024-01475-4