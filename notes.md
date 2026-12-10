# WiDeFus Research Notes

## 1. Project Objective

Simulate Wi-Fi Channel State Information (CSI) and recover the human-induced phase component using component decomposition and adaptive feature fusion.

## 2. Observations

- The CSI simulator generates complex-valued CSI data with separate amplitude and phase components.
- Phase preprocessing produces a phase-difference matrix of shape `(999, 30)`.
- Hermite-Gaussian basis functions show the expected Gaussian shape and increasing oscillations at higher orders.
- Increasing the basis count improves reconstruction accuracy but can worsen numerical conditioning.
- A highly orthogonal basis does not necessarily provide the best representation of the target motion signal.

## 3. Problems and Considerations

- Large sigma values produce highly correlated basis columns and numerical ill-conditioning.
- Increasing the number of basis functions can make the least-squares problem less numerically stable.
- The best sigma and basis count may depend on the motion type and signal characteristics.
- The current parameter selection is based on synthetic arm-swing data and needs further validation.

## 4. Questions for Further Investigation

- Does the selected basis configuration work well for other motion types?
- How does noise affect Hermite-Gaussian representation?
- Can sparse decomposition separate human-motion and dynamic components effectively?
- How should the regularization parameters be selected?

## 5. Experiments

### 5.1 CSI Preprocessing

Implemented and tested:
- Phase extraction and temporal phase unwrapping.
- Butterworth low-pass filtering.
- Phase differencing between consecutive time samples.

The resulting phase-difference matrix has shape `(999, 30)`.

### 5.2 Hermite-Gaussian Basis Construction

Implemented normalized Hermite-Gaussian basis generation using a recurrence relation.

- Basis matrix dimensions: T × N_K.
- Tested with 999 time samples.
- Verified finite values and unit column norms.
- Checked numerical orthogonality using the Gram matrix HᵀH.
- Visualized the first eight basis functions in `figures/hermite_basis.png`.

### 5.3 Sigma Sensitivity Experiment

Tested sigma values: 30, 60, 100, 150, 200.

| Sigma | Relative reconstruction error | Condition number |
|---:|---:|---:|
| 30 | 0.709453 | 1.000 |
| 60 | 0.378702 | 1.000 |
| 100 | 0.0000296 | 2.09 × 10³ |
| 150 | 4.55 × 10⁻¹⁰ | 1.83 × 10⁸ |
| 200 | 6.71 × 10⁻¹³ | 8.00 × 10¹¹ |

Observations:
- Sigma 30 and 60 produced highly orthogonal basis columns but relatively high reconstruction errors.
- Sigma 100 provided a very accurate reconstruction with more manageable conditioning.
- Sigma 150 and 200 produced extremely low reconstruction errors but severe numerical ill-conditioning.

### 5.4 Basis-Count Sensitivity Experiment

Tested with sigma = 100.

| Basis count | Relative reconstruction error | Condition number |
|---:|---:|---:|
| 10 | 0.469082 | 1.001 |
| 15 | 0.129360 | 1.142 |
| 20 | 0.008343 | 4.374 |
| 25 | 0.000345 | 67.2 |
| 30 | 0.000030 | 2.09 × 10³ |
| 35 | 0.000000199 | 1.07 × 10⁵ |
| 40 | 0.000000003 | 8.13 × 10⁶ |

Observations:
- Increasing the number of basis functions improves reconstruction accuracy.
- Numerical conditioning deteriorates as the basis count increases.
- Twenty basis functions provide a promising balance between reconstruction accuracy and numerical stability for the tested signal.

## 6. Provisional Experimental Configuration

| Parameter | Value |
|---|---:|
| Sigma | 100 |
| Number of basis functions | 20 |
| Number of time samples | 999 |
| Number of subcarriers | 30 |
| Motion type tested | Arm swing |

These are provisional experimental values, not final parameters for all motion types.

## 7. Next Implementation Stage

Implement the sparse decomposition solver:

Θ ≈ H(C_h + C_d)

with:
- Group sparsity regularization on C_h.
- Elementwise sparsity regularization on C_d.
- Proximal-gradient optimization.
- Objective-function tracking and synthetic-data validation.
