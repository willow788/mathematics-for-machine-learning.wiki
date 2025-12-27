# Multivariate Calculus

This section covers the calculus of multivariable functions, essential for understanding optimization in machine learning.

## 📖 Overview

Multivariate calculus extends single-variable calculus to functions of multiple variables. In machine learning, this is crucial for:

- **Gradient Descent** - Finding minima of loss functions
- **Optimization** - Minimizing error in neural networks
- **Feature Understanding** - How parameters affect model output
- **Constraint Handling** - Optimizing with restrictions

## 📂 Available Implementations

### 1. Partial Derivatives

**File:** `src/Multivariate Calculus/PartialDerivatives.py`

Computes partial derivatives using three numerical methods:

#### **Methods:**
- **Forward Difference:** `∂f/∂x ≈ [f(x+h) - f(x)] / h`
- **Backward Difference:** `∂f/∂x ≈ [f(x) - f(x-h)] / h`
- **Central Difference:** `∂f/∂x ≈ [f(x+h) - f(x-h)] / (2h)` ⭐ Most accurate

#### **Usage Example:**

```python
from PartialDerivatives import partial_derivatives

def f(x, y):
    return x**2 + y**3

point = [1.0, 2.0]

# Compute ∂f/∂x at (1, 2)
pd_x = partial_derivatives(f, point, var_indx=0, method='central')
print(f"∂f/∂x = {pd_x}")  # ≈ 2.0

# Compute ∂f/∂y at (1, 2)
pd_y = partial_derivatives(f, point, var_indx=1, method='central')
print(f"∂f/∂y = {pd_y}")  # ≈ 12.0
```

#### **When to Use Each Method:**
| Method | Accuracy | Speed | Use Case |
|--------|----------|-------|----------|
| Forward | O(h) | Fast | Quick approximations |
| Backward | O(h) | Fast | Boundary conditions |
| Central | O(h²) | Slower | High-accuracy needs |

---

### 2. Gradient Computation

**File:** `src/Multivariate Calculus/gradient.py`

Computes the **gradient vector** ∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ] which points in the direction of steepest ascent.

#### **Theory:**

The gradient is fundamental to optimization: 
- **Gradient Descent:** Move in direction `-∇f` to minimize
- **Newton's Method:** Uses gradient and Hessian
- **Backpropagation:** Computes gradients of loss w.r.t. weights

#### **Usage Example:**

```python
from gradient import grad

def f(x, y):
    return x**2 + 3*x*y + y**2

point = [1.0, 2.0]
gradient = grad(f, point, method='central')
print(f"∇f({point}) = {gradient}")  # ≈ [7.0, 5.0]
```

#### **Interpretation:**
- At point (1, 2), moving in direction [7, 5] increases function value fastest
- For minimization: move in direction [-7, -5]

---

### 3. Hessian Matrix

**File:** `src/Multivariate Calculus/hessian.py`

Computes the **Hessian matrix** H, containing all second partial derivatives: 

```
H = [∂²f/∂x²    ∂²f/∂x∂y ]
    [∂²f/∂y∂x   ∂²f/∂y²  ]
```

#### **Applications:**

1. **Curvature Analysis** - Understand function shape
2. **Newton's Method** - Second-order optimization:  `x_new = x - H⁻¹∇f`
3. **Convexity Testing** - If H is positive definite → convex function
4. **Saddle Point Detection** - Mixed eigenvalues indicate saddle

#### **Usage Example:**

```python
from hessian import hessianFunc

def f(x, y):
    return x**2 + y**3

point = [1.0, 2.0]
H = hessianFunc(f, point)

print("Hessian matrix:")
for row in H:
    print(row)
# Expected: [[2, 0], [0, 12]] (approximately)
```

#### **Analyzing the Hessian:**

```python
import numpy as np

H = np.array([[2, 0], [0, 12]])
eigenvalues = np.linalg.eigvals(H)

if all(eigenvalues > 0):
    print("Local minimum (convex)")
elif all(eigenvalues < 0):
    print("Local maximum (concave)")
else:
    print("Saddle point")
```

---

### 4. Lagrange Multipliers

**Files:** 
- `src/Multivariate Calculus/lagrange multipliers/main.py`
- `src/Multivariate Calculus/lagrange multipliers/explanations.txt`

Solves **constrained optimization** problems: 

```
Minimize:    f(x, y) = x² + 2y² - 2x
Subject to: g(x, y) = x² + y² - 4 = 0
```

#### **Theory:**

At a constrained extremum, the gradients of the objective and constraint are parallel: 

```
∇f = λ∇g
```

where λ is the **Lagrange multiplier**.

#### **Geometric Interpretation:**

The level curve of f(x, y) is **tangent** to the constraint curve g(x, y) = 0 at extrema.

#### **Implementation:**

The code: 
1. Forms the Lagrangian system of equations
2. Solves numerically using `scipy.optimize.fsolve`
3. Tests multiple initial guesses to find all critical points
4. Visualizes with contour plots + constraint circle

#### **Usage Example:**

```bash
python src/Multivariate\ Calculus/lagrange\ multipliers/main.py
```

**Output:**
```
Critical points (x, y):
(x, y) = (1.7889, 1.0772), λ = 1.2111, f(x,y) = 1.1056
(x, y) = (-1.7889, -1.0772), λ = -1.2111, f(x,y) = 8.8944
... 
```

Plus a beautiful visualization showing: 
- Rainbow contour plot of f(x, y)
- Constraint circle x² + y² = 4
- Critical points marked on the circle

---

### 5. Vector Field Visualization

**File:** `src/Multivariate Calculus/vector visualisation/main.py`

Visualizes the vector field **F(x, y) = (-y, x)** with particle flow simulation.

#### **What It Shows:**

- **Streamplot:** Continuous flow lines following the vector field
- **Particle Animation:** 12 particles starting on a circle, flowing with the field
- **Color Mapping:** Magnitude of vectors shown by color gradient

#### **Usage Example:**

```bash
python src/Multivariate\ Calculus/vector\ visualisation/main.py
```

#### **Mathematical Insight:**

The field F(x, y) = (-y, x) represents:
- **Rotation:** Particles rotate counterclockwise around origin
- **Conservative Field:** No divergence or curl
- **Incompressible Flow:** Particles maintain density

#### **Customization:**

Change the vector field: 
```python
# Original:  rotation field
U = -Y
V = X

# Try:  radial field
U = X
V = Y

# Try: saddle field
U = X
V = -Y
```

---

## 🎓 Learning Progression

**Recommended order:**

1. **Partial Derivatives** → Understand how functions change
2. **Gradient** → Combine partials into optimization direction
3. **Hessian** → Add curvature for faster optimization
4. **Lagrange Multipliers** → Handle constraints
5. **Vector Fields** → Visualize multi-dimensional behavior

## 🔬 Mathematical Concepts

### Central Difference Formula

Most implementations use central difference for accuracy:

```python
∂f/∂x ≈ [f(x + h, y) - f(x - h, y)] / (2h)
```

**Why central difference?**
- Error:  O(h²) vs O(h) for forward/backward
- More stable numerically
- Symmetrical approximation

### Choosing Step Size (h)

Default:  `h = 1e-5`

- Too large → Inaccurate approximation
- Too small → Numerical precision issues (float limitations)
- Sweet spot: `1e-5` to `1e-7`

---

## 📊 Visualization Examples

All scripts produce publication-quality plots:

- **3D Surface Plots** - See function shape
- **Contour Plots** - Level curves and optimization paths
- **Vector Fields** - Flow and direction visualization
- **Constraint Geometry** - Tangency conditions

---

## 🔗 Connections to Machine Learning

| Concept | ML Application |
|---------|----------------|
| Gradient | Backpropagation, gradient descent |
| Hessian | Second-order optimizers (Newton, L-BFGS) |
| Lagrange Multipliers | SVMs, constrained neural networks |
| Vector Fields | Dynamical systems, ODEs in neural ODEs |
| Partial Derivatives | Chain rule, sensitivity analysis |

---

## 📚 Further Reading

- **Books:**
  - *Calculus* by James Stewart
  - *Vector Calculus* by Marsden & Tromba
  
- **Online:**
  - [3Blue1Brown - Multivariable Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
  - [Khan Academy - Multivariable Calculus](https://www.khanacademy.org/math/multivariable-calculus)

---

## 🐛 Common Issues

**Problem:** Gradient returns wrong values  
**Solution:** Check `var_indx` parameter (0 for x, 1 for y, etc.)

**Problem:** Hessian matrix not symmetric  
**Solution:** Numerical precision issue; ensure h = 1e-5

**Problem:** Lagrange multiplier finds no solutions  
**Solution:** Try more initial guesses in different regions

---

**Next:** Explore [Linear Algebra](Linear-Algebra) implementations →