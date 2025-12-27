# Linear Algebra

Fundamental matrix operations and visualizations that power machine learning algorithms.

## 📖 Overview

Linear algebra is the backbone of machine learning:

- **Neural Networks** - Matrix multiplications in forward/backward pass
- **PCA** - Eigenvalue decomposition for dimensionality reduction
- **SVD** - Recommender systems, matrix factorization
- **Transformations** - Data preprocessing, feature engineering
- **Linear Systems** - Solving Ax = b in optimization

## 📂 Available Implementations

### 1. Function Visualization

**File:** `src/linear algebra/visualising functions`

Creates **dual visualizations** of mathematical functions:

1. **3D Surface Plot** - Full function geometry
2. **Contour Plot** - Top-down level curves

#### **Example Function:**

```python
def f(x, y):
    return np.sin(np.sqrt(x**2 + y**2))
```

This creates a **radial wave pattern** emanating from the origin.

#### **Usage:**

```bash
python src/linear\ algebra/visualising\ functions
```

#### **What You'll See:**

**Left Panel (3D Surface):**
- Rainbow-colored surface showing function height
- X, Y axes spanning [-5, 5]
- Z-axis showing function values
- Smooth surface with 1000×1000 grid resolution

**Right Panel (Contour Plot):**
- Top-down view of level curves
- Each contour line represents constant function value
- Color gradient matching 3D surface
- Colorbar showing value scale

#### **Customization Examples:**

```python
# Saddle function
def f(x, y):
    return x**2 - y**2

# Gaussian (bell curve)
def f(x, y):
    return np.exp(-(x**2 + y**2))

# Rosenbrock function (ML optimization benchmark)
def f(x, y):
    return (1 - x)**2 + 100*(y - x**2)**2

# Himmelblau function (multi-modal)
def f(x, y):
    return (x**2 + y - 11)**2 + (x + y**2 - 7)**2
```

---

## 🎨 Visualization Techniques

### Grid Creation

```python
x = np.linspace(-5, 5, 1000)  # 1000 points from -5 to 5
y = np.linspace(-5, 5, 1000)
X, Y = np.meshgrid(x, y)      # Create 2D grid
```

**Why meshgrid?**
- Converts 1D arrays into 2D coordinate grids
- Enables element-wise function evaluation
- Required for surface and contour plotting

### 3D Surface Plotting

```python
from mpl_toolkits.mplot3d import Axes3D

axis1 = fig.add_subplot(1, 2, 1, projection='3d')
axis1.plot_surface(X, Y, Z, cmap='rainbow_r', edgecolor='none')
```

**Parameters:**
- `cmap='rainbow_r'` - Color scheme (reverse rainbow)
- `edgecolor='none'` - Remove grid lines for smooth surface
- `projection='3d'` - Enable 3D rendering

### Contour Plotting

```python
contour = axis2.contour(X, Y, Z, cmap='rainbow')
fig.colorbar(contour, ax=axis2)
```

**Benefits:**
- Shows level sets where f(x, y) = constant
- Reveals gradient direction (perpendicular to contours)
- Easier to see critical points than 3D

---

## 🔬 Mathematical Concepts

### Level Curves

A **level curve** is the set of points where f(x, y) = c for constant c. 

**Example:** For f(x, y) = x² + y², level curves are circles: 
- f(x, y) = 1 → circle of radius 1
- f(x, y) = 4 → circle of radius 2
- f(x, y) = 9 → circle of radius 3

**In ML:** Decision boundaries are level curves of classification functions.

### Gradient Perpendicularity

The gradient ∇f is always **perpendicular** to level curves. 

**Why?** Moving along a level curve keeps function value constant, so derivative in that direction is zero.

**Visualization:** On contour plots, the gradient points from one contour to the next.

---

## 📊 Advanced Plotting Features

### Colormaps

Different colormaps highlight different features:

```python
cmap='rainbow'        # Full spectrum (good for general use)
cmap='viridis'        # Perceptually uniform (best for science)
cmap='plasma'         # High contrast
cmap='twilight'       # Cyclic (for periodic data)
cmap='coolwarm'       # Diverging (for +/- data)
```

### Resolution Control

```python
# Low resolution (fast, rough)
x = np.linspace(-5, 5, 100)

# Medium resolution (balanced)
x = np.linspace(-5, 5, 500)

# High resolution (slow, smooth)
x = np.linspace(-5, 5, 1000)
```

### Layout Optimization

```python
plt.tight_layout()  # Automatically adjust spacing
```

Prevents: 
- Overlapping labels
- Cut-off titles
- Subplot collisions

---

## 🎓 Learning Applications

### 1. Understanding Optimization

Plot a loss function and see:
- **Minima** - Low points (dark blue on default colormap)
- **Maxima** - High points (dark red)
- **Saddle Points** - Mix of min/max in different directions

### 2. Gradient Visualization

Add gradient arrows to contour plots: 

```python
U = -np.gradient(Z)[1]  # -∂Z/∂x (negative for descent)
V = -np.gradient(Z)[0]  # -∂Z/∂y

plt.quiver(X[::50, ::50], Y[::50, ::50], 
           U[::50, :: 50], V[::50, :: 50], 
           color='white', alpha=0.7)
```

### 3. Optimization Path Tracking

Overlay gradient descent trajectory:

```python
# Starting point
x_current, y_current = 3.0, 3.0
learning_rate = 0.1
path_x, path_y = [x_current], [y_current]

for _ in range(50):
    grad_x = numerical_gradient_x(f, x_current, y_current)
    grad_y = numerical_gradient_y(f, x_current, y_current)
    
    x_current -= learning_rate * grad_x
    y_current -= learning_rate * grad_y
    
    path_x.append(x_current)
    path_y.append(y_current)

# Plot on contour
plt.plot(path_x, path_y, 'wo-', linewidth=2, markersize=8)
```

---

## 🔗 Connections to Machine Learning

| Concept | ML Application |
|---------|----------------|
| Contour plots | Loss landscapes, decision boundaries |
| 3D surfaces | Visualizing high-dimensional projections |
| Level curves | Classification boundaries (SVM, logistic regression) |
| Gradients | Backpropagation direction |
| Meshgrids | Feature space discretization |

---

## 📚 Common Benchmark Functions

Test your visualization skills on these ML-relevant functions:

### Convex Bowl (Easy Optimization)
```python
def f(x, y):
    return x**2 + y**2
```

### Rosenbrock Valley (Hard Optimization)
```python
def f(x, y):
    return (1 - x)**2 + 100 * (y - x**2)**2
```

### Beale Function (Multiple Minima)
```python
def f(x, y):
    return ((1. 5 - x + x*y)**2 + 
            (2.25 - x + x*y**2)**2 + 
            (2.625 - x + x*y**3)**2)
```

### Ackley Function (Many Local Minima)
```python
def f(x, y):
    return (-20 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2))) -
            np.exp(0.5 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y))) +
            np.e + 20)
```

---

## 🎨 Styling Tips

### Dark Theme Plots

```python
fig, ax = plt.subplots(facecolor='#0a0e27')
ax.set_facecolor('#0d1117')
```

### High-DPI Export

```python
plt.savefig('output.png', dpi=300, bbox_inches='tight')
```

### Interactive 3D Rotation

```python
# After creating 3D plot
plt.show()  # Click and drag to rotate! 
```

---

## 🚀 Planned Features

Future additions to Linear Algebra section: 

- **Matrix Operations** - From-scratch implementation of multiplication, inverse, determinant
- **Eigenvalue Decomposition** - Power iteration, QR algorithm
- **PCA Implementation** - Manual principal component analysis
- **Linear Transformations** - Rotation, scaling, shearing visualizations
- **Orthogonalization** - Gram-Schmidt process
- **SVD** - Singular value decomposition and applications

---

## 📖 Further Reading

- **Books:**
  - *Linear Algebra Done Right* by Sheldon Axler
  - *Introduction to Linear Algebra* by Gilbert Strang
  
- **Online:**
  - [3Blue1Brown - Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
  - [MIT OCW 18.06 - Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)

---

## 🐛 Troubleshooting

**Problem:** Plots appear pixelated  
**Solution:** Increase `linspace` resolution: `np.linspace(-5, 5, 2000)`

**Problem:** 3D plot shows grid lines  
**Solution:** Add `edgecolor='none'` to `plot_surface()`

**Problem:** Colorbar not showing  
**Solution:** Ensure you save the contour object:  `contour = ax. contour(... )`

**Problem:** Memory error with high resolution  
**Solution:** Reduce grid size or plot smaller domain

---

**Next:** Explore [Vector Calculus](Vector-Calculus) (coming soon) →