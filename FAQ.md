# Frequently Asked Questions (FAQ)

Common questions about the Mathematics for Machine Learning repository.

## 🎯 General Questions

### What is this repository for?

This repository teaches the mathematical foundations of machine learning by implementing key concepts **from first principles**. Instead of using high-level libraries as black boxes, we build algorithms from scratch to understand what's happening under the hood.

### Who is this for?

Perfect for: 
- **Students** learning calculus, linear algebra, or ML
- **Developers** wanting to understand the math behind frameworks
- **Researchers** needing reference implementations
- **Educators** looking for teaching materials
- **Self-learners** who prefer hands-on understanding

### Do I need to know advanced math?

**Basic requirements:**
- High school algebra
- Basic Python programming
- Willingness to learn! 

**Helpful but not required:**
- Calculus (single variable)
- Linear algebra basics
- NumPy familiarity

The repository is designed to **teach** these concepts, so you'll learn as you go.

### Why not just use TensorFlow/PyTorch?

We intentionally avoid high-level ML frameworks in core implementations because: 

1. **Understanding** - See exactly how gradients are computed
2. **Debugging** - Know what can go wrong and why
3. **Customization** - Build non-standard methods
4. **Interviews** - Many ML interviews expect mathematical depth
5. **Research** - Innovate beyond existing frameworks

**Note:** The planned `applied_ml/` section WILL use these frameworks to connect theory to practice.

---

## 🔧 Setup & Installation

### What Python version do I need?

**Recommended:** Python 3.9 or 3.10

**Minimum:** Python 3.8

**Check your version:**
```bash
python --version
```

### What are the dependencies?

**Core dependencies:**
- `numpy` - Numerical arrays and math
- `matplotlib` - Plotting and visualization
- `scipy` - Advanced optimization (Lagrange multipliers)

**Optional:**
- `jupyterlab` - Interactive notebooks
- `ipython` - Enhanced REPL

**Install all:**
```bash
pip install numpy matplotlib scipy jupyterlab
```

### Do I need a GPU?

**No! ** All implementations run efficiently on CPU. We're doing pure math computation, not training large neural networks.

### Can I use this on Windows?

**Yes!** All code is cross-platform. 

**Minor differences:**
- Virtual environment activation:  `.venv\Scripts\activate` (Windows) vs `source .venv/bin/activate` (Mac/Linux)
- Path separators: Use Python's `pathlib` or forward slashes work in Git Bash

### How do I run the examples? 

**From repository root:**

```bash
# General pattern
python src/<category>/<script>.py

# Examples: 
python src/Multivariate\ Calculus/gradient. py
python src/linear\ algebra/visualising\ functions
```

**Tip:** The backslashes escape spaces in folder names.  Alternatively: 
```bash
cd "src/Multivariate Calculus"
python gradient.py
```

---

## 📖 Mathematical Concepts

### What's the difference between partial derivatives and gradients?

**Partial derivative:** Rate of change with respect to ONE variable, holding others constant. 

Example:  `∂f/∂x` for `f(x, y) = x² + y²` is `2x`

**Gradient:** Vector of ALL partial derivatives. 

Example: `∇f = [∂f/∂x, ∂f/∂y] = [2x, 2y]`

### Why use numerical derivatives instead of symbolic?

**Numerical (central difference):**
- ✅ Works for any Python function
- ✅ Handles discontinuities and non-smooth functions
- ✅ Mirrors how automatic differentiation works
- ❌ Approximate (not exact)

**Symbolic (SymPy, calculus):**
- ✅ Exact derivatives
- ❌ Requires symbolic expression, not general functions
- ❌ Can't handle black-box functions

**In ML:** Backpropagation is essentially symbolic differentiation applied via chain rule.

### What is central difference and why use it?

**Forward difference:**
```python
(f(x + h) - f(x)) / h  # Error:  O(h)
```

**Central difference:**
```python
(f(x + h) - f(x - h)) / (2h)  # Error: O(h²)
```

**Why central? **
- More accurate for same step size h
- Symmetric → cancels some error terms
- Standard in numerical analysis

### What's a good step size (h)?

**Default:** `h = 1e-5`

**Guidelines:**
- Too large (h > 1e-3): Inaccurate approximation
- Too small (h < 1e-9): Floating-point precision errors
- Sweet spot: `1e-5` to `1e-7`

**Test it:**
```python
for h in [1e-3, 1e-5, 1e-7, 1e-9]:
    grad = compute_gradient(f, point, h=h)
    print(f"h={h}: {grad}")
```

### What is the Hessian matrix?

The **Hessian** is a matrix of all second partial derivatives: 

```
H = [∂²f/∂x²      ∂²f/∂x∂y  ]
    [∂²f/∂y∂x     ∂²f/∂y²   ]
```

**Uses:**
- Optimization (Newton's method)
- Convexity testing
- Curvature analysis

**Properties:**
- Symmetric (if function is smooth)
- Positive definite → local minimum
- Negative definite → local maximum
- Mixed signs → saddle point

### When do I use Lagrange multipliers?

**Use Lagrange multipliers for constrained optimization:**

```
Minimize: f(x, y)
Subject to: g(x, y) = 0
```

**Example:** Minimize distance to origin on a curve. 

**Theory:** At optimum, gradients are parallel:  `∇f = λ∇g`

**ML applications:**
- Support Vector Machines
- Constrained neural networks
- Resource allocation

---

## 🎨 Visualization Questions

### Plots don't appear when I run scripts

**Problem:** Using remote server or headless environment

**Solutions:**

1. **Save instead of show:**
```python
plt.savefig('output.png')
# plt.show()  # Comment this out
```

2. **Use non-interactive backend:**
```python
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
```

3. **SSH with X11 forwarding:**
```bash
ssh -X user@server
```

### How do I change plot colors?

**Colormaps:**
```python
plt.contour(X, Y, Z, cmap='viridis')  # Blue-green-yellow
plt.contour(X, Y, Z, cmap='plasma')   # Purple-orange
plt.contour(X, Y, Z, cmap='twilight') # Cyclic colors
```

**List all available:**
```python
import matplotlib.pyplot as plt
print(plt.colormaps())
```

### How do I make plots higher resolution?

**For screen display:**
```python
plt.figure(figsize=(12, 10), dpi=120)
```

**For saving:**
```python
plt.savefig('output.png', dpi=300, bbox_inches='tight')
```

### Can I make interactive 3D plots?

**Yes! ** The default 3D plots are interactive: 

```python
from mpl_toolkits.mplot3d import Axes3D

# After creating plot
plt.show()  # Click and drag to rotate! 
```

**For advanced interactivity, try:**
```bash
pip install plotly
```

```python
import plotly.graph_objects as go

fig = go.Figure(data=[go.Surface(z=Z, x=X, y=Y)])
fig.show()  # Opens in browser with rotation, zoom, pan
```

---

## 🐛 Troubleshooting

### `ModuleNotFoundError: No module named 'numpy'`

**Solution:** Install dependencies:
```bash
pip install numpy matplotlib scipy
```

**If using virtual environment:**
```bash
source .venv/bin/activate  # Activate first! 
pip install numpy matplotlib scipy
```

### Gradient returns `None` or wrong values

**Common issues:**

1. **Function definition:**
```python
# ❌ Wrong:  returns list, not unpacked values
def f(point):
    x, y = point
    return x**2 + y**2

# ✅ Correct:  accepts unpacked arguments
def f(x, y):
    return x**2 + y**2
```

2. **Variable index:**
```python
# x is index 0, y is index 1
partial_derivatives(f, [1, 2], var_indx=0)  # ∂f/∂x
partial_derivatives(f, [1, 2], var_indx=1)  # ∂f/∂y
```

### Hessian matrix is not symmetric

**Cause:** Numerical precision or incorrect implementation

**Check:**
```python
H = hessianFunc(f, point)
print(np.allclose(H, np.array(H).T))  # Should be True
```

**Fix:** Ensure second derivative implementation uses consistent h:
```python
def second_deriv(f, point, var_i, var_j, h=1e-5):
    # Use same h for both derivatives
    ... 
```

### Lagrange multiplier finds no solutions

**Cause:** Initial guesses not near any solution

**Fix:** Try more starting points:
```python
guesses = [
    (2, 0, 1), (0, 2, 1), (-2, 0, 1), (0, -2, 1),
    (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1),
]
```

### Memory error with visualization

**Cause:** Grid too large

**Fix:** Reduce resolution:
```python
# ❌ Too large
x = np.linspace(-5, 5, 10000)  # 10000 points

# ✅ Reasonable
x = np.linspace(-5, 5, 500)    # 500 points
```

---

## 🚀 Advanced Usage

### Can I use this for my research/project?

**Yes!** This project is MIT licensed - you're free to: 
- Use in commercial projects
- Modify and distribute
- Use in academic research
- Include in educational materials

**Just:** Include the LICENSE file and give attribution.

### How accurate are the numerical methods?

**Partial derivatives (central difference):**
- Error: O(h²) ≈ 1e-10 for h=1e-5
- Sufficient for most ML applications

**Comparison to exact:**
```python
# Exact
def f_prime_exact(x):
    return 2*x

# Numerical
h = 1e-5
f_prime_numerical = (f(x+h) - f(x-h)) / (2*h)

# Error typically < 1e-9
```

### Can I vectorize these implementations?

**Yes!** Current implementations prioritize clarity.  For speed: 

**Before (loop):**
```python
gradient = []
for i in range(n):
    partial = compute_partial(f, point, i)
    gradient.append(partial)
```

**After (vectorized):**
```python
h_vectors = h * np.eye(n)
gradients = [(f(*(point + h_vec)) - f(*(point - h_vec))) / (2*h)
             for h_vec in h_vectors]
```

### How do I add GPU support?

For pure math functions (current scope): **Not needed**

For future neural network implementations: 
```bash
pip install torch  # or tensorflow
```

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x[0]**2 + x[1]**3
y.backward()
print(x.grad)  # Automatic gradients! 
```

---

## 📚 Learning Resources

### Where can I learn more about the math?

**Multivariate Calculus:**
- [3Blue1Brown - Multivariable Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- *Calculus* by James Stewart

**Linear Algebra:**
- [3Blue1Brown - Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- *Linear Algebra Done Right* by Sheldon Axler

**Optimization:**
- *Convex Optimization* by Boyd & Vandenberghe
- [Stanford CS229 - Machine Learning](http://cs229.stanford.edu/)

### Are there video tutorials?

**Coming soon!** Check the [Discussions](https://github.com/willow788/mathematics-for-machine-learning/discussions) for community resources.

### How does this relate to backpropagation?

**Direct connection:**

1. **Forward pass** → Function evaluation
2. **Backward pass** → Gradient computation (chain rule)
3. **Update** → Move in -∇f direction

Our gradient implementations ARE backpropagation for simple functions!

**Next level:** Check `applied_ml/` (coming soon) for neural network backprop.

---

## 🤝 Contributing

### How can I contribute? 

See the full [Contributing Guide](Contributing), but quick summary:

1. **Pick an issue** (or create one)
2. **Fork** the repo
3. **Create branch**:  `git checkout -b feat/your-feature`
4. **Make changes** with clear documentation
5. **Submit PR** with description

### I found a bug.  What do I do?

**Open an issue** with: 
- Bug description
- Steps to reproduce
- Expected vs actual behavior
- Your environment (Python version, OS)

### I have an idea for a new feature

**Great!** Open an issue with: 
- Feature description
- Why it's useful
- Proposed implementation
- ML relevance

### Do I need to be an expert?

**No!** We welcome contributors of all levels: 
- Fix typos in documentation
- Improve code comments
- Add examples
- Suggest improvements
- Write tutorials

---

## 📬 Getting Help

### Where do I ask questions?

1. **Check this FAQ first**
2. **Search existing [issues](https://github.com/willow788/mathematics-for-machine-learning/issues)**
3. **Open a [discussion](https://github.com/willow788/mathematics-for-machine-learning/discussions)** for general questions
4. **Open an [issue](https://github.com/willow788/mathematics-for-machine-learning/issues)** for bugs

### How quickly will I get a response?

This is a community project, so:
- **Issues/bugs:** Usually within 24-48 hours
- **Discussions:** Best effort, may take longer
- **Pull requests:** Reviewed within a week

**Want faster help?** Provide: 
- Clear problem description
- Code to reproduce
- What you've already tried

---

**Still have questions?** Open a [discussion](https://github.com/willow788/mathematics-for-machine-learning/discussions) - we're here to help!  🙋