# Getting Started

Welcome!  This guide will help you set up the Mathematics for Machine Learning repository and run your first examples.

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.8+** (Python 3.9 or 3.10 recommended)
- **pip** (Python package manager)
- **git** (for cloning the repository)

### Optional but Recommended: 
- **Jupyter Lab/Notebook** - For interactive exploration
- **Virtual environment tool** (venv or conda)

## 🔧 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/willow788/mathematics-for-machine-learning.git
cd mathematics-for-machine-learning
```

### Step 2: Create a Virtual Environment (Recommended)

**Using venv (built-in):**
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
. venv\Scripts\activate
```

**Using conda:**
```bash
conda create -n ml-math python=3.10
conda activate ml-math
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Common dependencies include:**
- `numpy` - Numerical computations
- `matplotlib` - Plotting and visualizations
- `scipy` - Scientific computing (optimization, etc.)

If there's no `requirements.txt`, install manually: 
```bash
pip install numpy matplotlib scipy
```

## 🚀 Running Your First Example

### Example 1: Computing Gradients

```bash
python src/Multivariate\ Calculus/gradient.py
```

**What it does:** Computes the gradient of `f(x, y) = x² + y³` at point `(1. 0, 2.0)` using central difference approximation.

### Example 2: Visualizing Vector Fields

```bash
python src/Multivariate\ Calculus/vector\ visualisation/main.py
```

**What it does:** Visualizes the vector field `F(x, y) = (-y, x)` with particle flow animation.

### Example 3: Lagrange Multipliers

```bash
python src/Multivariate\ Calculus/lagrange\ multipliers/main.py
```

**What it does:** Finds constrained extrema of `f(x, y) = x² + 2y² - 2x` subject to `x² + y² = 4`.

### Example 4: Function Visualization

```bash
python src/linear\ algebra/visualising\ functions
```

**What it does:** Creates 3D surface and contour plots of `f(x, y) = sin(√(x² + y²))`.

## 📂 Repository Structure

```
mathematics-for-machine-learning/
├── src/
│   ├── Multivariate Calculus/
│   │   ├── gradient.py              # Gradient computation
│   │   ├── hessian. py               # Hessian matrix
│   │   ├── PartialDerivatives.py    # Partial derivatives
│   │   ├── vector visualisation/    # Vector field plots
│   │   └── lagrange multipliers/    # Constrained optimization
│   ├── linear algebra/
│   │   └── visualising functions    # 3D plots
│   ├── vector_calculus/             # (Planned)
│   └── applied_ml/                  # (Planned)
├── notebooks/                       # Jupyter notebooks
├── utils/                           # Helper functions
├── README.md
└── LICENSE
```

## 🎓 Learning Path

We recommend following this order:

1. **Start with Partial Derivatives** → `PartialDerivatives.py`
2. **Move to Gradients** → `gradient.py`
3. **Understand Second-Order Info** → `hessian.py`
4. **Explore Constrained Optimization** → `lagrange multipliers/main.py`
5. **Visualize Mathematical Concepts** → `vector visualisation/main.py`

## 📊 Using Jupyter Notebooks

If you prefer interactive exploration: 

```bash
# Install Jupyter
pip install jupyterlab

# Launch Jupyter Lab
jupyter lab

# Navigate to notebooks/ directory and open . ipynb files
```

## 🛠️ Troubleshooting

### Problem: `ModuleNotFoundError: No module named 'numpy'`
**Solution:** Install dependencies:  `pip install numpy matplotlib scipy`

### Problem: Plots don't appear
**Solution:** 
- Make sure you have a display backend for matplotlib
- On remote servers, use `plt.savefig('output.png')` instead of `plt.show()`

### Problem: `ImportError` when running scripts
**Solution:** Run from repository root:
```bash
cd mathematics-for-machine-learning
python src/Multivariate\ Calculus/gradient.py
```

### Problem: Permission denied on activation script
**Solution (Linux/Mac):**
```bash
chmod +x . venv/bin/activate
```

## 🎯 Next Steps

Now that you're set up: 

1. **Explore the code** - Read through implementation files
2. **Modify examples** - Change functions and see what happens
3. **Read the wiki** - Check out [Multivariate Calculus](Multivariate-Calculus) and [Linear Algebra](Linear-Algebra) pages
4. **Try your own functions** - Implement new mathematical concepts
5. **Contribute** - See the [Contributing Guide](Contributing)

## 📚 Additional Resources

- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Gallery](https://matplotlib.org/stable/gallery/index.html)
- [SciPy Optimize](https://docs.scipy.org/doc/scipy/reference/optimize. html)

---

**Questions?** Open an [issue](https://github.com/willow788/mathematics-for-machine-learning/issues) or check the [FAQ](FAQ).