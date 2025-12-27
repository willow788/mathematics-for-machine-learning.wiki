# Contributing Guide

Thank you for your interest in contributing to **Mathematics for Machine Learning**!  🎉

This guide will help you contribute effectively, whether you're fixing bugs, adding features, improving documentation, or creating new mathematical implementations.

## 🌟 Ways to Contribute

- **Code contributions** - New algorithms, optimizations, implementations
- **Documentation** - Wiki pages, code comments, tutorials
- **Visualizations** - New plots, animations, interactive demos
- **Bug fixes** - Resolve issues, improve accuracy
- **Examples** - Add use cases, applications, notebooks
- **Tests** - Validation scripts, correctness checks

## 🚀 Getting Started

### 1. Fork and Clone

```bash
# Fork the repo on GitHub first, then: 
git clone https://github.com/YOUR-USERNAME/mathematics-for-machine-learning.git
cd mathematics-for-machine-learning
```

### 2. Create a Branch

Use descriptive branch names: 

```bash
# For features
git checkout -b feat/lagrange-3d-visualization

# For bug fixes
git checkout -b fix/hessian-matrix-indexing

# For documentation
git checkout -b docs/gradient-descent-tutorial
```

**Naming conventions:**
- `feat/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation
- `refactor/` - Code restructuring
- `test/` - Testing additions

### 3. Set Up Environment

```bash
python -m venv . venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 📝 Contribution Guidelines

### Code Style

**Python code should:**
- Follow **PEP 8** style guide
- Use descriptive variable names (prefer `gradient` over `g`)
- Include docstrings for functions
- Add comments explaining mathematical concepts
- Keep functions focused (single responsibility)

**Example:**

```python
def compute_gradient(f, point, h=1e-5):
    """
    Compute the gradient of a multivariable function using central difference.
    
    Parameters:
    -----------
    f : callable
        Function to differentiate, accepts unpacked point coordinates
    point : list of float
        Point at which to evaluate gradient
    h : float, optional
        Step size for numerical differentiation (default: 1e-5)
    
    Returns:
    --------
    list of float
        Gradient vector [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]
    
    Example:
    --------
    >>> def f(x, y): return x**2 + y**2
    >>> compute_gradient(f, [3.0, 4.0])
    [6.0, 8.0]
    """
    n = len(point)
    gradient = []
    
    for i in range(n):
        # Central difference:  [f(x+h) - f(x-h)] / (2h)
        point_plus = point. copy()
        point_minus = point.copy()
        point_plus[i] += h
        point_minus[i] -= h
        
        partial = (f(*point_plus) - f(*point_minus)) / (2 * h)
        gradient.append(partial)
    
    return gradient
```

### Documentation Standards

**Every implementation should include:**

1. **Code comments** - Explain the math, not just the syntax
2. **Docstrings** - Function purpose, parameters, returns, examples
3. **Explanation file** - `.txt` or `.md` with mathematical background
4. **Usage examples** - In `if __name__ == "__main__"` block

**Example explanation file:**

````text name=explanationOfGradient.txt
# Gradient Computation

## Mathematical Background

The gradient of a function f:  ℝⁿ → ℝ is a vector of partial derivatives:

∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]

It points in the direction of steepest ascent. 

## Numerical Method

This implementation uses central difference approximation: 

∂f/∂xᵢ ≈ [f(x + heᵢ) - f(x - heᵢ)] / (2h)

where eᵢ is the i-th unit vector. 

## Accuracy

- Error: O(h²)
- Recommended h: 1e-5 to 1e-7
- Trade-off: smaller h → better approximation but floating-point errors

## Applications in ML

- Gradient descent optimization
- Backpropagation
- Sensitivity analysis