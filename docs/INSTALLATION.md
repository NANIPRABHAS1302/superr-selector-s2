# Installation & Environment Guide
## SupeRR Selector Season 2 — Pressure-Based Cricket Player Reliability Analytics

This document provides a clean, reproducible installation guide for developers, academic evaluators, and analytics professionals.

---

## 1. System Requirements & Runtime Environment

- **Operating System**: Windows 10/11, macOS (Apple Silicon / Intel), or Ubuntu Linux 22.04+
- **Python Version**: **Python 3.12.x** (Validated on **Python 3.12.10**)
  > [!IMPORTANT]
  > **Python 3.12 is the authoritative project runtime**. Do not use Python 3.14 or unreleased preview versions, as compiled C-extensions for scientific libraries (`scipy`, `scikit-learn`, `numpy`) lack stable pre-built wheels on upcoming Python revisions.

---

## 2. Windows PowerShell Setup (Primary Guide)

Follow these steps using Windows PowerShell:

### Step 2.1: Clone or Navigate to the Repository
```powershell
cd path/to/SupeRR-Selector-S2
```

### Step 2.2: Ensure Script Execution Permissions (if required)
If PowerShell restricts script execution, run in an administrative terminal or for the current process:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

### Step 2.3: Create a Python 3.12 Virtual Environment
```powershell
py -3.12 -m venv .venv
```
*(If the `py` launcher is not configured, substitute with `python3.12 -m venv .venv`)*

### Step 2.4: Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
Verify activation:
```powershell
python --version
# Expected output: Python 3.12.x
```

### Step 2.5: Upgrade Package Manager & Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. macOS / Linux Setup

```bash
# 1. Create Python 3.12 virtual environment
python3.12 -m venv .venv

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Upgrade pip and install requirements
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Package Dependency Overview

All dependencies are locked and verified for strict forward-compatibility in `requirements.txt`:

| Package Category | Packages & Minimum Versions | Purpose in Pipeline |
| :--- | :--- | :--- |
| **Scientific Computing & Dataframes** | `numpy>=1.26.0,<3.0.0`<br>`pandas>=2.1.0`<br>`scipy>=1.11.0`<br>`scikit-learn>=1.3.0` | In-memory delivery grouping, empirical Bayes random effects estimation, regularized ridge regression, and out-of-fold expected baseline models. |
| **Visualization & App** | `matplotlib>=3.7.0`<br>`seaborn>=0.12.0`<br>`plotly>=5.15.0`<br>`streamlit>=1.28.0` | Multi-panel diagnostic figures, 2D decision quadrant matrices, and the interactive War Room dashboard. |
| **Testing & Quality Assurance** | `pytest>=8.0.0`<br>`pytest-cov>=4.1.0` | 115 unit and integration tests across data cleaning, pressure engine, Bayes reliability, and dashboard consistency. |

---

## 5. Verification & Sanity Checks

### Test Suite Execution
Execute the automated test suite to verify full algorithmic parity:
```powershell
python -m pytest tests/ -v
```
**Expected Result**: `115 passed in ~38s` (100% pass rate).

### Interactive War Room Dashboard Launch
Launch the Streamlit analytics application:
```powershell
python -m streamlit run app/warroom_dashboard.py
```
Open your browser to `http://localhost:8501`.

---

## 6. Troubleshooting Common Issues

1. **PowerShell `cannot be loaded because running scripts is disabled`**:
   - Solution: Execute `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current shell.
2. **Missing C++ Build Tools on SciPy install**:
   - Solution: Ensure you are using Python 3.12.10 64-bit on Windows; pre-compiled wheels are installed automatically without requiring MSVC compilers.
3. **ModuleNotFoundError: No module named 'src'**:
   - Solution: The repository includes `pyproject.toml` which registers `pythonpath = ["src", "."]`. Alternatively, run commands using `python -m pytest` or `python -m streamlit run ...`.
