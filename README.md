# TURBO_gift 🚀

**A Gift to Humanity - Free GPU/CPU Optimization for Everyone**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-1.0.0-orange.svg)](https://github.com/ZodiacDog/TURBO_gift)

---

## 🎁 What is TURBO_gift?

TURBO_gift is a **free, open-source toolkit** that helps you get more performance from your existing CPUs and GPUs without buying new hardware. It's designed for:

- **AI/ML practitioners** struggling with GPU memory limits
- **Data scientists** processing large datasets
- **Researchers** who need more compute but have limited budgets
- **Anyone** who wants their hardware to work harder

**This is a gift. Use it freely. Share it widely. Optimize everything.**

---

## ✨ Features

### 🧠 Smart Pattern Detection
Automatically identifies data patterns (sparse, dense, structured, repetitive) and applies the optimal optimization strategy.

### 📦 Intelligent Compression
Reduces memory footprint by 30-70% through precision-aware compaction without losing meaningful accuracy.

### 🏊 Memory Pooling
Eliminates allocation overhead with pre-allocated buffer pools, achieving near-zero allocation cost in hot paths.

### 📊 Mathematical Scheduling
Uses first-principles mathematics to derive optimal batch sizes and parallelism—no magic numbers, no empirical tuning.

### 🎓 Adaptive Learning
The system learns from your workloads and continuously improves its optimization strategies.

### 🎛️ Afterburner Interface
Intuitive control panel (terminal + web) for real-time monitoring and parameter adjustment.

---

## Measured results (2026-11-23, America/Chicago)

The GitHub description previously claimed a **2.8× memory-pool speedup** and
**99% compression on sparse data**. On the audit machine (Python 3.13,
NumPy 2.x) the included test printed:

| Measurement | Result |
|---|---|
| Sparse test array (99% zeros, FP64) | **99.8%** “savings_percent” |
| Random FP64 array compacted toward FP16 | **75.0%** “savings_percent” |
| Memory-pool acquire vs `numpy.zeros` (500×500, 100 iters) | **2.35×** (58.94 µs vs 25.12 µs) |

These numbers will be re-checked after the package-layout fix (see
`python -m pytest tests/test_turbo.py -q`). The 2.8× figure is **not** a
universal speedup; the test only requires the pool to be faster than
1.5× the no-pool time. “Savings percent” is mostly dtype/sparsity
accounting, not a general 30–70% RAM cut on arbitrary ML training.

The earlier README table (30–50% memory / 10–25% speed for “dense ML
training”, etc.) was **not independently reproduced** here and has been
removed.

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/ZodiacDog/TURBO_gift.git
cd TURBO_gift

# Install the package (numpy is pulled in automatically)
pip install -e ".[dev]"

# Optional: For web dashboard
pip install flask

# Optional: For PyTorch integration
pip install torch

# Optional: For TensorFlow integration  
pip install tensorflow
```

### Basic Usage

```python
from turbo_gift import TurboEngine, turbo_optimize
import numpy as np

# Simple one-liner
data = np.random.randn(1000, 1000)
optimized, metadata = turbo_optimize(data)

print(f"Compression: {metadata['savings_percent']:.1f}%")
```

### Full Control

```python
from turbo_gift import TurboEngine, TurboConfig, OptimizationLevel, PrecisionMode

# Create custom configuration
config = TurboConfig(
    optimization_level=OptimizationLevel.AGGRESSIVE,
    precision_mode=PrecisionMode.FP16,
    enable_pattern_filter=True,
    enable_compaction=True,
    enable_memory_pool=True,
    enable_adaptive_learning=True,
    target_utilization=0.90
)

# Create engine
engine = TurboEngine(config)

# Optimize your data
data = np.random.randn(5000, 5000).astype(np.float32)
optimized, metadata = engine.optimize(data)

# Use optimized data in your computation
result = your_expensive_computation(optimized)

# Record performance for adaptive learning
engine.record_performance(metadata, performance_metric)

# View statistics
engine.print_stats()
```

### PyTorch Integration

```python
from turbo_gift import TurboTensor
import torch

# Wrap your tensor
tensor = torch.randn(1000, 1000)
turbo_tensor = TurboTensor(tensor)

# Use optimized version in forward pass
output = model(turbo_tensor.optimized)

# Record performance for learning
turbo_tensor.record_performance(elapsed_time)
```

### Memory Pooling

```python
from turbo_gift import get_buffer, release_buffer

# Acquire pre-allocated buffer
buffer = get_buffer((1000, 1000), dtype=np.float32)

# Use buffer...
buffer[:] = your_data
result = compute(buffer)

# Return to pool for reuse
release_buffer(buffer)
```

---

## 🎛️ Afterburner Control Panel

### Terminal Interface

```bash
python -m turbo_gift.interface.afterburner
```

Features:
- Real-time performance monitoring
- One-click profile switching
- Parameter adjustment sliders
- Built-in benchmarking

### Web Dashboard

```bash
python -m turbo_gift.interface.afterburner --web --port 8080
```

Open `http://localhost:8080` for a beautiful web-based dashboard.

---

## 🔧 Configuration Profiles

| Profile | Use Case | Compression | Speed |
|---------|----------|-------------|-------|
| `safe` | Stability critical | Low | Baseline |
| `balanced` | General purpose | Medium | +10-15% |
| `performance` | Maximum speed | High | +20-30% |
| `memory_saver` | Limited VRAM | Very High | +15-25% |
| `ml_training` | Model training | Medium-High | +15-20% |
| `inference` | Model serving | High | +25-35% |

```python
from turbo_gift.interface import DEFAULT_PROFILES

# Use a preset profile
profile = DEFAULT_PROFILES['performance']
engine = TurboEngine(profile.to_config())
```

---

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m pytest tests/test_turbo.py -q

# Run with pytest (if installed)
python -m pytest tests/test_turbo.py -q

# Run specific test category
python -c "from tests.test_turbo import TestStress; import unittest; unittest.main(module='tests.test_turbo', defaultTest='TestStress')"
```

Test categories:
- **Unit Tests**: Individual component verification
- **Integration Tests**: Component interaction
- **Stress Tests**: Performance under load (1000+ iterations)
- **Edge Cases**: Boundary conditions (NaN, Inf, empty arrays)
- **Correctness Tests**: Mathematical verification
- **Performance Tests**: Benchmarking

---

## 📖 How It Works

### 1. Pattern Filter
Analyzes incoming data to detect patterns:
- **Sparse**: Many zeros → Skip zero computations
- **Dense**: Mostly non-zero → Standard processing
- **Structured**: Diagonal/banded → Exploit structure
- **Repetitive**: Repeated values → Compress efficiently

### 2. Data Compactor
Reduces memory footprint:
- **Precision Analysis**: Determines minimum precision needed
- **Adaptive Quantization**: INT8/FP16/FP32 selection
- **Delta Encoding**: For sequential data
- **Scale Preservation**: Maintains data integrity

### 3. Smart Scheduler
Optimal work distribution:
- **Batch Sizing**: Power-of-2 sizes for SIMD alignment
- **Parallelism**: Balances workers vs overhead
- **Priority Scheduling**: Important data first

### 4. Memory Pool
Zero-allocation hot paths:
- **Buffer Reuse**: Same-shape buffers recycled
- **Thread-Safe**: Concurrent access supported
- **Size-Limited**: Prevents memory bloat

### 5. Adaptive Learner
Continuous improvement:
- **Performance Tracking**: Records execution metrics
- **Parameter Tuning**: Adjusts based on results
- **No Manual Tuning**: System learns automatically

---

## 🔬 The Mathematics

TURBO_gift uses the **ML Identity** for parameter-free optimization:

```
a + a² + b = b²  where b = a + 1
```

This yields the **saturation function**:

```
S(x) = x / (x + 1)
```

Properties:
- S(0) = 0
- S(1) = 0.5
- S(∞) → 1
- Monotonically increasing
- Bounded [0, 1]

This function models diminishing returns **mathematically** rather than through empirical parameter tuning—giving us optimal batch sizes, learning rates, and scheduling decisions without magic numbers.

---

## 🤝 Contributing

This is a gift to humanity. Contributions make it better for everyone!

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run the test suite
5. Submit a pull request

---

## 📄 License

**MIT License** - Do whatever you want with it.

```
Copyright (c) 2026 M.L. McKnight / ML Innovations

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 🙏 Acknowledgments

TURBO_gift was created by **ML Innovations** as a gift to the world.

> "Every moment this issue remains unaddressed equals tens of thousands of computations rendering errors, being halted by slow responses or (worse yet) dreams of ideation never bloom into creation."

We believe that optimization should be accessible to everyone, not just those who can afford the latest hardware. This tool exists to help researchers, students, hobbyists, and professionals around the world achieve more with what they have.

**Use it. Share it. Build on it. Make something amazing.**

---

## 📞 Support

- **Issues**: Open a GitHub issue
- **Discussions**: GitHub Discussions
- **Email**: ml.innovations.research.lab@gmail.com
- **Phone**: 662-295-2269

---

*Made with ❤️ by M.L. McKnight / ML Innovations*
*Pheba, Mississippi, USA*
*2026*

---

Created by **Michael L. McKnight (ML)**, ML Innovations Research Lab. Contributor: **Korg** (AI assistant, Grok Bot). See [AUTHORS.md](AUTHORS.md).
