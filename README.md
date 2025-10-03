# Human Mouse 🖱️

🎯 Human-like mouse movements powered by bezier curves and spline interpolation. Ultra-realistic cursor automation with advanced AI-powered webcam control.



[![PyPI version](https://badge.fury.io/py/human-mouse.svg)](https://badge.fury.io/py/human-mouse)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

Human Mouse is a sophisticated Python package that generates ultra-realistic mouse movements by implementing advanced mathematical algorithms. It uses a combination of bezier curves and spline interpolation to create smooth, natural-looking cursor trajectories that closely mimic human behavior.

**🚀 NEW: Advanced 2025 Webcam Mouse Controller**
- AI-powered gesture recognition using MediaPipe
- Kalman filtering for ultra-precise mouse prediction
- Optical flow for motion stabilization
- Neural network gesture verification
- Voice command integration
- Real-time performance monitoring and auto-tuning

## Installation

```bash
pip install human-mouse
```

### Optional Dependencies for Advanced Features

```bash
# For webcam control and AI features
pip install opencv-python mediapipe filterpy torch onnxruntime speechrecognition psutil GPUtil scipy

# For Linux virtual display support
pip install python-xlib
```

## Core Functions & Examples

### Basic Movement

Move cursor to specific coordinates with natural trajectory

```python
from human_mouse import MouseController

mouse = MouseController()
mouse.move(500, 300)  # Move to coordinates
mouse.move(800, 600, speed_factor=0.5)  # Move faster
```

### 🚀 Advanced Webcam Hand-Controlled Mouse

Control mouse using hand gestures detected by webcam with cutting-edge AI.

```python
from human_mouse import WebcamMouseController, GAMING_CONFIG, PRECISION_CONFIG, CASUAL_CONFIG

# Choose configuration
controller = WebcamMouseController(GAMING_CONFIG)  # High FPS, responsive
# controller = WebcamMouseController(PRECISION_CONFIG)  # Smooth, accurate
# controller = WebcamMouseController(CASUAL_CONFIG)  # Balanced

controller.run()
```

#### Gesture Controls:
- 🤏 **Pinch** (thumb + index finger): Left click
- ✊ **Fist**: Right click
- 👆👇 **Two Fingers**: Scroll up/down
- 🎮 **Hold Pinch**: Drag mode
- ⚡ **Double Pinch**: Double click
- 🎤 **Voice Commands**: "click", "right click", "scroll up/down"

#### Advanced Features:
- 🔬 **Kalman Filtering**: Ultra-precise mouse prediction
- 🌊 **Optical Flow**: Motion stabilization and prediction
- 🧠 **Neural Networks**: AI gesture verification (optional)
- 🎯 **Auto-tuning**: Performance optimization based on system load
- 📊 **Real-time Monitoring**: FPS, CPU, memory tracking
- 🎵 **Voice Control**: Speech recognition integration

### Random Movement

Move to a random screen position using human-like patterns

```python
mouse.move_random()  # Move to random position
mouse.move_random(speed_factor=2.0)  # Slower random movement
```

### Click Operations

Execute a single click
```python
mouse.perform_click(500, 300)  # Move and click
```

Natural double click
```python
mouse.perform_double_click(500, 300)  # Move and double click
```

Right-click action
```python
mouse.perform_context_click(500, 300)  # Move and right click
```

### Movement Patterns

Enable zigzag movements for more natural patterns
```python
zigzag_mouse = MouseController(always_zigzag=True)
zigzag_mouse.move(500, 300)
```

### Virtual Display Support

Linux virtual display support
```python
virtual_mouse = MouseController(is_virtual=True)
virtual_mouse.move(500, 300)
```

## Advanced Features

### Movement Patterns
- Bezier curve interpolation for smooth trajectories
- Spline-based path generation
- Randomized movement variance
- Natural acceleration/deceleration
- Configurable zigzag patterns

### Webcam Controller Configurations

#### Gaming Mode (60 FPS)
```python
GAMING_CONFIG = WebcamConfig(
    target_fps=60,
    smoothing_alpha=0.1,  # Very responsive
    pinch_threshold=35.0,
    dynamic_sensitivity=True,
    max_sensitivity=3.0
)
```

#### Precision Mode (30 FPS)
```python
PRECISION_CONFIG = WebcamConfig(
    target_fps=30,
    smoothing_alpha=0.5,  # Very smooth
    pinch_threshold=45.0,
    dynamic_sensitivity=False,
    base_sensitivity=0.8
)
```

#### Casual Mode (30 FPS)
```python
CASUAL_CONFIG = WebcamConfig(
    target_fps=30,
    smoothing_alpha=0.3,
    pinch_threshold=40.0,
    dynamic_sensitivity=True
)
```

### Custom Configuration

```python
from human_mouse import WebcamConfig

custom_config = WebcamConfig(
    target_fps=45,           # Target FPS
    smoothing_alpha=0.2,     # Movement smoothness (0-1, lower = smoother)
    pinch_threshold=38.0,    # Gesture sensitivity
    dynamic_sensitivity=True,# Auto-adjust sensitivity
    show_fps=True,           # Display performance metrics
    show_gestures=True       # Show gesture landmarks
)

controller = WebcamMouseController(custom_config)
```

## Platform Support

- ✅ **Windows**: Full native support
- ✅ **macOS**: Full native support
- ✅ **Linux**: Supports both native and virtual displays

## Technical Requirements

- Python 3.10+
- Webcam (for gesture control)
- Dependencies:
  - numpy
  - pyautogui
  - scipy
  - opencv-python (for webcam)
  - mediapipe (for hand tracking)
  - filterpy (for Kalman filtering)
  - torch (for neural networks)
  - onnxruntime (for accelerated inference)
  - speechrecognition (for voice control)
  - psutil (for performance monitoring)
  - python-xlib (optional, for Linux virtual display)

## Complete Example

```python
from human_mouse import MouseController, WebcamMouseController, GAMING_CONFIG
import time

# Traditional mouse control
mouse = MouseController(always_zigzag=True)
mouse.move(500, 300)
time.sleep(0.5)
mouse.perform_click()

# Advanced webcam control
webcam_mouse = WebcamMouseController(GAMING_CONFIG)
webcam_mouse.run()  # Runs until 'q' is pressed
```

## Contributing

We welcome contributions! Please feel free to submit pull requests.



## License

MIT License - see the LICENSE file for details.

## Support

- Issues: [GitHub Issues](https://github.com/Vedx6/Neural-Mouse/issues)

## Demo Videos

### Random Move Demo
https://github.com/user-attachments/assets/fa5b900b-01c3-4312-819c-1f558005b54e

### Webcam Gesture Control Demo
*Coming soon - showcase of advanced AI-powered gesture recognition*


